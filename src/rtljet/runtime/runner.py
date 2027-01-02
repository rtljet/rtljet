"""Batch GPU simulation runner for compiled RTLJet kernels."""

from __future__ import annotations

import ctypes
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rtljet.runtime.cuda import (
    CudaContext,
    CudaDeviceInfo,
    check_vram_budget,
    compute_gmem_wave_instances,
    detect_gpu,
)

_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_RE_SPILL_STORE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores", re.IGNORECASE)
_RE_SPILL_LOAD = re.compile(r"(\d+)\s+bytes\s+spill\s+loads", re.IGNORECASE)
_RE_STACK = re.compile(r"(\d+)\s+bytes\s+stack\s+frame", re.IGNORECASE)


def parse_jit_stats(jit_log: str) -> dict[str, int]:
    """Extract register usage and spill/stack bytes from CUDA JIT verbose log."""
    m_reg = _RE_REGS.search(jit_log)
    m_st = _RE_SPILL_STORE.search(jit_log)
    m_ld = _RE_SPILL_LOAD.search(jit_log)
    m_stk = _RE_STACK.search(jit_log)
    return {
        "registers": int(m_reg.group(1)) if m_reg else 0,
        "spill_stores": int(m_st.group(1)) if m_st else 0,
        "spill_loads": int(m_ld.group(1)) if m_ld else 0,
        "stack_bytes": int(m_stk.group(1)) if m_stk else 0,
    }


def _validate_max_registers(max_registers: int | str | None) -> int | str | None:
    if max_registers is None or max_registers == "auto":
        return max_registers
    if isinstance(max_registers, bool) or not isinstance(max_registers, int):
        raise ValueError(
            f"Invalid max_registers={max_registers!r}: expected None, 'auto', or integer in [16, 255]"
        )
    if not (16 <= max_registers <= 255):
        raise ValueError(f"max_registers={max_registers} out of CUDA range [16, 255]")
    return max_registers


def select_max_registers_for_l2(
    ctx: CudaContext,
    gpu: CudaDeviceInfo | None,
    kernel_path: Path,
    kernel_name: str,
    block_size: int,
    candidates: Sequence[int] = (255, 192, 160, 128),
) -> tuple[ctypes.c_void_p, int | None, dict[str, int]]:
    """Load PTX module with L2-capacity-aware maxrregcount selection.

    Enforces: SM_count * active_threads_per_sm * local_bytes <= 0.8 * L2_cache_bytes.
    Returns (loaded_module, chosen_max_regs, func_stats).
    """
    is_ptx = kernel_path.suffix.lower() == ".ptx"
    if not is_ptx or gpu is None or gpu.l2_cache_bytes <= 0:
        mod = ctx.load_module(kernel_path)
        assert isinstance(mod, ctypes.c_void_p)
        try:
            fn = ctx.get_function(mod, kernel_name)
            return mod, None, ctx.get_func_stats(fn)
        except Exception:
            ctx.unload_module(mod)
            raise

    def probe(mr: int) -> tuple[ctypes.c_void_p, dict[str, int], int]:
        m, lg = ctx.load_module(kernel_path, max_registers=mr, return_jit_log=True)
        try:
            fn = ctx.get_function(m, kernel_name)
            st = ctx.get_func_stats(fn)
            jit = parse_jit_stats(lg)
            st["spill_stores"] = jit["spill_stores"]
            st["stack_bytes"] = jit["stack_bytes"]
            st["effective_spill"] = max(st["local_bytes"], jit["spill_stores"], jit["stack_bytes"])
            active_blocks = ctx.max_active_blocks_per_sm(fn, block_size)
            return m, st, active_blocks * block_size
        except Exception:
            ctx.unload_module(m)
            raise

    # Probe default (255) first; if zero local/spill bytes, keep immediately with zero extra JIT cost.
    first_mr = candidates[0]
    mod0, st0, thr0 = probe(first_mr)
    if st0["effective_spill"] == 0:
        return mod0, first_mr, st0

    l2_budget = int(gpu.l2_cache_bytes * 0.8)

    def eval_candidate(st: dict[str, int], active_threads_sm: int) -> tuple[bool, int, int]:
        spill = st["effective_spill"]
        total_spill = gpu.sm_count * active_threads_sm * spill
        fits_l2 = total_spill <= l2_budget
        return (fits_l2, spill, active_threads_sm)

    best_mod, best_mr, best_st = mod0, first_mr, st0
    best_score = eval_candidate(st0, thr0)

    try:
        for mr in candidates[1:]:
            try:
                m, st, active_thr = probe(mr)
            except Exception:
                continue
            sc = eval_candidate(st, active_thr)
            better = False
            if sc[0] and not best_score[0]:
                better = True
            elif sc[0] == best_score[0]:
                if sc[1] < best_score[1] or (sc[1] == best_score[1] and sc[2] > best_score[2]):
                    better = True
            if better:
                ctx.unload_module(best_mod)
                best_mod, best_mr, best_st, best_score = m, mr, st, sc
            else:
                ctx.unload_module(m)
    except Exception:
        ctx.unload_module(best_mod)
        raise

    return best_mod, best_mr, best_st


@dataclass(frozen=True)
class RunResult:
    module: str
    mode: str
    kernel_path: Path
    gpu_name: str
    num_instances: int
    num_cycles: int
    seed: int
    elapsed_ms: float
    signatures: list[int]
    xor_checksum: int
    max_registers: int | None = None
    jit_registers: int = 0
    jit_spill_bytes: int = 0

    @property
    def total_cycles(self) -> int:
        return self.num_instances * self.num_cycles

    @property
    def gcycles_per_sec(self) -> float:
        if self.elapsed_ms <= 0.0:
            return 0.0
        return (self.total_cycles / (self.elapsed_ms / 1000.0)) / 1e9

    def to_summary_dict(self) -> dict:
        return {
            "module": self.module,
            "mode": self.mode,
            "kernel_path": str(self.kernel_path),
            "gpu_name": self.gpu_name,
            "num_instances": self.num_instances,
            "num_cycles": self.num_cycles,
            "total_cycles": self.total_cycles,
            "seed": self.seed,
            "elapsed_ms": round(self.elapsed_ms, 4),
            "gcycles_per_sec": round(self.gcycles_per_sec, 4),
            "xor_checksum": f"0x{self.xor_checksum:08x}",
            "max_registers": self.max_registers,
            "jit_registers": self.jit_registers,
            "jit_spill_bytes": self.jit_spill_bytes,
            "sample_signatures": [f"0x{v:08x}" for v in self.signatures[:8]],
        }


def _resolve_kernel_spec(
    target: str | Path,
    *,
    mode: str | None = None,
    kernel_name: str | None = None,
    prefer_ptx: bool = False,
) -> tuple[Path, str, str, str, int | None, int, int, int, Path | None, int, str]:
    """Return (kernel_path, mode, module_name, kernel_name, compiled_block_size, shmem_bytes, kway, gmem_mem_bytes_per_inst, mem_init_file, mem_init_bytes, mem_init_sha256)."""
    p = Path(target).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Kernel or manifest not found: {p}")

    if p.suffix.lower() == ".json":
        manifest = json.loads(p.read_text(encoding="utf-8"))
        abi = manifest.get("kernel_abi", "sim_v1")
        if abi != "sim_v1":
            raise ValueError(
                f"Manifest {p.name} has kernel_abi={abi!r}, incompatible with standard 4-arg run_batch()."
            )
        arts = manifest.get("artifacts", {})
        cubin = arts.get("cubin")
        ptx = arts.get("ptx")
        if prefer_ptx and ptx and Path(ptx).is_file():
            kpath = Path(ptx)
        else:
            kpath = Path(cubin) if (cubin and Path(cubin).is_file()) else Path(ptx)
        if not kpath.is_file():
            raise FileNotFoundError(f"Manifest references missing kernel file: {kpath}")
        compiled_bs = manifest.get("block_size")
        shmem_bytes = int(manifest.get("shmem_bytes", 0))
        kway = int(manifest.get("kway", 1))
        gmem_mem_bytes_per_inst = int(manifest.get("gmem_mem_bytes_per_inst", 0))
        mem_init_bytes = int(manifest.get("mem_init_bytes", 0))
        raw_init_file = manifest.get("mem_init_file")
        mem_init_file = Path(raw_init_file) if raw_init_file else None
        mem_init_sha256 = str(manifest.get("mem_init_sha256", "") or "")
        manifest_mode = manifest["mode"]
        if mode is not None and mode != manifest_mode:
            raise ValueError(
                f"Mode mismatch: manifest '{p.name}' was compiled for mode={manifest_mode!r}, "
                f"cannot override with mode={mode!r}"
            )
        return (
            kpath,
            manifest_mode,
            manifest.get("module", kpath.stem),
            kernel_name or manifest.get("kernel_name", "rtljet_sim_batch"),
            int(compiled_bs) if compiled_bs is not None else None,
            shmem_bytes,
            kway,
            gmem_mem_bytes_per_inst,
            mem_init_file,
            mem_init_bytes,
            mem_init_sha256,
        )

    inferred_mode = mode
    if inferred_mode is None:
        if ".warp-kway" in p.name or "warp-kway" in p.name:
            inferred_mode = "warp-kway"
        elif ".bitsliced" in p.name or "bitsliced" in p.name:
            inferred_mode = "bitsliced"
        else:
            inferred_mode = "word"
    if inferred_mode == "warp-kway":
        raise ValueError(
            f"warp-kway kernel '{p.name}' must be launched via its .manifest.json "
            "(kway and exact block_size are baked into the compiled kernel)"
        )
    kname_resolved = kernel_name or "rtljet_sim_batch"

    def _ptx_has_extended_abi(ptx_file: Path) -> bool:
        ptx_head = ptx_file.read_text(encoding="utf-8", errors="ignore")
        m_entry = re.search(
            rf"\.entry\s+{re.escape(kname_resolved)}\s*\(([^)]*)\)",
            ptx_head,
            re.DOTALL,
        )
        return bool(m_entry and len(re.findall(r"\.param\b", m_entry.group(1))) > 4)

    def _ptx_has_fixed_smem(ptx_file: Path) -> bool:
        ptx_head = ptx_file.read_text(encoding="utf-8", errors="ignore")
        return bool(re.search(r"\.shared\b[^;]*\b(?:sh_mem_|sh_dff\b)", ptx_head))

    if p.suffix.lower() == ".ptx":
        if _ptx_has_extended_abi(p):
            raise ValueError(
                f"Kernel '{p.name}' requires extra parameters (e.g. spilled $mem_v2 global-memory scratch or init template); "
                "launch via its .manifest.json instead of a bare .ptx path."
            )
        if _ptx_has_fixed_smem(p):
            raise ValueError(
                f"Kernel '{p.name}' uses fixed-block-size shared memory (@sh_mem_/@sh_dff); "
                "launch via its .manifest.json instead of a bare .ptx path so compiled block_size is enforced."
            )
    elif p.suffix.lower() == ".cubin":
        sibling_ptx = p.with_suffix(".ptx")
        if sibling_ptx.is_file():
            if _ptx_has_extended_abi(sibling_ptx):
                raise ValueError(
                    f"CUBIN kernel '{p.name}' requires extra parameters (e.g. spilled $mem_v2 global-memory scratch or init template); "
                    "launch via its .manifest.json instead of a bare .cubin path."
                )
            if _ptx_has_fixed_smem(sibling_ptx):
                raise ValueError(
                    f"CUBIN kernel '{p.name}' uses fixed-block-size shared memory (@sh_mem_/@sh_dff); "
                    "launch via its .manifest.json instead of a bare .cubin path so compiled block_size is enforced."
                )
        elif inferred_mode == "word":
            raise ValueError(
                f"Bare word-mode CUBIN '{p.name}' cannot be verified for extended ABI parameters "
                "(e.g. spilled $mem_v2 scratch or init template) without a sibling .ptx or .manifest.json; "
                "launch via its .manifest.json."
            )
    return (p, inferred_mode, p.stem, kname_resolved, None, 0, 1, 0, None, 0, "")


def run_batch(
    target: str | Path,
    *,
    instances: int = 65536,
    cycles: int = 1000,
    seed: int = 1,
    mode: str | None = None,
    kernel_name: str | None = None,
    block_size: int | None = None,
    max_registers: int | str | None = "auto",
    device_id: int = 0,
    warmup: bool = False,
) -> RunResult:
    """Execute a compiled RTLJet kernel on GPU and return per-instance output signatures."""
    if instances <= 0:
        raise ValueError("instances must be > 0")
    if cycles <= 0:
        raise ValueError("cycles must be > 0")
    max_registers = _validate_max_registers(max_registers)

    prefer_ptx = max_registers is not None
    (
        kernel_path,
        resolved_mode,
        mod_name,
        kname,
        compiled_bs,
        shmem_bytes,
        kway,
        gmem_mem_bytes_per_inst,
        mem_init_file,
        mem_init_bytes,
        mem_init_sha256,
    ) = _resolve_kernel_spec(
        target, mode=mode, kernel_name=kernel_name, prefer_ptx=prefer_ptx
    )

    resolved_bs = block_size if block_size is not None else (compiled_bs or 128)
    if not (1 <= resolved_bs <= 1024):
        raise ValueError(f"block_size must be in [1, 1024], got {resolved_bs}")
    if shmem_bytes > 48 * 1024:
        raise ValueError(f"Kernel static shmem_bytes={shmem_bytes} exceeds CUDA 48 KB limit")
    if resolved_mode == "warp-kway":
        if compiled_bs is not None and resolved_bs != compiled_bs:
            raise ValueError(
                f"warp-kway requires exact runtime block_size=={compiled_bs} (got {resolved_bs})"
            )
        if kway < 2 or (resolved_bs % (32 * kway)) != 0:
            raise ValueError(
                f"warp-kway launch requires kway>=2 and block_size divisible by 32*kway "
                f"(got kway={kway}, block_size={resolved_bs})"
            )
    elif compiled_bs is not None and shmem_bytes > 0 and resolved_bs > compiled_bs:
        raise ValueError(
            f"Runtime block_size={resolved_bs} exceeds compiled shared-memory layout "
            f"block_size={compiled_bs} (shmem={shmem_bytes} B)"
        )

    is_ptx = kernel_path.suffix.lower() == ".ptx"
    if isinstance(max_registers, int) and not is_ptx:
        raise ValueError(
            f"Numeric max_registers={max_registers} requires a .ptx kernel, got {kernel_path.name}"
        )

    gpu_info = detect_gpu(device_id)
    gpu_name = f"{gpu_info.name} ({gpu_info.arch})" if gpu_info else f"cuda:{device_id}"

    if resolved_mode == "bitsliced":
        work_threads = (instances + 31) // 32
        grid_x = (work_threads + resolved_bs - 1) // resolved_bs
    elif resolved_mode == "warp-kway":
        inst_per_blk = resolved_bs // kway
        grid_x = (instances + inst_per_blk - 1) // inst_per_blk
    else:
        grid_x = (instances + resolved_bs - 1) // resolved_bs

    with CudaContext(device_id=device_id) as ctx:
        chosen_mr: int | None = None
        jit_stats: dict[str, int] = {}
        mod: ctypes.c_void_p | None = None
        try:
            if max_registers == "auto" and is_ptx:
                mod, chosen_mr, jit_stats = select_max_registers_for_l2(
                    ctx, gpu_info, kernel_path, kname, resolved_bs
                )
            elif isinstance(max_registers, int):
                mod, jit_log = ctx.load_module(
                    kernel_path, max_registers=max_registers, return_jit_log=True
                )
                chosen_mr = max_registers
                fn_tmp = ctx.get_function(mod, kname)
                jit_stats = ctx.get_func_stats(fn_tmp)
                parsed = parse_jit_stats(jit_log)
                jit_stats["effective_spill"] = max(
                    jit_stats["local_bytes"], parsed["spill_stores"], parsed["stack_bytes"]
                )
            else:
                loaded = ctx.load_module(kernel_path)
                assert isinstance(loaded, ctypes.c_void_p)
                mod = loaded
                fn_tmp = ctx.get_function(mod, kname)
                jit_stats = ctx.get_func_stats(fn_tmp)
                jit_stats["effective_spill"] = jit_stats["local_bytes"]

            fn = ctx.get_function(mod, kname)
            d_out = ctx.alloc_u32(instances)
            d_gmem = ctypes.c_uint64(0)
            d_mem_init = ctypes.c_uint64(0)
            wave_gmem_bytes = 0
            try:
                if mem_init_bytes > 0:
                    if mem_init_file is None or not mem_init_file.is_file():
                        raise FileNotFoundError(
                            f"Manifest references missing $mem_v2 init template file: {mem_init_file}"
                        )
                    init_blob = mem_init_file.read_bytes()
                    if len(init_blob) != mem_init_bytes:
                        raise ValueError(
                            f"$mem_v2 init template size mismatch: expected {mem_init_bytes} B, got {len(init_blob)} B"
                        )
                    if mem_init_sha256:
                        import hashlib

                        actual_sha = hashlib.sha256(init_blob).hexdigest()
                        if actual_sha != mem_init_sha256:
                            raise ValueError(
                                f"$mem_v2 init template SHA-256 mismatch: expected {mem_init_sha256}, got {actual_sha}"
                            )
                    d_mem_init = ctx.alloc_bytes(mem_init_bytes)
                    ctx.htod_bytes(d_mem_init, init_blob)

                if gmem_mem_bytes_per_inst > 0:
                    wave_inst = compute_gmem_wave_instances(
                        instances,
                        resolved_bs,
                        gmem_mem_bytes_per_inst,
                        gpu_info.l2_cache_bytes,
                    )
                    wave_grid_x = (wave_inst + resolved_bs - 1) // resolved_bs
                    wave_gmem_bytes = wave_grid_x * resolved_bs * gmem_mem_bytes_per_inst
                    check_vram_budget(
                        ctx,
                        wave_gmem_bytes,
                        bytes_per_inst=gmem_mem_bytes_per_inst,
                        instances=wave_inst,
                        block_size=resolved_bs,
                    )
                    d_gmem = ctx.alloc_bytes(wave_gmem_bytes)

                    def _launch_gmem_wave(inst_offset: int, wave_n: int) -> float:
                        w_grid = (wave_n + resolved_bs - 1) // resolved_bs
                        w_gmem = w_grid * resolved_bs * gmem_mem_bytes_per_inst
                        ctx.zero_bytes(d_gmem, w_gmem)
                        wa0 = ctypes.c_uint32(inst_offset + wave_n)
                        wa1 = ctypes.c_uint32(cycles)
                        wa2 = ctypes.c_uint32(seed & 0xFFFFFFFF)
                        wa3 = ctypes.c_uint64(d_out.value + inst_offset * 4)
                        wa4 = ctypes.c_uint32(inst_offset)
                        wa5 = ctypes.c_uint64(d_gmem.value)
                        w_args_list = [
                            ctypes.addressof(wa0),
                            ctypes.addressof(wa1),
                            ctypes.addressof(wa2),
                            ctypes.addressof(wa3),
                            ctypes.addressof(wa4),
                            ctypes.addressof(wa5),
                        ]
                        if mem_init_bytes > 0:
                            wa6 = ctypes.c_uint64(d_mem_init.value)
                            w_args_list.append(ctypes.addressof(wa6))
                        return ctx.launch_and_time(fn, w_grid, resolved_bs, tuple(w_args_list))

                    if warmup:
                        _launch_gmem_wave(0, min(instances, wave_inst))
                    elapsed_ms = 0.0
                    for inst_offset in range(0, instances, wave_inst):
                        wave_n = min(wave_inst, instances - inst_offset)
                        elapsed_ms += _launch_gmem_wave(inst_offset, wave_n)
                else:
                    a0 = ctypes.c_uint32(instances)
                    a1 = ctypes.c_uint32(cycles)
                    a2 = ctypes.c_uint32(seed & 0xFFFFFFFF)
                    a3 = ctypes.c_uint64(d_out.value)
                    arg_list = [
                        ctypes.addressof(a0),
                        ctypes.addressof(a1),
                        ctypes.addressof(a2),
                        ctypes.addressof(a3),
                    ]
                    if mem_init_bytes > 0:
                        a4 = ctypes.c_uint64(d_mem_init.value)
                        arg_list.append(ctypes.addressof(a4))
                    arg_ptrs = tuple(arg_list)
                    if warmup:
                        ctx.launch_and_time(fn, grid_x, resolved_bs, arg_ptrs)
                    elapsed_ms = ctx.launch_and_time(fn, grid_x, resolved_bs, arg_ptrs)
                sigs = ctx.dtoh_u32(d_out, instances)
            finally:
                if d_mem_init.value:
                    ctx.free(d_mem_init)
                if d_gmem.value:
                    ctx.free(d_gmem)
                ctx.free(d_out)
        finally:
            if mod is not None:
                ctx.unload_module(mod)

    xor_all = 0
    for s in sigs:
        xor_all ^= s

    return RunResult(
        module=mod_name,
        mode=resolved_mode,
        kernel_path=kernel_path,
        gpu_name=gpu_name,
        num_instances=instances,
        num_cycles=cycles,
        seed=seed,
        elapsed_ms=elapsed_ms,
        signatures=sigs,
        xor_checksum=xor_all,
        max_registers=chosen_mr,
        jit_registers=jit_stats.get("registers", 0),
        jit_spill_bytes=jit_stats.get("effective_spill", jit_stats.get("local_bytes", 0)),
    )


class CompiledSimulation:
    """High-level Python handle for running repeated GPU batch simulations on a compiled design."""

    def __init__(self, manifest_path: str | Path, *, block_size: int | None = None) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.block_size = block_size if block_size is not None else self.manifest.get("block_size")

    @property
    def module(self) -> str:
        return str(self.manifest["module"])

    @property
    def mode(self) -> str:
        return str(self.manifest["mode"])

    def run(
        self,
        *,
        instances: int = 65536,
        cycles: int = 1000,
        seed: int = 1,
        max_registers: int | str | None = "auto",
        device_id: int = 0,
        warmup: bool = False,
    ) -> RunResult:
        return run_batch(
            self.manifest_path,
            instances=instances,
            cycles=cycles,
            seed=seed,
            block_size=self.block_size,
            max_registers=max_registers,
            device_id=device_id,
            warmup=warmup,
        )

    def sweep(
        self,
        seeds: Sequence[int],
        *,
        instances: int = 65536,
        cycles: int = 1000,
        max_registers: int | str | None = "auto",
        device_id: int = 0,
    ) -> list[RunResult]:
        """Run a multi-seed batch sweep."""
        results: list[RunResult] = []
        for idx, s in enumerate(seeds):
            results.append(
                self.run(
                    instances=instances,
                    cycles=cycles,
                    seed=s,
                    max_registers=max_registers,
                    device_id=device_id,
                    warmup=(idx == 0),
                )
            )
        return results
