"""Zero-dependency NVIDIA CUDA Driver API wrapper via ctypes (libcuda.so.1)."""

from __future__ import annotations

import ctypes
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

CUDA_SUCCESS = 0
CUDA_ERROR_INVALID_PTX = 218
CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222
MIN_SUPPORTED_SM_MAJOR = 5

CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR = 82

# cuModuleLoadDataEx JIT options
CU_JIT_MAX_REGISTERS = 0
CU_JIT_INFO_LOG_BUFFER = 3
CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4
CU_JIT_ERROR_LOG_BUFFER = 5
CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
CU_JIT_LOG_VERBOSE = 12

# cuFuncGetAttribute keys (CUDA Driver API CUfunction_attribute)
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_NUM_REGS = 4

_PTX_VERSION_RE = re.compile(r"^\s*\.version\s+([0-9]+\.[0-9]+)", re.MULTILINE)
_PTX_TARGET_RE = re.compile(r"^\s*\.target\s+(sm_\d+[a-z]?)", re.MULTILINE)


class CudaError(RuntimeError):
    """Raised when a CUDA Driver API call returns a non-zero CUresult."""

    def __init__(self, op: str, code: int, detail: str = "") -> None:
        msg = f"CUDA Driver call '{op}' failed with error code {code}"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)
        self.op = op
        self.code = code


def _format_cuda_driver_version(version: int) -> str | None:
    if version <= 0:
        return None
    return f"{version // 1000}.{(version % 1000) // 10}"


def _query_driver_version(lib: ctypes.CDLL) -> int:
    try:
        drv = ctypes.c_int(0)
        if lib.cuDriverGetVersion(ctypes.byref(drv)) == CUDA_SUCCESS and drv.value > 0:
            return int(drv.value)
    except Exception:
        pass
    return 0


def _extract_ptx_header_meta(data: bytes) -> tuple[str | None, str | None]:
    head = data[:2048].decode("ascii", errors="ignore")
    m_ver = _PTX_VERSION_RE.search(head)
    m_tgt = _PTX_TARGET_RE.search(head)
    return (m_ver.group(1) if m_ver else None), (m_tgt.group(1) if m_tgt else None)


def _format_jit_load_error(
    rc: int,
    *,
    jit_err: str,
    drv_err: str,
    ptx_ver: str | None,
    ptx_target: str | None,
    driver_version: int,
) -> str:
    base = jit_err or drv_err
    drv_str = _format_cuda_driver_version(driver_version)
    meta_parts: list[str] = []
    if ptx_target:
        meta_parts.append(f"target={ptx_target}")
    if ptx_ver:
        meta_parts.append(f"ptx={ptx_ver}")
    if drv_str:
        meta_parts.append(f"installed CUDA driver={drv_str}")
    meta_s = f" ({', '.join(meta_parts)})" if meta_parts else ""

    if rc == CUDA_ERROR_UNSUPPORTED_PTX_VERSION:
        return (
            f"RTLJ_CUDA_UNSUPPORTED_PTX_VERSION: {base or 'PTX version not supported by installed NVIDIA driver'}"
            f"{meta_s}. Upgrade your NVIDIA GPU driver, or recompile for a lower target with --arch <sm_XX>."
        )
    if rc == CUDA_ERROR_INVALID_PTX:
        extra = ""
        if ptx_target:
            m_sm = re.match(r"\Asm_(\d+)", ptx_target)
            if m_sm and int(m_sm.group(1)) < MIN_SUPPORTED_SM_MAJOR * 10:
                extra = " RTLJ_CUDA_UNSUPPORTED_ARCH: requires Maxwell (sm_50) or newer."
        return f"{base or 'a PTX JIT compilation failed'}{meta_s}.{extra}"
    return base


@dataclass(frozen=True)
class CudaDeviceInfo:
    device_id: int
    name: str
    sm_major: int
    sm_minor: int
    sm_count: int
    total_mem_bytes: int
    l2_cache_bytes: int = 0
    max_regs_per_sm: int = 65536
    driver_version: int = 0

    @property
    def arch(self) -> str:
        return f"sm_{self.sm_major}{self.sm_minor}"

    @property
    def driver_cuda_version(self) -> str | None:
        return _format_cuda_driver_version(self.driver_version)


def _load_libcuda() -> ctypes.CDLL:
    if sys.platform == "win32":
        candidates = ("nvcuda.dll", "libcuda.so.1", "libcuda.so")
        primary = "nvcuda.dll"
    else:
        candidates = ("libcuda.so.1", "libcuda.so", "nvcuda.dll")
        primary = "libcuda.so.1"
    for libname in candidates:
        try:
            lib = ctypes.CDLL(libname)
            return lib
        except OSError:
            continue
    raise CudaError("dlopen", -1, f"Could not load {primary} (no NVIDIA driver found)")


def _check(lib: ctypes.CDLL, op: str, rc: int) -> None:
    if rc == CUDA_SUCCESS:
        return
    err_str = ""
    try:
        p = ctypes.c_char_p()
        if lib.cuGetErrorString(ctypes.c_int(rc), ctypes.byref(p)) == CUDA_SUCCESS and p.value:
            err_str = p.value.decode("utf-8", errors="replace")
    except Exception:
        pass
    raise CudaError(op, rc, err_str)


def detect_gpu(device_id: int = 0) -> CudaDeviceInfo | None:
    """Query local NVIDIA GPU info via CUDA Driver API, or return None if unavailable."""
    try:
        lib = _load_libcuda()
        _check(lib, "cuInit", lib.cuInit(ctypes.c_uint(0)))
        dev = ctypes.c_int()
        _check(lib, "cuDeviceGet", lib.cuDeviceGet(ctypes.byref(dev), ctypes.c_int(device_id)))

        name_buf = ctypes.create_string_buffer(256)
        _check(lib, "cuDeviceGetName", lib.cuDeviceGetName(name_buf, ctypes.c_int(256), dev))

        major = ctypes.c_int()
        minor = ctypes.c_int()
        sm_cnt = ctypes.c_int()
        l2_bytes = ctypes.c_int()
        max_regs_sm = ctypes.c_int()
        _check(
            lib,
            "cuDeviceGetAttribute(MAJOR)",
            lib.cuDeviceGetAttribute(ctypes.byref(major), ctypes.c_int(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR), dev),
        )
        _check(
            lib,
            "cuDeviceGetAttribute(MINOR)",
            lib.cuDeviceGetAttribute(ctypes.byref(minor), ctypes.c_int(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR), dev),
        )
        _check(
            lib,
            "cuDeviceGetAttribute(SM)",
            lib.cuDeviceGetAttribute(ctypes.byref(sm_cnt), ctypes.c_int(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT), dev),
        )
        _check(
            lib,
            "cuDeviceGetAttribute(L2)",
            lib.cuDeviceGetAttribute(ctypes.byref(l2_bytes), ctypes.c_int(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE), dev),
        )
        _check(
            lib,
            "cuDeviceGetAttribute(MAX_REGS_SM)",
            lib.cuDeviceGetAttribute(
                ctypes.byref(max_regs_sm), ctypes.c_int(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR), dev
            ),
        )

        total_mem = ctypes.c_size_t()
        _check(lib, "cuDeviceTotalMem_v2", lib.cuDeviceTotalMem_v2(ctypes.byref(total_mem), dev))
        drv_ver = _query_driver_version(lib)

        return CudaDeviceInfo(
            device_id=device_id,
            name=name_buf.value.decode("utf-8", errors="replace"),
            sm_major=major.value,
            sm_minor=minor.value,
            sm_count=sm_cnt.value,
            total_mem_bytes=total_mem.value,
            l2_cache_bytes=l2_bytes.value,
            max_regs_per_sm=max_regs_sm.value,
            driver_version=drv_ver,
        )
    except Exception:
        return None


def _probe_cuda_status(device_id: int = 0) -> dict[str, Any]:
    """Return structured CUDA driver & GPU probe info for `rtljet info` diagnostics."""
    try:
        lib = _load_libcuda()
    except CudaError as exc:
        return {
            "gpu": None,
            "driver_version": 0,
            "driver_cuda_version": None,
            "error": str(exc),
        }
    drv_ver = _query_driver_version(lib)
    drv_str = _format_cuda_driver_version(drv_ver)
    try:
        _check(lib, "cuInit", lib.cuInit(ctypes.c_uint(0)))
        dev = ctypes.c_int()
        _check(lib, "cuDeviceGet", lib.cuDeviceGet(ctypes.byref(dev), ctypes.c_int(device_id)))
    except CudaError as exc:
        return {
            "gpu": None,
            "driver_version": drv_ver,
            "driver_cuda_version": drv_str,
            "error": str(exc),
        }
    gpu = detect_gpu(device_id)
    return {
        "gpu": gpu,
        "driver_version": drv_ver,
        "driver_cuda_version": drv_str,
        "error": None if gpu is not None else "failed to query CUDA device attributes",
    }


class CudaContext:
    """Lightweight RAII CUDA Driver context for loading PTX/CUBIN modules and launching kernels."""

    def __init__(self, device_id: int = 0) -> None:
        self.lib = _load_libcuda()
        self.device_id = device_id
        self._ctx = ctypes.c_void_p()
        _check(self.lib, "cuInit", self.lib.cuInit(ctypes.c_uint(0)))
        dev = ctypes.c_int()
        _check(self.lib, "cuDeviceGet", self.lib.cuDeviceGet(ctypes.byref(dev), ctypes.c_int(device_id)))
        self._dev = dev
        _check(
            self.lib,
            "cuDevicePrimaryCtxRetain",
            self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(self._ctx), dev),
        )
        _check(self.lib, "cuCtxSetCurrent", self.lib.cuCtxSetCurrent(self._ctx))

    def close(self) -> None:
        if self._ctx.value:
            self.lib.cuCtxSetCurrent(ctypes.c_void_p(0))
            self.lib.cuDevicePrimaryCtxRelease(self._dev)
            self._ctx = ctypes.c_void_p()

    def __enter__(self) -> CudaContext:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def load_module(
        self,
        path: str | Path,
        *,
        max_registers: int | None = None,
        return_jit_log: bool = False,
    ) -> ctypes.c_void_p | tuple[ctypes.c_void_p, str]:
        data = Path(path).read_bytes()
        is_ptx = str(path).lower().endswith(".ptx")
        if is_ptx:
            data = data + b"\x00"
        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(data, len(data))

        if max_registers is None and not return_jit_log and not is_ptx:
            _check(self.lib, "cuModuleLoadData", self.lib.cuModuleLoadData(ctypes.byref(mod), buf))
            return mod

        info_buf = ctypes.create_string_buffer(8192)
        err_buf = ctypes.create_string_buffer(8192)
        opts_list: list[int] = [
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ]
        vals_list: list[int] = [
            ctypes.addressof(err_buf),
            len(err_buf),
        ]
        if return_jit_log or max_registers is not None:
            opts_list.extend([
                CU_JIT_INFO_LOG_BUFFER,
                CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                CU_JIT_LOG_VERBOSE,
            ])
            vals_list.extend([
                ctypes.addressof(info_buf),
                len(info_buf),
                1,
            ])
        if max_registers is not None and is_ptx:
            opts_list.append(CU_JIT_MAX_REGISTERS)
            vals_list.append(int(max_registers))

        n_opts = len(opts_list)
        opts_arr = (ctypes.c_int * n_opts)(*opts_list)
        vals_arr = (ctypes.c_void_p * n_opts)(*[ctypes.c_void_p(v) for v in vals_list])
        rc = self.lib.cuModuleLoadDataEx(
            ctypes.byref(mod),
            buf,
            ctypes.c_uint(n_opts),
            opts_arr,
            vals_arr,
        )
        if rc != CUDA_SUCCESS:
            jit_err = err_buf.value.decode("utf-8", errors="replace").strip()
            drv_err = ""
            try:
                p = ctypes.c_char_p()
                if self.lib.cuGetErrorString(ctypes.c_int(rc), ctypes.byref(p)) == CUDA_SUCCESS and p.value:
                    drv_err = p.value.decode("utf-8", errors="replace")
            except Exception:
                pass
            ptx_ver, ptx_target = _extract_ptx_header_meta(data) if is_ptx else (None, None)
            detail = _format_jit_load_error(
                rc,
                jit_err=jit_err,
                drv_err=drv_err,
                ptx_ver=ptx_ver,
                ptx_target=ptx_target,
                driver_version=_query_driver_version(self.lib),
            )
            raise CudaError("cuModuleLoadDataEx", rc, detail)
        if return_jit_log:
            return mod, info_buf.value.decode("utf-8", errors="replace")
        return mod

    def unload_module(self, mod: ctypes.c_void_p) -> None:
        if mod.value:
            _check(self.lib, "cuModuleUnload", self.lib.cuModuleUnload(mod))

    def get_function(self, mod: ctypes.c_void_p, name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        _check(
            self.lib,
            f"cuModuleGetFunction({name})",
            self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8")),
        )
        return fn

    def get_func_stats(self, fn: ctypes.c_void_p) -> dict[str, int]:
        """Query exact hardware register, local-memory (spill/stack), and shared-memory usage."""
        regs = ctypes.c_int()
        lmem = ctypes.c_int()
        smem = ctypes.c_int()
        _check(
            self.lib,
            "cuFuncGetAttribute(NUM_REGS)",
            self.lib.cuFuncGetAttribute(ctypes.byref(regs), ctypes.c_int(CU_FUNC_ATTRIBUTE_NUM_REGS), fn),
        )
        _check(
            self.lib,
            "cuFuncGetAttribute(LOCAL_SIZE_BYTES)",
            self.lib.cuFuncGetAttribute(ctypes.byref(lmem), ctypes.c_int(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES), fn),
        )
        _check(
            self.lib,
            "cuFuncGetAttribute(SHARED_SIZE_BYTES)",
            self.lib.cuFuncGetAttribute(ctypes.byref(smem), ctypes.c_int(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES), fn),
        )
        return {
            "registers": regs.value,
            "local_bytes": lmem.value,
            "shared_bytes": smem.value,
        }

    def max_active_blocks_per_sm(
        self, fn: ctypes.c_void_p, block_size: int, dynamic_smem_bytes: int = 0
    ) -> int:
        """Query exact active blocks/SM via cuOccupancyMaxActiveBlocksPerMultiprocessor."""
        num_blocks = ctypes.c_int()
        rc = self.lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(num_blocks),
            fn,
            ctypes.c_int(block_size),
            ctypes.c_size_t(dynamic_smem_bytes),
        )
        if rc == CUDA_SUCCESS and num_blocks.value > 0:
            return num_blocks.value
        return 1

    def alloc_bytes(self, num_bytes: int) -> ctypes.c_uint64:
        dptr = ctypes.c_uint64()
        _check(self.lib, "cuMemAlloc_v2", self.lib.cuMemAlloc_v2(ctypes.byref(dptr), ctypes.c_size_t(max(1, int(num_bytes)))))
        return dptr

    def zero_bytes(self, dptr: ctypes.c_uint64, num_bytes: int) -> None:
        if num_bytes > 0:
            _check(
                self.lib,
                "cuMemsetD8_v2",
                self.lib.cuMemsetD8_v2(dptr, ctypes.c_uint8(0), ctypes.c_size_t(int(num_bytes))),
            )

    def get_mem_info(self) -> tuple[int, int]:
        """Return (free_bytes, total_bytes) of GPU VRAM for the current CUDA context."""
        free_b = ctypes.c_size_t()
        total_b = ctypes.c_size_t()
        _check(
            self.lib,
            "cuMemGetInfo_v2",
            self.lib.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b)),
        )
        return int(free_b.value), int(total_b.value)

    def alloc_u32(self, count: int) -> ctypes.c_uint64:
        dptr = ctypes.c_uint64()
        _check(self.lib, "cuMemAlloc_v2", self.lib.cuMemAlloc_v2(ctypes.byref(dptr), ctypes.c_size_t(count * 4)))
        return dptr

    def alloc_u64(self, count: int) -> ctypes.c_uint64:
        dptr = ctypes.c_uint64()
        _check(self.lib, "cuMemAlloc_v2", self.lib.cuMemAlloc_v2(ctypes.byref(dptr), ctypes.c_size_t(count * 8)))
        return dptr

    def zero_u32(self, dptr: ctypes.c_uint64, count: int) -> None:
        if count > 0:
            _check(
                self.lib,
                "cuMemsetD32_v2",
                self.lib.cuMemsetD32_v2(dptr, ctypes.c_uint(0), ctypes.c_size_t(count)),
            )

    def fill_u32(self, dptr: ctypes.c_uint64, count: int, value: int = 0) -> None:
        if count > 0:
            _check(
                self.lib,
                "cuMemsetD32_v2",
                self.lib.cuMemsetD32_v2(dptr, ctypes.c_uint(value & 0xFFFFFFFF), ctypes.c_size_t(count)),
            )

    def zero_u64(self, dptr: ctypes.c_uint64, count: int) -> None:
        if count > 0:
            _check(
                self.lib,
                "cuMemsetD32_v2",
                self.lib.cuMemsetD32_v2(dptr, ctypes.c_uint(0), ctypes.c_size_t(count * 2)),
            )

    def free(self, dptr: ctypes.c_uint64) -> None:
        if dptr.value:
            _check(self.lib, "cuMemFree_v2", self.lib.cuMemFree_v2(dptr))

    def dtoh_u32(self, dptr: ctypes.c_uint64, count: int) -> list[int]:
        host = (ctypes.c_uint32 * count)()
        _check(
            self.lib,
            "cuMemcpyDtoH_v2",
            self.lib.cuMemcpyDtoH_v2(host, dptr, ctypes.c_size_t(count * 4)),
        )
        return list(host)

    def dtoh_u64(self, dptr: ctypes.c_uint64, count: int) -> list[int]:
        host = (ctypes.c_uint64 * count)()
        _check(
            self.lib,
            "cuMemcpyDtoH_v2",
            self.lib.cuMemcpyDtoH_v2(host, dptr, ctypes.c_size_t(count * 8)),
        )
        return list(host)

    def htod_u32(self, dptr: ctypes.c_uint64, values: Sequence[int]) -> None:
        if not values:
            return
        host = (ctypes.c_uint32 * len(values))(*(int(v) & 0xFFFFFFFF for v in values))
        _check(
            self.lib,
            "cuMemcpyHtoD_v2",
            self.lib.cuMemcpyHtoD_v2(dptr, host, ctypes.c_size_t(len(values) * 4)),
        )

    def htod_bytes(self, dptr: ctypes.c_uint64, data: bytes | bytearray | memoryview) -> None:
        if not data:
            return
        raw = bytes(data) if not isinstance(data, bytes) else data
        host = ctypes.create_string_buffer(raw, len(raw))
        _check(
            self.lib,
            "cuMemcpyHtoD_v2",
            self.lib.cuMemcpyHtoD_v2(dptr, host, ctypes.c_size_t(len(raw))),
        )

    def launch_and_time(
        self,
        fn: ctypes.c_void_p,
        grid_x: int,
        block_x: int,
        arg_ptrs: Sequence[int],
        *,
        shared_mem_bytes: int = 0,
    ) -> float:
        """Launch a 1D CUDA kernel and return GPU execution time in milliseconds via CUDA Events."""
        ev_start = ctypes.c_void_p()
        ev_end = ctypes.c_void_p()
        _check(self.lib, "cuEventCreate", self.lib.cuEventCreate(ctypes.byref(ev_start), ctypes.c_uint(0)))
        _check(self.lib, "cuEventCreate", self.lib.cuEventCreate(ctypes.byref(ev_end), ctypes.c_uint(0)))
        try:
            params = (ctypes.c_void_p * len(arg_ptrs))(*arg_ptrs)
            _check(self.lib, "cuEventRecord(start)", self.lib.cuEventRecord(ev_start, None))
            _check(
                self.lib,
                "cuLaunchKernel",
                self.lib.cuLaunchKernel(
                    fn,
                    ctypes.c_uint(grid_x),
                    ctypes.c_uint(1),
                    ctypes.c_uint(1),
                    ctypes.c_uint(block_x),
                    ctypes.c_uint(1),
                    ctypes.c_uint(1),
                    ctypes.c_uint(shared_mem_bytes),
                    None,
                    params,
                    None,
                ),
            )
            _check(self.lib, "cuEventRecord(end)", self.lib.cuEventRecord(ev_end, None))
            _check(self.lib, "cuEventSynchronize", self.lib.cuEventSynchronize(ev_end))
            ms = ctypes.c_float()
            _check(self.lib, "cuEventElapsedTime", self.lib.cuEventElapsedTime(ctypes.byref(ms), ev_start, ev_end))
            return float(ms.value)
        finally:
            self.lib.cuEventDestroy_v2(ev_start)
            self.lib.cuEventDestroy_v2(ev_end)


def check_vram_budget(
    ctx: CudaContext,
    required_bytes: int,
    *,
    bytes_per_inst: int,
    instances: int,
    block_size: int,
    existing_bytes: int = 0,
    max_free_fraction: float = 0.90,
) -> None:
    """Validate that allocating `required_bytes` of GMEM scratch fits within available GPU VRAM."""
    additional_bytes = max(0, int(required_bytes) - int(existing_bytes))
    if additional_bytes <= 0:
        return
    free_vram, total_vram = ctx.get_mem_info()
    budget = int(free_vram * max_free_fraction)
    if additional_bytes > budget:
        bpi = max(1, int(bytes_per_inst))
        bs = max(1, int(block_size))
        avail_total = budget + int(existing_bytes)
        max_inst = ((avail_total // bpi) // bs) * bs
        raise RuntimeError(
            f"RTLJ_MEM_VRAM_BUDGET: Spilled $mem_v2 global-memory scratch requires "
            f"{required_bytes} B ({required_bytes / (1024 * 1024):.1f} MiB) for "
            f"instances={instances} ({bytes_per_inst} B/inst, block_size={block_size}), "
            f"exceeding {int(max_free_fraction * 100)}% of available GPU VRAM "
            f"({free_vram} B free / {total_vram} B total); reduce instances to <= {max_inst}."
        )


def compute_gmem_wave_instances(
    instances: int,
    block_size: int,
    gmem_mem_bytes_per_inst: int,
    l2_cache_bytes: int,
    *,
    l2_fraction: float = 0.65,
) -> int:
    """Choose a balanced per-wave instance count so spilled `$mem_v2` GMEM stays resident in GPU L2.

    Returns ``instances`` unchanged when no GMEM spill is active, L2 size is unknown, or the
    entire run already fits within ``l2_fraction * l2_cache_bytes``. Otherwise partitions the
    blocks into evenly balanced waves (each a multiple of ``block_size``) so large instance
    counts do not thrash L2 cache.
    """
    if instances <= 0 or block_size <= 0 or gmem_mem_bytes_per_inst <= 0 or l2_cache_bytes <= 0:
        return instances
    budget_bytes = int(l2_cache_bytes * l2_fraction)
    max_wave_blocks = max(1, (budget_bytes // gmem_mem_bytes_per_inst) // block_size)
    total_blocks = (instances + block_size - 1) // block_size
    if total_blocks <= max_wave_blocks:
        return instances
    num_waves = (total_blocks + max_wave_blocks - 1) // max_wave_blocks
    wave_blocks = (total_blocks + num_waves - 1) // num_waves
    return min(instances, wave_blocks * block_size)
