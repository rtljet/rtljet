"""Shared Philox4x32-10 counter-based PRNG, Canonical Stream Matrix, and signature helpers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85

SIG_INIT = 305419896  # 0x12345678
SIG_MULT = 2654435761  # 0x9E3779B1

MAX_BS_IN_BANKS = 8  # Up to 256 independent keyed bit-plane PRNG streams in bitsliced mode


@dataclass(frozen=True)
class StreamEntry:
    """Canonical keyed PRNG stream allocation record."""

    role: str
    name: str
    stream_id: int
    words_per_cycle: int = 1

    def to_dict(self) -> dict[str, int | str]:
        return {
            "role": self.role,
            "name": self.name,
            "stream_id": self.stream_id,
            "words_per_cycle": self.words_per_cycle,
        }


class StreamMatrix:
    """Deterministic, collision-free Canonical Stream Matrix for all PRNG consumers."""

    def __init__(self) -> None:
        self._entries: list[StreamEntry] = []
        self._used_ids: set[int] = set()
        self._seq: int = 1

    def allocate(self, role: str, name: str, *, words_per_cycle: int = 1) -> int:
        key = f"{role}:{name}"
        h = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest(), "little")
        sid = ((h ^ (self._seq * 0x9E3779B9)) & 0x7FFFFFFF) or 1
        while sid in self._used_ids:
            sid = ((sid + 0x9E3779B9) & 0x7FFFFFFF) or 1
        self._seq += 1
        self._used_ids.add(sid)
        self._entries.append(
            StreamEntry(role=role, name=name, stream_id=sid, words_per_cycle=max(1, int(words_per_cycle)))
        )
        return sid

    def register(self, role: str, name: str, stream_id: int, *, words_per_cycle: int = 1) -> None:
        self._used_ids.add(stream_id)
        self._entries.append(
            StreamEntry(role=role, name=name, stream_id=stream_id, words_per_cycle=max(1, int(words_per_cycle)))
        )

    @property
    def entries(self) -> tuple[StreamEntry, ...]:
        return tuple(self._entries)

    def to_manifest_list(self) -> list[dict[str, int | str]]:
        return [e.to_dict() for e in self._entries]

    def consumption_report(self, instances: int, cycles: int) -> dict[str, dict[str, int | str]]:
        report: dict[str, dict[str, int | str]] = {}
        for e in self._entries:
            key = f"{e.role}:{e.name}"
            per_inst = e.words_per_cycle * cycles
            report[key] = {
                "role": e.role,
                "name": e.name,
                "stream_id": e.stream_id,
                "words_per_cycle": e.words_per_cycle,
                "draws_per_instance": per_inst,
                "total_u32_draws": per_inst * instances,
            }
        return report


def bs_input_triple(cursor: int) -> tuple[int, int, int]:
    """Return 3 guaranteed-distinct LFSR bit indices in [0, 31] for >32-bit bit-sliced inputs."""
    grp = cursor // 32
    i0 = (cursor + grp * 7) & 31
    i1 = (i0 + 1 + ((grp * 5 + 3) % 31)) & 31
    i2 = (i1 + 1 + ((grp * 11 + 7) % 30)) & 31
    if i2 == i0:
        i2 = (i2 + 1) & 31
    if i2 == i1:
        i2 = (i2 + 1) & 31
    return i0, i1, i2


def emit_philox_llvm_helper() -> str:
    """Return internal fastcc LLVM IR implementations of Philox4x32-10 (4-word struct & 1-word wrapper)."""
    lines = [
        "define internal fastcc { i32, i32, i32, i32 } @rtljet_philox4x32_10x4(i32 %c0, i32 %c1, i32 %k0, i32 %k1) nounwind readnone {",
        "entry:",
    ]
    x0, x1, x2, x3 = "%c0", "%c1", "0", "0"
    k0, k1 = "%k0", "%k1"
    for r in range(10):
        lines.append(f"  %z0_{r} = zext i32 {x0} to i64")
        lines.append(f"  %p0_{r} = mul i64 %z0_{r}, {_PHILOX_M0}")
        lines.append(f"  %lo0_{r} = trunc i64 %p0_{r} to i32")
        lines.append(f"  %sh0_{r} = lshr i64 %p0_{r}, 32")
        lines.append(f"  %hi0_{r} = trunc i64 %sh0_{r} to i32")

        lines.append(f"  %z1_{r} = zext i32 {x2} to i64")
        lines.append(f"  %p1_{r} = mul i64 %z1_{r}, {_PHILOX_M1}")
        lines.append(f"  %lo1_{r} = trunc i64 %p1_{r} to i32")
        lines.append(f"  %sh1_{r} = lshr i64 %p1_{r}, 32")
        lines.append(f"  %hi1_{r} = trunc i64 %sh1_{r} to i32")

        lines.append(f"  %t0_{r} = xor i32 %hi1_{r}, {x1}")
        lines.append(f"  %nx0_{r} = xor i32 %t0_{r}, {k0}")
        lines.append(f"  %t2_{r} = xor i32 %hi0_{r}, {x3}")
        lines.append(f"  %nx2_{r} = xor i32 %t2_{r}, {k1}")
        x0, x1, x2, x3 = f"%nx0_{r}", f"%lo1_{r}", f"%nx2_{r}", f"%lo0_{r}"
        if r < 9:
            lines.append(f"  %nk0_{r} = add i32 {k0}, {_PHILOX_W0}")
            lines.append(f"  %nk1_{r} = add i32 {k1}, {_PHILOX_W1}")
            k0, k1 = f"%nk0_{r}", f"%nk1_{r}"
    lines.append(f"  %r0 = insertvalue {{ i32, i32, i32, i32 }} undef, i32 {x0}, 0")
    lines.append(f"  %r1 = insertvalue {{ i32, i32, i32, i32 }} %r0, i32 {x1}, 1")
    lines.append(f"  %r2 = insertvalue {{ i32, i32, i32, i32 }} %r1, i32 {x2}, 2")
    lines.append(f"  %r3 = insertvalue {{ i32, i32, i32, i32 }} %r2, i32 {x3}, 3")
    lines.append("  ret { i32, i32, i32, i32 } %r3")
    lines.append("}")
    lines.append("")
    lines.append("define internal fastcc i32 @rtljet_philox4x32_10(i32 %c0, i32 %c1, i32 %k0, i32 %k1) nounwind readnone {")
    lines.append("entry:")
    lines.append("  %v = call fastcc { i32, i32, i32, i32 } @rtljet_philox4x32_10x4(i32 %c0, i32 %c1, i32 %k0, i32 %k1)")
    lines.append("  %w0 = extractvalue { i32, i32, i32, i32 } %v, 0")
    lines.append("  ret i32 %w0")
    lines.append("}")
    return "\n".join(lines)


PHILOX_CPP_HELPER = f"""struct RtljetU32x4 {{ uint32_t w[4]; }};

static inline RtljetU32x4 rtljet_philox4x32_10x4(uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1) {{
  uint32_t x0 = c0, x1 = c1, x2 = 0u, x3 = 0u;
  uint32_t key0 = k0, key1 = k1;
  for (int r = 0; r < 10; ++r) {{
    uint64_t p0 = static_cast<uint64_t>(x0) * UINT64_C({_PHILOX_M0});
    uint64_t p1 = static_cast<uint64_t>(x2) * UINT64_C({_PHILOX_M1});
    uint32_t hi0 = static_cast<uint32_t>(p0 >> 32), lo0 = static_cast<uint32_t>(p0);
    uint32_t hi1 = static_cast<uint32_t>(p1 >> 32), lo1 = static_cast<uint32_t>(p1);
    x0 = hi1 ^ x1 ^ key0;
    x1 = lo1;
    x2 = hi0 ^ x3 ^ key1;
    x3 = lo0;
    key0 += {_PHILOX_W0}u;
    key1 += {_PHILOX_W1}u;
  }}
  return {{{{x0, x1, x2, x3}}}};
}}

static inline uint32_t rtljet_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1) {{
  return rtljet_philox4x32_10x4(c0, c1, k0, k1).w[0];
}}"""

SIG_MIX_CPP_HELPER = f"""static inline uint32_t rtljet_sig_mix(uint32_t sig, uint32_t w) {{
  uint32_t h = ((sig << 5) | (sig >> 27)) ^ w;
  h *= {SIG_MULT}u;
  return h ^ (h >> 15);
}}

static inline uint32_t rtljet_chunk_hash(uint32_t w, uint32_t weight) {{
  uint32_t h = (w ^ weight) * 2246822507u;
  h ^= h >> 13;
  h *= 3266489909u;
  return h ^ (h >> 16);
}}"""
