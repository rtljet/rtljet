"""Unified SystemVerilog/Verilog filelist parser, identifier validation, and shared dependency extractors.

Pure Python, zero third-party dependencies. Serves as the single source of truth
for `-f`/`-F`/`+incdir+`/`-I`/`+define+`/`-D` expansion across Yosys (`read_verilog`,
`read_slang`) and all Verilator build/replay/diff/minimize/CPU paths.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

# ---------------------------------------------------------------------------
# Safe Identifier Validation (RTLJ_INVALID_IDENTIFIER)
# ---------------------------------------------------------------------------

_IDENT_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")

# Standard ISO C++20 keywords + alternative operator tokens that cannot serve as
# bare C++ class/member identifiers in Verilator harnesses or generated paths.
CPP_KEYWORDS: frozenset[str] = frozenset({
    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
    "bool", "break", "case", "catch", "char", "char8_t", "char16_t", "char32_t",
    "class", "compl", "concept", "const", "consteval", "constexpr", "constinit",
    "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype",
    "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
    "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
    "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept",
    "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private",
    "protected", "public", "register", "reinterpret_cast", "requires", "return",
    "short", "signed", "sizeof", "static", "static_assert", "static_cast",
    "struct", "switch", "template", "this", "thread_local", "throw", "true",
    "try", "typedef", "typeid", "typename", "union", "unsigned", "using",
    "virtual", "void", "volatile", "wchar_t", "while", "xor", "xor_eq",
})


def validate_top_identifier(top: str) -> str:
    """Validate top module name before emitting paths, Tcl args, or C++ identifiers."""
    if not isinstance(top, str) or not top or not _IDENT_RE.fullmatch(top):
        raise ValueError(
            f"RTLJ_INVALID_IDENTIFIER: invalid top module name {top!r}; "
            "must match ^[A-Za-z_][A-Za-z0-9_]*$ with no whitespace, path separators, or metacharacters."
        )
    if top in CPP_KEYWORDS:
        raise ValueError(
            f"RTLJ_INVALID_IDENTIFIER: top module name {top!r} is a reserved C++ keyword."
        )
    return top


def validate_cpp_identifier(name: str, *, kind: str = "port") -> str:
    """Validate a port or signal identifier emitted directly into Verilator C++ harness code."""
    if not isinstance(name, str) or not name or not _IDENT_RE.fullmatch(name):
        raise ValueError(
            f"RTLJ_INVALID_IDENTIFIER: unsafe C++ {kind} identifier {name!r}; "
            "must match ^[A-Za-z_][A-Za-z0-9_]*$ (escaped Verilog identifiers cannot be emitted safely)."
        )
    if name in CPP_KEYWORDS:
        raise ValueError(
            f"RTLJ_INVALID_IDENTIFIER: {kind} identifier {name!r} is a reserved C++ keyword."
        )
    return name


def validate_hier_net_identifier(name: str) -> str:
    """Validate a dot-separated hierarchical net name (e.g. ``u_sub.r_unreset``) for Verilator state injection."""
    if not isinstance(name, str) or not name:
        raise ValueError(
            f"RTLJ_INVALID_IDENTIFIER: unsafe hierarchical net identifier {name!r}."
        )
    parts = name.split(".")
    for seg in parts:
        if not seg or not _IDENT_RE.fullmatch(seg) or seg in CPP_KEYWORDS:
            raise ValueError(
                f"RTLJ_INVALID_IDENTIFIER: unsafe hierarchical net identifier {name!r} "
                f"(invalid segment {seg!r}; each segment must match ^[A-Za-z_][A-Za-z0-9_]*$ "
                "and must not be a C++ keyword)."
            )
    return name


def validate_define_entry(entry: str, *, location: str | None = None, filelist_syntax: bool = False) -> str:
    """Validate a ``KEY`` or ``KEY=VAL`` macro definition entry.

    Only the macro key (left of ``=``) is validated as an identifier; the value side is passed through verbatim.
    """
    prefix = "RTLJ_FILELIST_SYNTAX_ERROR" if filelist_syntax else "RTLJ_INVALID_IDENTIFIER"
    loc = f"{location}: " if location else ""
    if not isinstance(entry, str) or not entry:
        raise ValueError(f"{prefix}: {loc}empty macro definition.")
    key = entry.split("=", 1)[0]
    if not key or not _IDENT_RE.fullmatch(key):
        raise ValueError(
            f"{prefix}: {loc}invalid macro identifier {key!r} in define {entry!r}; "
            "macro name must match ^[A-Za-z_][A-Za-z0-9_]*$."
        )
    return entry


_LIBEXT_RE = re.compile(r"\A\.[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_SV_INT_LIT_RE = re.compile(r"\A[+-]?\d+\Z")
_SV_BASED_LIT_RE = re.compile(r"\A\d*'[sS]?[bBoOdDhH][0-9a-fA-F_xXzZ?]+\Z")
_SV_NON_SCALAR_PREFIX_RE = re.compile(
    r"\A(?:logic|bit|reg|wire|byte|shortint|int|longint|integer|struct|union|enum|typedef|type|interface)\b",
    re.IGNORECASE,
)


def normalize_param_overrides(
    params: Mapping[str, int | str] | None,
) -> tuple[tuple[str, str], ...]:
    """Validate and normalize top-level scalar RTL parameter overrides into canonical sorted ``(KEY, SV_LITERAL)`` pairs.

    Supports integer, boolean, Verilog sized literals (e.g. ``8'h5A``), and scalar string values.
    Rejects SystemVerilog ``parameter type`` / struct / unpacked-array expressions with an actionable hint.
    """
    if not params:
        return ()
    if not isinstance(params, Mapping):
        raise ValueError(
            f"RTLJ_INVALID_IDENTIFIER: params must be a mapping of parameter name -> int | str, got {type(params).__name__}."
        )
    out: dict[str, str] = {}
    for raw_k, raw_v in params.items():
        if not isinstance(raw_k, str) or not raw_k or not _IDENT_RE.fullmatch(raw_k):
            raise ValueError(
                f"RTLJ_INVALID_IDENTIFIER: invalid RTL parameter name {raw_k!r}; "
                "must match ^[A-Za-z_][A-Za-z0-9_]*$."
            )
        if isinstance(raw_v, bool):
            norm_v = "1" if raw_v else "0"
        elif isinstance(raw_v, int):
            norm_v = str(raw_v)
        elif isinstance(raw_v, str):
            s = raw_v.strip()
            if not s or any(ord(ch) < 32 for ch in s):
                raise ValueError(
                    f"RTLJ_INVALID_IDENTIFIER: invalid value {raw_v!r} for parameter '{raw_k}'."
                )
            if s.startswith(("'{", "{")) or _SV_NON_SCALAR_PREFIX_RE.match(s) or "::" in s:
                raise ValueError(
                    f"RTLJ_PARAM_NON_SCALAR: parameter '{raw_k}={raw_v}' appears to be a SystemVerilog "
                    "type, struct, enum, or unpacked-array parameter that cannot be overridden via scalar "
                    "-G / params={...}; instantiate the parameterized module inside a thin SV wrapper module "
                    "with the desired type/struct parameter instead."
                )
            if _SV_INT_LIT_RE.fullmatch(s) or _SV_BASED_LIT_RE.fullmatch(s):
                norm_v = s
            elif len(s) >= 2 and s[0] == '"' and s[-1] == '"':
                inner = s[1:-1]
                if '"' in inner.replace('\\"', ""):
                    raise ValueError(
                        f"RTLJ_INVALID_IDENTIFIER: malformed quoted string value {raw_v!r} for parameter '{raw_k}'."
                    )
                norm_v = s
            else:
                if '"' in s or "'" in s:
                    raise ValueError(
                        f"RTLJ_INVALID_IDENTIFIER: invalid scalar literal {raw_v!r} for parameter '{raw_k}'."
                    )
                norm_v = f'"{s}"'
        else:
            raise ValueError(
                f"RTLJ_PARAM_NON_SCALAR: parameter '{raw_k}' has unsupported value type {type(raw_v).__name__} "
                "(expected int or str); SystemVerilog type/struct/array parameters require a thin SV wrapper module."
            )
        out[raw_k] = norm_v
    return tuple(sorted(out.items()))


def parse_cli_param_entry(raw: str) -> tuple[str, str]:
    """Parse a single CLI ``-G KEY=VAL`` argument into a canonical ``(KEY, SV_LITERAL)`` pair."""
    if not isinstance(raw, str) or "=" not in raw:
        raise ValueError(
            f"RTLJ_INVALID_IDENTIFIER: invalid -G parameter override {raw!r}; expected KEY=VAL."
        )
    key, val = raw.split("=", 1)
    pairs = normalize_param_overrides({key.strip(): val.strip()})
    return pairs[0]


def validate_libext_entry(ext: str, *, location: str | None = None, filelist_syntax: bool = False) -> str:
    """Validate and normalize a library file extension (e.g. ``.v``, ``.sv``, ``.svh``)."""
    prefix = "RTLJ_FILELIST_SYNTAX_ERROR" if filelist_syntax else "RTLJ_INVALID_IDENTIFIER"
    loc = f"{location}: " if location else ""
    if not isinstance(ext, str) or not ext.strip():
        raise ValueError(f"{prefix}: {loc}empty library extension entry.")
    norm = ext.strip()
    if not norm.startswith("."):
        norm = "." + norm
    if ".." in norm or "/" in norm or "\\" in norm or not _LIBEXT_RE.fullmatch(norm):
        raise ValueError(
            f"{prefix}: {loc}invalid library extension {ext!r}; "
            "expected a dot-prefixed extension like '.v' or '.sv'."
        )
    return norm


# ---------------------------------------------------------------------------
# Unified Filelist Parser (FilelistSpec / parse_filelist / resolve_design_inputs)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FilelistSpec:
    """Immutable, ordered, deduplicated RTL compilation inputs (single source of truth)."""

    sources: tuple[Path, ...]
    include_dirs: tuple[Path, ...]
    defines: tuple[str, ...]
    filelist_paths: tuple[Path, ...]
    filelist_hashes: Mapping[str, str]
    resolved_digest: str
    lib_dirs: tuple[Path, ...] = ()
    lib_exts: tuple[str, ...] = ()


@dataclass(frozen=True)
class _RawToken:
    """Lexical token preserving per-character quote metadata before env expansion."""

    chars: tuple[tuple[str, bool], ...]  # (char, was_quoted_or_escaped)
    line: int
    had_quotes: bool

    @property
    def text(self) -> str:
        return "".join(ch for ch, _ in self.chars)

    @property
    def leading_unquoted_char(self) -> str | None:
        if not self.chars:
            return None
        ch, quoted = self.chars[0]
        return None if quoted else ch


def _tokenize_filelist(content: str, file_path: Path) -> list[_RawToken]:
    """Strip comments (//, #, /*...*/) and tokenize a filelist BEFORE any $VAR expansion."""
    tokens: list[_RawToken] = []
    cur: list[tuple[str, bool]] = []
    cur_line = 1
    cur_had_quotes = False
    line = 1
    i = 0
    n = len(content)

    def _flush() -> None:
        nonlocal cur, cur_had_quotes
        if cur or cur_had_quotes:
            tokens.append(_RawToken(tuple(cur), cur_line, cur_had_quotes))
            cur = []
            cur_had_quotes = False

    while i < n:
        ch = content[i]

        # Whitespace terminates current token
        if ch in (" ", "\t", "\r", "\n"):
            _flush()
            if ch == "\n":
                line += 1
            i += 1
            continue

        # Line comment: // or #
        if ch == "#" or (ch == "/" and i + 1 < n and content[i + 1] == "/"):
            _flush()
            while i < n and content[i] != "\n":
                i += 1
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and content[i + 1] == "*":
            _flush()
            start_line = line
            i += 2
            closed = False
            while i < n:
                if content[i] == "\n":
                    line += 1
                    i += 1
                elif content[i] == "*" and i + 1 < n and content[i + 1] == "/":
                    i += 2
                    closed = True
                    break
                else:
                    i += 1
            if not closed:
                raise ValueError(
                    f"RTLJ_FILELIST_SYNTAX_ERROR: {file_path}:{start_line}: "
                    "unterminated block comment '/*'."
                )
            continue

        # Start of token if buffer is empty
        if not cur and not cur_had_quotes:
            cur_line = line

        # Backslash escape outside quotes
        if ch == "\\":
            if i + 1 < n:
                nxt = content[i + 1]
                if nxt == "\n":
                    line += 1
                    i += 2
                    continue
                if nxt == "\r" and i + 2 < n and content[i + 2] == "\n":
                    line += 1
                    i += 3
                    continue
                cur.append((nxt, True))
                i += 2
                continue
            cur.append((ch, False))
            i += 1
            continue

        # Quoted string literal ("..." or '...')
        if ch in ('"', "'"):
            quote = ch
            start_line = line
            cur_had_quotes = True
            i += 1
            closed = False
            while i < n:
                qch = content[i]
                if qch == "\\":
                    if i + 1 < n:
                        nxt = content[i + 1]
                        if nxt in (quote, "\\"):
                            cur.append((nxt, True))
                            i += 2
                            continue
                        if nxt == "\n":
                            line += 1
                            i += 2
                            continue
                    cur.append(("\\", True))
                    i += 1
                    continue
                if qch == quote:
                    i += 1
                    closed = True
                    break
                if qch == "\n":
                    line += 1
                cur.append((qch, True))
                i += 1
            if not closed:
                raise ValueError(
                    f"RTLJ_FILELIST_SYNTAX_ERROR: {file_path}:{start_line}: "
                    f"unterminated string literal ({quote}...{quote})."
                )
            continue

        cur.append((ch, False))
        i += 1

    _flush()
    return tokens


_VAR_NAME_START = re.compile(r"[A-Za-z_]")
_VAR_NAME_CONT = re.compile(r"[A-Za-z0-9_]")


def _expand_env_in_segment(
    text: str,
    env: Mapping[str, str],
    *,
    file_path: Path,
    line: int,
) -> str:
    """Expand ``$VAR``, ``${VAR}``, ``$(VAR)``, and ``$$`` strictly inside a single token/segment.

    Never splits the resulting string on whitespace or option delimiters.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch != "$":
            out.append(ch)
            i += 1
            continue

        if i + 1 >= n:
            out.append("$")
            i += 1
            continue

        nxt = text[i + 1]
        # Escaped literal $$ -> $
        if nxt == "$":
            out.append("$")
            i += 2
            continue

        # Braced ${VAR} or parenthesized $(VAR)
        if nxt in ("{", "("):
            close_ch = "}" if nxt == "{" else ")"
            end = text.find(close_ch, i + 2)
            if end == -1:
                raise ValueError(
                    f"RTLJ_FILELIST_SYNTAX_ERROR: {file_path}:{line}: "
                    f"unterminated environment variable reference starting at {text[i:]!r}."
                )
            var_name = text[i + 2 : end]
            if not var_name or not _IDENT_RE.fullmatch(var_name):
                raise ValueError(
                    f"RTLJ_FILELIST_SYNTAX_ERROR: {file_path}:{line}: "
                    f"invalid environment variable name {var_name!r} in {text[i:end+1]!r}."
                )
            if var_name not in env:
                raise ValueError(
                    f"RTLJ_FILELIST_UNRESOLVED_ENV: {file_path}:{line}: "
                    f"environment variable '{var_name}' is not set; export {var_name} before running rtljet."
                )
            out.append(env[var_name])
            i = end + 1
            continue

        # Bare $VAR
        if _VAR_NAME_START.match(nxt):
            j = i + 2
            while j < n and _VAR_NAME_CONT.match(text[j]):
                j += 1
            var_name = text[i + 1 : j]
            if var_name not in env:
                raise ValueError(
                    f"RTLJ_FILELIST_UNRESOLVED_ENV: {file_path}:{line}: "
                    f"environment variable '{var_name}' is not set; export {var_name} before running rtljet."
                )
            out.append(env[var_name])
            i = j
            continue

        out.append("$")
        i += 1
    return "".join(out)


def _split_unquoted_plus(tok: _RawToken) -> list[str]:
    """Split a token on unquoted ``+`` characters BEFORE expanding environment variables."""
    segments: list[str] = []
    buf: list[str] = []
    for ch, quoted in tok.chars:
        if ch == "+" and not quoted:
            segments.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    segments.append("".join(buf))
    return segments


def _unsupported_flag_hint(flag_text: str) -> str:
    low = flag_text.lower()
    if low in ("-sverilog", "-sv") or low.startswith("+systemverilogext+") or low.startswith("+1800-"):
        return "use '--frontend slang' / frontend='slang' instead of filelist SV mode flags."
    if low == "-v" or low.startswith("-v"):
        return "use '-y <dir>' / '+libext+.v+.sv' or explicitly list required RTL source files instead of '-v'."
    if flag_text.startswith("-G") or flag_text.startswith("-P"):
        return "pass top-level scalar parameter overrides via '-G KEY=VAL' on the CLI or params={...} in Python."
    if low in ("--top", "-top", "--top-module"):
        return "pass the top module via '--top <module>' on the rtljet CLI or top= in the Python API."
    if flag_text == "INCLUDE":
        return "use '-f <file>' or '-F <file>' for nested filelists instead of 'INCLUDE'."
    return "only -f, -F, +incdir+, -I, +define+, -D, -y, and +libext+ are supported inside filelists."


def _resolve_entry_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p.resolve()
    return (base_dir / p).resolve()


def _dedup_paths_first_wins(paths: Sequence[Path]) -> tuple[Path, ...]:
    seen: set[Path] = set()
    out: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(rp)
    return tuple(out)


def _dedup_defines_last_wins(defs: Sequence[str]) -> tuple[str, ...]:
    last_idx: dict[str, int] = {}
    for idx, entry in enumerate(defs):
        key = entry.split("=", 1)[0]
        last_idx[key] = idx
    return tuple(
        entry for idx, entry in enumerate(defs) if last_idx[entry.split("=", 1)[0]] == idx
    )


def _dedup_strs_first_wins(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _compute_resolved_digest(
    sources: Sequence[Path],
    include_dirs: Sequence[Path],
    defines: Sequence[str],
    filelist_paths: Sequence[Path],
    filelist_hashes: Mapping[str, str],
    lib_dirs: Sequence[Path] = (),
    lib_exts: Sequence[str] = (),
) -> str:
    h = hashlib.sha256()

    def _add(tag: str, val: str) -> None:
        raw = val.encode("utf-8")
        h.update(f"{tag}:{len(raw)}:".encode("utf-8"))
        h.update(raw)

    for s in sources:
        _add("src", str(s))
    for inc in include_dirs:
        _add("inc", str(inc))
    for d in defines:
        _add("def", d)
    for ld in lib_dirs:
        _add("libdir", str(ld))
    for le in lib_exts:
        _add("libext", le)
    for fl in filelist_paths:
        s_fl = str(fl)
        _add("fl_path", s_fl)
        _add("fl_sha256", filelist_hashes.get(s_fl, ""))
    return h.hexdigest()[:32]


def _parse_filelist_recursive(
    fl_path: Path,
    *,
    relative_to_file: bool,
    root_cwd: Path,
    env: Mapping[str, str],
    stack: list[Path],
    sources_out: list[Path],
    incdirs_out: list[Path],
    defines_out: list[str],
    fl_paths_out: list[Path],
    fl_hashes_out: dict[str, str],
    libdirs_out: list[Path],
    libexts_out: list[str],
) -> None:
    fl_abs = fl_path.resolve()
    raw_bytes = fl_abs.read_bytes()
    fl_key = str(fl_abs)
    if fl_key not in fl_hashes_out:
        fl_hashes_out[fl_key] = hashlib.sha256(raw_bytes).hexdigest()
        fl_paths_out.append(fl_abs)

    active_base = fl_abs.parent if relative_to_file else root_cwd
    content = raw_bytes.decode("utf-8")
    tokens = _tokenize_filelist(content, fl_abs)

    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        idx += 1
        loc = f"{fl_abs}:{tok.line}"
        lead = tok.leading_unquoted_char
        raw_text = tok.text

        # Unquoted legacy INCLUDE directive
        if not tok.had_quotes and raw_text == "INCLUDE":
            raise ValueError(
                f"RTLJ_FILELIST_UNSUPPORTED_FLAG: {loc}: unsupported directive 'INCLUDE'; "
                f"{_unsupported_flag_hint('INCLUDE')}"
            )

        # Unquoted +... options (+incdir+, +define+, or unsupported +flag)
        if lead == "+":
            parts = _split_unquoted_plus(tok)
            # parts[0] is "" because token starts with unquoted '+'
            cmd = parts[1] if len(parts) > 1 else ""
            if cmd == "incdir":
                # Permit trailing empty '+' delimiters (e.g. +incdir+a+b+), reject empty interior segments
                raw_dirs = list(parts[2:])
                while raw_dirs and raw_dirs[-1] == "":
                    raw_dirs.pop()
                if not raw_dirs:
                    raise ValueError(
                        f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: '+incdir+' requires at least one directory."
                    )
                if any(seg == "" for seg in raw_dirs):
                    raise ValueError(
                        f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: empty segment in '+incdir+' option {raw_text!r}."
                    )
                for seg in raw_dirs:
                    expanded = _expand_env_in_segment(seg, env, file_path=fl_abs, line=tok.line)
                    if not expanded:
                        raise ValueError(
                            f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: empty include directory after env expansion."
                        )
                    inc_abs = _resolve_entry_path(expanded, active_base)
                    if not inc_abs.is_dir():
                        raise FileNotFoundError(
                            f"RTLJ_FILELIST_NOT_FOUND: {loc}: include directory '{expanded}' "
                            f"(resolved to '{inc_abs}' from base '{active_base}') does not exist."
                        )
                    incdirs_out.append(inc_abs)
                continue

            if cmd == "define":
                raw_defs = list(parts[2:])
                if not raw_defs:
                    raise ValueError(
                        f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: '+define+' requires at least one macro."
                    )
                for seg in raw_defs:
                    if seg == "":
                        raise ValueError(
                            f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: empty macro segment in '+define+' option {raw_text!r}."
                        )
                    expanded = _expand_env_in_segment(seg, env, file_path=fl_abs, line=tok.line)
                    validate_define_entry(expanded, location=loc, filelist_syntax=True)
                    defines_out.append(expanded)
                continue

            if cmd == "libext":
                raw_exts = list(parts[2:])
                while raw_exts and raw_exts[-1] == "":
                    raw_exts.pop()
                if not raw_exts:
                    raise ValueError(
                        f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: '+libext+' requires at least one extension (e.g. '+libext+.v+.sv')."
                    )
                if any(seg == "" for seg in raw_exts):
                    raise ValueError(
                        f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: empty segment in '+libext+' option {raw_text!r}."
                    )
                for seg in raw_exts:
                    expanded = _expand_env_in_segment(seg, env, file_path=fl_abs, line=tok.line)
                    norm_ext = validate_libext_entry(expanded, location=loc, filelist_syntax=True)
                    libexts_out.append(norm_ext)
                continue

            raise ValueError(
                f"RTLJ_FILELIST_UNSUPPORTED_FLAG: {loc}: unsupported plusarg {raw_text!r}; "
                f"{_unsupported_flag_hint(raw_text)}"
            )

        # Unquoted -... options (-f, -F, -I, -D, or unsupported -flag)
        if lead == "-":
            # Exact unquoted -f or -F
            if not tok.had_quotes and raw_text in ("-f", "-F"):
                child_rel = raw_text == "-F"
                if idx >= n or tokens[idx].leading_unquoted_char in ("-", "+"):
                    raise ValueError(
                        f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: '{raw_text}' requires a filelist path argument."
                    )
                arg_tok = tokens[idx]
                idx += 1
                expanded = _expand_env_in_segment(arg_tok.text, env, file_path=fl_abs, line=arg_tok.line)
                if not expanded:
                    raise ValueError(
                        f"RTLJ_FILELIST_SYNTAX_ERROR: {fl_abs}:{arg_tok.line}: empty path for '{raw_text}'."
                    )
                # Step 1: resolve child filename against OUTER active_base
                child_abs = _resolve_entry_path(expanded, active_base)
                if not child_abs.is_file():
                    raise FileNotFoundError(
                        f"RTLJ_FILELIST_NOT_FOUND: {fl_abs}:{arg_tok.line}: nested filelist '{expanded}' "
                        f"(resolved to '{child_abs}' from base '{active_base}') does not exist."
                    )
                # Cycle detection against active ancestor stack
                if child_abs in stack:
                    cyc_start = stack.index(child_abs)
                    chain = " -> ".join(str(p) for p in [*stack[cyc_start:], child_abs])
                    raise ValueError(
                        f"RTLJ_FILELIST_CYCLE: {fl_abs}:{arg_tok.line}: circular filelist include detected: {chain}"
                    )
                # Step 2: enter child with base = root_cwd (-f) or child_abs.parent (-F)
                stack.append(child_abs)
                try:
                    _parse_filelist_recursive(
                        child_abs,
                        relative_to_file=child_rel,
                        root_cwd=root_cwd,
                        env=env,
                        stack=stack,
                        sources_out=sources_out,
                        incdirs_out=incdirs_out,
                        defines_out=defines_out,
                        fl_paths_out=fl_paths_out,
                        fl_hashes_out=fl_hashes_out,
                        libdirs_out=libdirs_out,
                        libexts_out=libexts_out,
                    )
                finally:
                    stack.pop()
                continue

            # -I <dir> or -I<dir> (must have unquoted '-' and unquoted 'I')
            if len(tok.chars) >= 2 and tok.chars[1] == ("I", False):
                if len(tok.chars) == 2 and not tok.had_quotes:
                    if idx >= n or tokens[idx].leading_unquoted_char in ("-", "+"):
                        raise ValueError(
                            f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: '-I' requires a directory argument."
                        )
                    arg_tok = tokens[idx]
                    idx += 1
                    seg = arg_tok.text
                    seg_line = arg_tok.line
                else:
                    seg = "".join(c for c, _ in tok.chars[2:])
                    seg_line = tok.line
                expanded = _expand_env_in_segment(seg, env, file_path=fl_abs, line=seg_line)
                if not expanded:
                    raise ValueError(
                        f"RTLJ_FILELIST_SYNTAX_ERROR: {fl_abs}:{seg_line}: empty directory for '-I'."
                    )
                inc_abs = _resolve_entry_path(expanded, active_base)
                if not inc_abs.is_dir():
                    raise FileNotFoundError(
                        f"RTLJ_FILELIST_NOT_FOUND: {fl_abs}:{seg_line}: include directory '{expanded}' "
                        f"(resolved to '{inc_abs}' from base '{active_base}') does not exist."
                    )
                incdirs_out.append(inc_abs)
                continue

            # -D <K>[=<V>] or -D<K>[=<V>]
            if len(tok.chars) >= 2 and tok.chars[1] == ("D", False):
                if len(tok.chars) == 2 and not tok.had_quotes:
                    if idx >= n or tokens[idx].leading_unquoted_char in ("-", "+"):
                        raise ValueError(
                            f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: '-D' requires a macro argument."
                        )
                    arg_tok = tokens[idx]
                    idx += 1
                    seg = arg_tok.text
                    seg_line = arg_tok.line
                else:
                    seg = "".join(c for c, _ in tok.chars[2:])
                    seg_line = tok.line
                expanded = _expand_env_in_segment(seg, env, file_path=fl_abs, line=seg_line)
                validate_define_entry(expanded, location=f"{fl_abs}:{seg_line}", filelist_syntax=True)
                defines_out.append(expanded)
                continue

            # -y <dir> or -y<dir> (must have unquoted '-' and unquoted 'y')
            if len(tok.chars) >= 2 and tok.chars[1] == ("y", False):
                if len(tok.chars) == 2 and not tok.had_quotes:
                    if idx >= n or tokens[idx].leading_unquoted_char in ("-", "+"):
                        raise ValueError(
                            f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: '-y' requires a library directory argument."
                        )
                    arg_tok = tokens[idx]
                    idx += 1
                    seg = arg_tok.text
                    seg_line = arg_tok.line
                else:
                    seg = "".join(c for c, _ in tok.chars[2:])
                    seg_line = tok.line
                expanded = _expand_env_in_segment(seg, env, file_path=fl_abs, line=seg_line)
                if not expanded:
                    raise ValueError(
                        f"RTLJ_FILELIST_SYNTAX_ERROR: {fl_abs}:{seg_line}: empty directory for '-y'."
                    )
                lib_abs = _resolve_entry_path(expanded, active_base)
                if not lib_abs.is_dir():
                    raise FileNotFoundError(
                        f"RTLJ_FILELIST_NOT_FOUND: {fl_abs}:{seg_line}: library directory '{expanded}' "
                        f"(resolved to '{lib_abs}' from base '{active_base}') does not exist."
                    )
                libdirs_out.append(lib_abs)
                continue

            raise ValueError(
                f"RTLJ_FILELIST_UNSUPPORTED_FLAG: {loc}: unsupported flag {raw_text!r}; "
                f"{_unsupported_flag_hint(raw_text)}"
            )

        # Otherwise: RTL source path token (including quoted paths that happen to start with - or +)
        expanded = _expand_env_in_segment(raw_text, env, file_path=fl_abs, line=tok.line)
        if not expanded:
            raise ValueError(
                f"RTLJ_FILELIST_SYNTAX_ERROR: {loc}: empty source path token."
            )
        src_abs = _resolve_entry_path(expanded, active_base)
        if not src_abs.is_file():
            raise FileNotFoundError(
                f"RTLJ_FILELIST_NOT_FOUND: {loc}: source file '{expanded}' "
                f"(resolved to '{src_abs}' from base '{active_base}') does not exist."
            )
        sources_out.append(src_abs)


def parse_filelist(
    path: str | Path,
    *,
    relative_to_file: bool = False,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> FilelistSpec:
    """Parse a single ``-f`` (``relative_to_file=False``) or ``-F`` (``relative_to_file=True``) filelist."""
    root_cwd = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()
    eff_env = os.environ if env is None else env
    fl_abs = _resolve_entry_path(str(path), root_cwd)
    if not fl_abs.is_file():
        raise FileNotFoundError(
            f"RTLJ_FILELIST_NOT_FOUND: filelist '{path}' (resolved to '{fl_abs}' from base '{root_cwd}') does not exist."
        )

    sources_out: list[Path] = []
    incdirs_out: list[Path] = []
    defines_out: list[str] = []
    fl_paths_out: list[Path] = []
    fl_hashes_out: dict[str, str] = {}
    libdirs_out: list[Path] = []
    libexts_out: list[str] = []

    _parse_filelist_recursive(
        fl_abs,
        relative_to_file=relative_to_file,
        root_cwd=root_cwd,
        env=eff_env,
        stack=[fl_abs],
        sources_out=sources_out,
        incdirs_out=incdirs_out,
        defines_out=defines_out,
        fl_paths_out=fl_paths_out,
        fl_hashes_out=fl_hashes_out,
        libdirs_out=libdirs_out,
        libexts_out=libexts_out,
    )

    final_sources = _dedup_paths_first_wins(sources_out)
    final_incdirs = _dedup_paths_first_wins(incdirs_out)
    final_defines = _dedup_defines_last_wins(defines_out)
    final_libdirs = _dedup_paths_first_wins(libdirs_out)
    final_libexts = _dedup_strs_first_wins(libexts_out)
    final_fl_paths = tuple(fl_paths_out)
    digest = _compute_resolved_digest(
        final_sources,
        final_incdirs,
        final_defines,
        final_fl_paths,
        fl_hashes_out,
        lib_dirs=final_libdirs,
        lib_exts=final_libexts,
    )
    return FilelistSpec(
        sources=final_sources,
        include_dirs=final_incdirs,
        defines=final_defines,
        filelist_paths=final_fl_paths,
        filelist_hashes=MappingProxyType(dict(fl_hashes_out)),
        resolved_digest=digest,
        lib_dirs=final_libdirs,
        lib_exts=final_libexts,
    )


def resolve_design_inputs(
    sources: str | Path | Sequence[str | Path] = (),
    *,
    filelists: Sequence[str | Path] = (),
    filelists_rel: Sequence[str | Path] = (),
    ordered_filelists: Sequence[tuple[str | Path, bool]] = (),
    include_dirs: Sequence[str | Path] = (),
    defines: Sequence[str] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    allow_empty: bool = False,
) -> FilelistSpec:
    """Merge explicit arguments with ``-f`` / ``-F`` filelists into one immutable ``FilelistSpec``.

    Deterministic merge priority:
      - ``sources``: filelist sources first (in order), then explicit ``sources`` (first-occurrence wins).
      - ``include_dirs``: explicit ``include_dirs`` first, then filelist ``+incdir+``/``-I`` (first-occurrence wins).
      - ``defines``: filelist defines first, then explicit ``defines`` (last-definition wins per macro key).
      - ``lib_dirs``: explicit ``lib_dirs`` first, then filelist ``-y`` (first-occurrence wins).
      - ``lib_exts``: explicit ``lib_exts`` first, then filelist ``+libext+`` (first-occurrence wins).
    """
    root_cwd = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()
    eff_env = os.environ if env is None else env

    if isinstance(sources, (str, Path)):
        explicit_src_list: list[str | Path] = [sources]
    else:
        explicit_src_list = list(sources)

    # Build ordered list of (path, relative_to_file) pairs
    fl_entries: list[tuple[str | Path, bool]] = []
    if ordered_filelists:
        fl_entries.extend(ordered_filelists)
    if filelists:
        fl_entries.extend((p, False) for p in filelists)
    if filelists_rel:
        fl_entries.extend((p, True) for p in filelists_rel)

    fl_sources: list[Path] = []
    fl_incdirs: list[Path] = []
    fl_defines: list[str] = []
    fl_paths: list[Path] = []
    fl_hashes: dict[str, str] = {}
    fl_libdirs: list[Path] = []
    fl_libexts: list[str] = []

    for fl_item, rel_flag in fl_entries:
        fl_abs = _resolve_entry_path(str(fl_item), root_cwd)
        if not fl_abs.is_file():
            raise FileNotFoundError(
                f"RTLJ_FILELIST_NOT_FOUND: filelist '{fl_item}' "
                f"(resolved to '{fl_abs}' from base '{root_cwd}') does not exist."
            )
        _parse_filelist_recursive(
            fl_abs,
            relative_to_file=rel_flag,
            root_cwd=root_cwd,
            env=eff_env,
            stack=[fl_abs],
            sources_out=fl_sources,
            incdirs_out=fl_incdirs,
            defines_out=fl_defines,
            fl_paths_out=fl_paths,
            fl_hashes_out=fl_hashes,
            libdirs_out=fl_libdirs,
            libexts_out=fl_libexts,
        )

    explicit_sources = [_resolve_entry_path(str(s), root_cwd) for s in explicit_src_list]
    explicit_incdirs = [_resolve_entry_path(str(d), root_cwd) for d in include_dirs]
    explicit_defines = [validate_define_entry(d) for d in defines]
    explicit_libdirs: list[Path] = []
    for d in lib_dirs:
        ld_abs = _resolve_entry_path(str(d), root_cwd)
        if not ld_abs.is_dir():
            raise FileNotFoundError(
                f"RTLJ_FILELIST_NOT_FOUND: library directory '{d}' "
                f"(resolved to '{ld_abs}' from base '{root_cwd}') does not exist."
            )
        explicit_libdirs.append(ld_abs)
    explicit_libexts = [validate_libext_entry(e) for e in lib_exts]

    # Deterministic merge order:
    # - sources: filelists first, then explicit sources
    # - include_dirs: explicit include_dirs first, then filelist incdirs
    # - defines: filelist defines first, then explicit defines (last-definition wins)
    # - lib_dirs: explicit lib_dirs first, then filelist -y dirs
    # - lib_exts: explicit lib_exts first, then filelist +libext+ extensions
    final_sources = _dedup_paths_first_wins([*fl_sources, *explicit_sources])
    final_incdirs = _dedup_paths_first_wins([*explicit_incdirs, *fl_incdirs])
    final_defines = _dedup_defines_last_wins([*fl_defines, *explicit_defines])
    final_libdirs = _dedup_paths_first_wins([*explicit_libdirs, *fl_libdirs])
    final_libexts = _dedup_strs_first_wins([*explicit_libexts, *fl_libexts])
    final_fl_paths = tuple(fl_paths)

    if not final_sources and not allow_empty:
        raise ValueError(
            "RTLJ_FILELIST_EMPTY: no RTL source files provided; "
            "pass explicit source files or a non-empty -f/-F filelist."
        )

    digest = _compute_resolved_digest(
        final_sources,
        final_incdirs,
        final_defines,
        final_fl_paths,
        fl_hashes,
        lib_dirs=final_libdirs,
        lib_exts=final_libexts,
    )
    return FilelistSpec(
        sources=final_sources,
        include_dirs=final_incdirs,
        defines=final_defines,
        filelist_paths=final_fl_paths,
        filelist_hashes=MappingProxyType(dict(fl_hashes)),
        resolved_digest=digest,
        lib_dirs=final_libdirs,
        lib_exts=final_libexts,
    )


# ---------------------------------------------------------------------------
# Shared Dependency Extractors
# ---------------------------------------------------------------------------

_VERILATOR_LINE_RE = re.compile(r'^`line\s+\d+\s+"([^"]+)"\s+\d+')
_SLANG_PARSED_FILE_RE = re.compile(r"Parsing (?:design|include) file '([^']+)'\.")


def parse_makefile_deps(text: str) -> list[str]:
    """Parse a Makefile depfile (e.g. ``yosys -E``) with backslash-escaped spaces and line continuations."""
    cleaned = text.replace("\\\r\n", " ").replace("\\\n", " ").strip()
    if ":" not in cleaned:
        return []
    # Split on the first unescaped ':' separating target from prerequisites
    # (skipping Windows drive-letter colons like `C:\path\out.json:` or `C:/path/out.json:`).
    colon_idx = -1
    i = 0
    n = len(cleaned)
    while i < n:
        if cleaned[i] == "\\" and i + 1 < n:
            if cleaned[i + 1] in (" ", "\t", "#", ":", "\\"):
                i += 2
                continue
        if cleaned[i] == ":":
            is_win_drive = (
                i > 0
                and cleaned[i - 1].isalpha()
                and (i == 1 or cleaned[i - 2].isspace())
                and i + 1 < n
                and cleaned[i + 1] in ("/", "\\")
            )
            if not is_win_drive:
                colon_idx = i
                break
        i += 1
    if colon_idx < 0:
        return []
    rhs = cleaned[colon_idx + 1 :]
    tokens: list[str] = []
    cur: list[str] = []
    i = 0
    m = len(rhs)
    while i < m:
        ch = rhs[i]
        if ch == "\\" and i + 1 < m and rhs[i + 1] in (" ", "\t", "#", ":", "\\"):
            cur.append(rhs[i + 1])
            i += 2
            continue
        if ch.isspace():
            if cur:
                tokens.append("".join(cur))
                cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    if cur:
        tokens.append("".join(cur))
    return tokens


def parse_verilator_line_directives(preprocessed_stdout: str) -> list[str]:
    """Extract unique file paths from ``verilator -E`` `` `line N "path" lvl `` directives (100% space-safe)."""
    seen: set[str] = set()
    out: list[str] = []
    for line in preprocessed_stdout.splitlines():
        m = _VERILATOR_LINE_RE.match(line)
        if m:
            raw = m.group(1)
            if raw not in seen:
                seen.add(raw)
                out.append(raw)
    return out


def parse_slang_show_parsed_files(log_text: str) -> list[str]:
    """Extract design and include file paths from ``read_slang --show-parsed-files`` log output (space-safe)."""
    seen: set[str] = set()
    out: list[str] = []
    for line in log_text.splitlines():
        m = _SLANG_PARSED_FILE_RE.search(line)
        if m:
            raw = m.group(1)
            if raw not in seen:
                seen.add(raw)
                out.append(raw)
    return out


def is_verilator_tool_dep(
    path_str: str,
    verilator_exe: str | None = None,
    *,
    harness_paths: Sequence[Path] = (),
) -> bool:
    """Return True if a resolved dependency path belongs to Verilator's own installation or generated harness."""
    p = Path(path_str)
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p

    for hp in harness_paths:
        try:
            if resolved == Path(hp).resolve():
                return True
        except OSError:
            pass

    verilator_bin_names = frozenset({
        "verilator",
        "verilator.exe",
        "verilator_bin",
        "verilator_bin.exe",
        "verilator_bin_dbg",
        "verilator_bin_dbg.exe",
    })

    verilator_root_env = os.environ.get("VERILATOR_ROOT")
    if verilator_root_env:
        try:
            vr = Path(verilator_root_env).resolve()
            if (
                resolved.is_relative_to(vr / "include")
                or resolved.is_relative_to(vr / "share" / "verilator")
                or (
                    resolved.parent in (vr / "bin", vr / "libexec")
                    and resolved.name.lower() in verilator_bin_names
                )
            ):
                return True
        except OSError:
            pass

    if verilator_exe:
        try:
            vexe = Path(verilator_exe).resolve()
            if resolved == vexe:
                return True
            vroot = vexe.parent.parent
            for vshare_cand in (
                vroot / "share" / "verilator",
                vroot / "opt" / "ucrt64" / "share" / "verilator",
                vroot / "opt" / "oss-cad-suite" / "share" / "verilator",
            ):
                if resolved.is_relative_to(vshare_cand.resolve()):
                    return True
            vlibexec_dirs = {
                vexe.parent,
                (vroot / "bin").resolve(),
                (vroot / "libexec").resolve(),
                (vroot / "opt" / "oss-cad-suite" / "bin").resolve(),
                (vroot / "opt" / "oss-cad-suite" / "libexec").resolve(),
                (vroot / "opt" / "ucrt64" / "bin").resolve(),
                (vroot / "opt" / "ucrt64" / "libexec").resolve(),
            }
            if resolved.parent in vlibexec_dirs and resolved.name.lower() in verilator_bin_names:
                return True
            if any(resolved.is_relative_to(d / "verilator") for d in vlibexec_dirs):
                return True
        except OSError:
            pass
    else:
        # When verilator_exe is not supplied (e.g. offline log/unit tests), match only
        # Verilator installation directory layouts, never arbitrary project filenames.
        parts = tuple(part.lower() for part in resolved.parts)
        for idx in range(len(parts) - 2):
            if parts[idx] == "share" and parts[idx + 1] == "verilator":
                return True
        if len(parts) >= 2 and parts[-2] in ("bin", "libexec") and parts[-1] in verilator_bin_names:
            return True
    return False


def filter_rtl_deps(
    raw_paths: Sequence[str],
    *,
    verilator_exe: str | None = None,
    base_dir: Path | None = None,
    harness_paths: Sequence[Path] = (),
) -> list[Path]:
    """Resolve existing RTL dependency paths via realpath while filtering Verilator tool/harness entries."""
    seen: set[Path] = set()
    out: list[Path] = []
    for raw in raw_paths:
        if not raw or raw.startswith("<"):
            continue
        p = Path(raw)
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        if not p.is_file():
            continue
        rp = p.resolve()
        if is_verilator_tool_dep(str(rp), verilator_exe=verilator_exe, harness_paths=harness_paths):
            continue
        if rp not in seen:
            seen.add(rp)
            out.append(rp)
    return sorted(out, key=str)


def compute_logical_dep_name(
    dep_path: Path,
    sources: Sequence[Path],
    include_dirs: Sequence[Path],
    lib_dirs: Sequence[Path] = (),
) -> str:
    """Map an absolute resolved RTL dependency path to a deterministic, relocation-invariant logical name."""
    dp = dep_path.resolve()
    res_sources = [Path(s).resolve() for s in sources]
    res_incs = [Path(inc).resolve() for inc in include_dirs]
    res_libs = [Path(ld).resolve() for ld in lib_dirs]

    for idx, src in enumerate(res_sources):
        if dp == src:
            return f"src[{idx}]:{dp.name}"

    for idx, inc in enumerate(res_incs):
        if dp.is_relative_to(inc):
            return f"inc[{idx}]:{dp.relative_to(inc).as_posix()}"

    for idx, ld in enumerate(res_libs):
        if dp.is_relative_to(ld):
            return f"lib[{idx}]:{dp.relative_to(ld).as_posix()}"

    for idx, src in enumerate(res_sources):
        if dp.is_relative_to(src.parent):
            return f"src_dir[{idx}]:{dp.relative_to(src.parent).as_posix()}"

    anchor_dirs = [*(s.parent for s in res_sources), *res_incs, *res_libs]
    if anchor_dirs:
        try:
            common = Path(os.path.commonpath([str(d) for d in anchor_dirs]))
            if dp.is_relative_to(common):
                return f"tree:{dp.relative_to(common).as_posix()}"
            rel_ext = Path(os.path.relpath(str(dp), str(common))).as_posix()
            return f"rel:{rel_ext}"
        except ValueError:
            pass
    return f"abs:{dp.as_posix()}"


_RE_READMEM_CALL = re.compile(
    r"\$readmem[hb]\s*\(\s*([^,)\n]+?)\s*,",
)
_RE_PARAM_KW = re.compile(r"\b(?:parameter|localparam)\b")
_RE_PARAM_STR_ASSIGN = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_$]*)\s*=\s*\"([^\"]*)\"",
)
_RE_NAMED_PARAM_OVR = re.compile(
    r"\.([A-Za-z_][A-Za-z0-9_$]*)\s*\(\s*\"([^\"]*)\"\s*\)",
)
_RE_NAMED_PARAM_FWD = re.compile(
    r"\.([A-Za-z_][A-Za-z0-9_$]*)\s*\(\s*([A-Za-z_][A-Za-z0-9_$]*)\s*\)",
)
_RE_MOD_INST_HEAD = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_$]*)\s*#\s*\(",
)
_RE_DECL_KW_BEFORE = re.compile(
    r"\b(?:module|macromodule|interface|class|package|program)\s+$"
)
_RE_PARAM_NAME = re.compile(r"\b([A-Za-z_][A-Za-z0-9_$]*)\s*=")
_RE_MODULE_BLOCK = re.compile(
    r"\bmodule\s+([A-Za-z_][A-Za-z0-9_$]*)\b(.*?)\bendmodule\b",
    re.DOTALL,
)
_RE_QUOTED_STR = re.compile(r"\"([^\"]+)\"")
_RE_MACRO_STR_DEF = re.compile(
    r"^\s*`define\s+([A-Za-z_][A-Za-z0-9_$]*)\s+\"([^\"]*)\"",
    re.MULTILINE,
)
_RE_INCLUDE_DIR = re.compile(r'^\s*`include\s+"([^"]+)"')
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_PP_DIRECTIVE = re.compile(
    r"^\s*`(ifdef|ifndef|elsif|else|endif|define|undef)\b(.*)$"
)


def _strip_inactive_ifdef_branches(
    text: str,
    defined: set[str],
    macro_map: dict[str, str],
    *,
    ref_dir: Path | None = None,
    search_dirs: Sequence[Path] = (),
    _visited: set[Path] | None = None,
) -> str:
    """Filter out inactive `` `ifdef / `ifndef / `elsif / `else / `endif `` branches.

    Tracks active `` `define `` / `` `undef `` and follows active `` `include "..." ``
    headers so macro guards enabled by included files are respected.
    """
    visited = _visited if _visited is not None else set()
    # Stack entries: [parent_active, branch_taken, cur_active]
    stack: list[list[bool]] = []
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        is_active = stack[-1][2] if stack else True
        inc_m = _RE_INCLUDE_DIR.match(line)
        if inc_m and is_active:
            inc_name = inc_m.group(1)
            roots = ([ref_dir] if ref_dir is not None else []) + list(search_dirs)
            for root in roots:
                cand = (root / inc_name).resolve()
                if cand.is_file() and cand not in visited:
                    visited.add(cand)
                    try:
                        hdr_txt = cand.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        break
                    hdr_clean = _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", hdr_txt))
                    _strip_inactive_ifdef_branches(
                        hdr_clean,
                        defined,
                        macro_map,
                        ref_dir=cand.parent,
                        search_dirs=search_dirs,
                        _visited=visited,
                    )
                    break
            out_lines.append("\n")
            continue
        m = _RE_PP_DIRECTIVE.match(line)
        if m:
            kind = m.group(1)
            rest = m.group(2).strip()
            tok = rest.split()[0] if rest else ""
            parent_active = stack[-1][2] if stack else True
            if kind in ("ifdef", "ifndef"):
                cond = (tok in defined) if kind == "ifdef" else (tok not in defined)
                cur_active = parent_active and cond
                stack.append([parent_active, cur_active, cur_active])
                out_lines.append("\n")
                continue
            if kind == "elsif":
                if stack:
                    p_act, taken, _ = stack[-1]
                    cond = tok in defined
                    cur_active = p_act and (not taken) and cond
                    stack[-1][1] = taken or cur_active
                    stack[-1][2] = cur_active
                out_lines.append("\n")
                continue
            if kind == "else":
                if stack:
                    p_act, taken, _ = stack[-1]
                    cur_active = p_act and (not taken)
                    stack[-1][1] = True
                    stack[-1][2] = cur_active
                out_lines.append("\n")
                continue
            if kind == "endif":
                if stack:
                    stack.pop()
                out_lines.append("\n")
                continue
            if kind == "define":
                if parent_active and tok:
                    mkey = tok.split("(", 1)[0]
                    defined.add(mkey)
                    mm = _RE_MACRO_STR_DEF.match(line)
                    if mm:
                        macro_map[mm.group(1)] = mm.group(2)
                out_lines.append(line if parent_active else "\n")
                continue
            if kind == "undef":
                if parent_active and tok:
                    defined.discard(tok)
                    macro_map.pop(tok, None)
                out_lines.append("\n")
                continue
        out_lines.append(line if is_active else "\n")
    return "".join(out_lines)


def _extract_local_params(scope_text: str) -> tuple[dict[str, str], set[str]]:
    """Extract string-valued and all declared ``parameter``/``localparam`` names in a scope."""
    str_params: dict[str, str] = {}
    all_params: set[str] = set()
    n = len(scope_text)
    for km in _RE_PARAM_KW.finditer(scope_text):
        pos = km.end()
        depth = 0
        in_str = False
        while pos < n:
            ch = scope_text[pos]
            if ch == '"' and (pos == 0 or scope_text[pos - 1] != "\\"):
                in_str = not in_str
            elif not in_str:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    if depth == 0:
                        break
                    depth -= 1
                elif ch == ";" and depth == 0:
                    break
            pos += 1
        decl_body = scope_text[km.end() : pos]
        for nm in _RE_PARAM_NAME.finditer(decl_body):
            all_params.add(nm.group(1))
        for am in _RE_PARAM_STR_ASSIGN.finditer(decl_body):
            str_params[am.group(1)] = am.group(2)
    return str_params, all_params


def _iter_module_inst_params(scope_text: str) -> list[tuple[str, str]]:
    """Yield ``(callee_module, param_body)`` for actual instantiations, excluding module declarations."""
    out: list[tuple[str, str]] = []
    n = len(scope_text)
    for hm in _RE_MOD_INST_HEAD.finditer(scope_text):
        mod_ref = hm.group(1)
        if mod_ref in ("module", "macromodule", "interface", "class", "package", "program"):
            continue
        # Exclude module/interface/class declarations: `module child #(...)`
        prefix = scope_text[max(0, hm.start() - 32) : hm.start()]
        if _RE_DECL_KW_BEFORE.search(prefix):
            continue
        pos = hm.end()
        depth = 1
        in_str = False
        while pos < n and depth > 0:
            ch = scope_text[pos]
            if ch == '"' and (pos == 0 or scope_text[pos - 1] != "\\"):
                in_str = not in_str
            elif not in_str:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            pos += 1
        if depth == 0:
            out.append((mod_ref, scope_text[hm.end() : pos - 1]))
    return out


def discover_readmem_deps(
    rtl_files: Sequence[str | Path],
    *,
    params: Mapping[str, str] | Sequence[tuple[str, str]] = (),
    defines: Sequence[str] = (),
    search_dirs: Sequence[str | Path] = (),
    cwd: Path | None = None,
    strict: bool = False,
    top: str | None = None,
) -> list[Path]:
    """Discover existing data files referenced by ``$readmemh`` / ``$readmemb`` in RTL sources.

    Supports literal paths (``$readmemh("ram.hex", mem)``), macro-expanded paths
    (``$readmemh(`FW_HEX, mem)``), top-level ``params`` overrides (``-G``), child
    instantiation overrides (``.FILE("boot_b.hex")``), and local ``parameter``/``localparam``
    defaults (including comma-separated parameter lists). Inactive `` `ifdef `` branches
    are ignored, and local parameters are module-scoped to prevent cross-module shadowing.
    When ``strict=True``, unresolvable non-empty ``$readmem*`` targets fail explicitly
    so M2 provenance can never silently approve a missing or untracked image.
    """
    param_map: dict[str, str] = {}
    if isinstance(params, Mapping):
        for k, v in params.items():
            param_map[str(k)] = str(v).strip().strip('"')
    else:
        for k, v in params:
            param_map[str(k)] = str(v).strip().strip('"')

    defined_macros: set[str] = set()
    macro_map: dict[str, str] = {}
    for d in defines:
        if "=" in d:
            mk, mv = d.split("=", 1)
            mk_s = mk.strip()
            if mk_s:
                defined_macros.add(mk_s)
            mv_s = mv.strip()
            if len(mv_s) >= 2 and mv_s[0] == '"' and mv_s[-1] == '"':
                macro_map[mk_s] = mv_s[1:-1]
            elif mv_s:
                macro_map[mk_s] = mv_s
        else:
            mk_s = d.strip()
            if mk_s:
                defined_macros.add(mk_s)

    base_cwd = (cwd or Path.cwd()).resolve()
    extra_dirs = [Path(d).resolve() for d in search_dirs]

    # Pass 1: read all RTL files (headers first so shared macro defs are visible),
    # strip comments & inactive `ifdef branches, partition into module scopes, and collect overrides/forwarding
    parsed_scopes: list[tuple[Path, str | None, str, dict[str, str], set[str]]] = []
    local_str_params_by_mod: dict[str, dict[str, str]] = {}
    named_param_ovrs_by_mod: dict[str, dict[str, set[str]]] = {}
    positional_param_strs_by_mod: dict[str, set[str]] = {}
    all_positional_param_strs: set[str] = set()
    forwarded_ovrs: list[tuple[str, str, str, str]] = []  # (callee_mod, callee_param, caller_mod, caller_param)
    ordered_rtl = sorted(
        (Path(rf).resolve() for rf in rtl_files),
        key=lambda p: (0 if p.suffix.lower() in (".vh", ".svh", ".h") else 1),
    )
    for rp in ordered_rtl:
        if not rp.is_file():
            continue
        try:
            text = rp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        no_comments = _RE_LINE_COMMENT.sub("", _RE_BLOCK_COMMENT.sub("", text))
        clean = _strip_inactive_ifdef_branches(
            no_comments,
            defined_macros,
            macro_map,
            ref_dir=rp.parent,
            search_dirs=extra_dirs,
            _visited={rp},
        )
        scopes: list[tuple[str | None, str]] = []
        last_end = 0
        for mm in _RE_MODULE_BLOCK.finditer(clean):
            if mm.start() > last_end:
                scopes.append((None, clean[last_end : mm.start()]))
            scopes.append((mm.group(1), mm.group(0)))
            last_end = mm.end()
        if last_end < len(clean):
            scopes.append((None, clean[last_end:]))
        if not scopes:
            scopes.append((None, clean))

        for cur_mod, scope_text in scopes:
            loc_str, loc_all = _extract_local_params(scope_text)
            if cur_mod is not None:
                local_str_params_by_mod.setdefault(cur_mod, {}).update(loc_str)
            parsed_scopes.append((rp, cur_mod, scope_text, loc_str, loc_all))
            for mod_ref, pbody in _iter_module_inst_params(scope_text):
                for om in _RE_NAMED_PARAM_OVR.finditer(pbody):
                    named_param_ovrs_by_mod.setdefault(mod_ref, {}).setdefault(om.group(1), set()).add(om.group(2))
                if cur_mod is not None:
                    for fm in _RE_NAMED_PARAM_FWD.finditer(pbody):
                        forwarded_ovrs.append((mod_ref, fm.group(1), cur_mod, fm.group(2)))
                # Strip named parameter overrides before extracting positional string overrides
                pbody_pos = _RE_NAMED_PARAM_OVR.sub("", pbody)
                for sm in _RE_QUOTED_STR.finditer(pbody_pos):
                    if sm.group(1):
                        positional_param_strs_by_mod.setdefault(mod_ref, set()).add(sm.group(1))
                        all_positional_param_strs.add(sm.group(1))

    # Propagate hierarchical parameter forwarding (e.g. top -> wrap #(.FILE("b.hex")) -> child #(.FILE(FILE)))
    if forwarded_ovrs:
        changed = True
        while changed:
            changed = False
            for callee_mod, callee_p, caller_mod, caller_p in forwarded_ovrs:
                vals: set[str] = set()
                if (top is None or caller_mod == top) and caller_p in param_map:
                    vals.add(param_map[caller_p])
                vals |= named_param_ovrs_by_mod.get(caller_mod, {}).get(caller_p, set())
                caller_def = local_str_params_by_mod.get(caller_mod, {}).get(caller_p)
                if caller_def is not None:
                    vals.add(caller_def)
                if vals:
                    dst = named_param_ovrs_by_mod.setdefault(callee_mod, {}).setdefault(callee_p, set())
                    if not vals.issubset(dst):
                        dst |= vals
                        changed = True

    def _resolve_one(raw_fname: str, ref_dir: Path) -> Path | None:
        cand = Path(raw_fname)
        if cand.is_absolute():
            logical = Path(os.path.normpath(str(cand)))
            return logical if logical.is_file() else None
        for root in (base_cwd, ref_dir, *extra_dirs):
            logical = Path(os.path.normpath(str(root / cand)))
            if logical.is_file():
                return logical
        return None

    found: set[Path] = set()
    for rp, mod_name, scope_text, local_str_params, local_all_params in parsed_scopes:
        if "$readmem" not in scope_text:
            continue
        mod_named_ovrs = named_param_ovrs_by_mod.get(mod_name, {}) if mod_name else {}
        mod_pos_strs = (
            positional_param_strs_by_mod.get(mod_name, set())
            if mod_name is not None
            else all_positional_param_strs
        )

        for m in _RE_READMEM_CALL.finditer(scope_text):
            raw_arg = m.group(1).strip()
            candidates: list[str] = []
            had_override = False
            explicitly_empty = False
            resolved_direct = False

            if len(raw_arg) >= 2 and raw_arg[0] == '"' and raw_arg[-1] == '"':
                val = raw_arg[1:-1]
                if val:
                    candidates.append(val)
                else:
                    explicitly_empty = True
            elif raw_arg.startswith("`"):
                mname = raw_arg[1:].strip()
                if mname in macro_map:
                    if macro_map[mname]:
                        candidates.append(macro_map[mname])
                    else:
                        explicitly_empty = True
                elif strict:
                    raise ValueError(
                        f"RTLJ_READMEM_PROVENANCE_UNRESOLVED: cannot resolve macro {raw_arg!r} "
                        f"in $readmem call inside '{rp.name}'."
                    )
            elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", raw_arg):
                is_top_scope = top is None or mod_name is None or mod_name == top
                if is_top_scope and raw_arg in param_map:
                    had_override = True
                    if param_map[raw_arg]:
                        candidates.append(param_map[raw_arg])
                    else:
                        explicitly_empty = True
                else:
                    ovrs = sorted(mod_named_ovrs.get(raw_arg, ()))
                    if ovrs:
                        had_override = True
                        non_empty_ovrs = [o for o in ovrs if o]
                        if non_empty_ovrs:
                            candidates.extend(non_empty_ovrs)
                        else:
                            explicitly_empty = True
                    # Capture existing files passed via positional #(..., "foo.mem") overrides to this module
                    if raw_arg in local_all_params:
                        for pstr in sorted(mod_pos_strs):
                            res_pos = _resolve_one(pstr, rp.parent)
                            if res_pos is not None:
                                found.add(res_pos)
                                had_override = True
                                resolved_direct = True
                    if raw_arg in local_str_params:
                        loc_def = local_str_params[raw_arg]
                        if not loc_def:
                            if not candidates and not resolved_direct:
                                explicitly_empty = True
                        else:
                            res_def = _resolve_one(loc_def, rp.parent)
                            if res_def is not None:
                                found.add(res_def)
                                resolved_direct = True
                            elif strict and not had_override:
                                candidates.append(loc_def)
            elif strict:
                raise ValueError(
                    f"RTLJ_READMEM_PROVENANCE_UNRESOLVED: unsupported $readmem filename expression "
                    f"{raw_arg!r} inside '{rp.name}'."
                )

            resolved_any = resolved_direct
            for cname in candidates:
                res_p = _resolve_one(cname, rp.parent)
                if res_p is not None:
                    found.add(res_p)
                    resolved_any = True
                elif strict and not had_override:
                    raise ValueError(
                        f"RTLJ_READMEM_PROVENANCE_UNRESOLVED: $readmem data file {cname!r} "
                        f"referenced by '{rp.name}' was not found."
                    )
            if strict and candidates and not resolved_any:
                raise ValueError(
                    f"RTLJ_READMEM_PROVENANCE_UNRESOLVED: none of the $readmem candidate file(s) "
                    f"{candidates!r} referenced by '{rp.name}' were found."
                )
            if strict and not candidates and not resolved_any and not explicitly_empty:
                raise ValueError(
                    f"RTLJ_READMEM_PROVENANCE_UNRESOLVED: cannot resolve $readmem target "
                    f"{raw_arg!r} inside '{rp.name}'."
                )

    return sorted(found)


def build_resolved_deps_records(
    dep_paths: Sequence[Path],
    sources: Sequence[Path],
    include_dirs: Sequence[Path],
    lib_dirs: Sequence[Path] = (),
) -> list[dict[str, str]]:
    """Build deterministic ``effective_recipe.resolved_deps`` entries sorted by logical name."""
    records: list[dict[str, str]] = []
    seen_paths: set[Path] = set()
    for dep in dep_paths:
        rp = Path(dep).resolve()
        if rp in seen_paths or not rp.is_file():
            continue
        seen_paths.add(rp)
        records.append({
            "logical_name": compute_logical_dep_name(rp, sources, include_dirs, lib_dirs=lib_dirs),
            "path": str(rp),
            "sha256": hashlib.sha256(rp.read_bytes()).hexdigest(),
        })
    records.sort(key=lambda r: (r["logical_name"], r["sha256"], r["path"]))
    return records


def extract_verilator_prebuild_deps(
    sources: Sequence[str | Path],
    *,
    include_dirs: Sequence[str | Path] = (),
    defines: Sequence[str] = (),
    lib_dirs: Sequence[str | Path] = (),
    lib_exts: Sequence[str] = (),
    top: str | None = None,
    extra_flags: Sequence[str] = (),
    verilator_exe: str | None = None,
    cwd: str | Path | None = None,
    deadline: float | None = None,
) -> list[tuple[Path, str]]:
    """Discover exact RTL dependencies via ``verilator -E`` (or ``--lint-only --MMD`` when ``lib_dirs`` is used).

    Returns sorted ``[(realpath, sha256_hex), ...]`` covering local headers,
    multi-level ``-I`` shadowing, ``-y`` library modules, extensionless includes, and symlink targets.
    """
    from rtljet.toolchain import find_verilator

    exe = verilator_exe or find_verilator()
    if not exe:
        raise FileNotFoundError("verilator not found in PATH or managed toolchain")

    res_sources = [Path(s).resolve() for s in sources]
    res_incs = [Path(inc).resolve() for inc in include_dirs]
    res_libs = [Path(ld).resolve() for ld in lib_dirs]
    norm_libexts = [validate_libext_entry(e) for e in lib_exts]

    # Filter only preprocessor/elaboration-relevant flags
    pre_flags: list[str] = []
    i = 0
    ef = list(extra_flags)
    while i < len(ef):
        tok = ef[i]
        if tok == "--default-language" and i + 1 < len(ef):
            pre_flags.extend([tok, ef[i + 1]])
            i += 2
            continue
        if tok.startswith("--default-language="):
            pre_flags.append(tok)
            i += 1
            continue
        if tok in ("--relative-includes", "--no-relative-includes", "--no-timing", "-Wno-USEBEFOREDECL"):
            if tok != "--no-timing" or res_libs:
                pre_flags.append(tok)
            i += 1
            continue
        if tok.startswith("+1800-") or tok.startswith("+verilog") or (res_libs and tok.startswith("-G")):
            pre_flags.append(tok)
            i += 1
            continue
        i += 1

    use_posix_paths = os.name == "nt"
    from rtljet.compiler.subprocess_util import run_with_deadline

    if res_libs:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="rtljet_vmmd_") as td:
            mdir = Path(td) / "obj"
            cmd: list[str] = [exe, "--lint-only", "--MMD", "-Wno-fatal", "--Mdir", str(mdir)]
            if top:
                cmd.extend(["--top-module", top])
            cmd.extend(pre_flags)
            for inc in res_incs:
                cmd.append(f"-I{inc.as_posix() if use_posix_paths else str(inc)}")
            for ld in res_libs:
                cmd.extend(["-y", ld.as_posix() if use_posix_paths else str(ld)])
            eff_exts = list(dict.fromkeys([".v", ".sv", *norm_libexts]))
            cmd.append("+libext+" + "+".join(eff_exts))
            for d in defines:
                cmd.append(f"-D{d}")
            cmd.extend(s.as_posix() if use_posix_paths else str(s) for s in res_sources)

            proc = run_with_deadline(
                cmd,
                deadline=deadline,
                cwd=str(Path(cwd).resolve()) if cwd is not None else None,
                label="verilator --lint-only --MMD",
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Verilator pre-build dependency extraction (--lint-only --MMD) failed (exit {proc.returncode}):\n"
                    f"{proc.stderr or proc.stdout}"
                )
            raw_paths: list[str] = []
            for dfile in sorted(mdir.glob("*.d")):
                raw_paths.extend(parse_makefile_deps(dfile.read_text(encoding="utf-8", errors="replace")))
            all_raw = [*raw_paths, *(str(s) for s in res_sources)]
            rtl_deps = filter_rtl_deps(
                all_raw,
                verilator_exe=exe,
                base_dir=Path(cwd).resolve() if cwd is not None else Path.cwd().resolve(),
            )
            return [(p, hashlib.sha256(p.read_bytes()).hexdigest()) for p in rtl_deps]

    cmd = [exe, "-E", *pre_flags]
    for inc in res_incs:
        cmd.append(f"-I{inc.as_posix() if use_posix_paths else str(inc)}")
    for d in defines:
        cmd.append(f"-D{d}")
    cmd.extend(s.as_posix() if use_posix_paths else str(s) for s in res_sources)

    proc = run_with_deadline(
        cmd,
        deadline=deadline,
        cwd=str(Path(cwd).resolve()) if cwd is not None else None,
        label="verilator -E",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Verilator pre-build dependency extraction (-E) failed (exit {proc.returncode}):\n"
            f"{proc.stderr or proc.stdout}"
        )
    raw_paths = parse_verilator_line_directives(proc.stdout)
    # Ensure all explicit sources are included even if a source file was empty/comment-only
    all_raw = [*raw_paths, *(str(s) for s in res_sources)]
    rtl_deps = filter_rtl_deps(
        all_raw,
        verilator_exe=exe,
        base_dir=Path(cwd).resolve() if cwd is not None else Path.cwd().resolve(),
    )
    return [(p, hashlib.sha256(p.read_bytes()).hexdigest()) for p in rtl_deps]


__all__ = [
    "CPP_KEYWORDS",
    "FilelistSpec",
    "build_resolved_deps_records",
    "discover_readmem_deps",
    "compute_logical_dep_name",
    "extract_verilator_prebuild_deps",
    "filter_rtl_deps",
    "is_verilator_tool_dep",
    "normalize_param_overrides",
    "parse_cli_param_entry",
    "parse_filelist",
    "parse_makefile_deps",
    "parse_slang_show_parsed_files",
    "parse_verilator_line_directives",
    "resolve_design_inputs",
    "validate_cpp_identifier",
    "validate_define_entry",
    "validate_hier_net_identifier",
    "validate_libext_entry",
    "validate_top_identifier",
]
