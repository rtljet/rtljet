"""Vite-style declarative lifecycle plugin protocol and discovery for RTLJet.

Provides:
- `RTLJetPlugin` / `BasePlugin` / `PluginContext`
- `resolve_plugins()` with deterministic ordering (`pre` -> `normal` -> `post`) and
  pre-filter fail-fast CPU `transform_netlist` guard (`RTLJ_PLUGIN_CPU_NETLIST_UNSUPPORTED`)
- `discover_plugins()` and `load_plugins_from_names()` via stdlib `importlib.metadata.entry_points`
"""

from __future__ import annotations

import importlib.metadata
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, runtime_checkable

PluginOrder = Literal["pre", "normal", "post"]
PluginTarget = Literal["both", "gpu", "cpu"]

PLUGIN_API_VERSION = 1
PLUGIN_ENTRY_POINT_GROUP = "rtljet.plugins"

_PLUGIN_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_VALID_ORDERS = frozenset({"pre", "normal", "post"})
_VALID_TARGETS = frozenset({"both", "gpu", "cpu"})
_ORDER_RANK: dict[str, int] = {"pre": 0, "normal": 1, "post": 2}
_REQUIRED_HOOK_METHODS: tuple[str, ...] = (
    "fingerprint",
    "on_bench_build",
    "on_compiled",
    "on_run_result",
    "transform_netlist",
    "transform_vir",
)


@dataclass
class PluginContext:
    """Mutable per-compilation / per-run context shared across plugin hooks."""

    backend: Literal["gpu", "cpu"]
    mode: str
    top: str
    out_dir: Path | None = None
    config: Mapping[str, Any] = field(default_factory=dict)
    shared: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class RTLJetPlugin(Protocol):
    """Vite-style declarative lifecycle plugin protocol for RTLJet."""

    name: str
    enforce: PluginOrder
    apply: PluginTarget

    def fingerprint(self) -> str: ...

    # --- Tier 1 high-level orchestration & result hooks ---
    def on_bench_build(self, tb: Any, ctx: PluginContext) -> None: ...
    def on_compiled(self, manifest_path: Path, ctx: PluginContext) -> None: ...
    def on_run_result(self, result: Any, ctx: PluginContext) -> Any | None: ...

    # --- Tier 2 typed IR transformation hooks ---
    def transform_netlist(self, netlist: Any, ctx: PluginContext) -> Any: ...
    def transform_vir(self, vir: Any, ctx: PluginContext) -> Any: ...


class BasePlugin:
    """Convenience base class implementing `RTLJetPlugin` with no-op default hooks."""

    name: str = ""
    enforce: PluginOrder = "normal"
    apply: PluginTarget = "both"

    def fingerprint(self) -> str:
        return f"{self.name}:v1"

    def on_bench_build(self, tb: Any, ctx: PluginContext) -> None:
        return None

    def transform_netlist(self, netlist: Any, ctx: PluginContext) -> Any:
        return netlist

    def transform_vir(self, vir: Any, ctx: PluginContext) -> Any:
        return vir

    def on_compiled(self, manifest_path: Path, ctx: PluginContext) -> None:
        return None

    def on_run_result(self, result: Any, ctx: PluginContext) -> Any | None:
        return None


def implements_transform_netlist(plugin: Any) -> bool:
    """Return True if `plugin` provides a non-default `transform_netlist` implementation."""
    if isinstance(plugin, BasePlugin):
        return type(plugin).transform_netlist is not BasePlugin.transform_netlist
    return callable(getattr(plugin, "transform_netlist", None))


def _validate_single_plugin(plugin: Any) -> tuple[str, str, str]:
    """Validate basic plugin contract and return `(name, enforce, apply)`."""
    if plugin is None or isinstance(plugin, (type, str, bytes, int, float, bool, list, dict, tuple)):
        raise ValueError(
            f"RTLJ_PLUGIN_INVALID: plugin must be an RTLJetPlugin instance, got {type(plugin).__name__}"
        )
    name = getattr(plugin, "name", None)
    if not isinstance(name, str) or not _PLUGIN_NAME_RE.match(name):
        raise ValueError(
            f"RTLJ_PLUGIN_INVALID: plugin name must match {_PLUGIN_NAME_RE.pattern!r}, got {name!r}"
        )
    enforce = getattr(plugin, "enforce", "normal")
    if not isinstance(enforce, str) or enforce not in _VALID_ORDERS:
        raise ValueError(
            f"RTLJ_PLUGIN_INVALID: plugin '{name}' enforce must be one of {sorted(_VALID_ORDERS)}, got {enforce!r}"
        )
    apply = getattr(plugin, "apply", "both")
    if not isinstance(apply, str) or apply not in _VALID_TARGETS:
        raise ValueError(
            f"RTLJ_PLUGIN_INVALID: plugin '{name}' apply must be one of {sorted(_VALID_TARGETS)}, got {apply!r}"
        )
    fp_fn = getattr(plugin, "fingerprint", None)
    if not callable(fp_fn):
        raise ValueError(f"RTLJ_PLUGIN_INVALID: plugin '{name}' must define callable fingerprint() -> str")
    for hook_name in _REQUIRED_HOOK_METHODS:
        if not callable(getattr(plugin, hook_name, None)):
            raise ValueError(
                f"RTLJ_PLUGIN_INVALID: plugin '{name}' must define callable {hook_name}()"
            )
    fp = fp_fn()
    if not isinstance(fp, str) or not fp.strip():
        raise ValueError(f"RTLJ_PLUGIN_INVALID: plugin '{name}'.fingerprint() must return a non-empty string, got {fp!r}")

    if implements_transform_netlist(plugin) and apply != "gpu":
        raise ValueError(
            f"RTLJ_PLUGIN_INVALID: plugin '{name}' overrides transform_netlist() and MUST declare apply='gpu' "
            f"(got apply={apply!r}); CPU Verilator compiles original RTL sources directly."
        )
    return name, enforce, apply


def resolve_plugins(
    plugins: Sequence[Any],
    *,
    backend: Literal["gpu", "cpu"],
) -> tuple[Any, ...]:
    """Validate, enforce pre-filter CPU netlist guard, filter by backend, and deterministically order plugins.

    Ordering: `pre` -> `normal` -> `post` (stable within each bucket).
    """
    if backend not in ("gpu", "cpu"):
        raise ValueError(f"RTLJ_PLUGIN_INVALID: backend must be 'gpu' or 'cpu', got {backend!r}")

    validated: list[tuple[int, int, str, Any]] = []
    seen_names: set[str] = set()
    netlist_plugins: list[str] = []

    for idx, p in enumerate(plugins):
        name, enforce, apply = _validate_single_plugin(p)
        if name in seen_names:
            raise ValueError(f"RTLJ_PLUGIN_DUPLICATE: duplicate plugin name '{name}'")
        seen_names.add(name)
        if implements_transform_netlist(p):
            netlist_plugins.append(name)
        validated.append((_ORDER_RANK[enforce], idx, apply, p))

    # Pre-filter CPU guard: fail fast BEFORE filtering out apply='gpu' plugins!
    if backend == "cpu" and netlist_plugins:
        raise ValueError(
            f"RTLJ_PLUGIN_CPU_NETLIST_UNSUPPORTED: plugin(s) {netlist_plugins} override transform_netlist() "
            "and cannot run on backend='cpu' (Verilator compiles original Verilog/SV sources, not Python Netlist)."
        )

    active = [item for item in validated if item[2] in ("both", backend)]
    active.sort(key=lambda x: (x[0], x[1]))
    return tuple(item[3] for item in active)


def _select_entry_points(group: str) -> Sequence[Any]:
    eps = importlib.metadata.entry_points()
    if hasattr(eps, "select"):
        return list(eps.select(group=group))
    return list(eps.get(group, ()))  # type: ignore[union-attr]


def discover_plugins(*, group: str = PLUGIN_ENTRY_POINT_GROUP) -> dict[str, Callable[..., Any]]:
    """Discover installed plugin factories from `importlib.metadata.entry_points`."""
    discovered: dict[str, Callable[..., Any]] = {}
    for ep in _select_entry_points(group):
        ep_name = str(ep.name)
        if ep_name in discovered:
            raise ValueError(
                f"RTLJ_PLUGIN_DUPLICATE: multiple installed packages register entry point '{ep_name}' "
                f"in group '{group}'"
            )
        try:
            factory = ep.load()
        except Exception as exc:
            raise ValueError(
                f"RTLJ_PLUGIN_LOAD_FAILED: failed to load plugin entry point '{ep_name}': {exc}"
            ) from exc
        if not callable(factory):
            raise ValueError(
                f"RTLJ_PLUGIN_LOAD_FAILED: plugin entry point '{ep_name}' loaded non-callable {type(factory).__name__}"
            )
        discovered[ep_name] = factory
    return discovered


def load_plugins_from_names(
    names: Sequence[str],
    plugin_configs: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    registry: Mapping[str, Callable[..., Any]] | None = None,
) -> tuple[Any, ...]:
    """Instantiate plugins by name from discovered entry points (or an explicit factory mapping)."""
    if not names:
        return ()
    cfgs = plugin_configs or {}
    ep_by_name: dict[str, list[Any]] = {}
    if registry is None:
        for ep in _select_entry_points(PLUGIN_ENTRY_POINT_GROUP):
            ep_by_name.setdefault(str(ep.name), []).append(ep)
        available_names = sorted(ep_by_name.keys())
        factories: dict[str, Callable[..., Any]] = {}
    else:
        factories = dict(registry)
        available_names = sorted(factories.keys())

    loaded: list[Any] = []
    seen: set[str] = set()
    for raw_name in names:
        pname = str(raw_name).strip()
        if not pname:
            raise ValueError("RTLJ_PLUGIN_INVALID: plugin name in configuration cannot be empty")
        if pname in seen:
            raise ValueError(f"RTLJ_PLUGIN_DUPLICATE: duplicate plugin '{pname}' in configuration")
        seen.add(pname)
        if registry is None:
            eps = ep_by_name.get(pname)
            if not eps:
                raise ValueError(
                    f"RTLJ_PLUGIN_NOT_FOUND: plugin '{pname}' not found in entry_points group "
                    f"'{PLUGIN_ENTRY_POINT_GROUP}' (available: {available_names})"
                )
            if len(eps) > 1:
                raise ValueError(
                    f"RTLJ_PLUGIN_DUPLICATE: multiple installed packages register entry point '{pname}' "
                    f"in group '{PLUGIN_ENTRY_POINT_GROUP}'"
                )
            try:
                factory = eps[0].load()
            except Exception as exc:
                raise ValueError(
                    f"RTLJ_PLUGIN_LOAD_FAILED: failed to load plugin entry point '{pname}': {exc}"
                ) from exc
            if not callable(factory):
                raise ValueError(
                    f"RTLJ_PLUGIN_LOAD_FAILED: plugin entry point '{pname}' loaded non-callable {type(factory).__name__}"
                )
        else:
            factory = factories.get(pname)
            if factory is None:
                raise ValueError(
                    f"RTLJ_PLUGIN_NOT_FOUND: plugin '{pname}' not found in entry_points group "
                    f"'{PLUGIN_ENTRY_POINT_GROUP}' (available: {available_names})"
                )
        p_cfg = dict(cfgs.get(pname, {}))
        try:
            inst = factory(p_cfg)
        except ValueError as exc:
            if str(exc).startswith("RTLJ_PLUGIN_"):
                raise
            raise ValueError(f"RTLJ_PLUGIN_LOAD_FAILED: plugin factory '{pname}' failed: {exc}") from exc
        except Exception as exc:
            raise ValueError(f"RTLJ_PLUGIN_LOAD_FAILED: plugin factory '{pname}' failed: {exc}") from exc
        if isinstance(inst, type) or not isinstance(inst, RTLJetPlugin) or any(
            not callable(getattr(inst, h, None)) for h in _REQUIRED_HOOK_METHODS
        ):
            raise ValueError(
                f"RTLJ_PLUGIN_LOAD_FAILED: plugin factory '{pname}' returned non-RTLJetPlugin object "
                f"of type {type(inst).__name__}"
            )
        _validate_single_plugin(inst)
        loaded.append(inst)
    return tuple(loaded)


__all__ = [
    "PLUGIN_API_VERSION",
    "PLUGIN_ENTRY_POINT_GROUP",
    "BasePlugin",
    "PluginContext",
    "PluginOrder",
    "PluginTarget",
    "RTLJetPlugin",
    "discover_plugins",
    "implements_transform_netlist",
    "load_plugins_from_names",
    "resolve_plugins",
]
