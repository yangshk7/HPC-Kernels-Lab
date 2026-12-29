"""Declarative kernel metadata specification and central registry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class KernelSpec:
    """Metadata describing one concrete operator implementation."""

    name: str
    domain: str  # "common" | "diff_sar"
    backend: str  # "numpy_ref" | "torch_ref" | "triton" | "cuda_cpp"
    fn: Callable[..., Any]
    dtypes: tuple[str, ...] = ("float32", "float64")
    supports_backward: bool = False
    description: str = ""


_KERNEL_REGISTRY: dict[str, KernelSpec] = {}


def register_kernel(
    *,
    name: str,
    domain: str,
    backend: str,
    dtypes: tuple[str, ...] = ("float32", "float64"),
    supports_backward: bool = False,
    description: str = "",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register an operator implementation under ``<domain>/<name>/<backend>``."""
    if domain not in {"common", "diff_sar"}:
        raise ValueError(f"Unsupported domain {domain!r}; expected 'common' or 'diff_sar'")
    if backend not in {"numpy_ref", "torch_ref", "triton", "cuda_cpp"}:
        raise ValueError(f"Unsupported backend {backend!r}")
    key = f"{domain}/{name}/{backend}"

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if key in _KERNEL_REGISTRY and _KERNEL_REGISTRY[key].fn is not fn:
            raise ValueError(f"Duplicate kernel registration for {key!r}")
        _KERNEL_REGISTRY[key] = KernelSpec(
            name=name,
            domain=domain,
            backend=backend,
            fn=fn,
            dtypes=dtypes,
            supports_backward=supports_backward,
            description=description,
        )
        return fn

    return _decorator


def get_kernel(key: str) -> KernelSpec:
    if key not in _KERNEL_REGISTRY:
        available = ", ".join(sorted(_KERNEL_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown kernel {key!r}. Registered: {available}")
    return _KERNEL_REGISTRY[key]


def list_kernels(domain: str | None = None) -> list[str]:
    keys = sorted(_KERNEL_REGISTRY)
    if domain is None:
        return keys
    prefix = f"{domain}/"
    return [k for k in keys if k.startswith(prefix)]
