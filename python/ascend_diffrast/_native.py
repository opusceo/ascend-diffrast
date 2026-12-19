"""Lazy access to the compiled Ascend C extension.

The Python package can be imported on a packaging/CI host without the native
extension so metadata and pure-Python helpers remain inspectable. Any attempt
to use a native operator raises NativeExtensionUnavailable; there is no CPU
fallback and no silent substitution for the Ascend 910C kernels.
"""
from __future__ import annotations


class NativeExtensionUnavailable(ImportError):
    """The compiled ascend_diffrast._ascend_diffrast_c extension is unavailable."""


class _MissingNativeExtension:
    def __init__(self, cause: BaseException) -> None:
        self._cause = cause

    def __getattr__(self, name: str):
        raise NativeExtensionUnavailable(
            "ascend_diffrast native extension _ascend_diffrast_c is unavailable; "
            "install on an Ascend host with CANN 9.0.0 (ASCEND_HOME_PATH) and torch_npu. "
            f"Original import error: {self._cause}"
        ) from self._cause

    def __bool__(self) -> bool:
        return False


def load_extension():
    """Return (extension_or_proxy, available_flag)."""
    try:
        from . import _ascend_diffrast_c as extension
    except ImportError as exc:
        return _MissingNativeExtension(exc), False
    return extension, True
