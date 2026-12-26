"""
Keep Windows' DLL search list from overflowing during long runs with GemPy.

Every ``gempy.compute_model`` makes GemPy build a fresh copy of the numpy module
(``BackendTensor.change_backend_gempy``), and the Windows build of numpy registers
its DLL directory again on every import (``os.add_dll_directory``). After about
430 GemPy computations in one process, the search list is full and imports fail
with ``WinError 206`` ("The filename or extension is too long"). Long loops hit
this: an uncertainty ensemble on an Octree Grid failed from its 26th realization
on, and a full test session did too.

``register_each_dll_directory_once()`` wraps ``os.add_dll_directory`` so that a
directory that is already registered is not registered again. Each caller still
gets its own handle: the directory is removed only when every handle for it has
been closed, so code that uses ``with os.add_dll_directory(path):`` keeps working.

Only Windows has ``os.add_dll_directory``; elsewhere (Linux: Docker, CI) this does
nothing. The modules that call GemPy install the guard when they are imported.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

#: Marks the wrapper, so that installing twice does not wrap it again.
_GUARD_ATTRIBUTE = "_wbgeo_registers_each_directory_once"


class _SharedRegistration:
    """One real registration of a directory, shared by all handles for it."""

    def __init__(self, handle: Any) -> None:
        self.handle = handle
        self.users = 0


class _DllDirectoryHandle:
    """What ``os.add_dll_directory`` returns while the guard is installed."""

    def __init__(self, path: str, registration: _SharedRegistration) -> None:
        self.path: Optional[str] = path
        self._registration: Optional[_SharedRegistration] = registration
        registration.users += 1

    def close(self) -> None:
        """Release this handle; the directory is removed when the last handle for it is closed."""
        registration, self._registration = self._registration, None
        if registration is None:
            return
        registration.users -= 1
        if registration.users == 0:
            registration.handle.close()
        self.path = None

    def __enter__(self) -> "_DllDirectoryHandle":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<DllDirectoryHandle({self.path!r})>" if self.path else "<DllDirectoryHandle()>"


def make_register_once(add_dll_directory: Callable[[str], Any]) -> Callable[[str], _DllDirectoryHandle]:
    """
    A version of ``add_dll_directory`` that registers each directory only once.

    Args:
        add_dll_directory: The real function (``os.add_dll_directory``).

    Returns:
        A drop-in replacement; its handles close the real registration only when
        the last handle for that directory is closed.
    """
    registrations: Dict[str, _SharedRegistration] = {}

    def add_once(path: str) -> _DllDirectoryHandle:
        key = os.path.normcase(os.path.abspath(os.fspath(path)))
        registration = registrations.get(key)
        if registration is None or registration.users == 0:
            registration = _SharedRegistration(add_dll_directory(path))
            registrations[key] = registration
        return _DllDirectoryHandle(os.fspath(path), registration)

    setattr(add_once, _GUARD_ATTRIBUTE, True)
    return add_once


def register_each_dll_directory_once() -> None:
    """Install the guard on ``os.add_dll_directory`` (Windows only; installing again does nothing)."""
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is None or getattr(add_dll_directory, _GUARD_ATTRIBUTE, False):
        return
    os.add_dll_directory = make_register_once(add_dll_directory)
    logger.debug("os.add_dll_directory now registers each directory only once.")
