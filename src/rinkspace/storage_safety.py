"""Nonblocking probes shared by cache reclamation and cold storage."""
from __future__ import annotations

import os
from pathlib import Path
import stat
import time

from .ptz_storage import linked

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _create = _kernel.CreateFileW
    _create.restype = wintypes.HANDLE
    _create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    _close = _kernel.CloseHandle
    _close.argtypes = (wintypes.HANDLE,)



def busy(path: Path) -> bool:
    """Probe existing files without creating lock files or writing to a reader's file."""
    try:
        if not path.exists():
            return False
        if linked(path.lstat()) or not path.is_file():
            return True
        if os.name == "nt":
            # OPEN_EXISTING with zero sharing also catches ordinary readers (players, mmap).
            handle = _create(str(path), 0x80000000, 0, None, 3, 0, None)
            if handle == wintypes.HANDLE(-1).value:
                return True
            _close(handle)
        else:
            import fcntl

            with path.open("rb") as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError:
        return True


def lock_marker(path: Path) -> bool:
    return path.name.lower().endswith((".lock", ".lck", ".pid")) or path.name == "LOCK"


def locked_above(path: Path, root: Path) -> bool:
    """Reject redirected paths and live sidecars, including a lock on the enclosing trial."""
    try:
        if not path.is_relative_to(root) or path.resolve() != path:
            return True
        for parent in path.parents:
            if not parent.is_relative_to(root):
                break
            if not parent.exists():
                continue
            with os.scandir(parent) as entries:
                for entry in entries:
                    if entry.name.lower().endswith(".lock") and busy(Path(entry.path)):
                        return True
                    if entry.name.lower().endswith((".lck", ".pid")) or entry.name == "LOCK":
                        return True
        return False
    except OSError:
        return True


def idle_tree(folder: Path, *, hours: float = 0, recursive: bool = True) -> bool:
    """A maintenance unit is ineligible on any recent write, redirected entry or open file."""
    cutoff = time.time() - hours * 3600
    try:
        pending = [folder]
        while pending:
            current = pending.pop()
            info = current.lstat()
            if linked(info) or (hours and info.st_mtime > cutoff):
                return False
            with os.scandir(current) as entries:
                for item in entries:
                    if item.name.lower() == ".git":
                        return False
                    info = item.stat(follow_symlinks=False)
                    if linked(info) or (hours and info.st_mtime > cutoff):
                        return False
                    if stat.S_ISDIR(info.st_mode):
                        if recursive:
                            pending.append(Path(item.path))
                    elif (not stat.S_ISREG(info.st_mode) or item.name.lower().endswith((".lck", ".pid"))
                          or item.name == "LOCK" or busy(Path(item.path))):
                        return False
        return True
    except OSError:
        return False
