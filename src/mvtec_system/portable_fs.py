"""Small, fail-closed filesystem primitives shared by managed workflows."""

from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path
import sys


def atomic_rename_noreplace(source: str | Path, destination: str | Path) -> None:
    """Atomically move a path without replacing an existing destination.

    Windows ``os.rename`` already has no-replace semantics. Linux uses
    ``renameat2(RENAME_NOREPLACE)``; if the filesystem/kernel cannot provide
    that operation, publication fails closed. Staging and destination parent
    must be on the same filesystem.
    """
    src, dst = Path(source), Path(destination)
    if not src.exists() and not src.is_symlink():
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(src))
    if not dst.parent.is_dir():
        raise FileNotFoundError(errno.ENOENT, "destination parent is missing", str(dst.parent))
    if os.stat(src, follow_symlinks=False).st_dev != os.stat(dst.parent).st_dev:
        raise OSError(errno.EXDEV, "staging and destination must share a filesystem", str(dst))
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(dst))

    if os.name == "nt":
        os.rename(src, dst)
        return
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise OSError(errno.ENOTSUP, "Linux renameat2(RENAME_NOREPLACE) is unavailable", str(dst))
        renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        renameat2.restype = ctypes.c_int
        result = renameat2(-100, os.fsencode(src), -100, os.fsencode(dst), 1)  # AT_FDCWD, RENAME_NOREPLACE
        if result != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), str(dst))
        return
    raise OSError(errno.ENOTSUP, "no verified no-replace directory publication is available", str(dst))


def atomic_write_noreplace(path: str | Path, data: bytes) -> None:
    """Publish bytes using a same-directory durable temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Keep the temporary leaf independent of the destination basename. Managed
    # receipt paths can already be deep on Windows; copying a long target name
    # into the sibling temp name can exceed the platform path limit before the
    # atomic no-replace rename is attempted.
    temporary = target.parent / f".{os.urandom(12).hex()}.tmp"
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_rename_noreplace(temporary, target)
        if sys.platform.startswith("linux"):
            directory_fd = os.open(target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
