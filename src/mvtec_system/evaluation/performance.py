"""Small profiling helpers; they measure behavior without changing it."""

from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Any, Callable

import torch


def available_backends() -> dict[str, bool]:
    """Report whether each supported torch backend is available."""

    return {
        "cpu": True,
        "mps": bool(torch.backends.mps.is_available()),
        "cuda": bool(torch.cuda.is_available()),
    }


def synchronize(device: torch.device) -> None:
    """Wait for asynchronous device work before reading a timer."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def memory_usage_mb() -> float:
    """Return process RSS in MiB using the current platform's standard API."""

    if platform.system() == "Windows":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.WinDLL("kernel32", use_last_error=True).GetCurrentProcess()
        get_memory_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        get_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        get_memory_info.restype = wintypes.BOOL
        if not get_memory_info(process, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return float(counters.WorkingSetSize / (1024 * 1024))

    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return float(value / (1024 * 1024))
    return float(value / 1024)


def measure_callable(
    function: Callable[[], Any],
    device: torch.device | None = None,
) -> tuple[Any, float]:
    """Run one callable and return its value plus wall-clock seconds."""

    if device is not None:
        synchronize(device)
    start = time.perf_counter()
    value = function()
    if device is not None:
        synchronize(device)
    return value, time.perf_counter() - start


def file_size_mb(path: str | Path) -> float:
    """Return one artifact file size in MiB."""

    return float(Path(path).stat().st_size / (1024 * 1024))
