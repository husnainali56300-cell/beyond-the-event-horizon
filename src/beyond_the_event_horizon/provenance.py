"""Provenance and resource measurements for generated reports (read-only Git queries; no network)."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from beyond_the_event_horizon.transfer import TRANSFER_MAP_SCHEMA_VERSION, geometry_code_fingerprint

_PACKAGE_DIR = Path(__file__).resolve().parent


def peak_process_memory_mb() -> float:
    """Peak resident memory of this process so far (Windows peak working set / POSIX ``ru_maxrss``)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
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

        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE  # pointer-sized; default int truncates on 64-bit
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        get_info.restype = wintypes.BOOL
        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        if not get_info(get_process(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.PeakWorkingSetSize / 1e6
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3


def _git(repo_root: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(repo_root), *args], capture_output=True, text=True, timeout=30, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def git_state(repo_root: Path) -> dict[str, Any]:
    """HEAD, branch and working-tree modifications (paths relative to the repository)."""
    status = _git(repo_root, "status", "--porcelain=v1")
    changed = [] if status is None else [line[3:] for line in status.splitlines() if line.strip()]
    return {
        "head": _git(repo_root, "rev-parse", "HEAD"),
        "branch": _git(repo_root, "branch", "--show-current"),
        "working_tree_modified": None if status is None else bool(changed),
        "modified_or_untracked_paths": changed,
    }


def source_fingerprints(extra_files: list[Path] | None = None) -> dict[str, str]:
    """SHA-256 (line endings normalized) of every package module plus optional script files."""
    files = sorted(_PACKAGE_DIR.glob("*.py")) + list(extra_files or [])
    out = {"geometry_code_fingerprint_sha256": geometry_code_fingerprint()}
    for path in files:
        digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        out[path.name] = digest
    return out


def provenance_record(repo_root: Path, extra_files: list[Path] | None = None) -> dict[str, Any]:
    return {
        "git": git_state(repo_root),
        "source_fingerprints": source_fingerprints(extra_files),
        "transfer_map_schema": TRANSFER_MAP_SCHEMA_VERSION,
        "dependencies": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "platform": {"os": platform.system(), "machine": platform.machine()},
    }
