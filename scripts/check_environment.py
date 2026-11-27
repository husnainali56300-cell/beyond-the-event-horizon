"""Privacy-safe environment and dependency check script.

Reports Python architecture, package imports, and external CLI tool availability
without recording usernames, hostnames, or local absolute paths.
"""

from __future__ import annotations

import importlib
import json
import platform
import shutil
import struct
import subprocess
import sys


def _check_module(name: str) -> dict[str, str | bool]:
    try:
        mod = importlib.import_module(name)
        version = getattr(mod, "__version__", "unknown")
        return {"available": True, "version": str(version)}
    except Exception as exc:  # pragma: no cover - diagnostic path
        return {"available": False, "error": type(exc).__name__}


def _check_command(cmd_candidates: list[str], version_arg: str = "--version") -> dict[str, str | bool]:
    resolved = None
    for candidate in cmd_candidates:
        found = shutil.which(candidate)
        if found:
            resolved = found
            break
    if not resolved:
        return {"available": False, "version": "not found"}

    try:
        completed = subprocess.run(
            [resolved, version_arg],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        first_line = next(
            (line.strip() for line in completed.stdout.splitlines() if line.strip()),
            "unknown",
        )
        return {"available": True, "version": first_line}
    except Exception as exc:  # pragma: no cover - diagnostic path
        return {"available": False, "error": type(exc).__name__}


def collect_environment_summary() -> dict[str, object]:
    """Return a sanitized summary containing no private paths or host identifiers."""
    return {
        "python": {
            "version": platform.python_version(),
            "pointer_bits": struct.calcsize("P") * 8,
            "os_family": platform.system(),
        },
        "packages": {
            "numpy": _check_module("numpy"),
            "scipy": _check_module("scipy"),
            "pytest": _check_module("pytest"),
            "beyond_the_event_horizon": _check_module("beyond_the_event_horizon"),
        },
        "tools": {
            "git": _check_command(["git"], "--version"),
            "node": _check_command(["node"], "--version"),
            "npm": _check_command(["npm.cmd", "npm"], "--version"),
            "ffmpeg": _check_command(["ffmpeg"], "-version"),
        },
    }


def main() -> int:
    summary = collect_environment_summary()
    print(json.dumps(summary, indent=2))
    packages_ok = all(
        item["available"] for item in summary["packages"].values()  # type: ignore[union-attr]
    )
    tools_ok = all(
        item["available"] for item in summary["tools"].values()  # type: ignore[union-attr]
    )
    return 0 if (packages_ok and tools_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
