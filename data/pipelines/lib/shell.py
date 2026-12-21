"""Run an external tool (gdal*, ogr2ogr, tippecanoe, pmtiles...) without a shell.

Arguments are a list, so a path with a space or a shell metacharacter in it
reaches the tool as one argument instead of being re-parsed by ``sh``.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

_TAIL_CHARS = 800


def run_cmd(
    args: Sequence[object],
    *,
    capture_stdout: bool = True,
    capture_stderr: bool = True,
    echo_stderr: bool = False,
    cwd: str | Path | None = None,
    check: bool = True,
    timeout: float | None = None,
    text: bool = True,
) -> subprocess.CompletedProcess:
    """Run ``args`` (no shell); return the ``CompletedProcess``.

    With ``check`` (the default) a non-zero exit raises ``RuntimeError`` with a
    stderr tail; ``check=False`` returns the result for the caller to judge.

    ``capture_stdout=False`` lets the tool's stdout pass through (progress
    output); ``capture_stderr=False`` does the same for stderr (tippecanoe and
    gdalwarp progress), in which case there is no tail in the error message.
    ``echo_stderr=True`` replays a successful run's captured stderr (warnings)
    to ours instead of dropping it. ``text=False`` returns bytes (tile data).
    ``timeout`` raises ``subprocess.TimeoutExpired``; a missing binary raises
    ``FileNotFoundError``, both for the caller to translate.
    """
    argv = [str(a) for a in args]
    if not argv:
        raise ValueError("run_cmd needs a non-empty argument list")
    proc = subprocess.run(
        argv,
        shell=False,
        stdout=subprocess.PIPE if capture_stdout else None,
        stderr=subprocess.PIPE if capture_stderr else None,
        text=text,
        cwd=str(cwd) if cwd is not None else None,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        err = proc.stderr or ""
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        tail = err.strip()[-_TAIL_CHARS:]
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(argv)}\n{tail}")
    if echo_stderr and proc.stderr:
        sys.stderr.write(proc.stderr if isinstance(proc.stderr, str) else proc.stderr.decode("utf-8", "replace"))
    return proc
