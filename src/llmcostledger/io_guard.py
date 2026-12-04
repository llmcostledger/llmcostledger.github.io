"""Bounded I/O primitives: size-capped HTTP and file reads, atomic writes,
and subprocess execution with timeout and process-group kill."""

from __future__ import annotations

import os
import signal
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile

from .errors import BoundedIOError, SubprocessTimeoutError

_DEFAULT_CHUNK = 65536


def fetch_bounded_bytes(
    url: str,
    max_bytes: int,
    timeout_s: float = 30.0,
    headers: dict[str, str] | None = None,
) -> bytes:
    """GET a URL, enforcing an explicit timeout and a streaming byte cap.

    Raises BoundedIOError when the response exceeds max_bytes.
    """
    request = urllib.request.Request(url, headers=dict(headers or {}))
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            chunks: list[bytes] = []
            received = 0
            while True:
                chunk = response.read(_DEFAULT_CHUNK)
                if not chunk:
                    break
                received += len(chunk)
                if received > max_bytes:
                    raise BoundedIOError(
                        f"response from {url} exceeded max_bytes={max_bytes}"
                    )
                chunks.append(chunk)
    except urllib.error.HTTPError:
        raise
    except urllib.error.URLError as exc:
        raise BoundedIOError(f"request to {url} failed: {exc.reason}") from exc
    except TimeoutError as exc:
        raise BoundedIOError(f"request to {url} timed out after {timeout_s}s") from exc
    return b"".join(chunks)


def read_bounded_bytes(path: str | os.PathLike[str], max_bytes: int) -> bytes:
    """Read a file enforcing a byte cap; raises BoundedIOError when too large."""
    size = os.path.getsize(path)
    if size > max_bytes:
        raise BoundedIOError(
            f"{path} is {size} bytes, exceeding max_bytes={max_bytes}"
        )
    with open(path, "rb") as handle:
        return handle.read()


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Write bytes to path atomically via a temp file in the same directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False
    ) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, target)


def run_bounded_subprocess(
    command: list[str],
    timeout_s: float = 60.0,
    max_bytes: int = 8_000_000,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run a command with timeout and process-group kill, capping captured output."""
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        cwd=cwd,
        env=env,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc.pid)
        stdout, stderr = proc.communicate()
        raise SubprocessTimeoutError(
            f"command {command[0]!r} exceeded timeout of {timeout_s}s"
        ) from None
    if len(stdout) > max_bytes or len(stderr) > max_bytes:
        raise BoundedIOError(
            f"subprocess {command[0]!r} output exceeded max_bytes={max_bytes}"
        )
    return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


def _kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
