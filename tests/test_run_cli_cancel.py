"""A cancelled `run_cli` kills its child (inference-driver#13).

A client that disconnects from a non-streaming generate cancels the request's
task. `run_cli` killed the child only on a timeout, so the CLI went on running,
and spending subscription quota, until the timeout (up to 660 s). These tests
use a small Python child, never a real `claude` or `codex`.
"""

from __future__ import annotations

import asyncio
import ctypes
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from eugene_plexus_inference_driver.engines._subprocess import BackendTimeout, CliResult, run_cli

_SLEEPER = "import os, sys, time\nopen(sys.argv[1], 'w').write(str(os.getpid()))\ntime.sleep(60)\n"


def _alive(pid: int) -> bool:
    """True while the process exists. Never signals it (Windows `os.kill` would end it)."""
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
            return bool(code.value == 259)  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie still answers signal 0; the child is ours, so a reaped one is gone.
    try:
        reaped, _ = os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return False
    return reaped == 0


async def _until(predicate: Callable[[], bool], seconds: float) -> bool:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return predicate()


async def _start(
    tmp_path: Path, stdin_input: bytes | None = None
) -> tuple[asyncio.Task[CliResult], int]:
    pid_file = tmp_path / "pid"
    task = asyncio.create_task(
        run_cli(
            [sys.executable, "-c", _SLEEPER, str(pid_file)],
            timeout_seconds=120.0,
            stdin_input=stdin_input,
        )
    )
    assert await _until(lambda: pid_file.exists() and pid_file.read_text() != "", 15), (
        "the child never started"
    )
    return task, int(pid_file.read_text())


async def test_cancelling_run_cli_kills_the_child(tmp_path: Path) -> None:
    task, pid = await _start(tmp_path)
    assert _alive(pid)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert await _until(lambda: not _alive(pid), 5), f"child {pid} outlived the cancelled request"


async def test_cancelling_with_stdin_input_kills_the_child(tmp_path: Path) -> None:
    task, pid = await _start(tmp_path, b"a prompt")

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert await _until(lambda: not _alive(pid), 5), f"child {pid} outlived the cancelled request"


async def test_a_second_cancel_during_the_reap_still_ends_cleanly(tmp_path: Path) -> None:
    """The reaping wait survives a cancel and the CancelledError still comes out."""
    task, pid = await _start(tmp_path)

    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert await _until(lambda: not _alive(pid), 5), f"child {pid} outlived the cancelled request"


async def test_a_timeout_still_kills_the_child_and_keeps_its_message(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    with pytest.raises(BackendTimeout) as caught:
        await run_cli(
            [sys.executable, "-c", _SLEEPER, str(pid_file)],
            timeout_seconds=5.0,
        )

    assert "did not respond within 5.0s; killed" in str(caught.value)
    assert "requestTimeoutSeconds" in str(caught.value)
    assert await _until(lambda: not _alive(int(pid_file.read_text())), 5)
