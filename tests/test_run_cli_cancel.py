"""A cancelled `run_cli` kills its child (inference-driver#13).

A client that disconnects from a non-streaming generate cancels the request's
task. `run_cli` killed the child only on a timeout, so the CLI went on running,
and spending subscription quota, until the timeout (up to 660 s). These tests
use a small Python child, never a real `claude` or `codex`.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from eugene_plexus_inference_driver.engines._subprocess import (
    BackendTimeout,
    CliResult,
    run_cli,
    stream_cli_lines,
)

_SLEEPER = "import os, sys, time\nopen(sys.argv[1], 'w').write(str(os.getpid()))\ntime.sleep(60)\n"
_PARENT_WITH_GRANDCHILD = (
    "import os, subprocess, sys, time\n"
    "child = subprocess.Popen([sys.executable, '-c', sys.argv[3], sys.argv[2]])\n"
    "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
    "print('ready', flush=True)\n"
    "time.sleep(60)\n"
)


def _force_kill(pid: int) -> None:
    """Cleanup helper so a failing test never leaves a sleeper behind."""
    if not _alive(pid):
        return
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
        if handle:
            try:
                kernel32.TerminateProcess(ctypes.c_void_p(handle), 1)
            finally:
                kernel32.CloseHandle(ctypes.c_void_p(handle))
    else:
        import signal

        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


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
        return reaped == 0
    except ChildProcessError:
        # Not a direct child (e.g., a grandchild): `os.kill(pid, 0)` already
        # confirmed the PID exists; on Linux exclude zombies via /proc/<pid>/stat.
        proc_stat = Path(f"/proc/{pid}/stat")
        if proc_stat.exists():
            try:
                state = proc_stat.read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0]
                return state != "Z"
            except (OSError, IndexError):
                return False
        return True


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


async def test_cancelling_run_cli_kills_the_entire_child_tree(tmp_path: Path) -> None:
    """inference-driver#14: cancelling must kill grandchildren (e.g. Node/shell wrappers)."""
    parent_file = tmp_path / "parent.pid"
    grandchild_file = tmp_path / "grandchild.pid"
    task = asyncio.create_task(
        run_cli(
            [
                sys.executable,
                "-c",
                _PARENT_WITH_GRANDCHILD,
                str(parent_file),
                str(grandchild_file),
                _SLEEPER,
            ],
            timeout_seconds=120.0,
        )
    )
    assert await _until(
        lambda: (
            parent_file.exists()
            and parent_file.read_text() != ""
            and grandchild_file.exists()
            and grandchild_file.read_text() != ""
        ),
        15,
    ), "parent and grandchild never started"
    parent_pid = int(parent_file.read_text())
    grandchild_pid = int(grandchild_file.read_text())
    try:
        assert _alive(parent_pid) and _alive(grandchild_pid)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert await _until(lambda: not _alive(parent_pid), 5), (
            f"parent {parent_pid} outlived cancelled run_cli"
        )
        assert await _until(lambda: not _alive(grandchild_pid), 5), (
            f"grandchild {grandchild_pid} outlived cancelled run_cli"
        )
    finally:
        _force_kill(grandchild_pid)
        _force_kill(parent_pid)


async def test_stream_cli_lines_close_kills_the_entire_child_tree(tmp_path: Path) -> None:
    """Closing `stream_cli_lines` early also terminates the entire process tree."""
    parent_file = tmp_path / "parent.pid"
    grandchild_file = tmp_path / "grandchild.pid"
    stream = stream_cli_lines(
        [
            sys.executable,
            "-c",
            _PARENT_WITH_GRANDCHILD,
            str(parent_file),
            str(grandchild_file),
            _SLEEPER,
        ],
        timeout_seconds=120.0,
    )
    first = await anext(stream)
    assert first == "ready"
    assert await _until(
        lambda: grandchild_file.exists() and grandchild_file.read_text() != "",
        15,
    ), "grandchild never started"
    parent_pid = int(parent_file.read_text())
    grandchild_pid = int(grandchild_file.read_text())
    try:
        assert _alive(parent_pid) and _alive(grandchild_pid)

        await stream.aclose()

        assert await _until(lambda: not _alive(parent_pid), 5), (
            f"parent {parent_pid} outlived closed stream_cli_lines"
        )
        assert await _until(lambda: not _alive(grandchild_pid), 5), (
            f"grandchild {grandchild_pid} outlived closed stream_cli_lines"
        )
    finally:
        _force_kill(grandchild_pid)
        _force_kill(parent_pid)


async def test_timeout_kills_the_entire_child_tree(tmp_path: Path) -> None:
    """A timeout on `run_cli` also terminates grandchildren in the process tree."""
    parent_file = tmp_path / "parent.pid"
    grandchild_file = tmp_path / "grandchild.pid"
    with pytest.raises(BackendTimeout):
        await run_cli(
            [
                sys.executable,
                "-c",
                _PARENT_WITH_GRANDCHILD,
                str(parent_file),
                str(grandchild_file),
                _SLEEPER,
            ],
            timeout_seconds=2.5,
        )
    parent_pid = int(parent_file.read_text())
    grandchild_pid = int(grandchild_file.read_text())
    try:
        assert await _until(lambda: not _alive(parent_pid), 5), (
            f"parent {parent_pid} outlived timed-out run_cli"
        )
        assert await _until(lambda: not _alive(grandchild_pid), 5), (
            f"grandchild {grandchild_pid} outlived timed-out run_cli"
        )
    finally:
        _force_kill(grandchild_pid)
        _force_kill(parent_pid)
