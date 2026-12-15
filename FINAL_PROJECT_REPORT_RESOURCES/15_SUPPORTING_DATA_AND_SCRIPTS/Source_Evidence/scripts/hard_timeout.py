"""Run an experiment callable in a killable child process."""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import signal
import sys
import time
import traceback
from collections.abc import Callable
from typing import Any


class ExperimentTimeout(TimeoutError):
    """Raised after the child process is killed at its wall-clock limit."""


class ExperimentMemoryLimit(MemoryError):
    """The configured per-fit memory budget was exceeded, without a host OOM."""


def _proc_bytes(pid, field):
    try:
        with open(f"/proc/{pid}/status") as stream:
            for line in stream:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 0


def failure_reason(error: BaseException) -> str:
    if isinstance(error, ExperimentTimeout):
        return f"timeout: {error}"
    if isinstance(error, ExperimentMemoryLimit):
        return f"memory_limit: {error}"
    return f"{type(error).__name__}: {error}"


def _worker(output: Any, function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], parent_pid: int) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if sys.platform.startswith("linux"):
        # Do not leave a native fit running after its queue parent is SIGKILLed.
        import ctypes

        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM) != 0:
            raise OSError(ctypes.get_errno(), "Could not set parent-death signal")
        if os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGTERM)
    try:
        output.put((True, function(*args, **kwargs)))
    except BaseException as error:  # noqa: BLE001
        output.put((False, (type(error).__name__, str(error), traceback.format_exc())))


def run_with_hard_timeout(
    function: Callable[..., Any], *args: Any, timeout_seconds: int = 600, memory_limit_mb=None, **kwargs: Any
) -> Any:
    """Run work in a forked process so native code can be forcibly stopped."""
    context = mp.get_context("fork")
    if memory_limit_mb is None:
        memory_limit_mb = int(os.environ.get("PARSEL_MAX_FIT_RSS_MB", "0"))
    if memory_limit_mb < 0:
        raise ValueError("Memory limit must be nonnegative")
    memory_bytes = int(memory_limit_mb * 1024**2)
    output = context.Queue(maxsize=1)
    process = context.Process(target=_worker, args=(output, function, args, kwargs, os.getpid()))
    process.start()
    deadline = time.monotonic() + timeout_seconds
    try:
        # Read concurrently with the child so large NumPy results cannot fill
        # the pipe and block the child's feeder thread while the parent joins.
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ExperimentTimeout(f"experiment exceeded {timeout_seconds} seconds; child process killed")
            resident = _proc_bytes(process.pid, "VmRSS") if memory_bytes else 0
            if resident > memory_bytes > 0:
                raise ExperimentMemoryLimit(f"fit RSS {resident} bytes exceeded limit {memory_bytes} bytes; child process killed")
            try:
                succeeded, result = output.get(timeout=min(.01 if memory_bytes else .05, remaining))
                break
            except queue.Empty:
                if not process.is_alive():
                    raise RuntimeError(f"experiment child exited with code {process.exitcode} without a result") from None
    except BaseException:
        if process.is_alive():
            process.terminate()
            process.join(1)
            if process.is_alive():
                process.kill()
                process.join()
        output.close()
        process.close()
        raise
    process.join(5)
    if process.is_alive():
        process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()
        output.close()
        process.close()
        raise RuntimeError("experiment child sent a result but failed to exit cleanly")
    output.close()
    process.close()
    if not succeeded:
        name, message, child_traceback = result
        if name == "MemoryError" and memory_bytes:
            raise ExperimentMemoryLimit(f"allocation failed during RSS-guarded fit (limit {memory_limit_mb} MiB): {message}")
        raise RuntimeError(f"child {name}: {message}\n{child_traceback}")
    return result
