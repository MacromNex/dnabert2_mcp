"""Supervise one job process and clean up descendants that escape its group."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import time
from typing import Iterable


PR_SET_PDEATHSIG = 1
PR_SET_CHILD_SUBREAPER = 36
TERMINATION_GRACE_SECONDS = 0.5
POLL_INTERVAL_SECONDS = 0.05

_cancel_requested = False
_termination_signal = signal.SIGTERM


def _handle_termination(signum, _frame):
    global _cancel_requested, _termination_signal
    _cancel_requested = True
    _termination_signal = signum


def _configure_process_lifecycle() -> bool:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM) != 0:
        return False
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1) != 0:
        return False
    return True


def _configure_worker_pdeathsig(expected_parent_pid: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL) != 0:
        raise OSError(ctypes.get_errno(), "failed to set worker parent-death signal")
    if os.getppid() != expected_parent_pid:
        os._exit(125)


def _process_table() -> dict[int, tuple[int, str]]:
    table = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            payload = (entry.path + "/stat")
            with open(payload, encoding="utf-8") as handle:
                stat_line = handle.read()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        closing_parenthesis = stat_line.rfind(")")
        if closing_parenthesis < 0:
            continue
        fields = stat_line[closing_parenthesis + 2 :].split()
        if len(fields) < 2:
            continue
        table[int(entry.name)] = (int(fields[1]), fields[0])
    return table


def _descendants(root_pid: int, table: dict[int, tuple[int, str]]) -> set[int]:
    children: dict[int, list[int]] = {}
    for pid, (parent_pid, _state) in table.items():
        children.setdefault(parent_pid, []).append(pid)
    found = set()
    pending = list(children.get(root_pid, ()))
    while pending:
        pid = pending.pop()
        if pid in found:
            continue
        found.add(pid)
        pending.extend(children.get(pid, ()))
    return found


def _live_descendants(root_pid: int) -> set[int]:
    table = _process_table()
    return {
        pid
        for pid in _descendants(root_pid, table)
        if table[pid][1] not in {"Z", "X"}
    }


def _signal_processes(pids: Iterable[int], signum: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, signum)
        except (ProcessLookupError, PermissionError):
            pass


def _reap_children() -> None:
    while True:
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def _terminate_descendants() -> None:
    supervisor_pid = os.getpid()
    _signal_processes(_live_descendants(supervisor_pid), signal.SIGTERM)
    deadline = time.monotonic() + TERMINATION_GRACE_SECONDS
    while time.monotonic() < deadline:
        _reap_children()
        if not _live_descendants(supervisor_pid):
            return
        time.sleep(POLL_INTERVAL_SECONDS)

    _signal_processes(_live_descendants(supervisor_pid), signal.SIGKILL)
    deadline = time.monotonic() + TERMINATION_GRACE_SECONDS
    while time.monotonic() < deadline:
        _reap_children()
        if not _live_descendants(supervisor_pid):
            return
        time.sleep(POLL_INTERVAL_SECONDS)


def _exit_code(return_code: int) -> int:
    return 128 + abs(return_code) if return_code < 0 else return_code


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] != "--":
        print("usage: supervisor.py -- COMMAND [ARG ...]", file=sys.stderr)
        return 2

    blocked_signals = {signal.SIGTERM, signal.SIGINT, signal.SIGHUP}
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, blocked_signals)
    try:
        if not _configure_process_lifecycle():
            print("failed to configure supervisor process lifecycle", file=sys.stderr)
            return 1
        expected_parent = int(os.environ.get("DNABERT2_SUPERVISOR_PARENT_PID", "0"))
        if expected_parent and os.getppid() != expected_parent:
            return 1
        for signum in blocked_signals:
            signal.signal(signum, _handle_termination)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)

    if _cancel_requested:
        return 128 + int(_termination_signal)

    supervisor_pid = os.getpid()
    try:
        worker = subprocess.Popen(
            argv[2:],
            preexec_fn=lambda: _configure_worker_pdeathsig(supervisor_pid),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"failed to start job worker: {exc}", file=sys.stderr)
        return 127

    worker_exit_code = None
    while worker_exit_code is None:
        if _cancel_requested:
            break
        worker_exit_code = worker.poll()
        if worker_exit_code is not None:
            break
        time.sleep(POLL_INTERVAL_SECONDS)

    _terminate_descendants()
    if worker_exit_code is not None:
        return _exit_code(worker_exit_code)
    if _cancel_requested:
        return 128 + int(_termination_signal)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
