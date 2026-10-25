"""Thread-safe job management for long-running tasks."""

from __future__ import annotations

import atexit
import fcntl
import json
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger

from .store import JobStatus


JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{8}$")
TERMINAL_STATUSES = {
    JobStatus.COMPLETED.value,
    JobStatus.FAILED.value,
    JobStatus.CANCELLED.value,
}
INPUT_PATH_KEYS = {
    "config",
    "input",
    "input_dir",
    "input_file",
    "input_files",
    "model_path",
    "reference_file",
    "sequences_file",
}
OUTPUT_CONTRACTS = {
    "analyze_sequence_similarity.py": {
        "kind": "directory",
        "default": "outputs",
        "patterns": ("*.npy", "*.csv", "*.png"),
    },
    "batch_extract_embeddings.py": {
        "kind": "directory",
        "default": "outputs",
        "patterns": ("*.npy", "batch_manifest.json"),
    },
    "classify_dna_sequences.py": {
        "kind": "directory",
        "default": "outputs",
        "patterns": ("test_results.txt", "model/*", "model/**/*"),
    },
    "extract_dna_embeddings.py": {
        "kind": "file",
        "default": "embeddings.npy",
        "suffixes": (".npy",),
    },
    "predict_dna_sequences.py": {
        "kind": "file",
        "default": "predictions.csv",
        "suffixes": (".csv",),
    },
}
CANCEL_GRACE_SECONDS = 3.0
LOG_TAIL_MAX = 1000
DEFAULT_STORAGE_ROOT = Path("/data1024")
SUPERVISOR_PATH = Path(__file__).with_name("supervisor.py")
RECONCILE_LOCK_NAME = ".reconcile.lock"


class JobManager:
    """Manages asynchronous job execution with isolated state and artifacts."""

    def __init__(self, jobs_dir: Path = None):
        configured_jobs_dir = (
            jobs_dir
            if jobs_dir is not None
            else os.environ.get("DNABERT2_JOBS_DIR") or None
        )
        explicit_jobs_dir = configured_jobs_dir is not None
        self.jobs_dir = (
            Path(configured_jobs_dir).expanduser().resolve()
            if configured_jobs_dir
            else Path(__file__).parent.parent.parent / "jobs"
        )
        self.allowed_output_root = (
            self.jobs_dir.parent
            if explicit_jobs_dir
            else DEFAULT_STORAGE_ROOT.resolve()
        )
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._active_jobs: set[str] = set()
        self._cancel_requested: set[str] = set()
        self._running_jobs: Dict[str, subprocess.Popen] = {}
        self._threads: Dict[str, threading.Thread] = {}
        self.owner_id = uuid.uuid4().hex
        self.owner_pid = os.getpid()
        self.owner_start_time_ticks = self._process_start_time_ticks(self.owner_pid)
        atexit.register(self.shutdown)
        self._reconcile_stale_jobs()

    def submit_job(
        self,
        script_path: str,
        args: Dict[str, Any],
        job_name: str = None,
    ) -> Dict[str, Any]:
        """Submit a normalized job for background execution."""
        resolved_script = Path(script_path).expanduser().resolve()
        with self._lock:
            job_id = self._new_job_id()
            job_dir = self.jobs_dir / job_id
            job_dir.mkdir(parents=True, exist_ok=False)
            normalized_args, output_root, contract = self._normalize_args(
                resolved_script,
                args,
                job_dir,
            )
            job_token = uuid.uuid4().hex
            metadata = {
                "job_id": job_id,
                "job_name": job_name or f"job_{job_id}",
                "owner_id": self.owner_id,
                "owner_pid": self.owner_pid,
                "owner_start_time_ticks": self.owner_start_time_ticks,
                "job_token": job_token,
                "script": str(resolved_script),
                "project_root": str(self._project_root(resolved_script)),
                "args": normalized_args,
                "output_root": str(output_root),
                "output_contract": contract,
                "artifact_baseline": self._snapshot_existing_artifacts(
                    job_dir,
                    output_root,
                    contract,
                ),
                "status": JobStatus.PENDING.value,
                "submitted_at": datetime.now().isoformat(),
                "started_at": None,
                "completed_at": None,
                "error": None,
                "exit_code": None,
                "output_files": {},
            }
            self._active_jobs.add(job_id)
            self._save_metadata(job_id, metadata)
            self._fsync_jobs_directory()

        self._start_job(
            job_id,
            str(resolved_script),
            normalized_args,
            job_dir,
        )
        return {
            "status": "submitted",
            "job_id": job_id,
            "message": f"Job submitted. Use get_job_status('{job_id}') to check progress.",
        }

    def _new_job_id(self) -> str:
        while True:
            job_id = uuid.uuid4().hex[:8]
            if not (self.jobs_dir / job_id).exists():
                return job_id

    def _project_root(self, script_path: Path) -> Path:
        parent = script_path.parent
        if parent.name == "scripts":
            return parent.parent
        return parent

    def _normalize_path(self, project_root: Path, value: str) -> str:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = project_root / path
        return str(path.resolve())

    def _normalize_output_path(self, project_root: Path, value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = project_root / path
        path = Path(os.path.abspath(path))
        if not path.is_relative_to(self.allowed_output_root):
            raise ValueError(
                f"output path is outside {self.allowed_output_root}: {path}"
            )
        if path.is_symlink():
            raise ValueError(f"output path must not be a symlink: {path}")
        resolved_parent = path.parent.resolve()
        if not resolved_parent.is_relative_to(self.allowed_output_root):
            raise ValueError(
                f"output parent resolves outside {self.allowed_output_root}: {path}"
            )
        return path

    def _validate_final_output_path(self, path: Path) -> Path:
        path = Path(os.path.abspath(path))
        if not path.is_relative_to(self.allowed_output_root):
            raise ValueError(
                f"output path is outside {self.allowed_output_root}: {path}"
            )
        if path.is_symlink():
            raise ValueError(f"output path must not be a symlink: {path}")
        resolved_parent = path.parent.resolve()
        if not resolved_parent.is_relative_to(self.allowed_output_root):
            raise ValueError(
                f"output parent resolves outside {self.allowed_output_root}: {path}"
            )
        return path

    def _normalize_args(
        self,
        script_path: Path,
        args: Dict[str, Any],
        job_dir: Path,
    ) -> tuple[Dict[str, Any], Path, Optional[Dict[str, Any]]]:
        normalized = dict(args)
        output_aliases = [
            key for key in ("output", "output_file", "output_dir") if key in normalized
        ]
        if len(output_aliases) > 1:
            raise ValueError("output was supplied more than once")
        if "output_file" in normalized:
            normalized["output"] = normalized.pop("output_file")
        if "output_dir" in normalized:
            normalized["output"] = normalized.pop("output_dir")

        project_root = self._project_root(script_path)
        for key in INPUT_PATH_KEYS:
            value = normalized.get(key)
            if isinstance(value, str) and value:
                normalized[key] = self._normalize_path(project_root, value)
            elif isinstance(value, list):
                normalized[key] = [
                    self._normalize_path(project_root, item)
                    if isinstance(item, str)
                    else item
                    for item in value
                ]

        contract = OUTPUT_CONTRACTS.get(script_path.name)
        raw_output = normalized.get("output")
        if contract and contract["kind"] == "file":
            if raw_output:
                output_path = self._normalize_output_path(
                    project_root,
                    str(raw_output),
                )
                if output_path.suffix.lower() not in contract["suffixes"]:
                    output_path = output_path / contract["default"]
            else:
                output_path = job_dir / "outputs" / contract["default"]
            output_path = self._validate_final_output_path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            if raw_output:
                output_path = self._normalize_output_path(
                    project_root,
                    str(raw_output),
                )
            elif contract:
                output_path = job_dir / contract["default"]
            else:
                output_path = job_dir
            output_path = self._validate_final_output_path(output_path)
            output_path.mkdir(parents=True, exist_ok=True)

        normalized["output"] = str(output_path.resolve())
        return normalized, output_path.resolve(), contract

    def _build_command(self, script_path: str, args: Dict[str, Any]) -> list[str]:
        command = [sys.executable, script_path]
        for key, value in args.items():
            if value is None:
                continue
            if isinstance(value, bool):
                command.append(f"--{key}" if value else f"--no-{key}")
            elif isinstance(value, list):
                command.extend([f"--{key}", *[str(item) for item in value]])
            else:
                command.extend([f"--{key}", str(value)])
        return command

    def _start_job(
        self,
        job_id: str,
        script_path: str,
        args: Dict[str, Any],
        job_dir: Path,
    ) -> None:
        def run_job():
            process = None
            try:
                with self._lock:
                    metadata = self._load_metadata_unlocked(job_id)
                    if (
                        job_id in self._cancel_requested
                        or metadata.get("status") == JobStatus.CANCELLED.value
                    ):
                        self._finish_job(job_id, JobStatus.CANCELLED)
                        return
                    metadata["status"] = JobStatus.RUNNING.value
                    metadata["started_at"] = datetime.now().isoformat()
                    self._save_metadata(job_id, metadata)

                worker_command = self._build_command(script_path, args)
                command = [
                    sys.executable,
                    str(SUPERVISOR_PATH),
                    "--",
                    *worker_command,
                ]
                directory_fd = self._open_job_dir_fd(job_id)
                log_fd = -1
                try:
                    log_fd = os.open(
                        "job.log",
                        os.O_WRONLY
                        | os.O_CREAT
                        | os.O_TRUNC
                        | getattr(os, "O_NONBLOCK", 0)
                        | getattr(os, "O_NOFOLLOW", 0),
                        0o600,
                        dir_fd=directory_fd,
                    )
                    with os.fdopen(log_fd, "w", encoding="utf-8") as log:
                        log_fd = -1
                        with self._lock:
                            metadata = self._load_metadata_unlocked(job_id)
                            if (
                                job_id in self._cancel_requested
                                or metadata.get("status")
                                == JobStatus.CANCELLED.value
                            ):
                                self._finish_job(job_id, JobStatus.CANCELLED)
                                return
                            process_env = os.environ.copy()
                            process_env["DNABERT2_SUPERVISOR_PARENT_PID"] = str(
                                os.getpid()
                            )
                            process_env["DNABERT2_JOB_ID"] = job_id
                            process_env["DNABERT2_JOB_TOKEN"] = metadata["job_token"]
                            process = subprocess.Popen(
                                command,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,
                                cwd=str(self._project_root(Path(script_path))),
                                env=process_env,
                                start_new_session=True,
                            )
                            self._running_jobs[job_id] = process
                            metadata = self._load_metadata_unlocked(job_id)
                            metadata["pid"] = process.pid
                            metadata["pid_start_time_ticks"] = (
                                self._process_start_time_ticks(process.pid)
                            )
                            metadata["process_role"] = "supervisor"
                            self._save_metadata(job_id, metadata)
                finally:
                    if log_fd >= 0:
                        os.close(log_fd)
                    os.close(directory_fd)

                return_code = process.wait()
                with self._lock:
                    metadata = self._load_metadata_unlocked(job_id)
                    cancelled = (
                        job_id in self._cancel_requested
                        or metadata.get("status") == JobStatus.CANCELLED.value
                    )

                if cancelled:
                    self._finish_job(
                        job_id,
                        JobStatus.CANCELLED,
                        exit_code=return_code,
                    )
                elif return_code != 0:
                    self._terminate_job_processes(job_id, metadata, process)
                    output_files = self._collect_artifacts(job_id, metadata)
                    self._finish_job(
                        job_id,
                        JobStatus.FAILED,
                        error=f"Process exited with code {return_code}",
                        exit_code=return_code,
                        output_files=output_files,
                    )
                else:
                    output_files = self._collect_artifacts(job_id, metadata)
                    if metadata.get("output_contract") and not output_files:
                        self._finish_job(
                            job_id,
                            JobStatus.FAILED,
                            error="Process completed without producing artifacts",
                            exit_code=return_code,
                            output_files={},
                        )
                    else:
                        self._finish_job(
                            job_id,
                            JobStatus.COMPLETED,
                            exit_code=return_code,
                            output_files=output_files,
                        )
            except Exception as exc:
                if process is not None:
                    self._terminate_process_group(process)
                with self._lock:
                    cancelled = job_id in self._cancel_requested
                self._finish_job(
                    job_id,
                    JobStatus.CANCELLED if cancelled else JobStatus.FAILED,
                    error=None if cancelled else str(exc),
                )
                if not cancelled:
                    logger.error(f"Job {job_id} failed: {exc}")
            finally:
                if process is not None:
                    self._running_jobs.pop(job_id, None)
                self._threads.pop(job_id, None)

        thread = threading.Thread(target=run_job, daemon=True)
        self._threads[job_id] = thread
        thread.start()

    def _finish_job(
        self,
        job_id: str,
        status: JobStatus,
        *,
        error: Optional[str] = None,
        exit_code: Optional[int] = None,
        output_files: Optional[Dict[str, str]] = None,
    ) -> None:
        with self._lock:
            metadata = self._load_metadata_unlocked(job_id)
            if metadata.get("status") == JobStatus.CANCELLED.value:
                status = JobStatus.CANCELLED
            elif job_id in self._cancel_requested:
                status = JobStatus.CANCELLED
            metadata["status"] = status.value
            metadata["completed_at"] = datetime.now().isoformat()
            metadata["error"] = error
            metadata["exit_code"] = exit_code
            if output_files is not None:
                metadata["output_files"] = output_files
            self._save_metadata(job_id, metadata)
            self._active_jobs.discard(job_id)
            self._cancel_requested.discard(job_id)
            self._running_jobs.pop(job_id, None)

    def _snapshot_existing_artifacts(
        self,
        job_dir: Path,
        output_root: Path,
        contract: Optional[Dict[str, Any]],
    ) -> Dict[str, Dict[str, int]]:
        paths: set[Path] = set()
        if contract and contract["kind"] == "file":
            if output_root.is_file() and not output_root.is_symlink():
                paths.add(output_root)
        elif contract and output_root.is_dir() and not output_root.is_symlink():
            for pattern in contract.get("patterns", ()):
                paths.update(
                    path for path in output_root.glob(pattern) if path.is_file()
                )
        elif not contract:
            paths.update(
                path
                for path in job_dir.rglob("*")
                if path.is_file()
                and path.name not in {"metadata.json", "job.log"}
                and not path.is_symlink()
            )
        snapshot = {}
        for path in paths:
            stat = path.stat()
            snapshot[str(path.resolve())] = {
                "mtime_ns": stat.st_mtime_ns,
                "size": stat.st_size,
            }
        return snapshot

    def _artifact_candidates(
        self,
        job_dir: Path,
        output_root: Path,
        contract: Optional[Dict[str, Any]],
    ) -> list[Path]:
        candidates: set[Path] = set()
        if contract and contract["kind"] == "file":
            if output_root.is_file():
                candidates.add(output_root)
        elif contract:
            for root in {output_root, job_dir}:
                if not root.is_dir():
                    continue
                for pattern in contract.get("patterns", ()):
                    candidates.update(
                        path for path in root.glob(pattern) if path.is_file()
                    )
        else:
            candidates.update(
                path for path in job_dir.rglob("*") if path.is_file()
            )
        return sorted(candidates)

    def _collect_artifacts(self, job_id: str, metadata: Dict[str, Any]) -> Dict[str, str]:
        job_dir = self._job_dir(job_id)
        output_root = Path(metadata["output_root"]).resolve()
        contract = metadata.get("output_contract")
        baseline = metadata.get("artifact_baseline", {})
        output_root_resolved = output_root if output_root.is_dir() else output_root.parent

        artifacts = {}
        for path in self._artifact_candidates(job_dir, output_root, contract):
            if (
                path.is_symlink()
                or path.name in {"metadata.json", "job.log"}
                or path.name.startswith(".")
            ):
                continue
            resolved = path.resolve(strict=True)
            if contract and contract["kind"] == "file":
                if resolved != output_root:
                    continue
            elif not (
                resolved.is_relative_to(output_root_resolved)
                or resolved.is_relative_to(job_dir)
            ):
                continue
            stat = resolved.stat()
            if stat.st_size <= 0:
                continue
            previous = baseline.get(str(resolved))
            if previous and (
                previous.get("mtime_ns") == stat.st_mtime_ns
                and previous.get("size") == stat.st_size
            ):
                continue

            if contract and contract["kind"] == "file":
                key = resolved.stem
            else:
                try:
                    key = str(resolved.relative_to(output_root_resolved))
                except ValueError:
                    key = resolved.name
            while key in artifacts:
                key = f"{resolved.parent.name}/{key}"
            artifacts[key] = str(resolved)
        return artifacts

    def _job_dir(self, job_id: str) -> Path:
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            raise ValueError("invalid job_id")
        candidate = self.jobs_dir / job_id
        if candidate.is_symlink():
            raise ValueError("invalid job_id")
        job_dir = candidate.resolve()
        if job_dir.parent != self.jobs_dir:
            raise ValueError("invalid job_id")
        return job_dir

    def _open_job_dir_fd(self, job_id: str) -> int:
        """Open a validated job directory without following a replacement symlink."""
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            raise ValueError("invalid job_id")
        try:
            directory_fd = os.open(
                self.jobs_dir / job_id,
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NOFOLLOW", 0),
            )
        except FileNotFoundError as exc:
            raise ValueError(f"Job {job_id} not found") from exc
        except OSError as exc:
            raise ValueError("invalid job directory") from exc
        try:
            if not stat.S_ISDIR(os.fstat(directory_fd).st_mode):
                raise ValueError("invalid job directory")
        except Exception:
            os.close(directory_fd)
            raise
        return directory_fd

    @staticmethod
    def _read_process_stat(pid: int) -> Optional[Dict[str, Any]]:
        try:
            stat_line = Path(f"/proc/{pid}/stat").read_text()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            return None
        closing_parenthesis = stat_line.rfind(")")
        if closing_parenthesis < 0:
            return None
        fields = stat_line[closing_parenthesis + 2 :].split()
        if len(fields) < 20:
            return None
        try:
            return {
                "state": fields[0],
                "ppid": int(fields[1]),
                "pgrp": int(fields[2]),
                "session": int(fields[3]),
                "start_time_ticks": int(fields[19]),
            }
        except ValueError:
            return None

    @classmethod
    def _process_start_time_ticks(cls, pid: int) -> Optional[int]:
        process_stat = cls._read_process_stat(pid)
        return process_stat["start_time_ticks"] if process_stat else None

    @staticmethod
    def _process_environment(pid: int) -> Dict[str, str]:
        try:
            entries = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            return {}
        environment = {}
        for entry in entries:
            key, separator, value = entry.partition(b"=")
            if separator:
                environment[key.decode(errors="replace")] = value.decode(
                    errors="replace"
                )
        return environment

    @staticmethod
    def _process_command(pid: int) -> list[str]:
        try:
            entries = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            return []
        return [
            entry.decode(errors="replace")
            for entry in entries
            if entry
        ]

    def _verified_job_process_is_alive(self, metadata: Dict[str, Any]) -> bool:
        pid = metadata.get("pid")
        expected_start = metadata.get("pid_start_time_ticks")
        job_id = metadata.get("job_id")
        if (
            not isinstance(pid, int)
            or pid <= 1
            or not isinstance(expected_start, int)
            or expected_start <= 0
            or metadata.get("process_role") != "supervisor"
            or not isinstance(job_id, str)
        ):
            return False
        process_stat = self._read_process_stat(pid)
        if not (
            process_stat
            and process_stat["state"] not in {"Z", "X"}
            and process_stat["start_time_ticks"] == expected_start
        ):
            return False
        environment = self._process_environment(pid)
        if environment.get("DNABERT2_JOB_ID") != job_id:
            return False
        supervisor_path = str(SUPERVISOR_PATH.resolve())
        return any(
            os.path.realpath(argument) == supervisor_path
            for argument in self._process_command(pid)
        )

    def _terminate_verified_job_process(self, metadata: Dict[str, Any]) -> bool:
        if not self._verified_job_process_is_alive(metadata):
            return False
        pid = metadata["pid"]
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return False
        deadline = time.monotonic() + CANCEL_GRACE_SECONDS
        while time.monotonic() < deadline:
            if not self._verified_job_process_is_alive(metadata):
                return True
            time.sleep(0.05)
        if self._verified_job_process_is_alive(metadata):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        return True

    def _owner_is_alive(self, metadata: Dict[str, Any]) -> bool:
        owner_pid = metadata.get("owner_pid")
        owner_start = metadata.get("owner_start_time_ticks")
        if (
            not isinstance(owner_pid, int)
            or owner_pid <= 0
            or not isinstance(owner_start, int)
            or owner_start <= 0
        ):
            return False
        process_stat = self._read_process_stat(owner_pid)
        return bool(
            process_stat
            and process_stat["state"] not in {"Z", "X"}
            and process_stat["start_time_ticks"] == owner_start
        )

    @contextmanager
    def _reconciliation_lock(self, job_id: str):
        directory_fd = self._open_job_dir_fd(job_id)
        lock_fd = -1
        try:
            lock_fd = os.open(
                RECONCILE_LOCK_NAME,
                os.O_RDWR
                | os.O_CREAT
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
                dir_fd=directory_fd,
            )
            if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
                raise ValueError("invalid reconciliation lock file")
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            yield
        finally:
            if lock_fd >= 0:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)
            os.close(directory_fd)

    def _marker_processes(self, job_id: str, job_token: str) -> set[int]:
        processes = set()
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == os.getpid():
                continue
            environment = self._process_environment(pid)
            if (
                environment.get("DNABERT2_JOB_ID") == job_id
                and environment.get("DNABERT2_JOB_TOKEN") == job_token
            ):
                processes.add(pid)
        return processes

    def _terminate_marked_job_processes(
        self,
        job_id: str,
        job_token: Optional[str],
    ) -> None:
        if not isinstance(job_token, str) or not job_token:
            return
        processes = self._marker_processes(job_id, job_token)
        if not processes:
            return
        for pid in processes:
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        deadline = time.monotonic() + CANCEL_GRACE_SECONDS
        while time.monotonic() < deadline:
            processes = self._marker_processes(job_id, job_token)
            if not processes:
                return
            time.sleep(0.05)
        for pid in processes:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def _terminate_job_processes(
        self,
        job_id: str,
        metadata: Dict[str, Any],
        process: Optional[subprocess.Popen] = None,
    ) -> None:
        if process is not None:
            self._terminate_process_group(process)
        self._terminate_marked_job_processes(job_id, metadata.get("job_token"))

    def _reconcile_job_if_stale(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            try:
                with self._reconciliation_lock(job_id):
                    metadata = self._load_metadata_unlocked(job_id)
                    if not metadata or metadata.get("status") not in {
                        JobStatus.PENDING.value,
                        JobStatus.RUNNING.value,
                    }:
                        return metadata
                    if self._owner_is_alive(metadata):
                        return metadata

                    previous_status = metadata["status"]
                    terminated = self._terminate_verified_job_process(metadata)
                    self._terminate_marked_job_processes(
                        job_id,
                        metadata.get("job_token"),
                    )
                    metadata["status"] = JobStatus.FAILED.value
                    metadata["completed_at"] = datetime.now().isoformat()
                    metadata["error"] = (
                        f"Recovered stale {previous_status} job after owner loss "
                        "or manager restart"
                        + (
                            "; terminated verified orphan process"
                            if terminated
                            else "; no verified live orphan process"
                        )
                    )
                    try:
                        self._save_metadata(job_id, metadata)
                    except (ValueError, OSError) as exc:
                        logger.error(
                            f"Could not reconcile stale job {job_id}: {exc}"
                        )
                    return metadata
            except (ValueError, OSError, json.JSONDecodeError):
                return None

    def _reconcile_stale_jobs(self) -> None:
        for candidate in self.jobs_dir.iterdir():
            if (
                candidate.is_symlink()
                or not candidate.is_dir()
                or not JOB_ID_PATTERN.fullmatch(candidate.name)
            ):
                continue
            self._reconcile_job_if_stale(candidate.name)

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get status of a submitted job."""
        try:
            self._job_dir(job_id)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
        metadata = self._reconcile_job_if_stale(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}
        result = {
            "job_id": job_id,
            "job_name": metadata.get("job_name"),
            "status": metadata["status"],
            "submitted_at": metadata.get("submitted_at"),
            "started_at": metadata.get("started_at"),
            "completed_at": metadata.get("completed_at"),
            "exit_code": metadata.get("exit_code"),
            "pid": metadata.get("pid"),
        }
        if metadata.get("error"):
            result["error"] = metadata["error"]
        if metadata.get("output_files"):
            result["output_files"] = metadata["output_files"]
        return result

    def get_job_result(self, job_id: str) -> Dict[str, Any]:
        """Get results of a completed job."""
        try:
            self._job_dir(job_id)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
        metadata = self._reconcile_job_if_stale(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}
        if metadata["status"] != JobStatus.COMPLETED.value:
            return {
                "status": "error",
                "error": f"Job not completed. Current status: {metadata['status']}",
            }
        return {
            "status": "success",
            "job_id": job_id,
            "output_files": metadata.get("output_files", {}),
            "metadata": metadata,
        }

    def get_job_log(self, job_id: str, tail: int = 50) -> Dict[str, Any]:
        """Get log output from a job."""
        if (
            not isinstance(tail, int)
            or isinstance(tail, bool)
            or tail < 0
            or tail > LOG_TAIL_MAX
        ):
            return {
                "status": "error",
                "error": f"tail must be an integer between 0 and {LOG_TAIL_MAX}",
            }
        try:
            directory_fd = self._open_job_dir_fd(job_id)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
        self._reconcile_job_if_stale(job_id)
        try:
            file_descriptor = os.open(
                "job.log",
                os.O_RDONLY
                | getattr(os, "O_NONBLOCK", 0)
                | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=directory_fd,
            )
        except OSError:
            os.close(directory_fd)
            return {"status": "error", "error": f"Log not found for job {job_id}"}

        try:
            file_stat = os.fstat(file_descriptor)
            if not stat.S_ISREG(file_stat.st_mode):
                return {
                    "status": "error",
                    "error": f"Log is not a regular file for job {job_id}",
                }
            if file_stat.st_size == 0:
                return {"status": "error", "error": f"Log is empty for job {job_id}"}

            total_lines = 0
            log_lines = deque(maxlen=tail) if tail else []
            with os.fdopen(
                file_descriptor,
                "r",
                encoding="utf-8",
                errors="replace",
            ) as log_handle:
                file_descriptor = -1
                for line in log_handle:
                    total_lines += 1
                    log_lines.append(line)
        except OSError:
            return {"status": "error", "error": f"Could not read log for job {job_id}"}
        finally:
            if file_descriptor >= 0:
                os.close(file_descriptor)
            os.close(directory_fd)

        return {
            "status": "success",
            "job_id": job_id,
            "log_lines": list(log_lines),
            "total_lines": total_lines,
        }

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """Cancel a pending or running job and preserve a cancelled final state."""
        try:
            self._job_dir(job_id)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}

        with self._lock:
            metadata = self._reconcile_job_if_stale(job_id)
            if not metadata:
                return {"status": "error", "error": f"Job {job_id} not found"}
            current = metadata.get("status")
            if current == JobStatus.CANCELLED.value:
                return {"status": "success", "message": f"Job {job_id} already cancelled"}
            if current in TERMINAL_STATUSES:
                return {
                    "status": "error",
                    "error": f"Job {job_id} is already {current}",
                }
            process = self._running_jobs.get(job_id)
            if process is None:
                if (
                    current in {
                        JobStatus.PENDING.value,
                        JobStatus.RUNNING.value,
                    }
                    and job_id in self._active_jobs
                ):
                    self._cancel_requested.add(job_id)
                    self._finish_job(job_id, JobStatus.CANCELLED)
                    return {
                        "status": "success",
                        "message": f"Pending job {job_id} cancelled",
                    }
                return {
                    "status": "error",
                    "error": f"Job {job_id} has no live process handle",
                }
            self._cancel_requested.add(job_id)

        self._terminate_process_group(process)
        with self._lock:
            self._finish_job(job_id, JobStatus.CANCELLED)
        return {"status": "success", "message": f"Job {job_id} cancelled"}

    def _terminate_process_group(self, process: subprocess.Popen) -> None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError as exc:
            logger.warning(f"Could not terminate job process group {process.pid}: {exc}")
        try:
            process.wait(timeout=CANCEL_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        if self._process_group_exists(process.pid):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            except OSError as exc:
                logger.warning(f"Could not kill job process group {process.pid}: {exc}")
        try:
            process.wait(timeout=CANCEL_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            logger.error(f"Job process group {process.pid} did not exit after SIGKILL")
            return
        deadline = time.monotonic() + CANCEL_GRACE_SECONDS
        while (
            self._process_group_exists(process.pid)
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)

    @staticmethod
    def _process_group_exists(process_group_id: int) -> bool:
        try:
            os.killpg(process_group_id, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def shutdown(self) -> None:
        """Terminate active process groups and join worker threads."""
        with self._lock:
            active_jobs = list(self._active_jobs)
            threads = list(self._threads.values())
        for job_id in active_jobs:
            self.cancel_job(job_id)
        for thread in threads:
            if getattr(thread, "is_alive", lambda: False)():
                thread.join(timeout=CANCEL_GRACE_SECONDS * 2)

    def list_jobs(self, status: Optional[str] = None) -> Dict[str, Any]:
        """List all jobs, optionally filtered by status."""
        jobs = []
        for job_dir in self.jobs_dir.iterdir():
            if not job_dir.is_dir() or not JOB_ID_PATTERN.fullmatch(job_dir.name):
                continue
            metadata = self._reconcile_job_if_stale(job_dir.name)
            if metadata and (status is None or metadata["status"] == status):
                jobs.append(
                    {
                        "job_id": metadata["job_id"],
                        "job_name": metadata.get("job_name"),
                        "status": metadata["status"],
                        "submitted_at": metadata.get("submitted_at"),
                        "script": Path(metadata.get("script", "")).name,
                    }
                )
        jobs.sort(key=lambda item: item.get("submitted_at", ""), reverse=True)
        return {"status": "success", "jobs": jobs, "total": len(jobs)}

    def _save_metadata(self, job_id: str, metadata: Dict):
        """Atomically save job metadata to disk."""
        (self.jobs_dir / job_id).mkdir(exist_ok=True)
        directory_fd = self._open_job_dir_fd(job_id)
        temp_name = f".metadata.json.{uuid.uuid4().hex}.tmp"
        temp_fd = -1
        try:
            temp_fd = os.open(
                temp_name,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
                dir_fd=directory_fd,
            )
            with os.fdopen(temp_fd, "w", encoding="utf-8") as handle:
                temp_fd = -1
                json.dump(metadata, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(
                temp_name,
                "metadata.json",
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
            )
            os.fsync(directory_fd)
        finally:
            if temp_fd >= 0:
                os.close(temp_fd)
            try:
                os.unlink(temp_name, dir_fd=directory_fd)
            except FileNotFoundError:
                pass
            os.close(directory_fd)

    def _fsync_jobs_directory(self) -> None:
        directory_fd = os.open(
            self.jobs_dir,
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0),
        )
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def _load_metadata(self, job_id: str) -> Optional[Dict]:
        try:
            return self._load_metadata_unlocked(job_id)
        except (ValueError, OSError):
            return None

    def _load_metadata_unlocked(self, job_id: str) -> Optional[Dict]:
        directory_fd = self._open_job_dir_fd(job_id)
        metadata_fd = -1
        try:
            try:
                metadata_fd = os.open(
                    "metadata.json",
                    os.O_RDONLY
                    | getattr(os, "O_NONBLOCK", 0)
                    | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=directory_fd,
                )
            except FileNotFoundError:
                return None
            except OSError as exc:
                raise ValueError("invalid metadata file") from exc
            if not stat.S_ISREG(os.fstat(metadata_fd).st_mode):
                raise ValueError("invalid metadata file")
            with os.fdopen(metadata_fd, "r", encoding="utf-8") as handle:
                metadata_fd = -1
                return json.load(handle)
        finally:
            if metadata_fd >= 0:
                os.close(metadata_fd)
            os.close(directory_fd)


job_manager = JobManager()
