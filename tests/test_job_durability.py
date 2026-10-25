"""Durability and lifecycle regressions for cycle-2 job hardening."""

from __future__ import annotations

import json
import os
import signal
import shutil
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path


def wait_until(predicate, timeout=10, message="condition was not met"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.05)
    raise AssertionError(message)


def process_is_alive(pid):
    status_file = Path(f"/proc/{pid}/status")
    try:
        status = status_file.read_text()
    except FileNotFoundError:
        return False
    for line in status.splitlines():
        if line.startswith("State:"):
            return not line.endswith("\tZ")
    return True


def force_kill(pid):
    if not process_is_alive(pid):
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def test_metadata_rename_fsyncs_job_directory(monkeypatch, tmp_path):
    import src.jobs.manager as manager_module
    from src.jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    job_id = "deadbeef"
    (manager.jobs_dir / job_id).mkdir()
    directory_syncs = []
    real_fsync = manager_module.os.fsync

    def track_fsync(file_descriptor):
        if stat.S_ISDIR(os.fstat(file_descriptor).st_mode):
            directory_syncs.append(file_descriptor)
        return real_fsync(file_descriptor)

    monkeypatch.setattr(manager_module.os, "fsync", track_fsync)

    manager._save_metadata(job_id, {"job_id": job_id, "status": "pending"})

    assert directory_syncs


def test_submit_fsyncs_parent_jobs_directory(monkeypatch, tmp_path):
    import src.jobs.manager as manager_module
    from src.jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    jobs_dir_stat = manager.jobs_dir.stat()
    synced_directories = set()
    real_fsync = manager_module.os.fsync

    def track_fsync(file_descriptor):
        file_stat = os.fstat(file_descriptor)
        if stat.S_ISDIR(file_stat.st_mode):
            synced_directories.add((file_stat.st_dev, file_stat.st_ino))
        return real_fsync(file_descriptor)

    monkeypatch.setattr(manager_module.os, "fsync", track_fsync)
    script = tmp_path / "worker.py"
    script.write_text("raise SystemExit(0)\n")

    manager.submit_job(str(script), {}, "parent-fsync")

    assert (jobs_dir_stat.st_dev, jobs_dir_stat.st_ino) in synced_directories


def test_metadata_read_resists_job_directory_symlink_swap(monkeypatch, tmp_path):
    from src.jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    job_id = "deadbeef"
    real_job_dir = manager.jobs_dir / job_id
    real_job_dir.mkdir()
    (real_job_dir / "metadata.json").write_text(
        json.dumps({"job_id": job_id, "status": "running", "job_name": "real"})
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "status": "completed",
                "job_name": "OUTSIDE_SECRET",
            }
        )
    )
    swapped = False

    def racing_job_dir(requested_job_id):
        nonlocal swapped
        assert requested_job_id == job_id
        if not swapped:
            shutil.rmtree(real_job_dir)
            real_job_dir.symlink_to(outside, target_is_directory=True)
            swapped = True
        return real_job_dir

    monkeypatch.setattr(manager, "_job_dir", racing_job_dir)

    result = manager.get_job_status(job_id)

    assert swapped is True
    assert result["status"] == "error"
    assert "OUTSIDE_SECRET" not in json.dumps(result)


def test_special_files_do_not_block_job_inspection(tmp_path):
    jobs_dir = tmp_path / "jobs"
    probe = textwrap.dedent(
        f"""
        import json
        import os
        from pathlib import Path

        from src.jobs.manager import JobManager

        jobs_dir = Path({str(jobs_dir)!r})
        manager = JobManager(jobs_dir=jobs_dir)
        metadata_job = jobs_dir / "deadbeef"
        metadata_job.mkdir()
        os.mkfifo(metadata_job / "metadata.json")

        log_job = jobs_dir / "cafebabe"
        log_job.mkdir()
        (log_job / "metadata.json").write_text(
            json.dumps({{"job_id": "cafebabe", "status": "failed"}})
        )
        os.mkfifo(log_job / "job.log")

        print(json.dumps({{
            "metadata": manager.get_job_status("deadbeef"),
            "log": manager.get_job_log("cafebabe", 1),
        }}))
        """
    ).lstrip()

    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=5,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["metadata"]["status"] == "error"
    assert payload["log"]["status"] == "error"


def test_cancel_kills_descendant_that_creates_new_session(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    child_pid_file = tmp_path / "escaped.pid"
    script = scripts / "worker.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import os
            import signal
            import time
            from pathlib import Path

            child = os.fork()
            if child == 0:
                os.setsid()
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                Path({str(child_pid_file)!r}).write_text(str(os.getpid()))
                while True:
                    time.sleep(1)
            while True:
                time.sleep(1)
            """
        ).lstrip()
    )
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(script),
        args={},
        job_name="escaped-descendant",
    )
    child_pid = None

    try:
        wait_until(child_pid_file.is_file, message="escaped child did not start")
        child_pid = int(child_pid_file.read_text())

        cancelled = manager.cancel_job(submitted["job_id"])

        assert cancelled["status"] == "success", cancelled
        wait_until(
            lambda: not process_is_alive(child_pid),
            timeout=8,
            message=f"escaped child {child_pid} survived cancellation",
        )
    finally:
        if child_pid is not None:
            force_kill(child_pid)
        manager.shutdown()


def test_manager_reconciles_stale_running_job_without_signaling_reused_pid(
    monkeypatch,
    tmp_path,
):
    import src.jobs.manager as manager_module
    from src.jobs.manager import JobManager

    jobs_dir = tmp_path / "jobs"
    job_id = "deadbeef"
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "job_name": "stale",
                "status": "running",
                "pid": os.getpid(),
                "pid_start_time_ticks": 0,
                "submitted_at": "2026-01-01T00:00:00",
                "started_at": "2026-01-01T00:00:01",
            }
        )
    )
    signals_sent = []
    monkeypatch.setattr(
        manager_module.os,
        "kill",
        lambda pid, sig: signals_sent.append(("kill", pid, sig)),
    )
    monkeypatch.setattr(
        manager_module.os,
        "killpg",
        lambda pid, sig: signals_sent.append(("killpg", pid, sig)),
    )

    manager = JobManager(jobs_dir=jobs_dir)
    status = manager.get_job_status(job_id)

    assert status["status"] == "failed"
    assert "stale" in status.get("error", "").lower()
    assert status.get("completed_at")
    assert signals_sent == []


def test_reconciliation_requires_job_owner_marker_before_signaling(
    monkeypatch,
    tmp_path,
):
    import src.jobs.manager as manager_module
    from src.jobs.manager import JobManager

    pid = os.getpid()
    start_time = JobManager._process_start_time_ticks(pid)
    assert start_time
    jobs_dir = tmp_path / "jobs"
    job_id = "deadbeef"
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "job_name": "pid-reuse",
                "status": "running",
                "pid": pid,
                "pid_start_time_ticks": start_time,
                "process_role": "supervisor",
            }
        )
    )
    signals_sent = []
    monkeypatch.delenv("DNABERT2_JOB_ID", raising=False)
    monkeypatch.setattr(
        manager_module.os,
        "kill",
        lambda target, sig: signals_sent.append(("kill", target, sig)),
    )
    monkeypatch.setattr(
        manager_module.os,
        "killpg",
        lambda target, sig: signals_sent.append(("killpg", target, sig)),
    )

    manager = JobManager(jobs_dir=jobs_dir)
    status = manager.get_job_status(job_id)

    assert status["status"] == "failed"
    assert signals_sent == []


def test_reconciliation_terminates_verified_supervisor(tmp_path):
    from src.jobs.manager import SUPERVISOR_PATH, JobManager

    jobs_dir = tmp_path / "jobs"
    job_id = "deadbeef"
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True)
    environment = os.environ.copy()
    environment.update(
        {
            "DNABERT2_JOB_ID": job_id,
            "DNABERT2_SUPERVISOR_PARENT_PID": str(os.getpid()),
        }
    )
    supervisor = subprocess.Popen(
        [
            sys.executable,
            str(SUPERVISOR_PATH),
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(120)",
        ],
        env=environment,
        start_new_session=True,
    )
    try:
        start_time = JobManager._process_start_time_ticks(supervisor.pid)
        assert start_time
        (job_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "job_id": job_id,
                    "job_name": "verified-orphan",
                    "status": "running",
                    "pid": supervisor.pid,
                    "pid_start_time_ticks": start_time,
                    "process_role": "supervisor",
                }
            )
        )

        manager = JobManager(jobs_dir=jobs_dir)
        status = manager.get_job_status(job_id)
        supervisor.wait(timeout=8)

        assert status["status"] == "failed"
        assert "terminated verified orphan process" in status["error"]
        assert supervisor.poll() is not None
    finally:
        if supervisor.poll() is None:
            force_kill(supervisor.pid)


def test_supervisor_sigkill_terminates_worker(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    worker_pid_file = tmp_path / "worker.pid"
    worker = scripts / "worker.py"
    worker.write_text(
        textwrap.dedent(
            f"""
            import os
            import time
            from pathlib import Path

            Path({str(worker_pid_file)!r}).write_text(str(os.getpid()))
            while True:
                time.sleep(1)
            """
        ).lstrip()
    )
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(str(worker), {}, "supervisor-sigkill")
    supervisor_pid = None
    worker_pid = None

    try:
        wait_until(worker_pid_file.is_file, message="worker did not start")
        worker_pid = int(worker_pid_file.read_text())
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = manager.get_job_status(submitted["job_id"])
            supervisor_pid = status.get("pid")
            if status.get("status") == "running" and supervisor_pid:
                break
            time.sleep(0.05)
        assert supervisor_pid

        os.kill(supervisor_pid, signal.SIGKILL)

        wait_until(
            lambda: not process_is_alive(worker_pid),
            timeout=8,
            message=f"worker {worker_pid} survived supervisor SIGKILL",
        )
    finally:
        if supervisor_pid:
            force_kill(supervisor_pid)
        if worker_pid:
            force_kill(worker_pid)
        manager.shutdown()


def test_worker_has_independent_parent_death_signal(tmp_path):
    from src.jobs.manager import SUPERVISOR_PATH

    worker_pid_file = tmp_path / "worker.pid"
    worker_code = textwrap.dedent(
        f"""
        import signal
        import time
        from pathlib import Path

        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        Path({str(worker_pid_file)!r}).write_text(str(__import__('os').getpid()))
        while True:
            time.sleep(1)
        """
    ).lstrip()
    environment = os.environ.copy()
    environment.update(
        {
            "DNABERT2_JOB_ID": "deadbeef",
            "DNABERT2_SUPERVISOR_PARENT_PID": str(os.getpid()),
        }
    )
    supervisor = subprocess.Popen(
        [
            sys.executable,
            str(SUPERVISOR_PATH),
            "--",
            sys.executable,
            "-c",
            worker_code,
        ],
        env=environment,
        start_new_session=True,
    )
    worker_pid = None

    try:
        wait_until(worker_pid_file.is_file, message="worker did not start")
        worker_pid = int(worker_pid_file.read_text())

        os.kill(supervisor.pid, signal.SIGKILL)

        wait_until(
            lambda: not process_is_alive(worker_pid),
            timeout=8,
            message=f"worker {worker_pid} survived direct supervisor SIGKILL",
        )
    finally:
        force_kill(supervisor.pid)
        if worker_pid:
            force_kill(worker_pid)


def test_second_manager_preserves_healthy_owner_job(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    worker_pid_file = tmp_path / "worker.pid"
    worker = scripts / "worker.py"
    worker.write_text(
        textwrap.dedent(
            f"""
            import os
            import time
            from pathlib import Path

            Path({str(worker_pid_file)!r}).write_text(str(os.getpid()))
            while True:
                time.sleep(1)
            """
        ).lstrip()
    )
    jobs_dir = tmp_path / "jobs"
    owner = JobManager(jobs_dir=jobs_dir)
    submitted = owner.submit_job(str(worker), {}, "shared-jobs")
    worker_pid = None

    try:
        wait_until(worker_pid_file.is_file, message="worker did not start")
        worker_pid = int(worker_pid_file.read_text())
        wait_until(
            lambda: owner.get_job_status(submitted["job_id"]).get("status")
            == "running",
            message="owner job did not enter running state",
        )

        observer = JobManager(jobs_dir=jobs_dir)
        owner_status = owner.get_job_status(submitted["job_id"])
        observer_status = observer.get_job_status(submitted["job_id"])

        assert owner_status["status"] == "running", owner_status
        assert observer_status["status"] == "running", observer_status
        assert process_is_alive(worker_pid)
    finally:
        if worker_pid:
            force_kill(worker_pid)
        owner.shutdown()


def test_worker_supervision_stops_job_when_server_parent_is_sigkilled(tmp_path):
    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    worker_pid_file = tmp_path / "worker.pid"
    worker = scripts / "worker.py"
    worker.write_text(
        textwrap.dedent(
            f"""
            import os
            import time
            from pathlib import Path

            Path({str(worker_pid_file)!r}).write_text(str(os.getpid()))
            while True:
                time.sleep(1)
            """
        ).lstrip()
    )
    jobs_dir = tmp_path / "jobs"
    job_id_file = tmp_path / "job-id.txt"
    driver = tmp_path / "driver.py"
    repo_root = Path(__file__).resolve().parents[1]
    driver.write_text(
        textwrap.dedent(
            f"""
            import sys
            import time
            from pathlib import Path

            sys.path.insert(0, {str(repo_root)!r})
            from src.jobs.manager import JobManager

            manager = JobManager(jobs_dir=Path({str(jobs_dir)!r}))
            submitted = manager.submit_job(
                script_path={str(worker)!r},
                args={{}},
                job_name="crash-parent",
            )
            Path({str(job_id_file)!r}).write_text(submitted["job_id"])
            while True:
                time.sleep(1)
            """
        ).lstrip()
    )
    driver_process = subprocess.Popen(
        [sys.executable, str(driver)],
        cwd=repo_root,
    )
    worker_pid = None
    supervisor_pid = None

    try:
        wait_until(job_id_file.is_file, message="driver did not submit a job")
        wait_until(worker_pid_file.is_file, message="worker did not start")
        worker_pid = int(worker_pid_file.read_text())
        job_id = job_id_file.read_text()
        metadata_file = jobs_dir / job_id / "metadata.json"
        wait_until(metadata_file.is_file, message="job metadata was not written")
        metadata = json.loads(metadata_file.read_text())
        supervisor_pid = metadata.get("pid")
        assert supervisor_pid

        os.kill(driver_process.pid, signal.SIGKILL)
        driver_process.wait(timeout=5)

        wait_until(
            lambda: not process_is_alive(supervisor_pid),
            timeout=8,
            message=f"job supervisor {supervisor_pid} survived server SIGKILL",
        )
        wait_until(
            lambda: not process_is_alive(worker_pid),
            timeout=8,
            message=f"worker {worker_pid} survived server SIGKILL",
        )
    finally:
        if driver_process.poll() is None:
            driver_process.kill()
            driver_process.wait(timeout=5)
        if supervisor_pid:
            force_kill(supervisor_pid)
        if worker_pid:
            force_kill(worker_pid)


def test_observer_reconciles_job_after_owner_process_dies(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    worker_pid_file = tmp_path / "worker.pid"
    worker = scripts / "worker.py"
    worker.write_text(
        textwrap.dedent(
            f"""
            import os
            import time
            from pathlib import Path

            Path({str(worker_pid_file)!r}).write_text(str(os.getpid()))
            while True:
                time.sleep(1)
            """
        ).lstrip()
    )
    jobs_dir = tmp_path / "jobs"
    job_id_file = tmp_path / "job-id.txt"
    driver = tmp_path / "driver.py"
    repo_root = Path(__file__).resolve().parents[1]
    driver.write_text(
        textwrap.dedent(
            f"""
            import sys
            import time
            from pathlib import Path

            sys.path.insert(0, {str(repo_root)!r})
            from src.jobs.manager import JobManager

            manager = JobManager(jobs_dir=Path({str(jobs_dir)!r}))
            submitted = manager.submit_job(
                script_path={str(worker)!r},
                args={{}},
                job_name="owner-death-observer",
            )
            Path({str(job_id_file)!r}).write_text(submitted["job_id"])
            while True:
                time.sleep(1)
            """
        ).lstrip()
    )
    owner_process = subprocess.Popen([sys.executable, str(driver)], cwd=repo_root)
    worker_pid = None
    supervisor_pid = None

    try:
        wait_until(job_id_file.is_file, message="owner did not submit a job")
        wait_until(worker_pid_file.is_file, message="worker did not start")
        worker_pid = int(worker_pid_file.read_text())
        job_id = job_id_file.read_text()
        metadata_file = jobs_dir / job_id / "metadata.json"
        wait_until(metadata_file.is_file, message="metadata was not written")
        metadata = json.loads(metadata_file.read_text())
        supervisor_pid = metadata["pid"]

        observer = JobManager(jobs_dir=jobs_dir)
        assert observer.get_job_status(job_id)["status"] == "running"

        os.kill(owner_process.pid, signal.SIGKILL)
        owner_process.wait(timeout=5)
        wait_until(
            lambda: not process_is_alive(supervisor_pid),
            message="supervisor survived owner death",
        )
        wait_until(
            lambda: not process_is_alive(worker_pid),
            message="worker survived owner death",
        )

        status = observer.get_job_status(job_id)
        repeated = observer.get_job_status(job_id)

        assert status["status"] == "failed", status
        assert "stale" in status.get("error", "").lower()
        assert repeated["status"] == "failed"
        assert repeated.get("completed_at") == status.get("completed_at")
    finally:
        if owner_process.poll() is None:
            owner_process.kill()
            owner_process.wait(timeout=5)
        if supervisor_pid:
            force_kill(supervisor_pid)
        if worker_pid:
            force_kill(worker_pid)


def test_pid1_owner_with_matching_start_remains_running(monkeypatch, tmp_path):
    import src.jobs.manager as manager_module
    from src.jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    job_id = "deadbeef"
    job_dir = manager.jobs_dir / job_id
    job_dir.mkdir()
    (job_dir / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "job_name": "pid1-owner",
                "status": "running",
                "owner_pid": 1,
                "owner_start_time_ticks": 12345,
            }
        )
    )
    real_read_process_stat = manager._read_process_stat
    signals_sent = []

    def fake_read_process_stat(pid):
        if pid == 1:
            return {
                "state": "S",
                "ppid": 0,
                "pgrp": 1,
                "session": 1,
                "start_time_ticks": 12345,
            }
        return real_read_process_stat(pid)

    monkeypatch.setattr(manager, "_read_process_stat", fake_read_process_stat)
    monkeypatch.setattr(
        manager_module.os,
        "kill",
        lambda target, sig: signals_sent.append((target, sig)),
    )

    status = manager.get_job_status(job_id)

    assert status["status"] == "running"
    assert signals_sent == []


def test_reconciliation_lock_serializes_separate_processes(tmp_path):
    from src.jobs.manager import JobManager

    jobs_dir = tmp_path / "jobs"
    job_id = "deadbeef"
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "metadata.json").write_text(
        json.dumps({"job_id": job_id, "status": "failed"})
    )
    events_file = tmp_path / "lock-events.txt"
    probe = textwrap.dedent(
        f"""
        import sys
        import time
        from pathlib import Path

        sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
        from src.jobs.manager import JobManager

        label = sys.argv[1]
        events = Path({str(events_file)!r})
        manager = JobManager(jobs_dir=Path({str(jobs_dir)!r}))
        with manager._reconciliation_lock("deadbeef"):
            with events.open("a") as handle:
                handle.write(f"start-{{label}}\\n")
            time.sleep(0.6)
            with events.open("a") as handle:
                handle.write(f"end-{{label}}\\n")
        """
    ).lstrip()
    repo_root = Path(__file__).resolve().parents[1]
    first = subprocess.Popen(
        [sys.executable, "-c", probe, "1"],
        cwd=repo_root,
    )
    second = None

    try:
        wait_until(
            lambda: events_file.is_file()
            and "start-1" in events_file.read_text(),
            message="first process did not acquire reconciliation lock",
        )
        second = subprocess.Popen(
            [sys.executable, "-c", probe, "2"],
            cwd=repo_root,
        )
        first.wait(timeout=8)
        second.wait(timeout=8)

        events = events_file.read_text().splitlines()
        assert first.returncode == 0
        assert second.returncode == 0
        assert events == ["start-1", "end-1", "start-2", "end-2"]
    finally:
        for process in (first, second):
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=5)
