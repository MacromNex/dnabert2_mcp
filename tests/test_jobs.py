"""Regression tests for BUG-DNABERT2-005/006/007/008/012/013."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest


def wait_for_status(manager, job_id, expected, timeout=10):
    deadline = time.monotonic() + timeout
    status = None
    while time.monotonic() < deadline:
        status = manager.get_job_status(job_id)
        if status.get("status") in expected:
            return status
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not reach {expected}: {status}")


def test_public_job_lookups_reject_path_traversal(tmp_path):
    from src.jobs.manager import JobManager

    jobs_dir = tmp_path / "jobs"
    victim = tmp_path / "victim-mcp"
    victim.mkdir()
    (victim / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": "../victim-mcp",
                "job_name": "victim",
                "status": "completed",
                "submitted_at": "2026-01-01T00:00:00",
            }
        )
    )
    (victim / "job.log").write_text("controlled victim log\n")
    manager = JobManager(jobs_dir=jobs_dir)

    for job_id in ("../victim-mcp", str(victim)):
        assert manager.get_job_status(job_id)["status"] == "error"
        assert manager.get_job_result(job_id)["status"] == "error"
        assert manager.get_job_log(job_id)["status"] == "error"
        assert manager.cancel_job(job_id)["status"] == "error"


def test_metadata_symlink_is_rejected(tmp_path):
    from src.jobs.manager import JobManager

    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "deadbeef"
    job_dir.mkdir(parents=True)
    victim = tmp_path / "metadata.json"
    victim.write_text(
        json.dumps(
            {
                "job_id": "deadbeef",
                "status": "completed",
                "job_name": "outside",
            }
        )
    )
    (job_dir / "metadata.json").symlink_to(victim)
    manager = JobManager(jobs_dir=jobs_dir)

    assert manager.get_job_status("deadbeef")["status"] == "error"
    assert manager.get_job_result("deadbeef")["status"] == "error"


def test_get_job_log_reads_tail_and_all_lines(tmp_path):
    from src.jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    job_id = "deadbeef"
    job_dir = manager.jobs_dir / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "metadata.json").write_text(
        json.dumps({"job_id": job_id, "status": "failed"})
    )
    (job_dir / "job.log").write_text(
        "".join(f"line-{index}\n" for index in range(1, 101))
    )

    tail = manager.get_job_log(job_id, tail=3)
    full = manager.get_job_log(job_id, tail=0)

    assert tail["status"] == "success"
    assert tail["log_lines"] == ["line-98\n", "line-99\n", "line-100\n"]
    assert tail["total_lines"] == 100
    assert full["status"] == "success"
    assert len(full["log_lines"]) == 100


def test_get_job_log_rejects_negative_tail_missing_and_symlink(tmp_path):
    from src.jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    job_id = "deadbeef"
    job_dir = manager.jobs_dir / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "metadata.json").write_text(
        json.dumps({"job_id": job_id, "status": "failed"})
    )

    assert manager.get_job_log(job_id, tail=-1)["status"] == "error"
    assert manager.get_job_log(job_id, tail=1)["status"] == "error"

    victim = tmp_path / "outside.log"
    victim.write_text("OUTSIDE_SECRET\n")
    (job_dir / "job.log").symlink_to(victim)
    result = manager.get_job_log(job_id, tail=1)

    assert result["status"] == "error"
    assert "OUTSIDE_SECRET" not in json.dumps(result)


def test_relative_job_paths_resolve_from_project_root(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    (project / "data").mkdir()
    (project / "data" / "input.txt").write_text("ACGT\n")
    script = scripts / "extract_dna_embeddings.py"
    script.write_text(
        "\n".join(
            [
                "import argparse, json",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--input')",
                "parser.add_argument('--output')",
                "args = parser.parse_args()",
                "output = Path(args.output)",
                "output.parent.mkdir(parents=True, exist_ok=True)",
                "payload = {",
                "  'cwd': str(Path.cwd()),",
                "  'input': str(Path(args.input).resolve()),",
                "  'input_exists': Path(args.input).is_file(),",
                "}",
                "output.write_text(json.dumps(payload))",
            ]
        )
        + "\n"
    )
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(script),
        args={
            "input": "data/input.txt",
            "output": "outputs/embeddings.npy",
        },
        job_name="relative-paths",
    )
    status = wait_for_status(manager, submitted["job_id"], {"completed", "failed"})

    assert status["status"] == "completed", status
    payload = json.loads((project / "outputs" / "embeddings.npy").read_text())
    assert Path(payload["cwd"]) == project.resolve()
    assert payload["input_exists"] is True
    assert status["output_files"]["embeddings"] == str(
        (project / "outputs" / "embeddings.npy").resolve()
    )


def test_default_prediction_output_is_a_verified_file(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    (project / "input.csv").write_text("sequence\nACGT\n")
    script = scripts / "predict_dna_sequences.py"
    script.write_text(
        "\n".join(
            [
                "import argparse",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--input')",
                "parser.add_argument('--model_path')",
                "parser.add_argument('--output')",
                "args = parser.parse_args()",
                "output = Path(args.output)",
                "output.parent.mkdir(parents=True, exist_ok=True)",
                "output.write_text('sequence,prediction\\nACGT,0\\n')",
            ]
        )
        + "\n"
    )
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(script),
        args={
            "input": "input.csv",
            "model_path": "models/model",
        },
        job_name="default-prediction-output",
    )
    status = wait_for_status(manager, submitted["job_id"], {"completed", "failed"})

    assert status["status"] == "completed", status
    [artifact] = status["output_files"].values()
    artifact_path = Path(artifact)
    assert artifact_path.is_file()
    assert artifact_path.name == "predictions.csv"
    assert artifact_path.stat().st_size > 0


def test_zero_artifact_success_is_reported_as_failure(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    script = scripts / "predict_dna_sequences.py"
    script.write_text(
        "\n".join(
            [
                "import argparse",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--input')",
                "parser.add_argument('--model_path')",
                "parser.add_argument('--output')",
                "parser.parse_args()",
            ]
        )
        + "\n"
    )
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(script),
        args={"input": "input.csv", "model_path": "models/model"},
        job_name="no-artifact",
    )
    status = wait_for_status(manager, submitted["job_id"], {"completed", "failed"})

    assert status["status"] == "failed"
    assert "artifact" in status.get("error", "").lower()


def test_stale_and_symlink_files_are_not_registered_as_artifacts(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "stale.csv").write_text("stale\n")
    victim = tmp_path / "victim.txt"
    victim.write_text("do not expose\n")
    (output_dir / "linked.csv").symlink_to(victim)
    script = scripts / "analyze_sequence_similarity.py"
    script.write_text(
        "\n".join(
            [
                "import argparse",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--input')",
                "parser.add_argument('--output')",
                "parser.parse_args()",
            ]
        )
        + "\n"
    )
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(script),
        args={"input": "input.csv", "output": str(output_dir)},
        job_name="stale-artifacts",
    )
    status = wait_for_status(manager, submitted["job_id"], {"completed", "failed"})

    assert status["status"] == "failed"
    assert status.get("output_files", {}) == {}
    assert victim.read_text() == "do not expose\n"


def test_running_job_cancel_remains_cancelled(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    script = scripts / "worker.py"
    script.write_text("import time\ntime.sleep(120)\n")
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(script),
        args={},
        job_name="cancel-running",
    )
    job_id = submitted["job_id"]
    wait_for_status(manager, job_id, {"running"})

    cancelled = manager.cancel_job(job_id)
    assert cancelled["status"] == "success", cancelled
    status = wait_for_status(manager, job_id, {"cancelled", "failed", "completed"})
    assert status["status"] == "cancelled", status
    assert manager.cancel_job(job_id)["status"] in {"success", "error"}


def test_cancel_escalates_to_sigkill_and_reaps_process_group(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    pid_file = tmp_path / "worker.pid"
    script = scripts / "worker.py"
    script.write_text(
        "\n".join(
            [
                "import os, signal, time",
                "from pathlib import Path",
                f"Path({str(pid_file)!r}).write_text(str(os.getpid()))",
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)",
                "while True: time.sleep(1)",
            ]
        )
        + "\n"
    )
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(script),
        args={},
        job_name="cancel-stubborn",
    )
    deadline = time.monotonic() + 10
    while not pid_file.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert pid_file.is_file()
    pid = int(pid_file.read_text())

    cancelled = manager.cancel_job(submitted["job_id"])

    assert cancelled["status"] == "success", cancelled
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        alive = False
    else:
        alive = True
    assert alive is False


def test_cancel_kills_descendant_after_leader_exits(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    child_pid_file = tmp_path / "child.pid"
    script = scripts / "worker.py"
    script.write_text(
        "\n".join(
            [
                "import os, signal, time",
                "from pathlib import Path",
                "child = os.fork()",
                "if child == 0:",
                "    signal.signal(signal.SIGTERM, signal.SIG_IGN)",
                f"    Path({str(child_pid_file)!r}).write_text(str(os.getpid()))",
                "    while True: time.sleep(1)",
                "while True: time.sleep(1)",
            ]
        )
        + "\n"
    )
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(script),
        args={},
        job_name="cancel-descendant",
    )
    deadline = time.monotonic() + 10
    while not child_pid_file.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert child_pid_file.is_file()
    child_pid = int(child_pid_file.read_text())

    cancelled = manager.cancel_job(submitted["job_id"])

    assert cancelled["status"] == "success", cancelled
    try:
        os.kill(child_pid, 0)
    except ProcessLookupError:
        alive = False
    else:
        alive = True
    assert alive is False


def test_output_file_symlink_is_rejected_before_spawn(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    script = scripts / "extract_dna_embeddings.py"
    script.write_text("raise SystemExit(99)\n")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    victim = tmp_path / "victim.bin"
    victim.write_text("do not overwrite\n")
    (output_dir / "embeddings.npy").symlink_to(victim)
    manager = JobManager(jobs_dir=tmp_path / "jobs")

    with pytest.raises(ValueError, match="symlink"):
        manager.submit_job(
            script_path=str(script),
            args={
                "input": "input.csv",
                "output": str(output_dir / "embeddings.npy"),
            },
        )
    assert victim.read_text() == "do not overwrite\n"


def test_shutdown_terminates_running_children(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    pid_file = tmp_path / "worker.pid"
    script = scripts / "worker.py"
    script.write_text(
        "\n".join(
            [
                "import os, time",
                "from pathlib import Path",
                f"Path({str(pid_file)!r}).write_text(str(os.getpid()))",
                "while True: time.sleep(1)",
            ]
        )
        + "\n"
    )
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(script),
        args={},
        job_name="shutdown-child",
    )
    deadline = time.monotonic() + 10
    while not pid_file.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert pid_file.is_file()
    pid = int(pid_file.read_text())

    manager.shutdown()

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        raise AssertionError(f"child {pid} survived manager shutdown")
    assert manager.get_job_status(submitted["job_id"])["status"] == "cancelled"


def test_immediate_cancel_handles_pending_job(monkeypatch, tmp_path):
    import src.jobs.manager as manager_module
    from src.jobs.manager import JobManager

    class NonStartingThread:
        def __init__(self, target=None, daemon=None):
            self.target = target
            self.daemon = daemon

        def start(self):
            return None

        def is_alive(self):
            return False

    monkeypatch.setattr(manager_module.threading, "Thread", NonStartingThread)
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(tmp_path / "worker.py"),
        args={},
        job_name="cancel-pending",
    )
    job_id = submitted["job_id"]

    cancelled = manager.cancel_job(job_id)

    assert cancelled["status"] == "success", cancelled
    assert manager.get_job_status(job_id)["status"] == "cancelled"


def test_cancel_in_running_before_spawn_never_launches(monkeypatch, tmp_path):
    import threading
    import src.jobs.manager as manager_module
    from src.jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    build_started = threading.Event()
    release_build = threading.Event()
    popen_called = threading.Event()
    original_build = manager._build_command

    def delayed_build(script_path, args):
        build_started.set()
        release_build.wait(timeout=5)
        return original_build(script_path, args)

    def forbidden_popen(*args, **kwargs):
        popen_called.set()
        raise AssertionError("cancelled job must not spawn")

    manager._build_command = delayed_build
    monkeypatch.setattr(manager_module.subprocess, "Popen", forbidden_popen)
    submitted = manager.submit_job(
        script_path=str(tmp_path / "worker.py"),
        args={},
        job_name="cancel-spawn-window",
    )
    assert build_started.wait(timeout=5)

    cancelled = manager.cancel_job(submitted["job_id"])
    release_build.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        status = manager.get_job_status(submitted["job_id"])
        if status["status"] == "cancelled" and not manager._active_jobs:
            break
        time.sleep(0.05)

    assert cancelled["status"] == "success", cancelled
    assert popen_called.is_set() is False
    assert manager.get_job_status(submitted["job_id"])["status"] == "cancelled"


def test_batch_submission_uses_all_input_files(monkeypatch):
    from src import server

    captured = {}

    def record_submit(**kwargs):
        captured.update(kwargs)
        return {"status": "submitted", "job_id": "deadbeef"}

    monkeypatch.setattr(server.job_manager, "submit_job", record_submit)
    result = server.submit_batch_dna_embeddings(
        input_files=["examples/data/dev.csv", "examples/data/test.csv"],
        output_dir="/data/evidence/batch",
    )

    assert result["status"] == "submitted"
    assert Path(captured["script_path"]).name == "batch_extract_embeddings.py"
    assert captured["args"]["input_files"] == [
        "examples/data/dev.csv",
        "examples/data/test.csv",
    ]


def test_batch_runner_processes_every_file(monkeypatch, tmp_path):
    import scripts.batch_extract_embeddings as batch

    calls = []

    def fake_extract(**kwargs):
        calls.append(Path(kwargs["input_file"]).name)
        output = Path(kwargs["output_file"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("embedding\n")
        return {
            "embeddings": [[0.0]],
            "metadata": {"num_sequences": 1},
            "output_file": str(output),
        }

    monkeypatch.setattr(batch, "run_extract_dna_embeddings", fake_extract)
    inputs = [tmp_path / "first.csv", tmp_path / "second.csv"]
    for path in inputs:
        path.write_text("sequence\nACGT\n")

    result = batch.run_batch_extract_embeddings(
        input_files=[str(path) for path in inputs],
        output_dir=str(tmp_path / "output"),
    )

    assert calls == ["first.csv", "second.csv"]
    assert result["status"] == "completed"
    assert len(result["files"]) == 2
    manifest = json.loads((tmp_path / "output" / "batch_manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert len(manifest["files"]) == 2


def test_partial_batch_failure_keeps_verified_partial_artifacts(tmp_path):
    from src.jobs.manager import JobManager

    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    script = scripts / "batch_extract_embeddings.py"
    script.write_text(
        "\n".join(
            [
                "import argparse, json, sys",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--input_files', nargs='+')",
                "parser.add_argument('--output')",
                "args = parser.parse_args()",
                "root = Path(args.output); root.mkdir(parents=True, exist_ok=True)",
                "(root / '001_ok.npy').write_text('ok')",
                "(root / 'batch_manifest.json').write_text(json.dumps({'status': 'failed'}))",
                "sys.exit(1)",
            ]
        )
        + "\n"
    )
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(script),
        args={"input_files": ["a.csv", "b.csv"], "output": str(tmp_path / "out")},
        job_name="partial-batch",
    )
    status = wait_for_status(manager, submitted["job_id"], {"completed", "failed"})

    assert status["status"] == "failed"
    assert status["output_files"]
    assert any(path.endswith("batch_manifest.json") for path in status["output_files"].values())


def test_batch_runner_rejects_symlinked_manifest(monkeypatch, tmp_path):
    import scripts.batch_extract_embeddings as batch

    def fake_extract(**kwargs):
        output = Path(kwargs["output_file"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("embedding\n")
        return {
            "embeddings": [[0.0]],
            "metadata": {"num_sequences": 1},
            "output_file": str(output),
        }

    monkeypatch.setattr(batch, "run_extract_dna_embeddings", fake_extract)
    input_file = tmp_path / "input.csv"
    input_file.write_text("sequence\nACGT\n")
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    victim = tmp_path / "victim.json"
    victim.write_text("do not overwrite\n")
    (output_dir / "batch_manifest.json").symlink_to(victim)

    with pytest.raises(RuntimeError, match="symlink"):
        batch.run_batch_extract_embeddings(
            input_files=[str(input_file)],
            output_dir=str(output_dir),
        )

    assert victim.read_text() == "do not overwrite\n"


def test_mock_embedding_output_is_a_real_npy_file(tmp_path):
    from scripts.extract_dna_embeddings_mock import run_extract_dna_embeddings

    input_file = tmp_path / "input.csv"
    input_file.write_text("sequence\nACGT\n")
    output_file = tmp_path / "embeddings.npy"

    result = run_extract_dna_embeddings(
        input_file=str(input_file),
        output_file=str(output_file),
    )

    assert output_file.is_file()
    assert output_file.is_dir() is False
    assert np.load(output_file).shape == (1, 768)
    assert Path(result["output_file"]) == output_file
    assert output_file.with_suffix(".metadata.json").is_file()


def test_mock_embedding_appends_and_returns_npy_suffix(tmp_path):
    from scripts.extract_dna_embeddings_mock import run_extract_dna_embeddings

    input_file = tmp_path / "input.csv"
    input_file.write_text("sequence\nACGT\n")

    result = run_extract_dna_embeddings(
        input_file=str(input_file),
        output_file=str(tmp_path / "embeddings"),
    )

    returned = Path(result["output_file"])
    assert returned == tmp_path / "embeddings.npy"
    assert returned.is_file()
    assert np.load(returned).shape == (1, 768)


def test_conflicting_output_aliases_fail_submission(tmp_path):
    from src.jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    with pytest.raises(ValueError, match="output"):
        manager.submit_job(
            script_path=str(tmp_path / "extract_dna_embeddings.py"),
            args={
                "output_file": "one.npy",
                "output_dir": "two",
            },
        )
