"""Runtime and transport regressions for BUG-DNABERT2-001/002/014."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_install_uses_one_python_environment():
    setup = (PROJECT_ROOT / "quick_setup.sh").read_text()
    requirements = PROJECT_ROOT / "requirements.txt"

    assert "env_py3.8" not in setup
    assert requirements.is_file()
    pinned = requirements.read_text()
    for package in (
        "torch==1.13.1+cu117",
        "transformers==4.29.2",
        "fastmcp==4.1.3",
        "setuptools==69.5.1",
    ):
        assert package in pinned


def test_job_manager_uses_current_python(monkeypatch, tmp_path):
    from src.jobs.manager import JobManager

    script = tmp_path / "report_python.py"
    script.write_text(
        "\n".join(
            [
                "import argparse, json, sys",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--output')",
                "args = parser.parse_args()",
                "Path(args.output, 'executable.json').write_text(json.dumps({'executable': sys.executable}))",
            ]
        )
        + "\n"
    )

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    submitted = manager.submit_job(
        script_path=str(script),
        args={},
        job_name="interpreter-regression",
    )

    deadline = time.monotonic() + 10
    status = None
    while time.monotonic() < deadline:
        status = manager.get_job_status(submitted["job_id"])
        if status.get("status") in {"completed", "failed"}:
            break
        time.sleep(0.05)

    assert status is not None
    assert status["status"] == "completed", status
    outputs = status.get("output_files", {})
    artifact = next(
        Path(value)
        for key, value in outputs.items()
        if key == "executable" or Path(value).name == "executable.json"
    )
    assert json.loads(artifact.read_text())["executable"] == sys.executable


def test_job_manager_jobs_dir_can_be_isolated_by_environment(
    monkeypatch,
    tmp_path,
):
    from src.jobs.manager import JobManager

    jobs_dir = tmp_path / "isolated-jobs"
    monkeypatch.setenv("DNABERT2_JOBS_DIR", str(jobs_dir))

    manager = JobManager()

    assert manager.jobs_dir == jobs_dir.resolve()


def test_sync_embedding_does_not_write_diagnostics_to_stdout(
    monkeypatch, capsys, tmp_path
):
    from src import server

    input_file = tmp_path / "input.csv"
    input_file.write_text("sequence\nACGT\n")

    def fake_run_extract_dna_embeddings(**kwargs):
        print("NOISY MODEL DIAGNOSTIC")
        return {
            "embeddings": np.zeros((1, 768), dtype=np.float32),
            "metadata": {
                "num_sequences": 1,
                "config": {"pooling": "mean", "device": "cpu"},
            },
            "output_file": None,
        }

    class FakeModule:
        run_extract_dna_embeddings = staticmethod(fake_run_extract_dna_embeddings)

    monkeypatch.setitem(sys.modules, "extract_dna_embeddings", FakeModule())
    result = server.extract_dna_embeddings(
        input_file=str(input_file),
        pooling="mean",
        device="cpu",
    )

    captured = capsys.readouterr()
    assert result["status"] == "success"
    assert "NOISY MODEL DIAGNOSTIC" not in captured.out
    assert "NOISY MODEL DIAGNOSTIC" in captured.err
