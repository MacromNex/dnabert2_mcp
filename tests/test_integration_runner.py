"""Regression tests for the repository MCP integration runner."""

from __future__ import annotations

import asyncio
import importlib.util
import time
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = PROJECT_ROOT / "tests" / "run_integration_tests.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("integration_runner", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_runner_uses_wire_level_mcp_and_no_private_registry_access():
    source = RUNNER_PATH.read_text()

    assert "from mcp import ClientSession" in source
    assert "from mcp.client.stdio import stdio_client" in source
    assert "_tool_manager" not in source
    assert "run_extract_dna_embeddings(" not in source


def test_runner_does_not_treat_cancelled_or_missing_artifacts_as_success(
    tmp_path,
):
    runner = load_runner()

    assert runner.terminal_job_succeeded(
        {
            "status": "completed",
            "result": {
                "status": "success",
                "output_files": {"embeddings": str(tmp_path / "embeddings.npy")},
            },
        }
    ) is False
    assert runner.terminal_job_succeeded(
        {
            "status": "cancelled",
            "result": {"status": "success", "output_files": {}},
        }
    ) is False

    artifact = tmp_path / "embeddings.npy"
    np.save(artifact, np.ones((1, 768), dtype=np.float32))
    completed_payload = {
        "status": "completed",
        "result": {
            "status": "success",
            "output_files": {"embeddings": str(artifact)},
        },
    }
    assert runner.terminal_job_succeeded(completed_payload) is False

    np.save(artifact, np.ones((4, 768), dtype=np.float32))
    assert runner.terminal_job_succeeded(completed_payload) is True
    completed_payload["result"]["output_files"]["malformed"] = None
    assert runner.terminal_job_succeeded(completed_payload) is False
    completed_payload["result"]["output_files"]["malformed"] = ""
    assert runner.terminal_job_succeeded(completed_payload) is False


def test_async_job_requires_successful_log(tmp_path):
    runner = load_runner()
    artifact = tmp_path / "embeddings.npy"
    np.save(artifact, np.ones((4, 768), dtype=np.float32))
    payload = {
        "status": "completed",
        "result": {
            "status": "success",
            "output_files": {"embeddings": str(artifact)},
        },
        "log": {"status": "error", "error": "log unavailable"},
    }

    assert runner.job_inspection_succeeded(payload) is False

    payload["log"] = {
        "status": "success",
        "log_lines": ["complete\n"],
        "total_lines": 1,
    }
    assert runner.job_inspection_succeeded(payload) is True


def test_readme_documents_fastmcp_413_commands():
    runner_module = load_runner()
    readme = (PROJECT_ROOT / "README.md").read_text()

    assert (
        "fastmcp install mcp-json src/server.py --name DNABERT_2 "
        "--with-requirements requirements.txt"
    ) in readme
    assert "fastmcp inspect src/server.py" in readme
    assert "fastmcp dev inspector src/server.py" in readme
    assert "print([tool.name for tool in asyncio.run(mcp.list_tools())])" in readme
    assert "fastmcp dev src/server.py" not in readme
    assert "mcp.list_tools().keys()" not in readme
    assert "generated server-name entry" in readme
    assert runner_module.readme_shape_documented(readme) is True


def test_runner_consumes_list_tools_result_objects(tmp_path):
    runner_module = load_runner()

    class Tool:
        def __init__(self, name):
            self.name = name

    class Listing:
        def __init__(self, names):
            self.tools = [Tool(name) for name in names]

    class Session:
        async def list_tools(self):
            return Listing(sorted(runner_module.EXPECTED_TOOL_NAMES))

    runner = runner_module.MCPTestRunner(
        PROJECT_ROOT / "src" / "server.py",
        tmp_path,
    )
    runner._session = Session()

    assert asyncio.run(runner.test_tool_discovery()) is True
    assert runner.results["tool_count"] == 26


def test_runner_exact_tool_inventory_and_effective_timeout(tmp_path):
    runner_module = load_runner()

    expected = {
        "analyze_sequence_similarity",
        "cancel_job",
        "classify_dna_sequences",
        "extract_dna_embeddings",
        "extract_dna_embeddings_v2",
        "generate_dna_sequences",
        "get_job_log",
        "get_job_result",
        "get_job_status",
        "list_jobs",
        "predict_dna_sequences",
        "predict_variant_effects",
        "score_sequences",
        "submit_batch_dna_embeddings",
        "submit_batch_dna_generation",
        "submit_batch_sequence_analysis",
        "submit_dna_classification",
        "submit_dna_embeddings",
        "submit_dna_embeddings_v2",
        "submit_dna_generation",
        "submit_dna_prediction",
        "submit_phage_genome_design",
        "submit_sequence_embeddings",
        "submit_sequence_scoring",
        "submit_sequence_similarity",
        "submit_variant_effect_prediction",
    }
    assert runner_module.EXPECTED_TOOL_NAMES == expected

    runner = runner_module.MCPTestRunner(
        PROJECT_ROOT / "src" / "server.py",
        tmp_path,
        call_timeout=30,
        job_timeout=900,
    )
    assert runner.wire_timeout >= 900


def test_runner_job_timeout_is_a_strict_bound(tmp_path):
    runner_module = load_runner()

    class Session:
        def __init__(self):
            self.timeouts = []

        async def call_tool(self, name, arguments, *, read_timeout_seconds):
            self.timeouts.append(read_timeout_seconds)
            await asyncio.sleep(10)

    runner = runner_module.MCPTestRunner(
        PROJECT_ROOT / "src" / "server.py",
        tmp_path,
        call_timeout=5,
        job_timeout=0.3,
    )
    runner._session = Session()

    async def invoke():
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            await runner.wait_for_terminal_status("deadbeef")
        return time.monotonic() - started

    elapsed = asyncio.run(invoke())

    assert elapsed < 0.8
    assert runner._session.timeouts
    assert runner._session.timeouts[0] <= 0.3


def test_readme_documents_all_runtime_tools():
    runner_module = load_runner()
    readme = (PROJECT_ROOT / "README.md").read_text()

    documented = runner_module.parse_documented_tool_names(readme)

    assert documented == runner_module.EXPECTED_TOOL_NAMES
    assert "**26 tools**" in readme


def test_readme_tool_table_parser_detects_extra_entries():
    runner_module = load_runner()
    readme = (PROJECT_ROOT / "README.md").read_text()
    mutated = readme.replace(
        "| `list_jobs` | List all jobs | status (str, optional) |",
        "| `list_jobs` | List all jobs | status (str, optional) |\n"
        "| `unexpected_tool` | Unexpected | none |",
    )

    documented = runner_module.parse_documented_tool_names(mutated)

    assert "unexpected_tool" in documented
    assert documented != runner_module.EXPECTED_TOOL_NAMES


def test_readme_shape_helper_rejects_weak_documentation():
    runner_module = load_runner()
    readme = (PROJECT_ROOT / "README.md").read_text()

    assert runner_module.readme_shape_documented(readme) is True
    assert runner_module.readme_shape_documented("generated server-name entry") is False
