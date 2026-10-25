"""Regression tests for the repository MCP integration runner."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import numpy as np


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
    np.save(artifact, np.ones((1, 4), dtype=np.float32))
    assert runner.terminal_job_succeeded(
        {
            "status": "completed",
            "result": {
                "status": "success",
                "output_files": {"embeddings": str(artifact)},
            },
        }
    ) is True


def test_readme_documents_fastmcp_413_commands():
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
            return Listing(sorted(runner_module.EXPECTED_TOOLS))

    runner = runner_module.MCPTestRunner(
        PROJECT_ROOT / "src" / "server.py",
        tmp_path,
    )
    runner._session = Session()

    assert asyncio.run(runner.test_tool_discovery()) is True
    assert runner.results["tool_count"] == len(runner_module.EXPECTED_TOOLS)
