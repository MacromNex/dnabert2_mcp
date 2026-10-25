#!/usr/bin/env python3
"""Tests for the DNABERT MCP server."""

import asyncio
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_server_import():
    """Test that the server can be imported without errors."""
    import server

    assert server.mcp.name == "DNABERT_2"


def test_job_manager():
    """Test job manager functionality."""
    from jobs.manager import job_manager

    result = job_manager.list_jobs()
    assert result["status"] == "success"

    status = job_manager.get_job_status("zzzzzzzz")
    assert status["status"] == "error"


def test_mcp_tools():
    """Test that MCP tools are properly defined."""
    import server

    tools = asyncio.run(server.mcp.list_tools())
    names = {tool.name for tool in tools}
    expected_tools = {
        "get_job_status",
        "get_job_result",
        "get_job_log",
        "list_jobs",
        "extract_dna_embeddings",
        "submit_dna_embeddings",
    }

    assert expected_tools <= names
    assert len(names) == 26

def main():
    """Run all tests."""
    print("Testing DNABERT MCP Server")
    print("=" * 40)

    tests = [
        test_server_import,
        test_job_manager,
        test_mcp_tools
    ]

    for test in tests:
        test()
        print()

    print(f"Results: {len(tests)}/{len(tests)} tests passed")
    return 0

if __name__ == "__main__":
    sys.exit(main())
