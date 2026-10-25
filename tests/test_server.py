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

    assert names == expected_tools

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
