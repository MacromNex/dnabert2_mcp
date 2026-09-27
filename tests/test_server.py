#!/usr/bin/env python3
"""Tests for the DNABERT MCP server."""

import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_server_import():
    """Test that the server can be imported without errors."""
    try:
        import server
        print("✅ Server import successful")
        return True
    except Exception as e:
        print(f"❌ Server import failed: {e}")
        return False

def test_job_manager():
    """Test job manager functionality."""
    try:
        from jobs.manager import job_manager

        # Test job listing
        result = job_manager.list_jobs()
        assert result["status"] == "success"
        print("✅ Job manager list_jobs works")

        # Test job status for non-existent job
        status = job_manager.get_job_status("nonexistent")
        assert "error" in status
        print("✅ Job manager error handling works")

        return True
    except Exception as e:
        print(f"❌ Job manager test failed: {e}")
        return False

def test_mcp_tools():
    """Test that MCP tools are properly defined."""
    try:
        import server

        # Check that server.mcp is properly instantiated
        assert hasattr(server, 'mcp')
        print("✅ MCP server object exists")

        # Check that server can be introspected (try to access app)
        if hasattr(server.mcp, 'app'):
            print("✅ MCP server has app attribute")

        # Test that the server was created with the correct name
        assert server.mcp.name == "DNABERT_2"
        print("✅ MCP server name is correct")

        # Check for some key functions that should exist as tool decorators
        expected_functions = [
            "get_job_status",
            "get_job_result",
            "list_jobs",
            "extract_dna_embeddings",
            "submit_dna_embeddings"
        ]

        # Check that these functions exist in the server module
        for func_name in expected_functions:
            assert hasattr(server, func_name), f"Expected function {func_name} not found"

        print(f"✅ All {len(expected_functions)} expected tool functions found")
        return True
    except Exception as e:
        print(f"❌ MCP tools test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Testing DNABERT MCP Server")
    print("=" * 40)

    tests = [
        test_server_import,
        test_job_manager,
        test_mcp_tools
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} crashed: {e}")
        print()

    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed!")
        return 0
    else:
        print("❌ Some tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())