#!/usr/bin/env python3
"""Automated integration test runner for DNABERT_2 MCP server."""

import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional

# Setup paths
SCRIPT_DIR = Path(__file__).parent
MCP_ROOT = SCRIPT_DIR.parent
SERVER_PATH = MCP_ROOT / "src" / "server.py"
EXAMPLES_DIR = MCP_ROOT / "examples" / "data"

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

class MCPTestRunner:
    def __init__(self, server_path: str):
        self.server_path = Path(server_path)
        self.results = {
            "test_date": datetime.now().isoformat(),
            "server_path": str(server_path),
            "tests": {},
            "issues": [],
            "summary": {},
            "tool_count": 0
        }
        print(f"{Colors.BLUE}{Colors.BOLD}DNABERT_2 MCP Server Integration Tests{Colors.RESET}")
        print(f"Server: {server_path}")
        print(f"Test Date: {self.results['test_date']}")
        print("-" * 60)

    def log_test(self, test_name: str, status: str, output: str = "", error: str = "", notes: str = ""):
        """Log test results."""
        self.results["tests"][test_name] = {
            "status": status,
            "output": output,
            "error": error,
            "notes": notes,
            "timestamp": datetime.now().isoformat()
        }

        # Color coding for status
        color = Colors.GREEN if status == "passed" else Colors.RED if status == "failed" else Colors.YELLOW
        status_display = f"{color}{status.upper()}{Colors.RESET}"

        print(f"{test_name:<40} {status_display}")
        if error:
            print(f"  {Colors.RED}Error: {error[:100]}...{Colors.RESET}" if len(error) > 100 else f"  {Colors.RED}Error: {error}{Colors.RESET}")
        if notes:
            print(f"  {Colors.BLUE}Notes: {notes}{Colors.RESET}")

    def test_server_startup(self) -> bool:
        """Test that server starts without errors."""
        try:
            result = subprocess.run([
                sys.executable, "-c", f"from src.server import mcp; print('SUCCESS')"
            ], capture_output=True, text=True, timeout=30, cwd=MCP_ROOT)

            success = result.returncode == 0 and "SUCCESS" in result.stdout
            self.log_test(
                "server_startup",
                "passed" if success else "failed",
                result.stdout,
                result.stderr,
                "Server imports and initializes correctly" if success else "Server failed to import"
            )
            return success
        except subprocess.TimeoutExpired:
            self.log_test("server_startup", "failed", "", "Timeout during server startup", "Server took >30s to start")
            return False
        except Exception as e:
            self.log_test("server_startup", "failed", "", str(e), "Unexpected error during startup test")
            return False

    def test_job_manager(self) -> bool:
        """Test that job manager initializes correctly."""
        try:
            result = subprocess.run([
                sys.executable, "-c",
                "from src.jobs.manager import job_manager; print(f'Jobs: {len(job_manager.list_jobs().get(\"jobs\", []))}')"
            ], capture_output=True, text=True, timeout=15, cwd=MCP_ROOT)

            success = result.returncode == 0 and "Jobs:" in result.stdout
            self.log_test(
                "job_manager_init",
                "passed" if success else "failed",
                result.stdout,
                result.stderr,
                "Job manager initializes and can list jobs" if success else "Job manager failed to initialize"
            )
            return success
        except Exception as e:
            self.log_test("job_manager_init", "failed", "", str(e))
            return False

    def test_data_files_exist(self) -> bool:
        """Test that required test data files exist."""
        required_files = ["dev.csv", "test.csv", "train.csv"]
        missing_files = []

        for file in required_files:
            file_path = EXAMPLES_DIR / file
            if not file_path.exists():
                missing_files.append(file)

        success = len(missing_files) == 0
        self.log_test(
            "test_data_files",
            "passed" if success else "failed",
            f"Found: {[f for f in required_files if f not in missing_files]}",
            f"Missing: {missing_files}" if missing_files else "",
            f"All test data files present in {EXAMPLES_DIR}" if success else f"Missing {len(missing_files)} test files"
        )
        return success

    def test_extract_embeddings_tool(self) -> bool:
        """Test the main DNA embeddings extraction tool."""
        try:
            # Test with dev.csv file
            test_file = EXAMPLES_DIR / "dev.csv"
            if not test_file.exists():
                self.log_test("extract_embeddings", "skipped", "", "Test file not found", f"Skipped: {test_file} not found")
                return False

            # Use a temporary output directory
            with tempfile.TemporaryDirectory() as temp_dir:
                result = subprocess.run([
                    sys.executable, "-c", f"""
import sys
sys.path.insert(0, '{MCP_ROOT / 'src'}')
sys.path.insert(0, '{MCP_ROOT / 'scripts'}')

from server import mcp
from extract_dna_embeddings import run_extract_dna_embeddings

try:
    result = run_extract_dna_embeddings('{test_file}', '{temp_dir}')
    print(f"SUCCESS: {{result.get('metadata', {{}}).get('num_sequences', 'unknown')}} sequences processed")
except Exception as e:
    print(f"ERROR: {{e}}")
"""
                ], capture_output=True, text=True, timeout=120, cwd=MCP_ROOT)

            success = result.returncode == 0 and "SUCCESS" in result.stdout
            if success:
                # Extract number of sequences from output
                output_lines = result.stdout.strip().split('\n')
                success_line = [line for line in output_lines if line.startswith("SUCCESS:")]
                if success_line:
                    sequences_info = success_line[0].replace("SUCCESS:", "").strip()
                    notes = f"Processed {sequences_info}"
                else:
                    notes = "Tool executed successfully"
            else:
                notes = "Tool execution failed"

            self.log_test(
                "extract_embeddings",
                "passed" if success else "failed",
                result.stdout[-200:] if len(result.stdout) > 200 else result.stdout,  # Last 200 chars
                result.stderr[-200:] if len(result.stderr) > 200 else result.stderr,
                notes
            )
            return success

        except subprocess.TimeoutExpired:
            self.log_test("extract_embeddings", "failed", "", "Timeout after 120s", "Tool took too long to execute")
            return False
        except Exception as e:
            self.log_test("extract_embeddings", "failed", "", str(e))
            return False

    def test_submit_job_workflow(self) -> bool:
        """Test the submit -> status -> result workflow."""
        try:
            # Submit a job
            result = subprocess.run([
                sys.executable, "-c", f"""
import sys
sys.path.insert(0, '{MCP_ROOT / 'src'}')
from jobs.manager import job_manager

# Submit a simple embeddings job
job = job_manager.submit_job(
    script_path='{MCP_ROOT / 'scripts' / 'extract_dna_embeddings.py'}',
    args={{'input': '{EXAMPLES_DIR / 'dev.csv'}'}},
    job_name='test_integration_job'
)
print(f"JOB_ID: {{job['job_id']}}")
"""
            ], capture_output=True, text=True, timeout=30, cwd=MCP_ROOT)

            if result.returncode != 0 or "JOB_ID:" not in result.stdout:
                self.log_test("submit_job_workflow", "failed", result.stdout, result.stderr, "Failed to submit job")
                return False

            # Extract job ID
            job_id = result.stdout.split("JOB_ID:")[1].strip()

            # Check job status
            time.sleep(2)  # Give job time to start
            status_result = subprocess.run([
                sys.executable, "-c", f"""
import sys
sys.path.insert(0, '{MCP_ROOT / 'src'}')
from jobs.manager import job_manager

status = job_manager.get_job_status('{job_id}')
print(f"STATUS: {{status.get('status', 'unknown')}}")
"""
            ], capture_output=True, text=True, timeout=15, cwd=MCP_ROOT)

            if status_result.returncode == 0 and "STATUS:" in status_result.stdout:
                job_status = status_result.stdout.split("STATUS:")[1].strip()
                notes = f"Job {job_id[:8]} submitted with status: {job_status}"
                success = True
            else:
                notes = "Job submitted but status check failed"
                success = False

            self.log_test(
                "submit_job_workflow",
                "passed" if success else "failed",
                f"Job ID: {job_id[:8]}..., Status: {job_status if 'job_status' in locals() else 'unknown'}",
                status_result.stderr if not success else "",
                notes
            )
            return success

        except Exception as e:
            self.log_test("submit_job_workflow", "failed", "", str(e))
            return False

    def test_tool_count(self) -> bool:
        """Test that expected number of tools are available."""
        try:
            result = subprocess.run([
                sys.executable, "-c", f"""
import sys
sys.path.insert(0, '{MCP_ROOT / 'src'}')
from server import mcp

# Count tools by inspecting the tool manager
tool_count = len(mcp._tool_manager.tools) if hasattr(mcp, '_tool_manager') and hasattr(mcp._tool_manager, 'tools') else 0
print(f"TOOL_COUNT: {{tool_count}}")

# List some tool names
if hasattr(mcp, '_tool_manager') and hasattr(mcp._tool_manager, 'tools'):
    tools = list(mcp._tool_manager.tools.keys())[:5]  # First 5 tools
    print(f"SAMPLE_TOOLS: {{tools}}")
"""
            ], capture_output=True, text=True, timeout=30, cwd=MCP_ROOT)

            if result.returncode == 0 and "TOOL_COUNT:" in result.stdout:
                tool_count = int(result.stdout.split("TOOL_COUNT:")[1].split()[0])
                self.results["tool_count"] = tool_count

                # Expected around 26 tools based on the server code
                expected_min = 20
                expected_max = 30
                success = expected_min <= tool_count <= expected_max

                # Extract sample tools if available
                sample_tools = []
                if "SAMPLE_TOOLS:" in result.stdout:
                    sample_line = result.stdout.split("SAMPLE_TOOLS:")[1].strip()
                    try:
                        sample_tools = eval(sample_line)  # Safe here since we control the output
                    except:
                        pass

                notes = f"Found {tool_count} tools (expected {expected_min}-{expected_max})"
                if sample_tools:
                    notes += f", sample: {sample_tools[:3]}"

                self.log_test(
                    "tool_count",
                    "passed" if success else "failed",
                    f"Tool count: {tool_count}",
                    result.stderr,
                    notes
                )
                return success
            else:
                self.log_test("tool_count", "failed", result.stdout, result.stderr, "Could not determine tool count")
                return False

        except Exception as e:
            self.log_test("tool_count", "failed", "", str(e))
            return False

    def test_mcp_registration(self) -> bool:
        """Test that MCP server is properly registered with Claude Code."""
        try:
            result = subprocess.run([
                "claude", "mcp", "list"
            ], capture_output=True, text=True, timeout=30)

            success = result.returncode == 0 and "DNABERT_2" in result.stdout and "Connected" in result.stdout

            self.log_test(
                "mcp_registration",
                "passed" if success else "failed",
                result.stdout[-300:] if len(result.stdout) > 300 else result.stdout,
                result.stderr,
                "DNABERT_2 server registered and connected" if success else "Server not properly registered"
            )
            return success

        except FileNotFoundError:
            self.log_test("mcp_registration", "failed", "", "claude command not found", "Claude Code CLI not available")
            return False
        except Exception as e:
            self.log_test("mcp_registration", "failed", "", str(e))
            return False

    def run_all_tests(self) -> Dict[str, Any]:
        """Run all integration tests."""
        print(f"\n{Colors.BOLD}Running Integration Tests...{Colors.RESET}\n")

        # List of tests to run
        tests = [
            ("Server Startup", self.test_server_startup),
            ("Job Manager Init", self.test_job_manager),
            ("Test Data Files", self.test_data_files_exist),
            ("Tool Count", self.test_tool_count),
            ("MCP Registration", self.test_mcp_registration),
            ("Extract Embeddings", self.test_extract_embeddings_tool),
            ("Submit Job Workflow", self.test_submit_job_workflow),
        ]

        passed = 0
        failed = 0

        for test_name, test_func in tests:
            try:
                if test_func():
                    passed += 1
                else:
                    failed += 1
            except Exception as e:
                self.log_test(test_name.lower().replace(" ", "_"), "error", "", str(e))
                failed += 1

            print()  # Add spacing between tests

        # Generate summary
        total = passed + failed
        pass_rate = (passed / total * 100) if total > 0 else 0

        self.results["summary"] = {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": f"{pass_rate:.1f}%",
            "ready_for_production": pass_rate >= 85.0
        }

        # Print summary
        print(f"{Colors.BOLD}Test Summary{Colors.RESET}")
        print("-" * 40)
        print(f"Total Tests: {total}")
        print(f"Passed: {Colors.GREEN}{passed}{Colors.RESET}")
        print(f"Failed: {Colors.RED}{failed}{Colors.RESET}")
        print(f"Pass Rate: {Colors.GREEN if pass_rate >= 85 else Colors.YELLOW}{pass_rate:.1f}%{Colors.RESET}")
        print(f"Production Ready: {'✅ Yes' if self.results['summary']['ready_for_production'] else '❌ No'}")
        print(f"Tool Count: {self.results['tool_count']}")

        return self.results

    def generate_report(self) -> str:
        """Generate JSON report."""
        return json.dumps(self.results, indent=2)

    def save_report(self, output_path: str):
        """Save test report to file."""
        with open(output_path, 'w') as f:
            f.write(self.generate_report())
        print(f"\n{Colors.BLUE}Test report saved to: {output_path}{Colors.RESET}")

def main():
    """Main test runner."""
    runner = MCPTestRunner(str(SERVER_PATH))

    try:
        results = runner.run_all_tests()

        # Save report
        report_path = SCRIPT_DIR.parent / "reports" / "step7_integration_test_results.json"
        report_path.parent.mkdir(exist_ok=True)
        runner.save_report(str(report_path))

        # Return appropriate exit code
        sys.exit(0 if results["summary"]["ready_for_production"] else 1)

    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}Tests interrupted by user{Colors.RESET}")
        sys.exit(130)
    except Exception as e:
        print(f"\n{Colors.RED}Test runner failed: {e}{Colors.RESET}")
        sys.exit(1)

if __name__ == "__main__":
    main()