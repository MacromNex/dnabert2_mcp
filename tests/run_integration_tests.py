#!/usr/bin/env python3
"""Wire-level integration runner for the DNABERT-2 MCP server."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


SCRIPT_DIR = Path(__file__).parent
MCP_ROOT = SCRIPT_DIR.parent
SERVER_PATH = MCP_ROOT / "src" / "server.py"
EXAMPLES_DIR = MCP_ROOT / "examples" / "data"
STORAGE_ROOT = Path("/data1024")
DEFAULT_RUN_ROOT = STORAGE_ROOT / "macromnex" / "tmp" / "dnabert2_mcp" / "integration"
DEFAULT_OUTPUT = (
    STORAGE_ROOT
    / "macromnex"
    / "evidence"
    / "dnabert2_mcp"
    / "integration"
    / "step7_integration_test_results.json"
)
EXPECTED_TOOL_NAMES = {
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
EXPECTED_SEQUENCE_COUNT = 4
EXPECTED_EMBEDDING_SHAPE = (EXPECTED_SEQUENCE_COUNT, 768)


def inspect_npy_artifact(
    path: Path,
    expected_shape: Optional[tuple[int, int]] = None,
) -> Optional[Dict[str, Any]]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size <= 0:
        return None
    try:
        array = np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        return None
    if array.ndim != 2 or array.shape[0] <= 0 or array.shape[1] <= 0:
        return None
    if expected_shape is not None and array.shape != expected_shape:
        return None
    if not np.isfinite(array).all():
        return None
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "path": str(path.resolve()),
        "size": path.stat().st_size,
        "sha256": checksum,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
    }


def terminal_job_succeeded(payload: Dict[str, Any]) -> bool:
    """Require a completed job plus verified non-empty artifacts."""
    if payload.get("status") != "completed":
        return False
    result = payload.get("result") or {}
    if result.get("status") != "success":
        return False
    output_files = result.get("output_files")
    if not isinstance(output_files, dict) or not output_files:
        return False
    paths = []
    for key, value in output_files.items():
        if (
            not isinstance(key, str)
            or not key
            or not isinstance(value, str)
            or not value
        ):
            return False
        paths.append(Path(value))
    return bool(paths) and all(
        inspect_npy_artifact(path, EXPECTED_EMBEDDING_SHAPE) is not None
        for path in paths
    )


def job_inspection_succeeded(payload: Dict[str, Any]) -> bool:
    log = payload.get("log") or {}
    if not terminal_job_succeeded(payload):
        return False
    return bool(
        log.get("status") == "success"
        and isinstance(log.get("total_lines"), int)
        and log["total_lines"] > 0
        and isinstance(log.get("log_lines"), list)
        and log["log_lines"]
    )


def readme_shape_documented(readme: str) -> bool:
    compact = " ".join(readme.split())
    return bool(
        'top-level object such as `{"DNABERT_2": {...}}`' in compact
        and "outer `mcpServers` key" in compact
    )


def parse_documented_tool_names(readme: str) -> set[str]:
    names = set()
    for heading in (
        "### Job Management Tools",
        "### Synchronous Tools",
        "### Submit Tools",
        "### Planned Tools",
    ):
        start = readme.find(heading)
        if start < 0:
            continue
        next_heading = re.search(
            r"^#{2,3} ",
            readme[start + len(heading) :],
            flags=re.MULTILINE,
        )
        if next_heading:
            end = start + len(heading) + next_heading.start()
        else:
            end = len(readme)
        names.update(
            re.findall(
                r"^\|\s*`([^`]+)`\s*\|",
                readme[start:end],
                flags=re.MULTILINE,
            )
        )
    return names


class MCPTestRunner:
    def __init__(
        self,
        server_path: Path,
        run_root: Path,
        *,
        call_timeout: float = 180,
        job_timeout: float = 300,
    ):
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
        self.server_path = server_path.resolve()
        self.run_root = run_root.resolve() / timestamp
        self.jobs_dir = self.run_root / "jobs"
        self.temp_dir = self.run_root / "tmp"
        self.call_timeout = call_timeout
        self.job_timeout = job_timeout
        self.wire_timeout = max(
            600.0,
            self.job_timeout + self.call_timeout * 4,
        )
        self.run_root.mkdir(parents=True)
        self.jobs_dir.mkdir()
        self.temp_dir.mkdir()
        self.results: Dict[str, Any] = {
            "test_date": datetime.now().isoformat(),
            "server_path": str(self.server_path),
            "run_root": str(self.run_root),
            "tests": {},
            "issues": [],
            "summary": {},
            "tool_count": 0,
            "artifacts": [],
            "server_stderr": str(self.run_root / "server.stderr.log"),
        }
        self._session: Optional[ClientSession] = None

    def log_test(
        self,
        test_name: str,
        status: str,
        *,
        output: str = "",
        error: str = "",
        notes: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.results["tests"][test_name] = {
            "status": status,
            "output": output,
            "error": error,
            "notes": notes,
            "details": details or {},
            "timestamp": datetime.now().isoformat(),
        }
        print(f"{test_name:<30} {status.upper()}")
        if error:
            print(f"  error: {error[:300]}")
        if notes:
            print(f"  notes: {notes}")

    async def call_tool(
        self,
        name: str,
        arguments: Dict[str, Any],
        timeout: Optional[float] = None,
    ):
        if self._session is None:
            raise RuntimeError("MCP session is not initialized")
        timeout = timeout or self.call_timeout
        return await asyncio.wait_for(
            self._session.call_tool(
                name,
                arguments,
                read_timeout_seconds=timeout,
            ),
            timeout=timeout,
        )

    @staticmethod
    def structured(result) -> Dict[str, Any]:
        if getattr(result, "is_error", False):
            raise RuntimeError("MCP tool returned isError=true")
        return result.structured_content or {}

    def test_data_files(self) -> bool:
        required_files = ["dev.csv", "test.csv", "train.csv"]
        missing_files = [
            name for name in required_files if not (EXAMPLES_DIR / name).is_file()
        ]
        success = not missing_files
        self.log_test(
            "test_data_files",
            "passed" if success else "failed",
            details={
                "examples_dir": str(EXAMPLES_DIR),
                "missing_files": missing_files,
            },
            error=f"Missing files: {missing_files}" if missing_files else "",
        )
        return success

    async def test_initialization(self, initialization) -> bool:
        try:
            details = initialization.model_dump(mode="json")
            self.log_test(
                "mcp_initialize",
                "passed",
                notes="Official MCP stdio initialize completed",
                details=details,
            )
            return True
        except Exception as exc:
            self.log_test("mcp_initialize", "failed", error=str(exc))
            return False

    async def test_tool_discovery(self) -> bool:
        try:
            listing = await asyncio.wait_for(
                self._session.list_tools(),
                timeout=self.call_timeout,
            )
            tools = listing.tools
            names = sorted(tool.name for tool in tools)
            discovered = set(names)
            missing = sorted(EXPECTED_TOOL_NAMES - discovered)
            unexpected = sorted(discovered - EXPECTED_TOOL_NAMES)
            success = discovered == EXPECTED_TOOL_NAMES
            self.results["tool_count"] = len(names)
            self.log_test(
                "tool_discovery",
                "passed" if success else "failed",
                notes=f"Discovered {len(names)} tools",
                error=(
                    f"Missing tools: {missing}; unexpected tools: {unexpected}"
                    if missing or unexpected
                    else ""
                ),
                details={
                    "tool_count": len(names),
                    "tools": names,
                    "missing_required_tools": missing,
                    "unexpected_tools": unexpected,
                },
            )
            return success
        except Exception as exc:
            self.log_test("tool_discovery", "failed", error=str(exc))
            return False

    async def test_job_manager(self) -> bool:
        try:
            result = await self.call_tool("list_jobs", {})
            payload = self.structured(result)
            success = payload.get("status") == "success"
            self.log_test(
                "job_manager_init",
                "passed" if success else "failed",
                notes=f"list_jobs returned status={payload.get('status')}",
                details=payload,
            )
            return success
        except Exception as exc:
            self.log_test("job_manager_init", "failed", error=str(exc))
            return False

    async def test_extract_embeddings_tool(self) -> bool:
        output_file = self.run_root / "sync-embeddings.npy"
        try:
            result = await self.call_tool(
                "extract_dna_embeddings",
                {
                    "input_file": str(EXAMPLES_DIR / "dev.csv"),
                    "output_file": str(output_file),
                    "batch_size": 2,
                    "pooling": "mean",
                    "max_seq_length": 32,
                    "device": "cpu",
                },
            )
            payload = self.structured(result)
            artifact = inspect_npy_artifact(
                output_file,
                EXPECTED_EMBEDDING_SHAPE,
            )
            success = (
                payload.get("status") == "success"
                and artifact is not None
                and payload.get("num_sequences") == EXPECTED_SEQUENCE_COUNT
            )
            if artifact:
                self.results["artifacts"].append(artifact)
            self.log_test(
                "extract_embeddings",
                "passed" if success else "failed",
                notes=f"shape={artifact['shape'] if artifact else None}",
                error="" if success else f"invalid payload/artifact: {payload}",
                details={"payload": payload, "artifact": artifact},
            )
            return success
        except Exception as exc:
            self.log_test("extract_embeddings", "failed", error=str(exc))
            return False

    async def test_submit_job_workflow(self) -> bool:
        job_id = None
        try:
            submitted = await self.call_tool(
                "submit_dna_embeddings",
                {
                    "input_file": str(EXAMPLES_DIR / "dev.csv"),
                    "output_dir": str(self.run_root / "async-output"),
                    "batch_size": 2,
                    "pooling": "mean",
                    "max_seq_length": 32,
                    "device": "cpu",
                },
            )
            submitted_payload = self.structured(submitted)
            job_id = submitted_payload.get("job_id")
            if not job_id:
                raise RuntimeError(f"job_id unavailable: {submitted_payload}")

            terminal_payload = await self.wait_for_terminal_status(job_id)

            terminal_status = terminal_payload.get("status")
            result_payload = {}
            log_payload = {}
            try:
                result_response = await self.call_tool(
                    "get_job_result",
                    {"job_id": job_id},
                )
                result_payload = self.structured(result_response)
            except Exception as exc:
                result_payload = {"status": "error", "error": str(exc)}
            try:
                log_response = await self.call_tool(
                    "get_job_log",
                    {"job_id": job_id, "tail": 50},
                )
                log_payload = self.structured(log_response)
            except Exception as exc:
                log_payload = {"status": "error", "error": str(exc)}

            combined = {
                "status": terminal_status,
                "result": result_payload,
                "log": log_payload,
            }
            success = job_inspection_succeeded(combined)
            artifacts = []
            if success:
                for value in result_payload.get("output_files", {}).values():
                    artifact = inspect_npy_artifact(
                        Path(value),
                        EXPECTED_EMBEDDING_SHAPE,
                    )
                    if artifact:
                        artifacts.append(artifact)
                        self.results["artifacts"].append(artifact)
            self.log_test(
                "submit_job_workflow",
                "passed" if success else "failed",
                notes=(
                    f"job_id={job_id} terminal_status={terminal_status} "
                    f"log_lines={log_payload.get('total_lines')}"
                ),
                error="" if success else f"job result was not successful: {combined}",
                details={
                    "submitted": submitted_payload,
                    "terminal": terminal_payload,
                    "result": result_payload,
                    "log_total_lines": log_payload.get("total_lines"),
                    "artifacts": artifacts,
                },
            )
            return success
        except Exception as exc:
            self.log_test(
                "submit_job_workflow",
                "failed",
                error=str(exc),
                details={"job_id": job_id},
            )
            return False

    async def wait_for_terminal_status(self, job_id: str) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.job_timeout
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(
                    f"job {job_id} did not reach a terminal state in "
                    f"{self.job_timeout}s"
                )
            try:
                status_result = await self.call_tool(
                    "get_job_status",
                    {"job_id": job_id},
                    timeout=min(30, remaining),
                )
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    f"job {job_id} did not reach a terminal state in "
                    f"{self.job_timeout}s"
                ) from exc
            payload = self.structured(status_result)
            if payload.get("status") in {
                "completed",
                "failed",
                "cancelled",
            }:
                return payload
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(
                    f"job {job_id} did not reach a terminal state in "
                    f"{self.job_timeout}s"
                )
            await asyncio.sleep(min(0.5, remaining))

    async def test_error_contract(self) -> bool:
        async def rejected(tool: str, arguments: Dict[str, Any]) -> bool:
            try:
                result = await self.call_tool(tool, arguments, timeout=30)
            except Exception:
                return False
            return bool(getattr(result, "is_error", False))

        try:
            invalid_tail = await rejected(
                "get_job_log",
                {"job_id": "deadbeef", "tail": -1},
            )
            invalid_pooling = await rejected(
                "extract_dna_embeddings",
                {
                    "input_file": str(EXAMPLES_DIR / "dev.csv"),
                    "pooling": "invalid",
                    "device": "cpu",
                },
            )
            success = invalid_tail and invalid_pooling
            self.log_test(
                "mcp_error_contract",
                "passed" if success else "failed",
                notes="Invalid numeric and enum arguments rejected at MCP boundary",
                error="" if success else "One or more invalid calls were accepted",
                details={
                    "invalid_tail_rejected": invalid_tail,
                    "invalid_pooling_rejected": invalid_pooling,
                },
            )
            return success
        except Exception as exc:
            self.log_test("mcp_error_contract", "failed", error=str(exc))
            return False

    def server_environment(self) -> Dict[str, str]:
        env = os.environ.copy()
        env.update(
            {
                "DNABERT2_JOBS_DIR": str(self.jobs_dir),
                "TMPDIR": str(self.temp_dir),
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "NVIDIA_VISIBLE_DEVICES": "",
            }
        )
        if not env.get("HF_HOME"):
            env["HF_HOME"] = "/data1024/macromnex/cache/huggingface"
        if Path(env["HF_HOME"]).is_dir():
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")
        return env

    async def run_wire_tests(self) -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(self.server_path)],
            env=self.server_environment(),
            cwd=str(MCP_ROOT),
        )
        stderr_path = Path(self.results["server_stderr"])
        with stderr_path.open("w") as errlog:
            async with stdio_client(params, errlog=errlog) as streams:
                async with ClientSession(*streams) as session:
                    self._session = session
                    initialization = await asyncio.wait_for(
                        session.initialize(),
                        timeout=self.call_timeout,
                    )
                    await self.test_initialization(initialization)
                    await self.test_job_manager()
                    await self.test_tool_discovery()
                    await self.test_extract_embeddings_tool()
                    await self.test_submit_job_workflow()
                    await self.test_error_contract()
                    self._session = None

    def run_all_tests(self) -> Dict[str, Any]:
        print(f"DNABERT-2 MCP Integration Tests\nServer: {self.server_path}\n")
        self.test_data_files()
        try:
            asyncio.run(
                asyncio.wait_for(
                    self.run_wire_tests(),
                    timeout=self.wire_timeout,
                )
            )
        except Exception as exc:
            self.log_test(
                "mcp_initialize",
                "failed",
                error=f"wire test session failed: {exc}",
            )

        tests = self.results["tests"]
        passed = sum(item["status"] == "passed" for item in tests.values())
        failed = sum(item["status"] == "failed" for item in tests.values())
        skipped = sum(item["status"] == "skipped" for item in tests.values())
        total = passed + failed + skipped
        pass_rate = (passed / total * 100) if total else 0
        self.results["summary"] = {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "pass_rate": f"{pass_rate:.1f}%",
            "ready_for_production": failed == 0 and passed == total and total > 0,
        }
        print("\n" + json.dumps(self.results["summary"], indent=2))
        return self.results

    def save_report(self, output_path: Path) -> None:
        output_path = output_path.resolve()
        if not output_path.is_relative_to(STORAGE_ROOT):
            raise ValueError(f"report path is outside {STORAGE_ROOT}: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary_path.write_text(json.dumps(self.results, indent=2) + "\n")
        temporary_path.replace(output_path)
        print(f"Report: {output_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run DNABERT-2 MCP integration tests over stdio."
    )
    parser.add_argument("--server", type=Path, default=SERVER_PATH)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path(os.environ.get("DNABERT2_INTEGRATION_RUN_ROOT", DEFAULT_RUN_ROOT)),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.environ.get("DNABERT2_INTEGRATION_OUTPUT", DEFAULT_OUTPUT)),
    )
    parser.add_argument("--call-timeout", type=float, default=180)
    parser.add_argument("--job-timeout", type=float, default=300)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.run_root.resolve().is_relative_to(STORAGE_ROOT):
        print(
            f"error: run root must be under {STORAGE_ROOT}: {args.run_root}",
            file=sys.stderr,
        )
        return 2
    runner = MCPTestRunner(
        args.server,
        args.run_root,
        call_timeout=args.call_timeout,
        job_timeout=args.job_timeout,
    )
    try:
        results = runner.run_all_tests()
        return 0 if results["summary"]["ready_for_production"] else 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        runner.results["issues"].append(str(exc))
        print(f"runner failed: {exc}", file=sys.stderr)
        return 1
    finally:
        runner.save_report(args.output)


if __name__ == "__main__":
    raise SystemExit(main())
