"""End-to-end stdio regression for BUG-DNABERT2-014."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER = PROJECT_ROOT / "src" / "server.py"
HF_HOME = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
MODEL_CACHE = (
    HF_HOME
    / "hub"
    / "models--zhihan1996--DNABERT-2-117M"
    / "snapshots"
    / "7bce263b15377fc15361f52cfab88f8b586abda0"
)


@pytest.mark.skipif(not MODEL_CACHE.is_dir(), reason="pinned model cache is unavailable")
def test_sync_embedding_keeps_stdio_clean(capfd, tmp_path):
    input_file = tmp_path / "input.csv"
    input_file.write_text(
        "sequence\nACGTTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC\n"
    )
    server_stderr = tmp_path / "server.stderr.log"
    env = os.environ.copy()
    env.update(
        {
            "HF_HOME": str(HF_HOME),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "NVIDIA_VISIBLE_DEVICES": "",
        }
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env=env,
        cwd=str(PROJECT_ROOT),
    )

    async def invoke():
        with server_stderr.open("w") as errlog:
            async with stdio_client(params, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await asyncio.wait_for(
                        session.call_tool(
                            "extract_dna_embeddings",
                            {
                                "input_file": str(input_file),
                                "output_file": str(tmp_path / "embeddings.npy"),
                                "pooling": "mean",
                                "device": "cpu",
                            },
                            read_timeout_seconds=180,
                        ),
                        timeout=180,
                    )
                    return result

    result = asyncio.run(invoke())
    captured = capfd.readouterr()
    payload = result.model_dump(mode="json")
    assert payload["structured_content"]["status"] == "success"
    assert "Failed to parse JSONRPC" not in captured.out
    assert "Failed to parse JSONRPC" not in captured.err
    assert "Loading DNABERT-2 model" in server_stderr.read_text()


@pytest.mark.skipif(not MODEL_CACHE.is_dir(), reason="pinned model cache is unavailable")
def test_async_job_uses_installed_runtime(tmp_path):
    input_file = tmp_path / "input.csv"
    input_file.write_text(
        "sequence\nACGTTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC\n"
    )
    output_file = tmp_path / "embeddings.npy"
    env = os.environ.copy()
    env.update(
        {
            "HF_HOME": str(HF_HOME),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PATH": "/usr/bin:/bin",
            "CUDA_VISIBLE_DEVICES": "",
            "NVIDIA_VISIBLE_DEVICES": "",
        }
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env=env,
        cwd=str(PROJECT_ROOT),
    )

    async def invoke():
        with (tmp_path / "server.stderr.log").open("w") as errlog:
            async with stdio_client(params, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    submitted = await session.call_tool(
                        "submit_dna_embeddings",
                        {
                            "input_file": str(input_file),
                            "output_dir": str(output_file),
                            "pooling": "mean",
                            "device": "cpu",
                        },
                        read_timeout_seconds=30,
                    )
                    job_id = submitted.structured_content["job_id"]
                    deadline = time.monotonic() + 180
                    while time.monotonic() < deadline:
                        status = await session.call_tool(
                            "get_job_status",
                            {"job_id": job_id},
                            read_timeout_seconds=15,
                        )
                        state = status.structured_content["status"]
                        if state in {"completed", "failed", "cancelled"}:
                            return state, job_id
                        await asyncio.sleep(0.25)
                    return "timeout", job_id

    status, job_id = asyncio.run(invoke())
    assert status == "completed", job_id
    assert output_file.is_file()
    assert np.load(output_file).shape == (1, 768)
