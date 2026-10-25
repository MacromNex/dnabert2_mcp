"""Wire-schema boundary regressions for BUG-DNABERT2-029."""

from __future__ import annotations

import asyncio

import pytest


def tool_schema(name):
    from src import server

    tools = {
        tool.name: tool
        for tool in asyncio.run(server.mcp.list_tools())
    }
    return tools[name].parameters


def property_schema(name, field):
    return tool_schema(name)["properties"][field]


def test_job_and_log_schema_bounds():
    job_id = property_schema("get_job_log", "job_id")
    tail = property_schema("get_job_log", "tail")

    assert job_id["pattern"] == "^[0-9a-f]{8}$"
    assert tail["minimum"] == 0
    assert tail["maximum"] == 1000


def test_model_control_schema_bounds_and_enums():
    pooling = property_schema("extract_dna_embeddings", "pooling")
    batch_size = property_schema("extract_dna_embeddings", "batch_size")
    max_length = property_schema("extract_dna_embeddings", "max_seq_length")
    sequence = property_schema("predict_dna_sequences", "sequence")

    assert pooling["enum"] == ["cls", "mean", "max"]
    assert batch_size["minimum"] == 1
    assert batch_size["maximum"] == 512
    assert max_length["minimum"] == 1
    assert max_length["maximum"] == 512
    assert any(item.get("maxLength") == 100000 for item in sequence["anyOf"])


def test_batch_and_classification_schema_bounds():
    input_files = property_schema("submit_batch_dna_embeddings", "input_files")
    epochs = property_schema("submit_dna_classification", "epochs")
    learning_rate = property_schema("submit_dna_classification", "learning_rate")
    seed = property_schema("submit_dna_classification", "seed")
    device = property_schema("submit_dna_classification", "device")

    assert input_files["minItems"] == 1
    assert input_files["maxItems"] == 100
    assert epochs["minimum"] == 1
    assert epochs["maximum"] == 100
    assert learning_rate["exclusiveMinimum"] == 0
    assert learning_rate["maximum"] == 1
    assert seed["minimum"] == 0
    assert seed["maximum"] == 4294967295
    assert any(
        item.get("enum") == ["auto", "cuda", "cpu"]
        for item in device["anyOf"]
    )


def test_invalid_boundaries_are_rejected_before_business_logic():
    from src import server

    async def invoke():
        with pytest.raises(Exception):
            await server.mcp.call_tool(
                "get_job_log",
                {"job_id": "deadbeef", "tail": -1},
            )
        with pytest.raises(Exception):
            await server.mcp.call_tool(
                "extract_dna_embeddings",
                {
                    "input_file": "/tmp/not-read.csv",
                    "batch_size": 0,
                },
            )
        with pytest.raises(Exception):
            await server.mcp.call_tool(
                "submit_batch_dna_embeddings",
                {"input_files": ["x.csv"] * 101},
            )

    asyncio.run(invoke())
