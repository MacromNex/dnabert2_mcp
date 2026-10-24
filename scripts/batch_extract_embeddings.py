#!/usr/bin/env python3
"""Extract embeddings for every supplied sequence file in one background job."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path

from extract_dna_embeddings import run_extract_dna_embeddings


def run_batch_extract_embeddings(
    input_files: list[str],
    output_dir: str,
    batch_size: int = 32,
    pooling: str = "cls",
    max_length: int = 100,
    device: str | None = None,
    validate_sequences: bool = True,
) -> dict:
    """Run every input and persist a per-file batch manifest."""
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    entries = []
    errors = []

    for index, input_file in enumerate(input_files, start=1):
        input_path = Path(input_file)
        output_file = output_root / f"{index:03d}_{input_path.stem}.npy"
        entry = {
            "input_file": str(input_path.resolve()),
            "output_file": str(output_file.resolve()),
            "status": "failed",
            "error": None,
        }
        try:
            kwargs = {
                "input_file": str(input_path),
                "output_file": str(output_file),
                "batch_size": batch_size,
                "pooling": pooling,
                "max_length": max_length,
                "validate_sequences": validate_sequences,
            }
            if device is not None:
                kwargs["device"] = device
            result = run_extract_dna_embeddings(**kwargs)
            entry["num_sequences"] = result["metadata"]["num_sequences"]
            entry["status"] = "completed"
        except Exception as exc:
            entry["error"] = str(exc)
            errors.append({"input_file": str(input_path), "error": str(exc)})
        entries.append(entry)

    result = {
        "status": "completed" if not errors else "failed",
        "input_count": len(input_files),
        "completed_count": sum(
            entry["status"] == "completed" for entry in entries
        ),
        "failed_count": len(errors),
        "files": entries,
        "errors": errors,
    }
    manifest_path = output_root / "batch_manifest.json"
    if manifest_path.is_symlink():
        raise RuntimeError(f"refusing to overwrite symlinked manifest: {manifest_path}")
    result["manifest_file"] = str(manifest_path)
    temp_path = manifest_path.with_name(
        f".{manifest_path.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        temp_path.write_text(json.dumps(result, indent=2) + "\n")
        os.replace(temp_path, manifest_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    if errors:
        raise RuntimeError(
            f"batch completed with {len(errors)} failed file(s); see {manifest_path}"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_files", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--pooling", choices=["cls", "mean", "max"], default="cls")
    parser.add_argument("--max_length", type=int, default=100)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    parser.add_argument(
        "--validate_sequences",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    result = run_batch_extract_embeddings(
        input_files=args.input_files,
        output_dir=args.output,
        batch_size=args.batch_size,
        pooling=args.pooling,
        max_length=args.max_length,
        device=args.device,
        validate_sequences=args.validate_sequences,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
