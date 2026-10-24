"""Pin and validate the executable DNABERT-2 model artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable


MODULE_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).with_name("model_manifest.json")


class ModelSecurityError(RuntimeError):
    """The requested model cannot be loaded under the security policy."""


def _manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_snapshot_hashes(root: Path, expected: dict[str, str]) -> dict[str, str]:
    root = Path(root).resolve(strict=True)
    verified = {}
    for filename, expected_hash in expected.items():
        path = root / filename
        if not path.is_file():
            raise ModelSecurityError(f"required model file is missing: {path}")
        actual_hash = _sha256(path)
        if actual_hash != expected_hash:
            raise ModelSecurityError(
                f"checksum mismatch for {path}: expected {expected_hash}, got {actual_hash}"
            )
        verified[filename] = actual_hash
    return verified


def _hf_cache_root() -> Path:
    explicit = os.environ.get("HF_HUB_CACHE")
    if explicit:
        return Path(explicit).expanduser().resolve()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return (Path(hf_home).expanduser() / "hub").resolve()
    return (Path.home() / ".cache" / "huggingface" / "hub").resolve()


def pinned_model_path() -> Path:
    manifest = _manifest()
    configured = os.environ.get("DNABERT2_MODEL_PATH")
    if configured:
        path = Path(configured).expanduser().resolve(strict=True)
    else:
        repo_dir = "models--" + manifest["model_id"].replace("/", "--")
        path = _hf_cache_root() / repo_dir / "snapshots" / manifest["revision"]
        if not path.is_dir():
            try:
                from huggingface_hub import snapshot_download

                path = Path(
                    snapshot_download(
                        repo_id=manifest["model_id"],
                        revision=manifest["revision"],
                        cache_dir=str(_hf_cache_root()),
                        allow_patterns=list(manifest["files"]),
                    )
                ).resolve(strict=True)
            except Exception as exc:
                raise ModelSecurityError(
                    f"pinned model snapshot is unavailable at {path}: {exc}"
                ) from exc
    verify_pinned_snapshot(path)
    return path


def verify_pinned_snapshot(path: Path) -> dict[str, str]:
    manifest = _manifest()
    return verify_snapshot_hashes(path, manifest["files"])


def _approved_roots() -> list[Path]:
    roots = [(MODULE_ROOT / "models").resolve()]
    extra = os.environ.get("DNABERT2_MODEL_ROOTS", "")
    for raw in extra.split(os.pathsep):
        if raw.strip():
            roots.append(Path(raw).expanduser().resolve())
    return roots


def _is_under(path: Path, roots: Iterable[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


def validate_model_directory(
    model_path: str | Path,
    *,
    require_safetensors: bool = True,
) -> Path:
    path = Path(model_path).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ModelSecurityError(f"model path is not a directory: {path}")
    if not _is_under(path, _approved_roots()):
        raise ModelSecurityError(
            f"model path is outside an approved model root: {path}"
        )
    if not (path / "config.json").is_file():
        raise ModelSecurityError(f"model config.json is missing: {path}")
    if not any(
        (path / name).is_file()
        for name in ("tokenizer.json", "tokenizer_config.json")
    ):
        raise ModelSecurityError(f"model tokenizer metadata is missing: {path}")
    if require_safetensors and not (path / "model.safetensors").is_file():
        raise ModelSecurityError(
            f"model.safetensors is required for local checkpoints: {path}"
        )
    return path


def resolve_model_reference(
    model_name: str | Path | None,
    *,
    require_safetensors: bool = False,
) -> str:
    manifest = _manifest()
    if model_name is None or str(model_name) in {
        manifest["model_id"],
        manifest["revision"],
    }:
        return str(pinned_model_path())
    return str(
        validate_model_directory(
            model_name,
            require_safetensors=require_safetensors,
        )
    )
