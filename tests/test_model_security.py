"""Supply-chain regressions for BUG-DNABERT2-018."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_REVISION = "7bce263b15377fc15361f52cfab88f8b586abda0"
HF_HOME = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
PINNED_SNAPSHOT = (
    HF_HOME
    / "hub"
    / "models--zhihan1996--DNABERT-2-117M"
    / "snapshots"
    / MODEL_REVISION
)


def test_snapshot_hash_verification_detects_tampering(tmp_path):
    from scripts.lib.model_security import (
        ModelSecurityError,
        verify_snapshot_hashes,
    )

    config = tmp_path / "config.json"
    config.write_text('{"model_type": "bert"}\n')
    expected = hashlib.sha256(config.read_bytes()).hexdigest()
    manifest = {"config.json": expected}

    assert verify_snapshot_hashes(tmp_path, manifest) == manifest

    config.write_text('{"model_type": "tampered"}\n')
    with pytest.raises(ModelSecurityError, match="checksum mismatch"):
        verify_snapshot_hashes(tmp_path, manifest)


def test_model_directory_must_be_under_approved_root(monkeypatch, tmp_path):
    from scripts.lib.model_security import ModelSecurityError, validate_model_directory

    allowed = tmp_path / "allowed"
    unapproved = tmp_path / "unapproved" / "model"
    allowed.mkdir()
    unapproved.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (unapproved / name).write_bytes(b"controlled")
    monkeypatch.setenv("DNABERT2_MODEL_ROOTS", str(allowed))

    with pytest.raises(ModelSecurityError, match="approved model root"):
        validate_model_directory(unapproved, require_safetensors=True)


def test_model_directory_requires_safetensors(monkeypatch, tmp_path):
    from scripts.lib.model_security import ModelSecurityError, validate_model_directory

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n")
    (model / "tokenizer.json").write_text("{}\n")
    (model / "pytorch_model.bin").write_bytes(b"pickle")
    monkeypatch.setenv("DNABERT2_MODEL_ROOTS", str(tmp_path))

    with pytest.raises(ModelSecurityError, match="model.safetensors"):
        validate_model_directory(model, require_safetensors=True)


@pytest.mark.skipif(not PINNED_SNAPSHOT.is_dir(), reason="pinned snapshot missing")
def test_pinned_snapshot_is_complete_and_verified():
    from scripts.lib.model_security import pinned_model_path, verify_pinned_snapshot

    path = pinned_model_path()
    assert path == PINNED_SNAPSHOT
    verified = verify_pinned_snapshot(path)
    assert verified["pytorch_model.bin"] == (
        "7ff39ec77a484dd01070a41bfd6e95cdd7247bec80fe357ab43a4be33687aeba"
    )
