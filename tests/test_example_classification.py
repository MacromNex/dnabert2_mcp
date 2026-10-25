"""Regression coverage for BUG-DNABERT2-033."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = PROJECT_ROOT / "examples" / "use_case_2_sequence_classification.py"
PREDICTION_EXAMPLE_PATH = (
    PROJECT_ROOT / "examples" / "use_case_4_predict_sequence.py"
)
EXAMPLE_README = PROJECT_ROOT / "examples" / "README.md"


def load_example():
    spec = importlib.util.spec_from_file_location(
        "example_sequence_classification",
        EXAMPLE_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_prediction_example():
    spec = importlib.util.spec_from_file_location(
        "example_sequence_prediction",
        PREDICTION_EXAMPLE_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_split_files(root: Path) -> None:
    root.mkdir(parents=True)
    for name in ("train", "dev", "test"):
        (root / f"{name}.csv").write_text(
            "sequence,label\nACGT,0\nTGCA,1\n"
        )


class FakeTokenizer:
    def save_pretrained(self, path):
        path = Path(path)
        (path / "tokenizer_config.json").write_text("{}\n")
        (path / "vocab.txt").write_text("A\nC\nG\nT\n")


class FakeModel:
    def save_pretrained(self, path, safe_serialization=True):
        path = Path(path)
        (path / "config.json").write_text('{"model_type": "bert"}\n')
        (path / "model.safetensors").write_text("fake-weights\n")


class FakeLoraModel(FakeModel):
    def merge_and_unload(self):
        return FakeModel()


def test_save_model_artifact_creates_predictor_verifiable_contract(
    monkeypatch,
    tmp_path,
):
    import scripts.classify_dna_sequences as classifier
    import scripts.predict_dna_sequences as predictor

    example = load_example()
    source_model = tmp_path / "source-model"
    source_model.mkdir()
    input_dir = tmp_path / "input"
    write_split_files(input_dir)
    monkeypatch.setattr(
        classifier,
        "resolve_model_reference",
        lambda _model_name: source_model,
    )
    args = SimpleNamespace(
        data_path=str(input_dir),
        use_lora=False,
        epochs=5,
        max_length=256,
        seed=123,
        learning_rate=0.0002,
    )

    manifest = example.save_model_artifact(
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        output_dir=tmp_path / "results",
        label_map={"0": 0, "1": 1},
        args=args,
        dataset_sizes={"train": 2, "dev": 2, "test": 2},
        metrics={"test_accuracy": 0.5},
    )

    artifact_dir = tmp_path / "results" / "model"
    for name in (
        "config.json",
        "model.safetensors",
        "tokenizer_config.json",
        "vocab.txt",
        "label_map.json",
        "training_metadata.json",
        "artifact_manifest.json",
    ):
        assert (artifact_dir / name).is_file(), name
    assert manifest["verified"] is True
    assert predictor.verify_artifact_manifest(artifact_dir)["verified"] is True
    metadata = (artifact_dir / "training_metadata.json").read_text()
    assert '"test_accuracy": 0.5' in metadata
    metadata_payload = json.loads(metadata)
    assert metadata_payload["config"]["epochs"] == 5
    assert metadata_payload["config"]["max_length"] == 256
    assert metadata_payload["config"]["seed"] == 123
    assert metadata_payload["config"]["learning_rate"] == 0.0002


def test_save_model_artifact_handles_lora_and_noncontiguous_labels(
    monkeypatch,
    tmp_path,
):
    import scripts.classify_dna_sequences as classifier

    example = load_example()
    source_model = tmp_path / "source-model"
    source_model.mkdir()
    input_dir = tmp_path / "input"
    write_split_files(input_dir)
    monkeypatch.setattr(
        classifier,
        "resolve_model_reference",
        lambda _model_name: source_model,
    )
    args = SimpleNamespace(
        data_path=str(input_dir),
        use_lora=True,
        epochs=1,
        max_length=32,
        seed=7,
        learning_rate=0.0001,
    )

    manifest = example.save_model_artifact(
        model=FakeLoraModel(),
        tokenizer=FakeTokenizer(),
        output_dir=tmp_path / "results",
        label_map={"0": 10, "1": 20},
        args=args,
        dataset_sizes={"train": 2, "dev": 2, "test": 2},
        metrics={"eval_accuracy": 0.5},
    )

    metadata = json.loads(
        (tmp_path / "results" / "model" / "training_metadata.json").read_text()
    )
    assert manifest["model_type"] == "peft_merged"
    assert metadata["label_map"] == {"0": 10, "1": 20}
    assert metadata["config"]["use_lora"] is True


def test_example_main_calls_artifact_save(monkeypatch, tmp_path):
    example = load_example()
    frames = {
        split: pd.DataFrame(
            {"sequence": ["ACGT", "TGCA"], "label": [0, 1]}
        )
        for split in ("train", "dev", "test")
    }
    captured = {}

    class FakeTrainer:
        model = FakeModel()

    def fake_save_model_artifact(**kwargs):
        captured.update(kwargs)
        artifact_dir = Path(kwargs["output_dir"]) / "model"
        artifact_dir.mkdir(parents=True)
        (artifact_dir / "artifact_manifest.json").write_text("{}\n")
        return {"artifact_dir": str(artifact_dir), "verified": True}

    monkeypatch.setattr(
        example,
        "load_data",
        lambda _path: (frames["train"], frames["dev"], frames["test"]),
    )
    monkeypatch.setattr(
        example,
        "load_model_and_tokenizer",
        lambda num_labels, use_lora: (FakeModel(), FakeTokenizer()),
    )
    monkeypatch.setattr(
        example,
        "train_model",
        lambda *args, **kwargs: FakeTrainer(),
    )
    monkeypatch.setattr(
        example,
        "evaluate_model",
        lambda *args, **kwargs: {"eval_accuracy": 0.5},
    )
    monkeypatch.setattr(example, "save_model_artifact", fake_save_model_artifact)

    example.main(
        [
            "--data_path",
            str(tmp_path / "data"),
            "--epochs",
            "1",
            "--max_length",
            "8",
            "--output_dir",
            str(tmp_path / "results"),
        ]
    )

    assert captured
    assert captured["dataset_sizes"] == {"train": 2, "dev": 2, "test": 2}
    assert captured["metrics"]["eval_accuracy"] == 0.5
    results_text = (tmp_path / "results" / "test_results.txt").read_text()
    assert str(tmp_path / "results" / "model") in results_text


def test_example_readme_documents_actual_splits_and_artifact():
    readme = EXAMPLE_README.read_text()

    assert "`train.csv`: 12 DNA sequences" in readme
    assert "`dev.csv`: 4 DNA sequences" in readme
    assert "`test.csv`: 4 DNA sequences" in readme
    assert "`results/model/`" in readme
    assert "DNABERT2_MODEL_ROOTS" in readme
    assert "--model_path ../results/model" in readme
    assert "100 DNA sequences" not in readme


def test_prediction_example_invalid_path_never_falls_back(monkeypatch, tmp_path):
    example = load_prediction_example()
    fallback_calls = []

    def forbidden_base_model(*args, **kwargs):
        fallback_calls.append((args, kwargs))
        raise AssertionError("base model fallback must not run")

    monkeypatch.setattr(
        example,
        "resolve_model_reference",
        forbidden_base_model,
    )

    with pytest.raises(Exception):
        example.load_model_and_tokenizer(tmp_path / "missing-model")

    assert fallback_calls == []


def test_prediction_example_loads_fine_tuned_remote_code(monkeypatch, tmp_path):
    example = load_prediction_example()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    calls = {}

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls["model"] = (path, kwargs)
            return object()

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls["tokenizer"] = (path, kwargs)
            return object()

    monkeypatch.setattr(
        example,
        "validate_model_directory",
        lambda path, require_safetensors: model_dir.resolve(),
    )
    monkeypatch.setattr(
        example,
        "AutoModelForSequenceClassification",
        FakeAutoModel,
    )
    monkeypatch.setattr(example, "AutoTokenizer", FakeAutoTokenizer)

    model, tokenizer = example.load_model_and_tokenizer(model_dir)

    assert model is not None and tokenizer is not None
    assert calls["model"][1]["trust_remote_code"] is True
    assert calls["tokenizer"][1]["trust_remote_code"] is True


def test_prediction_example_maps_model_indices_to_original_labels():
    example = load_prediction_example()

    assert example.map_class_index(0, {"0": 10, "1": 20}) == 10
    assert example.map_class_index(1, {"0": 10, "1": 20}) == 20
    assert example.map_class_index(1, None) == 1


def test_prediction_example_rejects_missing_label_key():
    example = load_prediction_example()

    with pytest.raises(ValueError, match="label_map"):
        example.map_class_index(1, {"0": 10})


def test_prediction_example_rejects_class_count_mismatch():
    example = load_prediction_example()

    with pytest.raises(ValueError, match="class"):
        example.validate_class_mapping(2, {"0": 10})
    example.validate_class_mapping(2, {"0": 10, "1": 20})


def test_prediction_example_no_input_exits_nonzero(tmp_path):
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            str(PREDICTION_EXAMPLE_PATH),
            "--model_path",
            str(tmp_path / "model"),
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert result.returncode != 0
    assert "Must provide either --sequence or --file" in result.stdout + result.stderr
