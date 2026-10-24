"""Regression tests for BUG-DNABERT2-003/004/015."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class RecordingTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, sequences, **kwargs):
        if isinstance(sequences, str):
            sequences = [sequences]
        self.calls.append({"count": len(sequences), **kwargs})
        length = min(int(kwargs.get("max_length", 3)), 3)
        return {
            "input_ids": torch.ones((len(sequences), length), dtype=torch.long),
            "attention_mask": torch.ones((len(sequences), length), dtype=torch.long),
        }

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "tokenizer.json").write_text("{}\n")
        (path / "tokenizer_config.json").write_text("{}\n")


class SavingClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = type("Config", (), {"num_labels": 2})()

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        batch = input_ids.shape[0]
        logits = torch.zeros((batch, 2))
        logits[:, 1] = 2.0
        return type("Outputs", (), {"logits": logits})()

    def save_pretrained(self, path, safe_serialization=True):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text('{"model_type": "bert"}\n')
        (path / "model.safetensors").write_text("safe tensors\n")


def write_split(path: Path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence", "label"])
        writer.writerows(rows)


def write_disjoint_data(root: Path):
    write_split(
        root / "train.csv",
        [("ACGT", 0), ("TGCA", 1), ("AAAA", 0), ("CCCC", 1)],
    )
    write_split(root / "dev.csv", [("GGGG", 0), ("TTTT", 1)])
    write_split(root / "test.csv", [("ACAC", 0), ("TGTG", 1)])


class FakeTrainer:
    def __init__(self, model, captured_training_args, **kwargs):
        self.model = model
        self.captured_training_args = captured_training_args
        self.model = model

    def train(self):
        return None

    def evaluate(self, dataset):
        return {"eval_accuracy": 0.5}

    def predict(self, dataset):
        return type(
            "Prediction",
            (),
            {
                "predictions": np.array([[0.0, 2.0], [2.0, 0.0]]),
                "label_ids": np.array([1, 1]),
            },
        )()


def patch_training(monkeypatch, classifier, model, tokenizer):
    captured_args = {}

    monkeypatch.setattr(
        classifier,
        "load_classification_model",
        lambda **kwargs: (model, tokenizer),
    )
    monkeypatch.setattr(
        classifier,
        "create_datasets",
        lambda *args, **kwargs: ([0, 1], [0, 1], [0, 1]),
    )
    monkeypatch.setattr(classifier, "DataCollatorWithPadding", lambda tokenizer: None)
    monkeypatch.setattr(
        classifier,
        "TrainingArguments",
        lambda **kwargs: captured_args.update(kwargs) or object(),
    )
    monkeypatch.setattr(
        classifier,
        "Trainer",
        lambda **kwargs: FakeTrainer(kwargs["model"], captured_args),
    )
    monkeypatch.setattr(classifier, "classification_report", lambda *args: "report")
    monkeypatch.setattr(classifier.torch.cuda, "is_available", lambda: False)
    return captured_args


def test_classification_rejects_cross_split_sequence_leakage(tmp_path):
    from scripts.classify_dna_sequences import load_classification_data

    write_split(tmp_path / "train.csv", [("ACGT", 0), ("TGCA", 1)])
    write_split(tmp_path / "dev.csv", [("ACGT", 0), ("GGGG", 1)])
    write_split(tmp_path / "test.csv", [("TGTG", 0), ("CCCC", 1)])

    with pytest.raises(ValueError, match="overlap|leak"):
        load_classification_data(tmp_path)


def test_classification_normalizes_case_for_split_leakage(tmp_path):
    from scripts.classify_dna_sequences import load_classification_data

    write_split(tmp_path / "train.csv", [("ACGT", 0), ("TGCA", 1)])
    write_split(tmp_path / "dev.csv", [("acgt", 0), ("GGGG", 1)])
    write_split(tmp_path / "test.csv", [("TGTG", 0), ("CCCC", 1)])

    with pytest.raises(ValueError, match="overlap|leak"):
        load_classification_data(tmp_path)


def test_bundled_splits_are_disjoint_and_balanced():
    sequences = {}
    labels = {}
    for split in ("train", "dev", "test"):
        rows = list(csv.DictReader((PROJECT_ROOT / "examples" / "data" / f"{split}.csv").open()))
        sequences[split] = {row["sequence"] for row in rows}
        labels[split] = {int(row["label"]) for row in rows}
        assert labels[split] == {0, 1}

    assert not (sequences["train"] & sequences["dev"])
    assert not (sequences["train"] & sequences["test"])
    assert not (sequences["dev"] & sequences["test"])


def test_classification_passes_seed_to_training(monkeypatch, tmp_path):
    import scripts.classify_dna_sequences as classifier

    write_disjoint_data(tmp_path)
    captured = patch_training(
        monkeypatch,
        classifier,
        SavingClassifier(),
        RecordingTokenizer(),
    )

    result = classifier.run_classify_dna_sequences(
        input_dir=tmp_path,
        output_dir=tmp_path / "output",
        config={"device": "cpu", "epochs": 1, "seed": 123},
    )

    assert captured["seed"] == 123
    assert captured["data_seed"] == 123
    assert result["metadata"]["seed"] == 123


def test_classification_saves_complete_loadable_artifact(monkeypatch, tmp_path):
    import scripts.classify_dna_sequences as classifier

    write_disjoint_data(tmp_path)
    patch_training(
        monkeypatch,
        classifier,
        SavingClassifier(),
        RecordingTokenizer(),
    )

    result = classifier.run_classify_dna_sequences(
        input_dir=tmp_path,
        output_dir=tmp_path / "output",
        config={"device": "cpu", "epochs": 1, "seed": 42},
    )

    artifact = Path(result["model_path"])
    assert artifact.name == "model"
    for name in (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "label_map.json",
        "training_metadata.json",
    ):
        assert (artifact / name).is_file(), name
    assert result["artifact_verified"] is True
    metadata = json.loads((artifact / "training_metadata.json").read_text())
    assert metadata["seed"] == 42
    assert metadata["num_labels"] == 2


def test_repeated_artifact_save_keeps_manifest_verifiable(monkeypatch, tmp_path):
    import scripts.classify_dna_sequences as classifier
    import scripts.predict_dna_sequences as predictor

    source = tmp_path / "source"
    source.mkdir()
    for name in (
        "configuration_bert.py",
        "bert_layers.py",
        "bert_padding.py",
        "flash_attn_triton.py",
    ):
        (source / name).write_text("# pinned code\n")
    monkeypatch.setattr(
        classifier,
        "resolve_model_reference",
        lambda model_name: str(source),
    )

    output = tmp_path / "output"
    kwargs = {
        "model": SavingClassifier(),
        "tokenizer": RecordingTokenizer(),
        "output_dir": output,
        "label_map": {"0": 0, "1": 1},
        "config": {
            "model_name": "fixture",
            "seed": 42,
            "use_lora": False,
        },
        "dataset_sizes": {"train": 1, "dev": 1, "test": 1},
        "metrics": {"test_accuracy": 0.5},
        "input_dir": tmp_path,
    }
    for split in ("train", "dev", "test"):
        (tmp_path / f"{split}.csv").write_text("sequence,label\nACGT,0\n")

    classifier.save_classification_artifact(**kwargs)
    classifier.save_classification_artifact(**kwargs)

    manifest = predictor.verify_artifact_manifest(output / "model")
    assert manifest["verified"] is True
    assert "artifact_manifest.json" not in manifest["files"]


def test_classification_remaps_noncontiguous_labels(monkeypatch, tmp_path):
    import scripts.classify_dna_sequences as classifier

    write_split(
        tmp_path / "train.csv",
        [("ACGT", 0), ("TGCA", 2), ("AAAA", 0), ("CCCC", 2)],
    )
    write_split(tmp_path / "dev.csv", [("GGGG", 0), ("TTTT", 2)])
    write_split(tmp_path / "test.csv", [("ACAC", 0), ("TGTG", 2)])
    captured_targets = {}
    patch_training(
        monkeypatch,
        classifier,
        SavingClassifier(),
        RecordingTokenizer(),
    )

    def capture_datasets(train_df, dev_df, test_df, tokenizer, max_length):
        captured_targets["train"] = sorted(set(train_df["label"].tolist()))
        captured_targets["dev"] = sorted(set(dev_df["label"].tolist()))
        captured_targets["test"] = sorted(set(test_df["label"].tolist()))
        return [0, 1], [0, 1], [0, 1]

    monkeypatch.setattr(classifier, "create_datasets", capture_datasets)

    result = classifier.run_classify_dna_sequences(
        input_dir=tmp_path,
        output_dir=tmp_path / "output",
        config={"device": "cpu", "epochs": 1, "seed": 42},
    )

    assert captured_targets == {"train": [0, 1], "dev": [0, 1], "test": [0, 1]}
    assert result["metadata"]["label_map"] == {"0": 0, "1": 2}


def test_prediction_requires_an_explicit_model_artifact(monkeypatch):
    import scripts.predict_dna_sequences as predictor

    monkeypatch.setattr(
        predictor,
        "load_prediction_model",
        lambda *args, **kwargs: pytest.fail("base model loading must not run"),
    )

    with pytest.raises(ValueError, match="model_path"):
        predictor.run_predict_dna_sequences(sequence="ACGT")


def test_prediction_missing_checkpoint_does_not_fall_back(monkeypatch):
    import scripts.predict_dna_sequences as predictor
    from scripts.lib.model_security import ModelSecurityError

    monkeypatch.setattr(
        predictor.AutoModelForSequenceClassification,
        "from_pretrained",
        lambda *args, **kwargs: pytest.fail("model loading must not run"),
    )
    monkeypatch.setattr(
        predictor,
        "validate_model_directory",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ModelSecurityError("checkpoint rejected")
        ),
    )

    with pytest.raises(ModelSecurityError, match="checkpoint rejected"):
        predictor.load_prediction_model(
            model_path="/missing/model",
            config={"trust_remote_code": False},
        )


def test_prediction_rejects_tampered_artifact_manifest(monkeypatch, tmp_path):
    import scripts.predict_dna_sequences as predictor

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}\n")
    (model_dir / "label_map.json").write_text('{"0": 0, "1": 1}\n')
    (model_dir / "artifact_manifest.json").write_text(
        json.dumps(
            {
                "verified": True,
                "files": {
                    "config.json": {
                        "bytes": 3,
                        "sha256": "0" * 64,
                    }
                },
            }
        )
    )
    monkeypatch.setattr(
        predictor,
        "validate_model_directory",
        lambda *args, **kwargs: model_dir,
    )
    with pytest.raises(ValueError, match="manifest|checksum"):
        predictor.load_prediction_artifact(model_dir)


def test_artifact_verification_rejects_empty_custom_code(tmp_path):
    from scripts.classify_dna_sequences import verify_classification_artifact

    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "config.json").write_text(
        json.dumps(
            {
                "auto_map": {
                    "AutoModel": "bert_layers.BertModel",
                }
            }
        )
    )
    (artifact / "model.safetensors").write_text("weights\n")
    (artifact / "tokenizer_config.json").write_text("{}\n")
    (artifact / "tokenizer.json").write_text("")
    (artifact / "bert_layers.py").write_text("")
    (artifact / "label_map.json").write_text('{"0": 0, "1": 1}\n')
    (artifact / "training_metadata.json").write_text("{}\n")

    with pytest.raises(RuntimeError, match="empty"):
        verify_classification_artifact(artifact)


def test_artifact_verification_rejects_empty_auto_map(tmp_path):
    from scripts.classify_dna_sequences import verify_classification_artifact

    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "config.json").write_text('{"auto_map": {}}\n')
    (artifact / "model.safetensors").write_text("weights\n")
    (artifact / "tokenizer_config.json").write_text("{}\n")
    (artifact / "tokenizer.json").write_text("{}\n")
    (artifact / "label_map.json").write_text('{"0": 0, "1": 1}\n')
    (artifact / "training_metadata.json").write_text("{}\n")

    with pytest.raises(RuntimeError, match="auto_map|custom"):
        verify_classification_artifact(artifact)


def test_prediction_manifest_rejects_empty_tokenizer(monkeypatch, tmp_path):
    import scripts.predict_dna_sequences as predictor

    artifact = tmp_path / "model"
    artifact.mkdir()
    payloads = {
        "config.json": "{}\n",
        "model.safetensors": "weights\n",
        "tokenizer_config.json": "{}\n",
        "tokenizer.json": "",
        "label_map.json": '{"0": 0, "1": 1}\n',
        "training_metadata.json": "{}\n",
    }
    files = {}
    for name, payload in payloads.items():
        path = artifact / name
        path.write_text(payload)
        data = path.read_bytes()
        files[name] = {
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    (artifact / "artifact_manifest.json").write_text(
        json.dumps({"verified": True, "files": files})
    )
    monkeypatch.setattr(
        predictor,
        "validate_model_directory",
        lambda *args, **kwargs: artifact,
    )

    with pytest.raises(ValueError, match="empty|tokenizer"):
        predictor.load_prediction_artifact(artifact)


def test_prediction_applies_saved_label_map(monkeypatch, tmp_path):
    import scripts.predict_dna_sequences as predictor

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "label_map.json").write_text('{"0": 10, "1": 20}\n')
    monkeypatch.setattr(
        predictor,
        "validate_model_directory",
        lambda *args, **kwargs: model_dir,
    )
    monkeypatch.setattr(predictor, "verify_artifact_manifest", lambda path: {})
    monkeypatch.setattr(
        predictor,
        "AutoModelForSequenceClassification",
        type(
            "ModelFactory",
            (),
            {"from_pretrained": staticmethod(lambda *args, **kwargs: SavingClassifier())},
        ),
    )
    monkeypatch.setattr(
        predictor,
        "AutoTokenizer",
        type(
            "TokenizerFactory",
            (),
            {"from_pretrained": staticmethod(lambda *args, **kwargs: RecordingTokenizer())},
        ),
    )

    result = predictor.run_predict_dna_sequences(
        sequence="ACGT",
        model_path=str(model_dir),
        config={"device": "cpu", "trust_remote_code": False},
    )

    assert result["predictions"][0]["prediction"] == 20
    assert result["metadata"]["backend"] == "fine_tuned"
    assert result["metadata"]["label_map"] == {"0": 10, "1": 20}


def test_prediction_rejects_label_map_model_class_mismatch(monkeypatch):
    import scripts.predict_dna_sequences as predictor

    class ThreeClassClassifier(SavingClassifier):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"num_labels": 3})()

        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            batch = input_ids.shape[0]
            return type(
                "Outputs",
                (),
                {"logits": torch.tensor([[0.0, 0.0, 2.0]]).repeat(batch, 1)},
            )()

    monkeypatch.setattr(
        predictor,
        "load_prediction_artifact",
        lambda model_path: (Path(model_path), {"0": 0, "1": 1}),
    )
    monkeypatch.setattr(
        predictor,
        "load_prediction_model",
        lambda *args, **kwargs: (
            ThreeClassClassifier(),
            RecordingTokenizer(),
        ),
    )

    with pytest.raises(ValueError, match="label_map|class|logit"):
        predictor.run_predict_dna_sequences(
            sequence="ACGT",
            model_path="/fixture/model",
            config={"device": "cpu"},
        )


def test_model_output_class_count_prefers_classifier_width():
    import scripts.predict_dna_sequences as predictor

    model = torch.nn.Module()
    model.config = type("Config", (), {"num_labels": 2})()
    model.classifier = torch.nn.Linear(4, 3)

    assert predictor.model_output_class_count(model) == 3
