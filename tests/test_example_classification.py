"""Regression coverage for BUG-DNABERT2-033."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = PROJECT_ROOT / "examples" / "use_case_2_sequence_classification.py"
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
    assert "100 DNA sequences" not in readme
