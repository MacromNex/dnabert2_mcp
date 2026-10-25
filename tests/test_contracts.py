"""Regressions for BUG-DNABERT2-009/010/011/016/017."""

from __future__ import annotations

import importlib
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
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


class RecordingModel(torch.nn.Module):
    def __init__(self, hidden=None):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.hidden = hidden

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        if self.hidden is not None:
            return (self.hidden,)
        batch, length = input_ids.shape
        return (torch.ones((batch, length, 4), dtype=torch.float32),)


class RecordingClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = type("Config", (), {"num_labels": 4})()

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        return type(
            "Outputs",
            (),
            {"logits": torch.tensor([[2.0, 0.0, 0.0, 0.0]])},
        )()


def test_euclidean_similarity_is_stable_and_identical_pair_is_one():
    from scripts.analyze_sequence_similarity import compute_similarity_matrix

    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    baseline = compute_similarity_matrix(vectors, "euclidean")
    with_outlier = compute_similarity_matrix(
        np.vstack([vectors, [100.0, 0.0]]),
        "euclidean",
    )

    assert baseline[0, 1] == pytest.approx(1.0)
    assert baseline[0, 2] == pytest.approx(1.0 / (1.0 + np.sqrt(2.0)))
    assert with_outlier[0, 2] == pytest.approx(baseline[0, 2])


def test_cls_and_mask_aware_mean_pooling(monkeypatch):
    from scripts.extract_dna_embeddings import extract_single_embedding

    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    model = RecordingModel(hidden)

    class PaddingTokenizer(RecordingTokenizer):
        def __call__(self, sequences, **kwargs):
            super().__call__(sequences, **kwargs)
            return {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.tensor([[1, 1, 0]]),
            }

    tokenizer = PaddingTokenizer()
    cls = extract_single_embedding(
        "ACGT", model, tokenizer, pooling="cls", max_length=7
    )
    mean = extract_single_embedding(
        "ACGT", model, tokenizer, pooling="mean", max_length=7
    )

    assert cls.tolist() == [1.0, 2.0]
    assert mean.tolist() == [2.0, 3.0]
    assert tokenizer.calls[-1]["max_length"] == 7
    assert tokenizer.calls[-1]["truncation"] is True


def test_file_extraction_honors_batch_size_and_max_length(monkeypatch, tmp_path):
    import scripts.extract_dna_embeddings as extractor

    tokenizer = RecordingTokenizer()
    model = RecordingModel()
    monkeypatch.setattr(
        extractor,
        "load_dnabert_model",
        lambda **kwargs: (model, tokenizer),
    )
    input_file = tmp_path / "sequences.csv"
    input_file.write_text("sequence\nAAAA\nCCCC\nGGGG\n")

    result = extractor.run_extract_dna_embeddings(
        input_file=str(input_file),
        config={
            "batch_size": 2,
            "max_length": 7,
            "pooling": "mean",
            "device": "cpu",
        },
    )

    assert result["embeddings"].shape == (3, 4)
    assert [call["count"] for call in tokenizer.calls] == [2, 1]
    assert all(call["max_length"] == 7 for call in tokenizer.calls)


def test_mock_embeddings_are_deterministic_and_order_invariant(tmp_path):
    from scripts.extract_dna_embeddings_mock import (
        run_extract_dna_embeddings as mock_extract,
    )

    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text("sequence\nACGT\nACGT\nTGCA\n")
    second.write_text("sequence\nTGCA\nACGT\nACGT\n")

    a = mock_extract(str(first), pooling="mean", device="cpu")
    b = mock_extract(str(second), pooling="mean", device="cuda")

    assert np.array_equal(a["embeddings"][0], a["embeddings"][1])
    assert np.array_equal(a["embeddings"][0], b["embeddings"][1])
    assert not np.array_equal(a["embeddings"][0], a["embeddings"][2])
    cls = mock_extract(str(first), pooling="cls", device="cpu")
    assert not np.array_equal(a["embeddings"][0], cls["embeddings"][0])
    assert a["metadata"]["backend"] == "mock"


def test_embedding_tool_fails_closed_instead_of_using_mock(monkeypatch, tmp_path):
    from src import server

    input_file = tmp_path / "input.csv"
    input_file.write_text("sequence\nACGT\n")
    mock_called = False

    def fail(**kwargs):
        raise RuntimeError("real model failed")

    def mock_run(**kwargs):
        nonlocal mock_called
        mock_called = True
        raise AssertionError("automatic mock fallback must not run")

    class RealModule:
        run_extract_dna_embeddings = staticmethod(fail)

    class MockModule:
        run_extract_dna_embeddings = staticmethod(mock_run)

    monkeypatch.setitem(sys.modules, "extract_dna_embeddings", RealModule())
    monkeypatch.setitem(sys.modules, "extract_dna_embeddings_mock", MockModule())
    result = server.extract_dna_embeddings(
        input_file=str(input_file),
        pooling="mean",
        device="cpu",
    )

    assert result["status"] == "error"
    assert "real model failed" in result["error"]
    assert mock_called is False


def test_enhanced_embedding_tool_also_fails_closed(monkeypatch, tmp_path):
    from src import server

    input_file = tmp_path / "input.csv"
    input_file.write_text("sequence\nACGT\n")
    mock_called = False

    def fail(**kwargs):
        raise RuntimeError("enhanced real model failed")

    def mock_run(**kwargs):
        nonlocal mock_called
        mock_called = True
        return {}

    class RealModule:
        run_extract_dna_embeddings = staticmethod(fail)

    class MockModule:
        run_extract_dna_embeddings = staticmethod(mock_run)

    monkeypatch.setitem(sys.modules, "extract_dna_embeddings", RealModule())
    monkeypatch.setitem(sys.modules, "extract_dna_embeddings_mock", MockModule())
    result = server.extract_dna_embeddings_v2(
        input_file=str(input_file),
        pooling="mean",
        device="cpu",
    )

    assert result["status"] == "error"
    assert "enhanced real model failed" in result["error"]
    assert mock_called is False


def test_embedding_tool_schema_removes_unsupported_kmer_and_keeps_effective_controls():
    from src import server

    params = inspect.signature(server.extract_dna_embeddings).parameters
    assert "kmer" not in params
    assert {"batch_size", "pooling", "max_seq_length", "device"} <= set(params)


def test_prediction_honors_configured_max_length():
    from scripts.predict_dna_sequences import predict_single_sequence

    tokenizer = RecordingTokenizer()
    model = RecordingClassifier()
    result = predict_single_sequence(
        "ACGT",
        model,
        tokenizer,
        device="cpu",
        max_length=17,
    )

    assert tokenizer.calls[-1]["max_length"] == 17
    assert len(result["probabilities"]) == 4


@pytest.mark.filterwarnings("ignore:pkg_resources is deprecated as an API:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:Deprecated call to `pkg_resources.declare_namespace:DeprecationWarning")
def test_classification_cli_accepts_learning_rate(monkeypatch, tmp_path):
    import scripts.classify_dna_sequences as classifier

    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"results_file": str(tmp_path / "result.txt"), "test_accuracy": 0.5}

    monkeypatch.setattr(classifier, "run_classify_dna_sequences", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "classify_dna_sequences.py",
            "--input",
            str(tmp_path),
            "--learning_rate",
            "0.001",
            "--epochs",
            "1",
            "--device",
            "cpu",
        ],
    )
    classifier.main()

    assert captured["learning_rate"] == 0.001
    assert captured["epochs"] == 1
    assert captured["device"] == "cpu"


def test_config_loader_flattens_tracked_configs():
    from scripts.lib.config import load_config_file

    extract = load_config_file(PROJECT_ROOT / "configs" / "extract_dna_embeddings_config.json")
    classify = load_config_file(PROJECT_ROOT / "configs" / "classify_dna_sequences_config.json")
    analyze = load_config_file(PROJECT_ROOT / "configs" / "analyze_sequence_similarity_config.json")
    predict = load_config_file(PROJECT_ROOT / "configs" / "predict_dna_sequences_config.json")

    assert extract["model_name"] == "zhihan1996/DNABERT-2-117M"
    assert extract["batch_size"] == 1
    assert classify["learning_rate"] == 2e-5
    assert classify["batch_size_train"] == 8
    assert analyze["clusters"] == 2
    assert analyze["metric"] == "cosine"
    assert predict["max_length"] == 512


def test_config_loader_applies_shared_then_explicit_precedence(tmp_path):
    from scripts.lib.config import load_config_file

    shared_only = load_config_file(
        defaults={"max_length": 100, "device": "cuda"},
    )
    override_path = tmp_path / "override.json"
    override_path.write_text('{"max_length": 7, "device": "cpu"}\n')
    explicit = load_config_file(
        override_path,
        defaults={"max_length": 100, "device": "cuda"},
    )

    assert shared_only["max_length"] == 100
    assert shared_only["device"] == "auto"
    assert explicit["max_length"] == 7
    assert explicit["device"] == "cpu"


def test_config_loader_rejects_nested_unknown_and_wrong_types(tmp_path):
    from scripts.lib.config import load_config_file

    configs = {
        "nested.json": '{"processing": {"max_length": 7}}\n',
        "unknown.json": '{"max_lenght": 7}\n',
        "wrong_type.json": '{"max_length": "seven"}\n',
        "nonpositive.json": '{"max_length": 0}\n',
    }
    for name, payload in configs.items():
        path = tmp_path / name
        path.write_text(payload)
        with pytest.raises(ValueError, match="configuration"):
            load_config_file(path, defaults={"max_length": 100})


def test_sequence_loader_supports_csv_tsv_and_fasta(tmp_path):
    from scripts.lib.io import load_sequence_records

    csv_path = tmp_path / "seq.csv"
    tsv_path = tmp_path / "seq.tsv"
    fasta_path = tmp_path / "seq.fasta"
    csv_path.write_text("sequence,label\nACGT,1\nTGCA,0\n")
    tsv_path.write_text("sequence\tlabel\nACGT\t1\nTGCA\t0\n")
    fasta_path.write_text(">first\nACGT\n>second\nTGCA\n")

    assert load_sequence_records(csv_path) == (["ACGT", "TGCA"], [1, 0])
    assert load_sequence_records(tsv_path) == (["ACGT", "TGCA"], [1, 0])
    assert load_sequence_records(fasta_path) == (["ACGT", "TGCA"], None)


def test_sequence_loader_validates_alphabet_before_model_loading(tmp_path):
    from scripts.lib.io import load_sequence_records

    invalid = tmp_path / "invalid.csv"
    invalid.write_text("sequence\nACGTX\n")
    with pytest.raises(ValueError, match="invalid DNA character"):
        load_sequence_records(invalid, validate=True)


@pytest.mark.parametrize(
    "content",
    [
        "ACGT\nTGCA\n",
        "ACGT\n>second\nTGCA\n",
    ],
)
def test_sequence_loader_rejects_malformed_fasta_structure(tmp_path, content):
    from scripts.lib.io import load_sequence_records

    invalid = tmp_path / "invalid.fasta"
    invalid.write_text(content)

    with pytest.raises(ValueError, match="FASTA"):
        load_sequence_records(invalid, validate=True)


def test_embedding_entrypoint_rejects_invalid_input_before_model_loading(
    monkeypatch, tmp_path
):
    import scripts.extract_dna_embeddings as extractor

    invalid = tmp_path / "invalid.tsv"
    invalid.write_text("sequence\nACGTX\n")
    model_loaded = False

    def load_model(**kwargs):
        nonlocal model_loaded
        model_loaded = True
        raise AssertionError("model must not load for invalid input")

    monkeypatch.setattr(extractor, "load_dnabert_model", load_model)

    with pytest.raises(ValueError, match="invalid DNA character"):
        extractor.run_extract_dna_embeddings(
            input_file=str(invalid),
            config={"device": "cpu", "validate_sequences": True},
        )

    assert model_loaded is False


def test_submit_tools_forward_advertised_controls(monkeypatch):
    from src import server

    calls = []

    def record_submit(**kwargs):
        calls.append(kwargs)
        return {"status": "submitted", "job_id": "test"}

    monkeypatch.setattr(server.job_manager, "submit_job", record_submit)

    server.submit_dna_classification(
        input_dir="/data/fixture",
        learning_rate=0.001,
        seed=123,
        device="cpu",
    )
    server.submit_dna_embeddings_v2(
        input_file="/data/fixture/input.fasta",
        validate_sequences=False,
    )

    assert calls[0]["args"]["learning_rate"] == 0.001
    assert calls[0]["args"]["seed"] == 123
    assert calls[0]["args"]["device"] == "cpu"
    assert calls[1]["args"]["validate_sequences"] is False


def test_job_manager_serializes_boolean_flags_without_values(monkeypatch, tmp_path):
    from src.jobs.manager import JobManager, SUPERVISOR_PATH

    captured = {}

    class FakeProcess:
        returncode = 0
        pid = 12345

        def wait(self):
            return 0

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["cwd"] = kwargs.get("cwd")
        return FakeProcess()

    monkeypatch.setattr("src.jobs.manager.subprocess.Popen", fake_popen)
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    submitted = manager.submit_job(
        script_path=str(tmp_path / "worker.py"),
        args={
            "visualize": True,
            "use_lora": False,
            "validate_sequences": False,
        },
        job_name="boolean-argv",
    )
    deadline = time.monotonic() + 5
    status = None
    while time.monotonic() < deadline:
        status = manager.get_job_status(submitted["job_id"])
        if status.get("status") == "completed":
            break
        time.sleep(0.01)

    assert status is not None and status["status"] == "completed"
    assert captured["cmd"] == [
        sys.executable,
        str(SUPERVISOR_PATH),
        "--",
        sys.executable,
        str(tmp_path / "worker.py"),
        "--visualize",
        "--no-use_lora",
        "--no-validate_sequences",
        "--output",
        str(tmp_path / "jobs" / submitted["job_id"]),
    ]


def test_job_metadata_update_never_exposes_partial_json(monkeypatch, tmp_path):
    from src.jobs.manager import JobManager

    manager = JobManager(jobs_dir=tmp_path / "jobs")
    job_id = "deadbeef"
    manager._save_metadata(job_id, {"status": "pending", "version": 1})

    def fail_mid_write(data, handle, **kwargs):
        handle.write('{"status": "running"')
        handle.flush()
        raise RuntimeError("simulated interrupted metadata write")

    with monkeypatch.context() as patch:
        patch.setattr("src.jobs.manager.json.dump", fail_mid_write)
        with pytest.raises(RuntimeError, match="interrupted"):
            manager._save_metadata(job_id, {"status": "running", "version": 2})

    assert manager._load_metadata(job_id) == {
        "status": "pending",
        "version": 1,
    }


@pytest.mark.parametrize(
    "module_name",
    [
        "scripts.extract_dna_embeddings",
        "scripts.analyze_sequence_similarity",
    ],
)
def test_encoder_loaders_honor_trust_remote_code(monkeypatch, module_name):
    module = importlib.import_module(module_name)
    calls = []

    class FakeModel:
        def to(self, device):
            return self

    class FakeConfig:
        pass

    class FakeConfigFactory:
        @staticmethod
        def from_pretrained(model_name):
            return FakeConfig()

    class FakeModelFactory:
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            calls.append(("model", kwargs["trust_remote_code"]))
            return FakeModel()

    class FakeTokenizerFactory:
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            calls.append(("tokenizer", kwargs["trust_remote_code"]))
            return object()

    monkeypatch.setattr(module, "resolve_model_reference", lambda value: "/pinned")
    monkeypatch.setattr(module, "BertConfig", FakeConfigFactory)
    monkeypatch.setattr(module, "AutoModel", FakeModelFactory)
    monkeypatch.setattr(module, "AutoTokenizer", FakeTokenizerFactory)

    module.load_dnabert_model(
        model_name="fixture",
        device="cpu",
        trust_remote_code=False,
    )

    assert calls == [("model", False), ("tokenizer", False)]


def test_classification_loader_honors_trust_remote_code(monkeypatch):
    import scripts.classify_dna_sequences as classifier

    calls = []

    class FakeConfig:
        num_labels = None

    class FakeConfigFactory:
        @staticmethod
        def from_pretrained(model_name):
            return FakeConfig()

    class FakeModelFactory:
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            calls.append(("model", kwargs["trust_remote_code"]))
            return object()

    class FakeTokenizerFactory:
        @staticmethod
        def from_pretrained(model_name, **kwargs):
            calls.append(("tokenizer", kwargs["trust_remote_code"]))
            return object()

    monkeypatch.setattr(classifier, "resolve_model_reference", lambda value: "/pinned")
    monkeypatch.setattr(classifier, "BertConfig", FakeConfigFactory)
    monkeypatch.setattr(
        classifier,
        "AutoModelForSequenceClassification",
        FakeModelFactory,
    )
    monkeypatch.setattr(classifier, "AutoTokenizer", FakeTokenizerFactory)

    classifier.load_classification_model(
        num_labels=2,
        model_name="fixture",
        trust_remote_code=False,
    )

    assert calls == [("model", False), ("tokenizer", False)]


def test_prediction_honors_batch_size(monkeypatch, tmp_path):
    import scripts.predict_dna_sequences as predictor

    tokenizer = RecordingTokenizer()

    class BatchClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.config = type("Config", (), {"num_labels": 2})()

        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            batch = input_ids.shape[0]
            logits = torch.zeros((batch, 2))
            logits[:, 0] = 2.0
            return type("Outputs", (), {"logits": logits})()

    monkeypatch.setattr(
        predictor,
        "load_prediction_model",
        lambda model_path, config=None: (BatchClassifier(), tokenizer),
    )
    monkeypatch.setattr(
        predictor,
        "load_prediction_artifact",
        lambda model_path: (tmp_path / "model", {"0": 0, "1": 1}),
    )
    input_file = tmp_path / "sequences.csv"
    input_file.write_text("sequence\nAAAA\nCCCC\nGGGG\n")

    result = predictor.run_predict_dna_sequences(
        input_file=str(input_file),
        model_path=str(tmp_path / "model"),
        config={"device": "cpu", "batch_size": 2, "max_length": 9},
    )

    assert len(result["predictions"]) == 3
    assert [call["count"] for call in tokenizer.calls] == [2, 1]
    assert all(call["max_length"] == 9 for call in tokenizer.calls)


def test_validate_sequences_false_is_honored_by_model_entrypoints():
    from scripts.analyze_sequence_similarity import extract_embedding
    from scripts.extract_dna_embeddings import extract_single_embedding
    from scripts.predict_dna_sequences import predict_sequence_batch

    tokenizer = RecordingTokenizer()
    model = RecordingModel()

    extract_single_embedding(
        "ACGTX",
        model,
        tokenizer,
        pooling="mean",
        validate=False,
    )
    extract_embedding("ACGTX", model, tokenizer, validate=False)
    predictions = predict_sequence_batch(
        ["ACGTX"],
        RecordingClassifier(),
        tokenizer,
        device="cpu",
        validate=False,
    )

    assert len(predictions) == 1


def test_classification_data_can_disable_alphabet_validation(tmp_path):
    from scripts.classify_dna_sequences import load_classification_data

    split_rows = {
        "train": [("ACGTX", 0), ("TGCAA", 1)],
        "dev": [("GGGGX", 0), ("TTTTY", 1)],
        "test": [("CCCCX", 0), ("AAAAY", 1)],
    }
    for split, rows in split_rows.items():
        (tmp_path / f"{split}.csv").write_text(
            "sequence,label\n"
            + "".join(f"{sequence},{label}\n" for sequence, label in rows)
        )

    train, dev, test = load_classification_data(
        tmp_path,
        validate_sequences=False,
    )

    assert len(train) == len(dev) == len(test) == 2


def test_input_modes_are_mutually_exclusive(monkeypatch, tmp_path):
    from scripts import (
        analyze_sequence_similarity,
        extract_dna_embeddings,
        predict_dna_sequences,
    )

    input_file = tmp_path / "sequences.csv"
    input_file.write_text("sequence\nACGT\n")

    monkeypatch.setattr(
        extract_dna_embeddings,
        "load_dnabert_model",
        lambda **kwargs: pytest.fail("model must not load"),
    )
    with pytest.raises(ValueError, match="input_file.*sequence"):
        extract_dna_embeddings.run_extract_dna_embeddings(
            input_file=str(input_file),
            sequence="ACGT",
        )
    with pytest.raises(ValueError, match="input_file.*seq1.*seq2"):
        analyze_sequence_similarity.run_analyze_sequence_similarity(
            input_file=str(input_file),
            seq1="ACGT",
            seq2="TGCA",
        )
    with pytest.raises(ValueError, match="input_file.*sequence"):
        predict_dna_sequences.run_predict_dna_sequences(
            input_file=str(input_file),
            sequence="ACGT",
        )


def test_prediction_batch_size_is_exposed_and_forwarded(monkeypatch, tmp_path):
    import scripts.predict_dna_sequences as predictor
    from src import server

    cli_capture = {}

    def fake_run(**kwargs):
        cli_capture.update(kwargs)
        return {"output_file": None, "accuracy": None}

    monkeypatch.setattr(predictor, "run_predict_dna_sequences", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict_dna_sequences.py",
            "--sequence",
            "ACGT",
            "--model_path",
            "/fixture/model",
            "--batch_size",
            "7",
        ],
    )
    predictor.main()
    assert cli_capture["batch_size"] == 7

    sync_calls = []

    def fake_sync(**kwargs):
        sync_calls.append(kwargs)
        return {"predictions": []}

    class RealModule:
        run_predict_dna_sequences = staticmethod(fake_sync)

    monkeypatch.setitem(sys.modules, "predict_dna_sequences", RealModule())
    server.predict_dna_sequences(
        model_path="/fixture/model",
        sequence="ACGT",
        batch_size=7,
    )
    assert sync_calls[-1]["batch_size"] == 7

    submit_calls = []

    def record_submit(**kwargs):
        submit_calls.append(kwargs)
        return {"status": "submitted", "job_id": "test"}

    monkeypatch.setattr(server.job_manager, "submit_job", record_submit)
    server.submit_dna_prediction(
        input_file=str(tmp_path / "sequences.csv"),
        model_path="/fixture/model",
        batch_size=7,
    )
    assert submit_calls[-1]["args"]["batch_size"] == 7


def test_prediction_can_omit_probabilities(monkeypatch, tmp_path):
    import scripts.predict_dna_sequences as predictor

    class BatchClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.config = type("Config", (), {"num_labels": 2})()

        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            batch = input_ids.shape[0]
            return type(
                "Outputs",
                (),
                {"logits": torch.tensor([[2.0, 0.0]]).repeat(batch, 1)},
            )()

    monkeypatch.setattr(
        predictor,
        "load_prediction_model",
        lambda model_path, config=None: (
            BatchClassifier(),
            RecordingTokenizer(),
        ),
    )
    monkeypatch.setattr(
        predictor,
        "load_prediction_artifact",
        lambda model_path: (tmp_path / "model", {"0": 0, "1": 1}),
    )
    input_file = tmp_path / "sequences.csv"
    input_file.write_text("sequence\nAAAA\nCCCC\n")

    result = predictor.run_predict_dna_sequences(
        input_file=str(input_file),
        model_path=str(tmp_path / "model"),
        config={
            "device": "cpu",
            "batch_size": 2,
            "include_probabilities": False,
        },
    )

    assert all("probabilities" not in prediction for prediction in result["predictions"])


def test_classification_training_honors_cpu_device(monkeypatch, tmp_path):
    import pandas as pd
    import scripts.classify_dna_sequences as classifier

    frame = pd.DataFrame({"sequence": ["ACGT", "TGCA"], "label": [0, 1]})
    for split in ("train", "dev", "test"):
        (tmp_path / f"{split}.csv").write_text(
            "sequence,label\nACGT,0\nTGCA,1\n"
        )
    monkeypatch.setattr(
        classifier,
        "load_classification_data",
        lambda *args, **kwargs: (frame, frame, frame),
    )
    model_capture = {}

    def load_model(**kwargs):
        model_capture.update(kwargs)
        return object(), object()

    monkeypatch.setattr(classifier, "load_classification_model", load_model)
    monkeypatch.setattr(
        classifier,
        "create_datasets",
        lambda *args, **kwargs: ([0], [0], [0]),
    )
    monkeypatch.setattr(classifier, "DataCollatorWithPadding", lambda tokenizer: None)
    captured = {}

    def make_training_args(**kwargs):
        captured.update(kwargs)
        return object()

    class FakeTrainer:
        def __init__(self, **kwargs):
                self.model = kwargs["model"]

        def train(self):
            return None

        def evaluate(self, dataset):
            return {"eval_accuracy": 0.5}

        def predict(self, dataset):
            return type(
                "Prediction",
                (),
                {
                    "predictions": np.array([[2.0, 0.0], [0.0, 2.0]]),
                    "label_ids": np.array([0, 1]),
                },
            )()

    monkeypatch.setattr(classifier, "TrainingArguments", make_training_args)
    monkeypatch.setattr(classifier, "Trainer", FakeTrainer)
    monkeypatch.setattr(classifier, "classification_report", lambda *args: "report")
    monkeypatch.setattr(classifier.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        classifier,
        "save_classification_artifact",
        lambda **kwargs: {
            "artifact_dir": str(tmp_path / "model"),
            "verified": True,
        },
    )

    classifier.run_classify_dna_sequences(
        input_dir=tmp_path,
        output_dir=tmp_path / "output",
        config={
            "device": "cpu",
            "epochs": 1,
            "use_lora": True,
            "lora": {"r": 16},
        },
    )

    assert captured["no_cuda"] is True
    assert captured["fp16"] is False
    assert model_capture["lora_config"]["r"] == 16
    assert (
        model_capture["lora_config"]["lora_alpha"]
        == classifier.DEFAULT_CONFIG["lora"]["lora_alpha"]
    )


def test_extract_runner_and_mcp_path_use_shared_config(monkeypatch, tmp_path):
    import scripts.extract_dna_embeddings as extractor
    from src import server

    shared = {
        "model_name": "shared/model",
        "device": "cpu",
        "trust_remote_code": False,
    }
    monkeypatch.setattr(
        extractor,
        "load_config_file",
        lambda *args, defaults=None, **kwargs: {**defaults, **shared},
    )
    captured = {}
    tokenizer = RecordingTokenizer()
    model = RecordingModel()

    def load_model(**kwargs):
        captured.update(kwargs)
        return model, tokenizer

    monkeypatch.setattr(extractor, "load_dnabert_model", load_model)
    input_file = tmp_path / "sequences.csv"
    input_file.write_text("sequence\nACGT\n")
    result = extractor.run_extract_dna_embeddings(input_file=str(input_file))

    assert result["embeddings"].shape == (1, 4)
    assert captured["model_name"] == "shared/model"
    assert captured["device"] == "cpu"
    assert captured["trust_remote_code"] is False

    server_capture = {}

    def fake_run(**kwargs):
        server_capture.update(kwargs)
        return {
            "embeddings": np.zeros((1, 768), dtype=np.float32),
            "metadata": {
                "num_sequences": 1,
                "config": {"model_name": "shared/model"},
            },
            "output_file": None,
        }

    monkeypatch.setattr(server, "load_config_file", lambda path: shared)
    monkeypatch.setitem(
        sys.modules,
        "extract_dna_embeddings",
        type("Module", (), {"run_extract_dna_embeddings": staticmethod(fake_run)}),
    )
    server.extract_dna_embeddings(input_file=str(input_file))
    assert server_capture["config"]["model_name"] == "shared/model"
    assert server_capture["config"]["device"] == "cpu"
    assert "device" not in server_capture


def test_similarity_runner_uses_shared_config(monkeypatch):
    import scripts.analyze_sequence_similarity as similarity

    shared = {
        "model_name": "shared/model",
        "device": "cpu",
        "trust_remote_code": False,
    }
    monkeypatch.setattr(
        similarity,
        "load_config_file",
        lambda *args, defaults=None, **kwargs: {**defaults, **shared},
    )
    captured = {}
    model = RecordingModel()
    tokenizer = RecordingTokenizer()

    def load_model(**kwargs):
        captured.update(kwargs)
        return model, tokenizer

    monkeypatch.setattr(similarity, "load_dnabert_model", load_model)
    result = similarity.run_analyze_sequence_similarity(
        seq1="ACGT",
        seq2="TGCA",
    )

    assert "pairwise_similarity" in result
    assert captured["model_name"] == "shared/model"
    assert captured["device"] == "cpu"
    assert captured["trust_remote_code"] is False


def test_prediction_runner_uses_shared_config(monkeypatch, tmp_path):
    import scripts.predict_dna_sequences as predictor

    shared = {
        "model_name": "shared/model",
        "device": "cpu",
        "trust_remote_code": False,
    }
    monkeypatch.setattr(
        predictor,
        "load_config_file",
        lambda *args, defaults=None, **kwargs: {**defaults, **shared},
    )
    monkeypatch.setattr(
        predictor,
        "load_prediction_artifact",
        lambda model_path: (tmp_path / "model", {"0": 0, "1": 1}),
    )
    captured = {}

    def load_model(model_path=None, config=None):
        captured.update(config)
        model = RecordingClassifier()
        model.config.num_labels = 2
        return model, RecordingTokenizer()

    monkeypatch.setattr(predictor, "load_prediction_model", load_model)
    result = predictor.run_predict_dna_sequences(
        sequence="ACGT",
        model_path=str(tmp_path / "model"),
    )

    assert len(result["predictions"]) == 1
    assert captured["model_name"] == "shared/model"
    assert captured["trust_remote_code"] is False


def test_embedding_runner_honors_validate_false_for_single_sequence(monkeypatch):
    import scripts.extract_dna_embeddings as extractor

    monkeypatch.setattr(
        extractor,
        "load_dnabert_model",
        lambda **kwargs: (RecordingModel(), RecordingTokenizer()),
    )
    result = extractor.run_extract_dna_embeddings(
        sequence="ACGTX",
        config={"device": "cpu", "validate_sequences": False},
    )

    assert result["embeddings"].shape == (1, 4)


def test_local_prediction_checkpoint_honors_trust_remote_code(monkeypatch):
    import scripts.predict_dna_sequences as predictor

    calls = []

    class FakeModel:
        pass

    class FakeTokenizer:
        pass

    monkeypatch.setattr(
        predictor,
        "validate_model_directory",
        lambda path, require_safetensors=True: "/approved/model",
    )

    def model_loader(path, **kwargs):
        calls.append(("model", kwargs.get("trust_remote_code")))
        return FakeModel()

    def tokenizer_loader(path, **kwargs):
        calls.append(("tokenizer", kwargs.get("trust_remote_code")))
        return FakeTokenizer()

    monkeypatch.setattr(
        predictor.AutoModelForSequenceClassification,
        "from_pretrained",
        model_loader,
    )
    monkeypatch.setattr(
        predictor.AutoTokenizer,
        "from_pretrained",
        tokenizer_loader,
    )

    predictor.load_prediction_model(
        model_path="/requested/model",
        config={"trust_remote_code": False},
    )

    assert calls == [("model", False), ("tokenizer", False)]


def test_config_loader_deep_merges_partial_lora_config(tmp_path):
    from scripts.classify_dna_sequences import DEFAULT_CONFIG
    from scripts.lib.config import load_config_file

    path = tmp_path / "lora.json"
    path.write_text('{"lora": {"r": 16}}\n')

    config = load_config_file(path, defaults=DEFAULT_CONFIG)

    assert config["lora"]["r"] == 16
    assert config["lora"]["lora_alpha"] == DEFAULT_CONFIG["lora"]["lora_alpha"]
    assert (
        config["lora"]["target_modules"]
        == DEFAULT_CONFIG["lora"]["target_modules"]
    )


def test_similarity_cluster_controls_are_forwarded(monkeypatch):
    from src import server

    sync_capture = {}

    def fake_run(**kwargs):
        sync_capture.update(kwargs)
        return {"pairwise_similarity": 1.0, "output_files": {}}

    monkeypatch.setitem(
        sys.modules,
        "analyze_sequence_similarity",
        type(
            "Module",
            (),
            {"run_analyze_sequence_similarity": staticmethod(fake_run)},
        ),
    )
    server.analyze_sequence_similarity(
        seq1="ACGT",
        seq2="ACGT",
        clusters=1,
        visualize=False,
    )
    assert sync_capture["clusters"] == 1
    assert sync_capture["visualize"] is False

    async_capture = {}

    def record_submit(**kwargs):
        async_capture.update(kwargs)
        return {"status": "submitted", "job_id": "test"}

    monkeypatch.setattr(server.job_manager, "submit_job", record_submit)
    server.submit_sequence_similarity(
        input_file="/data/fixture.csv",
        clusters=1,
        visualize=False,
    )
    assert async_capture["args"]["clusters"] == 1
    assert async_capture["args"]["visualize"] is False


def test_invalid_single_sequences_fail_before_model_loading(monkeypatch):
    import scripts.analyze_sequence_similarity as similarity
    import scripts.predict_dna_sequences as predictor

    monkeypatch.setattr(
        similarity,
        "load_dnabert_model",
        lambda **kwargs: pytest.fail("similarity model must not load"),
    )
    with pytest.raises(ValueError, match="invalid DNA character"):
        similarity.run_analyze_sequence_similarity(
            seq1="ACGTX",
            seq2="ACGT",
        )

    monkeypatch.setattr(
        predictor,
        "load_prediction_model",
        lambda *args, **kwargs: pytest.fail("prediction model must not load"),
    )
    monkeypatch.setattr(
        predictor,
        "load_prediction_artifact",
        lambda model_path: (
            Path(model_path),
            {"0": 0, "1": 1},
        ),
    )
    with pytest.raises(ValueError, match="invalid DNA character"):
        predictor.run_predict_dna_sequences(
            sequence="ACGTX",
            model_path="/fixture/model",
        )


def test_async_shared_device_is_not_overridden(monkeypatch):
    from src import server

    monkeypatch.setattr(
        server,
        "load_config_file",
        lambda path: {"device": "cpu"},
    )
    calls = []

    def record_submit(**kwargs):
        calls.append(kwargs)
        return {"status": "submitted", "job_id": "test"}

    monkeypatch.setattr(server.job_manager, "submit_job", record_submit)
    server.submit_dna_embeddings_v2(input_file="/data/fixture.csv", device=None)
    server.submit_dna_prediction(
        input_file="/data/fixture.csv",
        model_path="/data/fixture/model",
        device=None,
    )

    assert "device" not in calls[0]["args"]
    assert "device" not in calls[1]["args"]
