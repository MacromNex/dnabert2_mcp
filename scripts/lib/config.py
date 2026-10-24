"""Configuration loading shared by all DNABERT-2 entrypoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMMON_CONFIG = PROJECT_ROOT / "configs" / "default_config.json"

_STRING_KEYS = {
    "model_name",
    "device",
    "pooling",
    "metric",
}
_BOOLEAN_KEYS = {
    "trust_remote_code",
    "use_lora",
    "visualize",
    "validate_sequences",
    "include_probabilities",
}
_INTEGER_KEYS = {
    "max_length",
    "batch_size",
    "epochs",
    "batch_size_train",
    "batch_size_eval",
    "warmup_steps",
    "clusters",
    "default_num_labels",
    "seed",
}
_NUMBER_KEYS = {"learning_rate", "weight_decay"}
_POSITIVE_INTEGER_KEYS = _INTEGER_KEYS - {"warmup_steps", "seed"}
_ALLOWED_KEYS = (
    _STRING_KEYS | _BOOLEAN_KEYS | _INTEGER_KEYS | _NUMBER_KEYS | {"lora"}
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be a JSON object: {path}")
    return {key: item for key, item in value.items() if not key.startswith("_")}


def merge_config(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if (
            key in merged
            and isinstance(merged[key], Mapping)
            and isinstance(value, Mapping)
        ):
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def _validate_lora(value: Any, source: Path | None) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"configuration lora must be an object: {source or 'defaults'}")
    allowed = {"r", "lora_alpha", "lora_dropout", "target_modules"}
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(
            f"configuration has unknown lora keys {sorted(unknown)}: "
            f"{source or 'defaults'}"
        )
    for key in ("r", "lora_alpha"):
        if key in value and (
            isinstance(value[key], bool) or not isinstance(value[key], int)
        ):
            raise ValueError(
                f"configuration lora.{key} must be an integer: "
                f"{source or 'defaults'}"
            )
        if key in value and value[key] < 1:
            raise ValueError(
                f"configuration lora.{key} must be positive: "
                f"{source or 'defaults'}"
            )
    if "lora_dropout" in value and (
        isinstance(value["lora_dropout"], bool)
        or not isinstance(value["lora_dropout"], (int, float))
    ):
        raise ValueError(
            f"configuration lora.lora_dropout must be numeric: "
            f"{source or 'defaults'}"
        )
    if "lora_dropout" in value and not 0 <= value["lora_dropout"] <= 1:
        raise ValueError(
            f"configuration lora.lora_dropout must be between 0 and 1: "
            f"{source or 'defaults'}"
        )
    modules = value.get("target_modules")
    if modules is not None and (
        not isinstance(modules, list)
        or not all(isinstance(item, str) for item in modules)
    ):
        raise ValueError(
            f"configuration lora.target_modules must be a list of strings: "
            f"{source or 'defaults'}"
        )


def validate_config(config: Mapping[str, Any], source: Path | None = None) -> None:
    unknown = set(config) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(
            f"configuration has unknown keys {sorted(unknown)}: "
            f"{source or 'defaults'}"
        )
    for key, value in config.items():
        label = source or "defaults"
        if key in _STRING_KEYS and not isinstance(value, str):
            raise ValueError(f"configuration {key} must be a string: {label}")
        if key in _BOOLEAN_KEYS and not isinstance(value, bool):
            raise ValueError(f"configuration {key} must be a boolean: {label}")
        if key in _INTEGER_KEYS and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise ValueError(f"configuration {key} must be an integer: {label}")
        if key in _NUMBER_KEYS and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise ValueError(f"configuration {key} must be numeric: {label}")
        if key in _POSITIVE_INTEGER_KEYS and value < 1:
            raise ValueError(f"configuration {key} must be positive: {label}")
        if key == "warmup_steps" and value < 0:
            raise ValueError(f"configuration {key} must be non-negative: {label}")
        if key == "seed" and value < 0:
            raise ValueError(f"configuration {key} must be non-negative: {label}")
        if key == "learning_rate" and value <= 0:
            raise ValueError(f"configuration {key} must be positive: {label}")
        if key == "weight_decay" and value < 0:
            raise ValueError(f"configuration {key} must be non-negative: {label}")
    if "device" in config and config["device"] not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"configuration device is unsupported: {source or 'defaults'}")
    if "pooling" in config and config["pooling"] not in {"cls", "mean", "max"}:
        raise ValueError(f"configuration pooling is unsupported: {source or 'defaults'}")
    if "metric" in config and config["metric"] not in {"cosine", "euclidean"}:
        raise ValueError(f"configuration metric is unsupported: {source or 'defaults'}")
    if "lora" in config:
        _validate_lora(config["lora"], source)


def load_config_file(
    config_path: str | Path | None = None,
    *,
    defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge script defaults, shared defaults, and an explicit config file."""
    config = dict(defaults or {})
    common_path = COMMON_CONFIG.resolve()
    selected = Path(config_path).expanduser().resolve() if config_path else None
    if common_path.is_file():
        config = merge_config(config, _read_json(common_path))
    if selected is not None:
        if not selected.is_file():
            raise FileNotFoundError(f"Configuration file not found: {selected}")
        config = merge_config(config, _read_json(selected))
    validate_config(config, selected)
    return config
