"""Strict configuration loading for the real Qwen3 KV-transfer POC."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

_PINNED_REVISION_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ModelPin:
    """A local, pinned Hugging Face checkpoint reference."""

    model_id: str
    revision: str
    snapshot_path: Path | None = None

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("model_id must be a non-empty string")
        if not _PINNED_REVISION_RE.fullmatch(self.revision):
            raise ValueError("revision must be a pinned 40-character commit SHA")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, section: str) -> ModelPin:
        _reject_unknown(raw, {"model_id", "revision", "snapshot_path"}, section)
        return cls(
            model_id=_required_str(raw, "model_id", section),
            revision=_required_str(raw, "revision", section),
            snapshot_path=_optional_path(raw, "snapshot_path", section),
        )

    def to_dict(self) -> dict[str, str]:
        output = {"model_id": self.model_id, "revision": self.revision}
        if self.snapshot_path is not None:
            output["snapshot_path"] = str(self.snapshot_path)
        return output


@dataclass(frozen=True, slots=True)
class TransferConfig:
    """Core adapter knobs for the POC."""

    k: int
    lambda_: float
    shared_layers: int
    k_candidates: tuple[int, ...] = (1, 2, 4)
    capture_stride: int = 4
    solve_dtype: str = "float32"
    standardize: bool = False

    def __post_init__(self) -> None:
        _validate_positive_int(self.k, "transfer.k")
        _validate_non_negative_finite(self.lambda_, "transfer.lambda")
        _validate_positive_int(self.shared_layers, "transfer.shared_layers")
        if not self.k_candidates:
            raise ValueError("transfer.k_candidates must not be empty")
        for index, candidate in enumerate(self.k_candidates):
            _validate_positive_int(candidate, f"transfer.k_candidates[{index}]")
        if len(set(self.k_candidates)) != len(self.k_candidates):
            raise ValueError("transfer.k_candidates must be unique")
        if tuple(sorted(self.k_candidates)) != self.k_candidates:
            raise ValueError("transfer.k_candidates must be sorted ascending")
        if self.k not in self.k_candidates:
            raise ValueError("transfer.k must be present in transfer.k_candidates")
        _validate_positive_int(self.capture_stride, "transfer.capture_stride")
        if self.solve_dtype not in {"float32", "float64"}:
            raise ValueError("transfer.solve_dtype must be 'float32' or 'float64'")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> TransferConfig:
        _reject_unknown(
            raw,
            {
                "k",
                "lambda",
                "shared_layers",
                "k_candidates",
                "capture_stride",
                "solve_dtype",
                "standardize",
            },
            "transfer",
        )
        k = _required_int(raw, "k", "transfer")
        return cls(
            k=k,
            lambda_=_required_float(raw, "lambda", "transfer"),
            shared_layers=_required_int(raw, "shared_layers", "transfer"),
            k_candidates=_optional_int_tuple(raw, "k_candidates", "transfer", default=(k,)),
            capture_stride=_optional_int(raw, "capture_stride", "transfer", default=4),
            solve_dtype=_optional_str(raw, "solve_dtype", "transfer") or "float32",
            standardize=_optional_bool(raw, "standardize", "transfer", default=False),
        )

    def to_dict(self) -> dict[str, bool | int | float | str | list[int]]:
        return {
            "k": self.k,
            "lambda": self.lambda_,
            "shared_layers": self.shared_layers,
            "k_candidates": list(self.k_candidates),
            "capture_stride": self.capture_stride,
            "solve_dtype": self.solve_dtype,
            "standardize": self.standardize,
        }


@dataclass(frozen=True, slots=True)
class DatasetPin:
    """Immutable Hugging Face dataset reference used by a POC split."""

    dataset_id: str
    revision: str
    split: str
    name: str | None = None
    text_key: str = "text"
    id_key: str | None = None

    def __post_init__(self) -> None:
        if not self.dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not _PINNED_REVISION_RE.fullmatch(self.revision):
            raise ValueError("dataset revision must be a pinned 40-character commit SHA")
        if not self.split:
            raise ValueError("dataset split must be non-empty")
        if not self.text_key:
            raise ValueError("dataset text_key must be non-empty")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, section: str) -> DatasetPin:
        _reject_unknown(
            raw,
            {"dataset_id", "revision", "split", "name", "text_key", "id_key"},
            section,
        )
        return cls(
            dataset_id=_required_str(raw, "dataset_id", section),
            revision=_required_str(raw, "revision", section),
            split=_required_str(raw, "split", section),
            name=_optional_str(raw, "name", section),
            text_key=_optional_str(raw, "text_key", section) or "text",
            id_key=_optional_str(raw, "id_key", section),
        )

    def to_dict(self) -> dict[str, str | None]:
        return {
            "dataset_id": self.dataset_id,
            "revision": self.revision,
            "split": self.split,
            "name": self.name,
            "text_key": self.text_key,
            "id_key": self.id_key,
        }


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Pinned inference settings that affect cache layout and timing."""

    device: str = "cuda"
    dtype: str = "bfloat16"
    attention_implementation: str = "sdpa"
    seed: int = 20260809
    local_files_only: bool = False
    allow_chat_template_mismatch_for_raw_tokens: bool = False

    def __post_init__(self) -> None:
        if self.device != "cuda":
            raise ValueError("runtime.device must be cuda for the acceptance experiment")
        if self.dtype not in {"bfloat16", "float32"}:
            raise ValueError("runtime.dtype must be bfloat16 or float32")
        if self.attention_implementation not in {"eager", "sdpa", "flash_attention_2"}:
            raise ValueError("runtime.attention_implementation is unsupported")
        _validate_non_negative_int(self.seed, "runtime.seed")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> RuntimeConfig:
        _reject_unknown(
            raw,
            {
                "device",
                "dtype",
                "attention_implementation",
                "seed",
                "local_files_only",
                "allow_chat_template_mismatch_for_raw_tokens",
            },
            "runtime",
        )
        return cls(
            device=_optional_str(raw, "device", "runtime") or "cuda",
            dtype=_optional_str(raw, "dtype", "runtime") or "bfloat16",
            attention_implementation=(
                _optional_str(raw, "attention_implementation", "runtime") or "sdpa"
            ),
            seed=_optional_int(raw, "seed", "runtime", default=20260809),
            local_files_only=_optional_bool(raw, "local_files_only", "runtime", default=False),
            allow_chat_template_mismatch_for_raw_tokens=_optional_bool(
                raw,
                "allow_chat_template_mismatch_for_raw_tokens",
                "runtime",
                default=False,
            ),
        )


@dataclass(frozen=True, slots=True)
class ExperimentDataConfig:
    """Pinned calibration and held-out datasets plus bounded selection settings."""

    calibration: DatasetPin
    wikitext: DatasetPin
    hellaswag: DatasetPin
    piqa: DatasetPin
    calibration_sequence_length: int = 1024
    selection_prompts: int = 25
    scan_limit: int = 10_000
    wikitext_prefix_length: int = 1024
    wikitext_continuation_length: int = 1024
    wikitext_chunk_offset: int = 0
    hellaswag_examples: int = 500
    piqa_examples: int = 500
    next_token_prompts: int = 100
    rollout_prompts: int = 50
    rollout_tokens: int = 128

    def __post_init__(self) -> None:
        for name in (
            "calibration_sequence_length",
            "selection_prompts",
            "scan_limit",
            "wikitext_prefix_length",
            "wikitext_continuation_length",
            "hellaswag_examples",
            "piqa_examples",
            "next_token_prompts",
            "rollout_prompts",
            "rollout_tokens",
        ):
            _validate_positive_int(getattr(self, name), f"data.{name}")
        _validate_non_negative_int(self.wikitext_chunk_offset, "data.wikitext_chunk_offset")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ExperimentDataConfig:
        scalar_keys = {
            "calibration_sequence_length",
            "selection_prompts",
            "scan_limit",
            "wikitext_prefix_length",
            "wikitext_continuation_length",
            "wikitext_chunk_offset",
            "hellaswag_examples",
            "piqa_examples",
            "next_token_prompts",
            "rollout_prompts",
            "rollout_tokens",
        }
        _reject_unknown(
            raw,
            {"calibration", "wikitext", "hellaswag", "piqa", *scalar_keys},
            "data",
        )
        defaults = cls.__dataclass_fields__
        return cls(
            calibration=DatasetPin.from_mapping(
                _required_mapping(raw, "calibration", "data"), section="data.calibration"
            ),
            wikitext=DatasetPin.from_mapping(
                _required_mapping(raw, "wikitext", "data"), section="data.wikitext"
            ),
            hellaswag=DatasetPin.from_mapping(
                _required_mapping(raw, "hellaswag", "data"), section="data.hellaswag"
            ),
            piqa=DatasetPin.from_mapping(
                _required_mapping(raw, "piqa", "data"), section="data.piqa"
            ),
            **{
                key: _optional_int(raw, key, "data", default=cast(int, defaults[key].default))
                for key in scalar_keys
            },
        )

    def to_dict(self) -> dict[str, Any]:
        result = {
            "calibration": self.calibration.to_dict(),
            "wikitext": self.wikitext.to_dict(),
            "hellaswag": self.hellaswag.to_dict(),
            "piqa": self.piqa.to_dict(),
        }
        for name in (
            "calibration_sequence_length",
            "selection_prompts",
            "scan_limit",
            "wikitext_prefix_length",
            "wikitext_continuation_length",
            "wikitext_chunk_offset",
            "hellaswag_examples",
            "piqa_examples",
            "next_token_prompts",
            "rollout_prompts",
            "rollout_tokens",
        ):
            result[name] = getattr(self, name)
        return result


@dataclass(frozen=True, slots=True)
class SequenceConfig:
    """Sequence lengths used by the transfer experiment."""

    lengths: tuple[int, ...]
    max_length: int

    def __post_init__(self) -> None:
        if not self.lengths:
            raise ValueError("sequence.lengths must not be empty")
        for index, length in enumerate(self.lengths):
            _validate_positive_int(length, f"sequence.lengths[{index}]")
        _validate_positive_int(self.max_length, "sequence.max_length")
        if len(set(self.lengths)) != len(self.lengths):
            raise ValueError("sequence.lengths must be unique")
        if tuple(sorted(self.lengths)) != self.lengths:
            raise ValueError("sequence.lengths must be sorted ascending")
        if max(self.lengths) > self.max_length:
            raise ValueError("sequence.lengths cannot exceed sequence.max_length")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> SequenceConfig:
        _reject_unknown(raw, {"lengths", "max_length"}, "sequence")
        return cls(
            lengths=_required_int_tuple(raw, "lengths", "sequence"),
            max_length=_required_int(raw, "max_length", "sequence"),
        )

    def to_dict(self) -> dict[str, int | list[int]]:
        return {"lengths": list(self.lengths), "max_length": self.max_length}


@dataclass(frozen=True, slots=True)
class CountConfig:
    """Prompt counts for train, calibration, and held-out evaluation splits."""

    train_prompts: int
    calibration_prompts: int
    eval_prompts: int

    def __post_init__(self) -> None:
        _validate_positive_int(self.train_prompts, "counts.train_prompts")
        _validate_non_negative_int(self.calibration_prompts, "counts.calibration_prompts")
        _validate_positive_int(self.eval_prompts, "counts.eval_prompts")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> CountConfig:
        _reject_unknown(
            raw,
            {"train_prompts", "calibration_prompts", "eval_prompts"},
            "counts",
        )
        return cls(
            train_prompts=_required_int(raw, "train_prompts", "counts"),
            calibration_prompts=_required_int(raw, "calibration_prompts", "counts"),
            eval_prompts=_required_int(raw, "eval_prompts", "counts"),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "train_prompts": self.train_prompts,
            "calibration_prompts": self.calibration_prompts,
            "eval_prompts": self.eval_prompts,
        }


@dataclass(frozen=True, slots=True)
class ThresholdConfig:
    """Numerical acceptance thresholds for transfer quality."""

    same_model_max_logit_error: float
    same_model_cache_nrmse: float
    cache_nrmse: float
    logit_nrmse: float
    kl_divergence: float
    top_token_agreement: float
    perplexity_ratio: float = 1.25
    floor_normalized_retention: float = 0.80
    transfer_p50_ms: float = 250.0
    transfer_p95_ms: float = 400.0
    speedup: float = 2.0

    def __post_init__(self) -> None:
        _validate_non_negative_finite(
            self.same_model_max_logit_error, "thresholds.same_model_max_logit_error"
        )
        _validate_non_negative_finite(
            self.same_model_cache_nrmse, "thresholds.same_model_cache_nrmse"
        )
        _validate_non_negative_finite(self.cache_nrmse, "thresholds.cache_nrmse")
        _validate_non_negative_finite(self.logit_nrmse, "thresholds.logit_nrmse")
        _validate_non_negative_finite(self.kl_divergence, "thresholds.kl_divergence")
        if not math.isfinite(float(self.top_token_agreement)):
            raise ValueError("thresholds.top_token_agreement must be finite")
        if not 0.0 <= float(self.top_token_agreement) <= 1.0:
            raise ValueError("thresholds.top_token_agreement must be between 0 and 1")
        _validate_positive_finite(self.perplexity_ratio, "thresholds.perplexity_ratio")
        if not 0.0 <= float(self.floor_normalized_retention) <= 1.0:
            raise ValueError("thresholds.floor_normalized_retention must be between 0 and 1")
        _validate_positive_finite(self.transfer_p50_ms, "thresholds.transfer_p50_ms")
        _validate_positive_finite(self.transfer_p95_ms, "thresholds.transfer_p95_ms")
        _validate_positive_finite(self.speedup, "thresholds.speedup")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ThresholdConfig:
        _reject_unknown(
            raw,
            {
                "same_model_max_logit_error",
                "same_model_cache_nrmse",
                "cache_nrmse",
                "logit_nrmse",
                "kl_divergence",
                "top_token_agreement",
                "perplexity_ratio",
                "floor_normalized_retention",
                "transfer_p50_ms",
                "transfer_p95_ms",
                "speedup",
            },
            "thresholds",
        )
        return cls(
            same_model_max_logit_error=_required_float(
                raw, "same_model_max_logit_error", "thresholds"
            ),
            same_model_cache_nrmse=_optional_float(
                raw, "same_model_cache_nrmse", "thresholds", default=0.05
            ),
            cache_nrmse=_required_float(raw, "cache_nrmse", "thresholds"),
            logit_nrmse=_required_float(raw, "logit_nrmse", "thresholds"),
            kl_divergence=_required_float(raw, "kl_divergence", "thresholds"),
            top_token_agreement=_required_float(raw, "top_token_agreement", "thresholds"),
            perplexity_ratio=_optional_float(raw, "perplexity_ratio", "thresholds", default=1.25),
            floor_normalized_retention=_optional_float(
                raw, "floor_normalized_retention", "thresholds", default=0.80
            ),
            transfer_p50_ms=_optional_float(raw, "transfer_p50_ms", "thresholds", default=250.0),
            transfer_p95_ms=_optional_float(raw, "transfer_p95_ms", "thresholds", default=400.0),
            speedup=_optional_float(raw, "speedup", "thresholds", default=2.0),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "same_model_max_logit_error": self.same_model_max_logit_error,
            "same_model_cache_nrmse": self.same_model_cache_nrmse,
            "cache_nrmse": self.cache_nrmse,
            "logit_nrmse": self.logit_nrmse,
            "kl_divergence": self.kl_divergence,
            "top_token_agreement": self.top_token_agreement,
            "perplexity_ratio": self.perplexity_ratio,
            "floor_normalized_retention": self.floor_normalized_retention,
            "transfer_p50_ms": self.transfer_p50_ms,
            "transfer_p95_ms": self.transfer_p95_ms,
            "speedup": self.speedup,
        }


@dataclass(frozen=True, slots=True)
class RealKvTransferConfig:
    """Complete strict config for one real-model KV-transfer run."""

    source: ModelPin
    target: ModelPin
    transfer: TransferConfig
    sequence: SequenceConfig
    counts: CountConfig
    thresholds: ThresholdConfig
    runtime: RuntimeConfig | None = None
    data: ExperimentDataConfig | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> RealKvTransferConfig:
        _reject_unknown(
            raw,
            {
                "source",
                "target",
                "transfer",
                "sequence",
                "counts",
                "thresholds",
                "runtime",
                "data",
            },
            "config",
        )
        return cls(
            source=ModelPin.from_mapping(
                _required_mapping(raw, "source", "config"), section="source"
            ),
            target=ModelPin.from_mapping(
                _required_mapping(raw, "target", "config"), section="target"
            ),
            transfer=TransferConfig.from_mapping(_required_mapping(raw, "transfer", "config")),
            sequence=SequenceConfig.from_mapping(_required_mapping(raw, "sequence", "config")),
            counts=CountConfig.from_mapping(_required_mapping(raw, "counts", "config")),
            thresholds=ThresholdConfig.from_mapping(_required_mapping(raw, "thresholds", "config")),
            runtime=(
                RuntimeConfig.from_mapping(_required_mapping(raw, "runtime", "config"))
                if "runtime" in raw
                else None
            ),
            data=(
                ExperimentDataConfig.from_mapping(_required_mapping(raw, "data", "config"))
                if "data" in raw
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "source": self.source.to_dict(),
            "target": self.target.to_dict(),
            "transfer": self.transfer.to_dict(),
            "sequence": self.sequence.to_dict(),
            "counts": self.counts.to_dict(),
            "thresholds": self.thresholds.to_dict(),
        }
        if self.runtime is not None:
            result["runtime"] = {
                "device": self.runtime.device,
                "dtype": self.runtime.dtype,
                "attention_implementation": self.runtime.attention_implementation,
                "seed": self.runtime.seed,
                "local_files_only": self.runtime.local_files_only,
                "allow_chat_template_mismatch_for_raw_tokens": (
                    self.runtime.allow_chat_template_mismatch_for_raw_tokens
                ),
            }
        if self.data is not None:
            result["data"] = self.data.to_dict()
        return result


def load_config(path: str | Path) -> RealKvTransferConfig:
    """Load a strict YAML POC config from disk."""

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("config YAML must contain a mapping at the top level")
    return RealKvTransferConfig.from_mapping(cast(Mapping[str, Any], raw))


def _reject_unknown(raw: Mapping[str, Any], allowed: set[str], section: str) -> None:
    unknown = sorted(str(key) for key in raw if str(key) not in allowed)
    if unknown:
        raise ValueError(f"unknown key(s) in {section}: {', '.join(unknown)}")


def _required_mapping(raw: Mapping[str, Any], key: str, section: str) -> Mapping[str, Any]:
    value = _required(raw, key, section)
    if not isinstance(value, Mapping):
        raise ValueError(f"{section}.{key} must be a mapping")
    return cast(Mapping[str, Any], value)


def _required_str(raw: Mapping[str, Any], key: str, section: str) -> str:
    value = _required(raw, key, section)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{section}.{key} must be a non-empty string")
    return value


def _optional_path(raw: Mapping[str, Any], key: str, section: str) -> Path | None:
    if key not in raw or raw[key] is None:
        return None
    value = raw[key]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{section}.{key} must be a non-empty path string")
    return Path(value)


def _optional_str(raw: Mapping[str, Any], key: str, section: str) -> str | None:
    if key not in raw or raw[key] is None:
        return None
    value = raw[key]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{section}.{key} must be a non-empty string")
    return value


def _optional_bool(raw: Mapping[str, Any], key: str, section: str, *, default: bool) -> bool:
    if key not in raw:
        return default
    value = raw[key]
    if not isinstance(value, bool):
        raise ValueError(f"{section}.{key} must be a boolean")
    return value


def _required_int(raw: Mapping[str, Any], key: str, section: str) -> int:
    value = _required(raw, key, section)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{section}.{key} must be an integer")
    return value


def _optional_int(raw: Mapping[str, Any], key: str, section: str, *, default: int) -> int:
    if key not in raw:
        return default
    return _required_int(raw, key, section)


def _required_float(raw: Mapping[str, Any], key: str, section: str) -> float:
    value = _required(raw, key, section)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{section}.{key} must be numeric")
    return float(value)


def _optional_float(raw: Mapping[str, Any], key: str, section: str, *, default: float) -> float:
    if key not in raw:
        return default
    return _required_float(raw, key, section)


def _required_int_tuple(raw: Mapping[str, Any], key: str, section: str) -> tuple[int, ...]:
    value = _required(raw, key, section)
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise ValueError(f"{section}.{key} must be a sequence of integers")
    items = cast(Sequence[object], value)
    values: list[int] = []
    for index, item in enumerate(items):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{section}.{key}[{index}] must be an integer")
        values.append(item)
    return tuple(values)


def _optional_int_tuple(
    raw: Mapping[str, Any],
    key: str,
    section: str,
    *,
    default: tuple[int, ...],
) -> tuple[int, ...]:
    if key not in raw:
        return default
    return _required_int_tuple(raw, key, section)


def _required(raw: Mapping[str, Any], key: str, section: str) -> Any:
    if key not in raw:
        raise ValueError(f"missing required key {section}.{key}")
    return raw[key]


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _validate_non_negative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_non_negative_finite(value: float, name: str) -> None:
    if not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")


def _validate_positive_finite(value: float, name: str) -> None:
    if not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
