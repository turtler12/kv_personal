# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""Hidden-boundary anchor experiment for real Qwen3 KV-transfer runs.

The experiment keeps the existing mapper-k24 KV transfer intact, then learns a
separate hidden-state bridge from source taps to target decoder-boundary input
states. At sweep time it executes the real target suffix layers from a selected
boundary over the whole prefix, using a DynamicCache containing only the mapped
lower target layers. It does not synthesize upper KV tensors directly.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from .artifacts import (
    sha256_file,
    stable_json_bytes,
    write_artifact_json,
    write_json_atomic,
)
from .cache_adapter import create_dynamic_cache, to_legacy_cache
from .data import (
    DatasetSelectionManifest,
    TokenizedSample,
    load_and_select_dataset_samples,
    token_sha256,
    tokenize_samples,
)
from .diagnostic_execution import oracle_forced_decode_logits
from .evaluate import (
    kl_divergence_from_logits,
    oracle_forced_multistep_fidelity,
    top1_agreement,
)
from .execution import _greedy_rollout, _score_continuation
from .mapper import (
    TransferMapArtifact,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    normalise_cache_layers,
)
from .modeling import PinnedCheckpoint, QwenRotaryAdapter, load_pinned_checkpoint
from .ridge import RidgeMap, fit_centered_ridge

SCHEMA_VERSION = "kv-transfer-hidden-anchor/v2"
PROGRESS_SCHEMA_VERSION = "kv-transfer-hidden-anchor-progress/v2"
HIDDEN_MAP_FORMAT = "kv-transfer-hidden-anchor-hidden-map/v2"
PROTOCOL_SCHEMA_VERSION = "kv-transfer-hidden-anchor-protocol/v2"
DEFAULT_SOURCE_TAPS = (9, 14, 19)
DEFAULT_TARGET_BOUNDARIES = (12, 18, 24)
DEFAULT_LAMBDAS = (0.01, 0.1, 1.0, 10.0)
DEFAULT_CALIBRATION_PROMPTS = 128
DEFAULT_FIT_PROMPTS = 112
DEFAULT_HOLDOUT_PROMPTS = 16
DEFAULT_CAPTURE_STRIDE = 8
DEFAULT_FORCED_STEPS = 32
DEFAULT_ROLLOUT_TOKENS = 32
Variant = Literal[
    "exact_target",
    "mapped_baseline",
    "exact_suffix_control",
    "operational_causal_ceiling",
    "hidden_anchor",
    "shuffled_mapped_hidden",
]


class HiddenAnchorBlocked(RuntimeError):
    """Raised when real target suffix execution is blocked by model internals."""


@dataclass(frozen=True, slots=True)
class HiddenBoundaryMap:
    """One FP64 standardized centered ridge map from a source tap to a target boundary."""

    source_tap: int
    target_boundary: int
    ridge_lambda: float
    ridge: RidgeMap

    def predict(self, source_hidden: Any) -> Any:
        torch = _torch()
        if torch.is_tensor(source_hidden):
            x = source_hidden.to(dtype=torch.float64)
            x_mean = self.ridge.x_mean.to(device=x.device, dtype=torch.float64)
            y_mean = self.ridge.y_mean.to(device=x.device, dtype=torch.float64)
            coef = self.ridge.coef.to(device=x.device, dtype=torch.float64)
            return (x - x_mean.unsqueeze(-2)) @ coef + y_mean.unsqueeze(-2)
        return self.ridge.predict(source_hidden)

    def to_metadata(self, index: int) -> dict[str, Any]:
        return {
            "index": index,
            "source_tap": self.source_tap,
            "target_boundary": self.target_boundary,
            "ridge_lambda": self.ridge_lambda,
            "solve_dtype": "float64",
            "standardize": True,
            "x_mean": f"maps.{index}.x_mean",
            "y_mean": f"maps.{index}.y_mean",
            "coef": f"maps.{index}.coef",
        }


@dataclass(frozen=True, slots=True)
class HiddenMapArtifact:
    """Serialization-friendly hidden-boundary map artifact."""

    source_model_id: str
    source_revision: str
    target_model_id: str
    target_revision: str
    source_taps: tuple[int, ...]
    target_boundaries: tuple[int, ...]
    ridge_lambdas: tuple[float, ...]
    maps: tuple[HiddenBoundaryMap, ...]
    sample_provenance: dict[str, Any]
    mapper_provenance: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    format_version: str = HIDDEN_MAP_FORMAT

    def __post_init__(self) -> None:
        if len(self.source_taps) != len(self.target_boundaries):
            raise ValueError("source_taps and target_boundaries must be paired")
        expected = {
            (boundary, float(lambda_))
            for boundary in self.target_boundaries
            for lambda_ in self.ridge_lambdas
        }
        actual = {
            (item.target_boundary, float(item.ridge_lambda)) for item in self.maps
        }
        missing = expected - actual
        if missing:
            raise ValueError(
                f"hidden map artifact is missing maps for {sorted(missing)}"
            )

    def map_for(self, *, boundary: int, ridge_lambda: float) -> HiddenBoundaryMap:
        for item in self.maps:
            if item.target_boundary == boundary and float(item.ridge_lambda) == float(
                ridge_lambda
            ):
                return item
        raise KeyError(f"no hidden map for boundary={boundary}, lambda={ridge_lambda}")

    def source_tap_for_boundary(self, boundary: int) -> int:
        try:
            index = self.target_boundaries.index(boundary)
        except ValueError as exc:
            raise KeyError(f"boundary {boundary} is not present in artifact") from exc
        return self.source_taps[index]

    def to_description(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "source_model_id": self.source_model_id,
            "source_revision": self.source_revision,
            "target_model_id": self.target_model_id,
            "target_revision": self.target_revision,
            "source_taps": list(self.source_taps),
            "target_boundaries": list(self.target_boundaries),
            "ridge_lambdas": [float(value) for value in self.ridge_lambdas],
            "maps": [item.to_metadata(index) for index, item in enumerate(self.maps)],
            "sample_provenance": self.sample_provenance,
            "mapper_provenance": self.mapper_provenance,
            "metadata": self.metadata,
        }

    def digest(self) -> str:
        import hashlib

        h = hashlib.sha256(stable_json_bytes(self.to_description()))
        for item in sorted(
            self.maps, key=lambda m: (m.target_boundary, m.ridge_lambda)
        ):
            for tensor in (item.ridge.x_mean, item.ridge.y_mean, item.ridge.coef):
                _update_tensor_hash(h, tensor)
        return h.hexdigest()


@dataclass(frozen=True, slots=True)
class HiddenAnchorProtocolPhase:
    dataset_id: str
    dataset_name: str | None
    split: str
    revision: str | None
    text_key: str
    chunk_offset: int
    count: int
    prefix_tokens: int
    continuation_tokens: int
    rollout_tokens: int


@dataclass(frozen=True, slots=True)
class HiddenAnchorProtocol:
    path: str
    sha256: str
    source_taps: tuple[int, ...]
    target_boundaries: tuple[int, ...]
    ridge_lambdas: tuple[float, ...]
    calibration_prompts: int
    fit_prompts: int
    holdout_prompts: int
    capture_stride: int
    pilot: HiddenAnchorProtocolPhase
    confirmation: HiddenAnchorProtocolPhase
    thresholds: dict[str, float]
    raw: dict[str, Any]

    def phase(self, name: str) -> HiddenAnchorProtocolPhase:
        if name == "pilot":
            return self.pilot
        if name == "confirmation":
            return self.confirmation
        raise ValueError("phase must be pilot or confirmation")


@dataclass(frozen=True, slots=True)
class HiddenAnchorSample:
    """One immutable WikiText sweep chunk split into prefix and continuation."""

    exact_id: str
    token_hash: str
    token_ids: tuple[int, ...]
    prefix_ids: tuple[int, ...]
    continuation_ids: tuple[int, ...]
    token_offset: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VariantState:
    """Logits, cache, and timings for one evaluated path."""

    logits: Any
    cache: Any
    timings: dict[str, float]


@dataclass(frozen=True, slots=True)
class SuffixExecutionResult:
    """Result of real target suffix execution."""

    hidden_states: Any
    logits: Any
    cache: tuple[tuple[Any, Any], ...]
    cache_position: Any
    attention_mask: Any


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m router.research.real_kv_transfer.hidden_anchor",
        description="Hidden-boundary anchor capture-fit and sweep experiment.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture = subparsers.add_parser(
        "capture-fit", help="capture calibration hiddens and fit g maps"
    )
    capture.add_argument(
        "--config", required=True, type=Path, help="real KV-transfer yaml config"
    )
    capture.add_argument(
        "--protocol", required=True, type=Path, help="hidden-anchor v2 protocol json"
    )
    capture.add_argument(
        "--run-dir",
        required=True,
        type=Path,
        help="existing run dir with fit/mapper-k24.safetensors",
    )
    capture.add_argument(
        "--output",
        required=True,
        type=Path,
        help="output directory for hidden-map artifacts",
    )
    capture.add_argument(
        "--mapper",
        type=Path,
        default=None,
        help="explicit mapper path; any positive k with full target-layer coverage",
    )
    capture.add_argument(
        "--source-device",
        default=None,
        help="device for the source checkpoint, for example cuda:0",
    )
    capture.add_argument(
        "--target-device",
        default=None,
        help="device for the target checkpoint, for example cuda:1",
    )
    capture.add_argument("--json", action="store_true", help="emit compact JSON")

    sweep = subparsers.add_parser(
        "sweep", help="evaluate hidden anchors on protocol WikiText train chunks"
    )
    sweep.add_argument(
        "--config", required=True, type=Path, help="real KV-transfer yaml config"
    )
    sweep.add_argument(
        "--protocol", required=True, type=Path, help="hidden-anchor v2 protocol json"
    )
    sweep.add_argument("--phase", choices=("pilot", "confirmation"), default="pilot")
    sweep.add_argument(
        "--run-dir",
        required=True,
        type=Path,
        help="existing run dir with fit/mapper-k24.safetensors",
    )
    sweep.add_argument(
        "--hidden-maps",
        required=True,
        type=Path,
        help="hidden maps .safetensors from capture-fit",
    )
    sweep.add_argument(
        "--output",
        required=True,
        type=Path,
        help="output directory for sweep artifacts",
    )
    sweep.add_argument(
        "--mapper",
        type=Path,
        default=None,
        help="explicit mapper path; any positive k with full target-layer coverage",
    )
    sweep.add_argument(
        "--source-device",
        default=None,
        help="device for the source checkpoint, for example cuda:0",
    )
    sweep.add_argument(
        "--target-device",
        default=None,
        help="device for the target checkpoint, for example cuda:1",
    )
    sweep.add_argument("--forced-steps", type=int, default=DEFAULT_FORCED_STEPS)
    sweep.add_argument("--rollout-tokens", type=int, default=DEFAULT_ROLLOUT_TOKENS)
    sweep.add_argument(
        "--candidate-boundary",
        type=int,
        default=None,
        help="frozen target boundary for confirmation; must be paired with --candidate-lambda",
    )
    sweep.add_argument(
        "--candidate-lambda",
        type=float,
        default=None,
        help="frozen ridge lambda for confirmation; must be paired with --candidate-boundary",
    )
    sweep.add_argument("--json", action="store_true", help="emit compact JSON")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "capture-fit":
        payload = capture_fit_from_paths(
            config_path=args.config,
            protocol_path=args.protocol,
            run_dir=args.run_dir,
            output_dir=args.output,
            mapper_path=args.mapper,
            source_device=args.source_device,
            target_device=args.target_device,
        )
    elif args.command == "sweep":
        hidden_maps = load_hidden_map_artifact(args.hidden_maps)
        payload = sweep_from_paths(
            config_path=args.config,
            protocol_path=args.protocol,
            phase=args.phase,
            run_dir=args.run_dir,
            hidden_maps_path=args.hidden_maps,
            output_dir=args.output,
            mapper_path=args.mapper,
            forced_steps=args.forced_steps,
            rollout_tokens=args.rollout_tokens,
            candidate_boundary=args.candidate_boundary,
            candidate_lambda=args.candidate_lambda,
            hidden_maps=hidden_maps,
            source_device=args.source_device,
            target_device=args.target_device,
        )
    else:  # pragma: no cover - argparse enforces choices.
        raise ValueError(f"unsupported command: {args.command}")
    print(
        json.dumps(
            _summary_payload(payload), indent=None if args.json else 2, sort_keys=True
        )
    )
    return 0 if payload.get("status") == "complete" else 1


def load_protocol(path: str | Path) -> HiddenAnchorProtocol:
    """Load the hidden-anchor v2 protocol and pin all counts/splits by hash."""
    protocol_path = Path(path)
    raw = json.loads(protocol_path.read_text(encoding="utf-8"))
    schema = str(raw.get("schema_version", ""))
    if schema != PROTOCOL_SCHEMA_VERSION:
        raise ValueError(f"unsupported hidden-anchor protocol schema: {schema}")
    method = dict(raw.get("method", {}))
    pairs = method.get("source_tap_to_target_boundary")
    if pairs is not None:
        source_taps = tuple(int(item["source_tap"]) for item in pairs)
        target_boundaries = tuple(int(item["target_boundary"]) for item in pairs)
    else:
        source_taps = _parse_ints(raw.get("source_taps", DEFAULT_SOURCE_TAPS))
        target_boundaries = _parse_ints(
            raw.get(
                "target_boundaries", raw.get("boundaries", DEFAULT_TARGET_BOUNDARIES)
            )
        )
    ridge_lambdas = _parse_floats(
        method.get(
            "lambdas", raw.get("ridge_lambdas", raw.get("lambdas", DEFAULT_LAMBDAS))
        )
    )
    if (
        source_taps != DEFAULT_SOURCE_TAPS
        or target_boundaries != DEFAULT_TARGET_BOUNDARIES
    ):
        raise ValueError(
            "protocol v2 source taps/boundaries drifted from [9,14,19]->[12,18,24]"
        )
    if ridge_lambdas != DEFAULT_LAMBDAS:
        raise ValueError("protocol v2 requires ridge lambdas [0.01, 0.1, 1, 10]")
    calibration = dict(raw.get("calibration", raw.get("capture_fit", {})))
    calibration_prompts = int(
        calibration.get(
            "prompts",
            calibration.get("calibration_prompts", DEFAULT_CALIBRATION_PROMPTS),
        )
    )
    fit_prompts = int(calibration.get("fit_prompts", DEFAULT_FIT_PROMPTS))
    holdout_prompts = int(
        calibration.get(
            "internal_holdout_prompts",
            calibration.get("holdout_prompts", DEFAULT_HOLDOUT_PROMPTS),
        )
    )
    capture_stride = int(calibration.get("capture_stride", DEFAULT_CAPTURE_STRIDE))
    if (calibration_prompts, fit_prompts, holdout_prompts, capture_stride) != (
        DEFAULT_CALIBRATION_PROMPTS,
        DEFAULT_FIT_PROMPTS,
        DEFAULT_HOLDOUT_PROMPTS,
        DEFAULT_CAPTURE_STRIDE,
    ):
        raise ValueError(
            "protocol v2 requires calibration=128, fit=112, holdout=16, stride=8"
        )
    if fit_prompts + holdout_prompts != calibration_prompts:
        raise ValueError(
            "fit and holdout prompt counts must partition calibration prompts"
        )

    def phase(
        name: str, *, default_offset: int, default_count: int
    ) -> HiddenAnchorProtocolPhase:
        item = dict(raw.get(name, {}))
        if not item:
            raise ValueError(f"protocol is missing {name} phase")
        split = str(item.get("split", item.get("dataset_split", "train")))
        if (
            split.lower() in {"test", "final"}
            or "test" in split.lower()
            or "final" in split.lower()
        ):
            raise ValueError(
                "hidden-anchor sweep must not use reserved test/final splits"
            )
        offset = int(
            item.get("chunk_offset_exclusive", item.get("chunk_offset", default_offset))
        )
        first_chunk = int(item.get("first_chunk", offset + 1))
        if first_chunk != offset + 1:
            raise ValueError(
                f"{name} first_chunk must equal chunk_offset_exclusive + 1"
            )
        count = int(item.get("count", default_count))
        if name == "pilot" and (offset, count) != (0, 16):
            raise ValueError(
                "protocol v2 pilot must use exclusive train offset 0/count 16"
            )
        if name == "confirmation" and (offset, count) != (16, 48):
            raise ValueError(
                "protocol v2 confirmation must use exclusive train offset 16/count 48"
            )
        return HiddenAnchorProtocolPhase(
            dataset_id=str(item["dataset_id"]),
            dataset_name=item.get("dataset_name", item.get("name")),
            split=split,
            revision=str(item.get("dataset_revision", item.get("revision")))
            if item.get("dataset_revision", item.get("revision")) is not None
            else None,
            text_key=str(item.get("text_key", "text")),
            chunk_offset=offset,
            count=count,
            prefix_tokens=int(item.get("prefix_tokens", 1024)),
            continuation_tokens=int(item.get("continuation_tokens", 1024)),
            rollout_tokens=int(item.get("rollout_tokens", DEFAULT_ROLLOUT_TOKENS)),
        )

    thresholds = {
        "exact_suffix_logit_max_abs_error": float(
            dict(raw.get("controls", {})).get(
                "oracle_suffix_next_token_max_abs_logit_error", 0.02
            )
        ),
        "exact_suffix_cache_max_abs_error": 1e-4,
        "min_kl32_gap_recovery": float(
            dict(raw.get("confirmation_promotion_rule", {})).get(
                "candidate_kl_gap_recovery_min",
                dict(raw.get("pilot_rule", {})).get(
                    "stop_if_every_oracle_boundary_arm_gap_recovery_is_below", 0.8
                ),
            )
        ),
        "pilot_ceiling_gap_recovery": float(
            dict(raw.get("pilot_rule", {})).get(
                "stop_if_every_oracle_boundary_arm_gap_recovery_is_below", 0.8
            )
        ),
        "next_token_top1_agreement_min": float(
            dict(raw.get("confirmation_promotion_rule", {})).get(
                "next_token_top1_agreement_min", 0.8
            )
        ),
        "continuation_perplexity_ratio_max": float(
            dict(raw.get("confirmation_promotion_rule", {})).get(
                "continuation_perplexity_ratio_max", 1.25
            )
        ),
    }
    return HiddenAnchorProtocol(
        path=str(protocol_path),
        sha256=sha256_file(protocol_path),
        source_taps=source_taps,
        target_boundaries=target_boundaries,
        ridge_lambdas=ridge_lambdas,
        calibration_prompts=calibration_prompts,
        fit_prompts=fit_prompts,
        holdout_prompts=holdout_prompts,
        capture_stride=capture_stride,
        pilot=phase("pilot", default_offset=0, default_count=16),
        confirmation=phase("confirmation", default_offset=16, default_count=48),
        thresholds=thresholds,
        raw=raw,
    )


def capture_fit_from_paths(
    *,
    config_path: Path,
    protocol_path: Path,
    run_dir: Path,
    output_dir: Path,
    mapper_path: Path | None = None,
    source_device: str | None = None,
    target_device: str | None = None,
) -> dict[str, Any]:
    """CLI boundary for capture-fit with immutable v2 protocol resume checks."""
    from .config import load_config

    cfg = load_config(config_path)
    protocol = load_protocol(protocol_path)
    mapper_override = mapper_path is not None
    mapper = mapper_path or run_dir / "fit" / "mapper-k24.safetensors"
    if not mapper.exists():
        description = (
            "explicit mapper" if mapper_override else "required retained mapper-k24"
        )
        raise FileNotFoundError(f"{description} not found: {mapper}")
    if cfg.runtime is None or cfg.data is None:
        raise ValueError("config requires runtime and data sections")
    run_identity = {
        "schema_version": SCHEMA_VERSION,
        "command": "capture-fit",
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol.sha256,
        "run_dir": str(run_dir),
        "mapper_path": str(mapper),
        "mapper_sha256": sha256_file(mapper),
        "source_taps": list(protocol.source_taps),
        "target_boundaries": list(protocol.target_boundaries),
        "ridge_lambdas": [float(value) for value in protocol.ridge_lambdas],
        "calibration_prompts": protocol.calibration_prompts,
        "fit_prompts": protocol.fit_prompts,
        "holdout_prompts": protocol.holdout_prompts,
        "capture_stride": protocol.capture_stride,
    }
    if source_device is not None:
        run_identity["source_device"] = source_device
    if target_device is not None:
        run_identity["target_device"] = target_device
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = _resume_payload(output_dir, run_identity)
    if existing is not None:
        return existing
    write_progress(
        output_dir,
        {
            "schema_version": PROGRESS_SCHEMA_VERSION,
            "status": "starting",
            "run_identity": run_identity,
            "stage": "capture-fit",
        },
    )
    result = run_capture_fit(
        cfg=cfg,
        protocol=protocol,
        mapper_path=mapper,
        require_mapper_k24=not mapper_override,
        source_device=source_device,
        target_device=target_device,
        progress_writer=lambda payload: write_progress(
            output_dir,
            {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "status": "in_progress",
                "run_identity": run_identity,
                **payload,
            },
        ),
    )
    artifact_path = output_dir / "hidden-boundary-maps.safetensors"
    save_hidden_map_artifact(result["artifact"], artifact_path)
    final = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "run_identity": run_identity,
        "hidden_maps_path": str(artifact_path),
        "hidden_maps_sha256": sha256_file(artifact_path),
        "hidden_maps_digest": result["artifact"].digest(),
        "capture": result["capture"],
        "fit": result["fit"],
        "holdout": result["holdout"],
    }
    finalise(output_dir, final)
    return final


def run_capture_fit(
    *,
    cfg: Any,
    protocol: HiddenAnchorProtocol,
    mapper_path: Path,
    require_mapper_k24: bool = True,
    source_device: str | None = None,
    target_device: str | None = None,
    progress_writer: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Load real checkpoints, capture hidden states, and fit FP64 standardized maps."""
    source_taps = protocol.source_taps
    target_boundaries = protocol.target_boundaries
    ridge_lambdas = protocol.ridge_lambdas
    capture_stride = protocol.capture_stride
    if len(source_taps) != len(target_boundaries):
        raise ValueError("source_taps and target_boundaries must have equal length")
    torch = _torch()
    _set_seed(torch, cfg.runtime.seed)
    dtype = _runtime_dtype(cfg)
    source_loaded = _load_config_pin(
        cfg.source, cfg.runtime, torch_dtype=dtype, device=source_device
    )
    target_loaded = _load_config_pin(
        cfg.target, cfg.runtime, torch_dtype=dtype, device=target_device
    )
    source_model = source_loaded.model.eval()
    target_model = target_loaded.model.eval()
    source_model_device = _model_device(source_model)
    target_model_device = _model_device(target_model)
    # Capture-fit only validates and records the retained mapper. Keep its original
    # CPU dtype so the artifact digest is stable and NumPy never has to encode
    # runtime bfloat16 tensors. The mapper is not executed in this phase.
    mapper = load_mapper_artifact(mapper_path)
    _validate_retained_mapper(
        mapper,
        target_layers=len(_decoder_layers(target_model)),
        require_k24=require_mapper_k24,
    )
    samples, selection = _calibration_tokenized_samples(
        cfg,
        protocol=protocol,
        tokenizer=target_loaded.tokenizer,
        count=protocol.calibration_prompts,
    )
    fit_samples = samples[: protocol.fit_prompts]
    holdout_samples = samples[
        protocol.fit_prompts : protocol.fit_prompts + protocol.holdout_prompts
    ]
    if (
        len(fit_samples) != protocol.fit_prompts
        or len(holdout_samples) != protocol.holdout_prompts
    ):
        raise ValueError(
            "calibration sample partition did not produce exact fit/holdout counts"
        )
    sample_provenance = {
        "dataset": dict(protocol.raw.get("calibration", {})),
        "selection_manifest": selection.to_json_dict(),
        "fit": [asdict(sample) for sample in fit_samples],
        "holdout": [asdict(sample) for sample in holdout_samples],
        "partition": {
            "fit_prompts": protocol.fit_prompts,
            "holdout_prompts": protocol.holdout_prompts,
            "exclusive_fit_range": [0, protocol.fit_prompts],
            "exclusive_holdout_range": [
                protocol.fit_prompts,
                protocol.calibration_prompts,
            ],
        },
        "capture_stride": capture_stride,
        "sequence_length": int(
            dict(protocol.raw.get("calibration", {})).get(
                "sequence_length", cfg.data.calibration_sequence_length
            )
        ),
        "source_taps": list(source_taps),
        "target_boundaries": list(target_boundaries),
        "protocol_path": protocol.path,
        "protocol_sha256": protocol.sha256,
    }
    mapper_provenance = {
        "path": str(mapper_path),
        "sha256": sha256_file(mapper_path),
        "digest": mapper.digest(),
        "metadata": mapper.metadata,
        "format_version": mapper.format_version,
    }
    fit_source_rows: dict[int, list[Any]] = {tap: [] for tap in source_taps}
    fit_target_rows: dict[int, list[Any]] = {
        boundary: [] for boundary in target_boundaries
    }
    holdout_source_rows: dict[int, list[Any]] = {tap: [] for tap in source_taps}
    holdout_target_rows: dict[int, list[Any]] = {
        boundary: [] for boundary in target_boundaries
    }
    capture_start = time.perf_counter()
    for index, sample in enumerate(samples):
        target_tokens = torch.tensor(
            [sample.token_ids], device=target_model_device, dtype=torch.long
        )
        source_tokens = (
            target_tokens
            if source_model_device == target_model_device
            else target_tokens.to(device=source_model_device)
        )
        with torch.inference_mode():
            source_out = source_model(
                input_ids=source_tokens, use_cache=False, output_hidden_states=True
            )
            target_out = target_model(
                input_ids=target_tokens, use_cache=False, output_hidden_states=True
            )
        source_hidden = _hidden_tuple(source_out, min_required=max(source_taps))
        target_hidden = _hidden_tuple(target_out, min_required=max(target_boundaries))
        source_bucket = (
            fit_source_rows if index < protocol.fit_prompts else holdout_source_rows
        )
        target_bucket = (
            fit_target_rows if index < protocol.fit_prompts else holdout_target_rows
        )
        for tap in source_taps:
            source_bucket[tap].append(
                _stride_hidden(source_hidden[tap], capture_stride).detach().cpu()
            )
        for boundary in target_boundaries:
            target_bucket[boundary].append(
                _stride_hidden(target_hidden[boundary], capture_stride).detach().cpu()
            )
        if progress_writer is not None:
            progress_writer(
                {
                    "stage": "capturing",
                    "captured_samples": index + 1,
                    "total_samples": len(samples),
                }
            )
        del (
            source_tokens,
            target_tokens,
            source_out,
            target_out,
            source_hidden,
            target_hidden,
        )
        _empty_cuda(torch)
    _sync(source_model_device)
    _sync(target_model_device)
    capture_seconds = time.perf_counter() - capture_start

    maps: list[HiddenBoundaryMap] = []
    fit_rows: list[dict[str, Any]] = []
    fit_start = time.perf_counter()
    for source_tap, boundary in zip(source_taps, target_boundaries, strict=True):
        x = torch.cat(fit_source_rows[source_tap], dim=0).to(
            device=target_model_device, dtype=torch.float64
        )
        y = torch.cat(fit_target_rows[boundary], dim=0).to(
            device=target_model_device, dtype=torch.float64
        )
        if x.shape[0] != y.shape[0]:
            raise RuntimeError(
                "source and target hidden captures produced different sample counts"
            )
        for lambda_ in ridge_lambdas:
            start = time.perf_counter()
            ridge = fit_centered_ridge(
                x,
                y,
                regularization=float(lambda_),
                solve_dtype="float64",
                standardize=True,
            )
            _sync(target_model_device)
            elapsed = time.perf_counter() - start
            stored = RidgeMap(
                x_mean=ridge.x_mean.detach().cpu().contiguous(),
                y_mean=ridge.y_mean.detach().cpu().contiguous(),
                coef=ridge.coef.detach().cpu().contiguous(),
                regularization=float(lambda_),
            )
            maps.append(HiddenBoundaryMap(source_tap, boundary, float(lambda_), stored))
            fit_rows.append(
                {
                    "source_tap": source_tap,
                    "target_boundary": boundary,
                    "ridge_lambda": float(lambda_),
                    "samples": int(x.shape[0]),
                    "source_hidden_dim": int(x.shape[1]),
                    "target_hidden_dim": int(y.shape[1]),
                    "fit_seconds": elapsed,
                    "coef_finite": bool(torch.isfinite(ridge.coef).all().item()),
                }
            )
            if progress_writer is not None:
                progress_writer({"stage": "fitting", "fit_rows": fit_rows})
            del ridge, stored
        del x, y
        _empty_cuda(torch)
    fit_seconds = time.perf_counter() - fit_start
    artifact = HiddenMapArtifact(
        source_model_id=cfg.source.model_id,
        source_revision=cfg.source.revision,
        target_model_id=cfg.target.model_id,
        target_revision=cfg.target.revision,
        source_taps=source_taps,
        target_boundaries=target_boundaries,
        ridge_lambdas=ridge_lambdas,
        maps=tuple(maps),
        sample_provenance=sample_provenance,
        mapper_provenance=mapper_provenance,
        metadata={
            "method": "FP64 standardized centered ridge from source hidden tap to target boundary input hidden",
            "capture_dtype": str(dtype),
            "protocol_schema": PROTOCOL_SCHEMA_VERSION,
            "calibration_prompts": protocol.calibration_prompts,
            "fit_prompts": protocol.fit_prompts,
            "holdout_prompts": protocol.holdout_prompts,
        },
    )
    holdout_rows = _hidden_holdout_diagnostics(
        artifact,
        holdout_source_rows=holdout_source_rows,
        holdout_target_rows=holdout_target_rows,
        device=target_model_device,
    )
    return {
        "artifact": artifact,
        "capture": {
            "seconds": capture_seconds,
            "sample_count": len(samples),
            "fit_sample_count": len(fit_samples),
            "holdout_sample_count": len(holdout_samples),
            "capture_stride": capture_stride,
            "fit_rows_per_tap": {
                str(key): sum(int(t.shape[0]) for t in value)
                for key, value in fit_source_rows.items()
            },
            "holdout_rows_per_tap": {
                str(key): sum(int(t.shape[0]) for t in value)
                for key, value in holdout_source_rows.items()
            },
        },
        "fit": {"seconds": fit_seconds, "maps": fit_rows},
        "holdout": {
            "dataset": "FineWeb-edu calibration holdout",
            "diagnostics": holdout_rows,
        },
    }


def sweep_from_paths(
    *,
    config_path: Path,
    protocol_path: Path,
    phase: str,
    run_dir: Path,
    hidden_maps_path: Path,
    output_dir: Path,
    mapper_path: Path | None = None,
    forced_steps: int = DEFAULT_FORCED_STEPS,
    rollout_tokens: int = DEFAULT_ROLLOUT_TOKENS,
    candidate_boundary: int | None = None,
    candidate_lambda: float | None = None,
    hidden_maps: HiddenMapArtifact | None = None,
    source_device: str | None = None,
    target_device: str | None = None,
) -> dict[str, Any]:
    """CLI boundary for resumable protocol-pinned WikiText train sweeps."""
    from .config import load_config

    cfg = load_config(config_path)
    protocol = load_protocol(protocol_path)
    phase_cfg = protocol.phase(phase)
    if (candidate_boundary is None) != (candidate_lambda is None):
        raise ValueError("candidate boundary and lambda must be supplied together")
    if candidate_boundary is not None:
        assert candidate_lambda is not None
        if phase != "confirmation":
            raise ValueError("a frozen candidate may only be used for confirmation")
        if candidate_boundary not in protocol.target_boundaries:
            raise ValueError("candidate boundary is not in the frozen protocol")
        if float(candidate_lambda) not in protocol.ridge_lambdas:
            raise ValueError("candidate lambda is not in the frozen protocol")
    maps = hidden_maps or load_hidden_map_artifact(hidden_maps_path)
    mapper_override = mapper_path is not None
    mapper = mapper_path or run_dir / "fit" / "mapper-k24.safetensors"
    if not mapper.exists():
        description = (
            "explicit mapper" if mapper_override else "required retained mapper-k24"
        )
        raise FileNotFoundError(f"{description} not found: {mapper}")
    if cfg.runtime is None or cfg.data is None:
        raise ValueError("config requires runtime and data sections")
    run_identity = {
        "schema_version": SCHEMA_VERSION,
        "command": "sweep",
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol.sha256,
        "phase": phase,
        "phase_dataset": asdict(phase_cfg),
        "run_dir": str(run_dir),
        "mapper_path": str(mapper),
        "mapper_sha256": sha256_file(mapper),
        "hidden_maps_path": str(hidden_maps_path),
        "hidden_maps_sha256": sha256_file(hidden_maps_path),
        "hidden_maps_digest": maps.digest(),
        "boundaries": list(protocol.target_boundaries),
        "ridge_lambdas": [float(value) for value in protocol.ridge_lambdas],
        "prefix_length": int(phase_cfg.prefix_tokens),
        "continuation_length": int(phase_cfg.continuation_tokens),
        "forced_steps": int(forced_steps),
        "rollout_tokens": int(rollout_tokens),
        "candidate_boundary": candidate_boundary,
        "candidate_lambda": candidate_lambda,
    }
    if source_device is not None:
        run_identity["source_device"] = source_device
    if target_device is not None:
        run_identity["target_device"] = target_device
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = _resume_payload(output_dir, run_identity)
    if existing is not None:
        return existing
    write_progress(
        output_dir,
        {
            "schema_version": PROGRESS_SCHEMA_VERSION,
            "status": "starting",
            "run_identity": run_identity,
            "stage": "sweep",
            "sample_results": [],
        },
    )
    result = run_sweep(
        cfg=cfg,
        protocol=protocol,
        phase=phase,
        mapper_path=mapper,
        hidden_maps=maps,
        forced_steps=int(forced_steps),
        rollout_tokens=int(rollout_tokens),
        candidate_boundary=candidate_boundary,
        candidate_lambda=candidate_lambda,
        require_mapper_k24=not mapper_override,
        source_device=source_device,
        target_device=target_device,
        progress_writer=lambda payload: write_progress(
            output_dir,
            {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "status": "in_progress",
                "run_identity": run_identity,
                **payload,
            },
        ),
    )
    status = "complete" if not result["failures"] else "complete_with_failures"
    final = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "run_identity": run_identity,
        **result,
    }
    finalise(output_dir, final)
    return final


def run_sweep(
    *,
    cfg: Any,
    protocol: HiddenAnchorProtocol,
    phase: str,
    mapper_path: Path,
    hidden_maps: HiddenMapArtifact,
    forced_steps: int = DEFAULT_FORCED_STEPS,
    rollout_tokens: int = DEFAULT_ROLLOUT_TOKENS,
    candidate_boundary: int | None = None,
    candidate_lambda: float | None = None,
    require_mapper_k24: bool = True,
    source_device: str | None = None,
    target_device: str | None = None,
    progress_writer: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run all controls and hidden-anchor candidates on protocol train chunks."""
    phase_cfg = protocol.phase(phase)
    prefix_length = int(phase_cfg.prefix_tokens)
    continuation_length = int(phase_cfg.continuation_tokens)
    if prefix_length < 2 or continuation_length < 1:
        raise ValueError("prefix_length and continuation_length are invalid")
    if forced_steps <= 0 or rollout_tokens <= 0:
        raise ValueError("forced_steps and rollout_tokens must be positive")
    torch = _torch()
    _set_seed(torch, cfg.runtime.seed)
    dtype = _runtime_dtype(cfg)
    source_loaded = _load_config_pin(
        cfg.source, cfg.runtime, torch_dtype=dtype, device=source_device
    )
    target_loaded = _load_config_pin(
        cfg.target, cfg.runtime, torch_dtype=dtype, device=target_device
    )
    source_model = source_loaded.model.eval()
    target_model = target_loaded.model.eval()
    source_model_device = _model_device(source_model)
    target_model_device = _model_device(target_model)
    # Ridge coefficients are reused for every sample and candidate. Move them
    # once instead of copying multi-gigabyte FP64 matrices inside predict().
    hidden_maps = _hidden_maps_to_device(
        hidden_maps, device=str(target_model_device)
    )
    mapper = load_mapper_artifact(
        mapper_path, device=str(target_model_device), dtype=dtype
    )
    _validate_retained_mapper(
        mapper,
        target_layers=len(_decoder_layers(target_model)),
        require_k24=require_mapper_k24,
    )
    if candidate_boundary is not None:
        assert candidate_lambda is not None
    boundaries = (
        (int(candidate_boundary),)
        if candidate_boundary is not None
        else protocol.target_boundaries
    )
    ridge_lambdas = (
        (float(candidate_lambda),)
        if candidate_lambda is not None
        else protocol.ridge_lambdas
    )
    samples = load_wikitext_samples(
        phase_cfg,
        tokenizer=target_loaded.tokenizer,
        prefix_length=prefix_length,
        continuation_length=continuation_length,
    )
    sample_results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        try:
            rows = evaluate_hidden_anchor_sample(
                source_model=source_model,
                target_model=target_model,
                mapper=mapper,
                hidden_maps=hidden_maps,
                sample=sample,
                boundaries=boundaries,
                ridge_lambdas=ridge_lambdas,
                device=str(target_model_device),
                source_device=str(source_model_device),
                source_rope=QwenRotaryAdapter(source_model),
                target_rope=QwenRotaryAdapter(target_model),
                forced_steps=forced_steps,
                rollout_tokens=rollout_tokens,
                thresholds=protocol.thresholds,
            )
            sample_results.extend(rows)
        except Exception as exc:
            failures.append(
                {
                    "sample_id": sample.exact_id,
                    "token_hash": sample.token_hash,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
        if progress_writer is not None:
            progress_writer(
                {
                    "stage": "sweeping",
                    "completed_samples": index + 1,
                    "total_samples": len(samples),
                    "sample_results": sample_results,
                    "failures": failures,
                }
            )
        _empty_cuda(torch)
    aggregates = aggregate_sweep_results(sample_results)
    selection = select_best_hidden_anchor(aggregates, thresholds=protocol.thresholds)
    return {
        "samples": [sample.to_dict() for sample in samples],
        "sample_results": sample_results,
        "aggregates": aggregates,
        "selection": selection,
        "failures": failures,
        "provenance": {
            "protocol": {
                "path": protocol.path,
                "sha256": protocol.sha256,
                "phase": phase,
                "phase_dataset": asdict(phase_cfg),
            },
            "method": (
                "mapper-k24 lower KV + source-tap hidden ridge to target boundary input + "
                "real target suffix prefix cache + normal boundary-token decode"
            ),
            "controls": [
                "mapped_baseline",
                "exact_target",
                "exact_suffix_control",
                "operational_causal_ceiling",
                "shuffled_mapped_hidden",
            ],
            "metrics": [
                "next_token_top1_agreement",
                "next_token_kl",
                "oracle_forced_32step_fidelity",
                "kl32_gap_recovery",
                "continuation_ppl_ratio",
                "greedy_common_prefix_tokens",
                "cuda_synchronized_timings",
            ],
            "hidden_maps_digest": hidden_maps.digest(),
            "mapper_path": str(mapper_path),
            "mapper_sha256": sha256_file(mapper_path),
        },
    }


def evaluate_hidden_anchor_sample(
    *,
    source_model: Any,
    target_model: Any,
    mapper: TransferMapArtifact,
    hidden_maps: HiddenMapArtifact,
    sample: HiddenAnchorSample,
    boundaries: Sequence[int],
    ridge_lambdas: Sequence[float],
    device: str,
    source_rope: Any,
    target_rope: Any,
    source_device: str | None = None,
    forced_steps: int = DEFAULT_FORCED_STEPS,
    rollout_tokens: int = DEFAULT_ROLLOUT_TOKENS,
    thresholds: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate variants using protocol-v2 held-out boundary-token semantics."""
    torch = _torch()
    target_device = device
    source_device = source_device or target_device
    prompt_tokens = torch.tensor(
        [sample.prefix_ids], device=target_device, dtype=torch.long
    )
    continuation = torch.tensor(
        [sample.continuation_ids], device=device, dtype=torch.long
    )
    if prompt_tokens.shape[1] < 2:
        raise ValueError("prompt prefix must contain at least two tokens")
    if continuation.shape[1] < 1:
        raise ValueError("continuation must contain at least one token")
    prefix = prompt_tokens[:, :-1]
    boundary_token = prompt_tokens[:, -1:]
    prefix_positions = torch.arange(
        prefix.shape[1], device=prefix.device, dtype=torch.long
    )

    # Keep a full-prompt pass only as a numerical-backend diagnostic. All transfer
    # variants decode the boundary token from a prefix cache, so the acceptance
    # oracle must use that same incremental path. At long BF16 contexts, comparing
    # incremental SDPA decode with full-prompt SDPA prefill introduces backend
    # rounding drift that is unrelated to suffix reconstruction correctness.
    with torch.inference_mode():
        _sync(target_device)
        exact_prompt_start = time.perf_counter()
        exact_prompt_output = target_model(
            input_ids=prompt_tokens, use_cache=True, output_hidden_states=True
        )
        _sync(target_device)
        exact_prompt_time = time.perf_counter() - exact_prompt_start
    full_prompt_state = VariantState(
        logits=exact_prompt_output.logits[:, -1, :].detach(),
        cache=_detach_legacy(to_legacy_cache(exact_prompt_output.past_key_values)),
        timings={"target_full_prompt_prefill_s": exact_prompt_time},
    )

    # Hidden maps and suffix caches are built only over prompt_tokens[:, :-1].
    with torch.inference_mode():
        _sync(target_device)
        exact_prefix_start = time.perf_counter()
        exact_prefix_output = target_model(
            input_ids=prefix, use_cache=True, output_hidden_states=True
        )
        _sync(target_device)
        exact_prefix_time = time.perf_counter() - exact_prefix_start
    exact_prefix_cache = _detach_legacy(
        to_legacy_cache(exact_prefix_output.past_key_values)
    )
    exact_state = _decode_boundary_from_prefix_cache(
        target_model,
        boundary_token=boundary_token,
        prefix_cache=exact_prefix_cache,
        timings={
            "target_exact_prefix_prefill_s": exact_prefix_time,
            "composed_transfer_s": exact_prefix_time,
        },
    )
    exact_prefix_hidden = _hidden_tuple(
        exact_prefix_output, min_required=max(boundaries)
    )

    source_prefix = (
        prefix if source_device == target_device else prefix.to(device=source_device)
    )
    with torch.inference_mode():
        _sync(source_device)
        source_start = time.perf_counter()
        source_output = source_model(
            input_ids=source_prefix, use_cache=True, output_hidden_states=True
        )
        _sync(source_device)
        source_time = time.perf_counter() - source_start
    source_hidden = _hidden_tuple(
        source_output, min_required=max(hidden_maps.source_taps)
    )
    source_cache = to_legacy_cache(source_output.past_key_values)
    _sync(source_device)
    _sync(target_device)
    map_start = time.perf_counter()
    mapped_layers = _map_source_cache_to_target_device(
        source_cache,
        mapper,
        positions=prefix_positions,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=source_device,
        target_device=target_device,
    )
    _sync(source_device)
    _sync(target_device)
    mapping_time = time.perf_counter() - map_start
    mapped_prefix_cache = tuple((layer.keys, layer.values) for layer in mapped_layers)

    baseline_state = _mapped_baseline_state(
        source_model=source_model,
        target_model=target_model,
        mapper=mapper,
        prefix=prompt_tokens,
        source_rope=source_rope,
        target_rope=target_rope,
        source_prefill_time_s=source_time,
        device=target_device,
        source_device=source_device,
    )

    rows: list[dict[str, Any]] = []
    oracle_nll = _score_continuation(
        target_model, exact_state.logits, exact_state.cache, continuation
    )
    exact_row = _score_variant_row(
        sample=sample,
        variant="exact_target",
        boundary=None,
        ridge_lambda=None,
        state=exact_state,
        exact_state=exact_state,
        target_model=target_model,
        continuation=continuation,
        oracle_nll=oracle_nll,
        forced_steps=forced_steps,
        rollout_tokens=rollout_tokens,
    )
    exact_row["full_prefill_incremental_logit_max_abs_error"] = float(
        torch.max(torch.abs(full_prompt_state.logits.float() - exact_state.logits.float()))
        .detach()
        .cpu()
        .item()
    )
    exact_row["full_prefill_incremental_kl"] = float(
        kl_divergence_from_logits(full_prompt_state.logits, exact_state.logits)
    )
    exact_row["full_prefill_incremental_top1_agreement"] = float(
        top1_agreement(full_prompt_state.logits, exact_state.logits)
    )
    rows.append(exact_row)
    baseline_row = _score_variant_row(
        sample=sample,
        variant="mapped_baseline",
        boundary=None,
        ridge_lambda=None,
        state=baseline_state,
        exact_state=exact_state,
        target_model=target_model,
        continuation=continuation,
        oracle_nll=oracle_nll,
        forced_steps=forced_steps,
        rollout_tokens=rollout_tokens,
    )
    rows.append(baseline_row)

    ceiling_by_boundary: dict[int, dict[str, Any]] = {}
    for boundary in boundaries:
        exact_lower = exact_prefix_cache[:boundary]
        exact_boundary_hidden = exact_prefix_hidden[boundary].detach()
        try:
            _sync(target_device)
            suffix_start = time.perf_counter()
            exact_suffix_prefix = execute_target_suffix_layers(
                target_model,
                boundary_hidden=exact_boundary_hidden,
                lower_cache=exact_lower,
                boundary=boundary,
                attention_mask=torch.ones_like(prefix),
                cache_position=prefix_positions,
                position_ids=prefix_positions.unsqueeze(0),
            )
            _sync(target_device)
            suffix_time = time.perf_counter() - suffix_start
            exact_suffix_state = _decode_boundary_from_prefix_cache(
                target_model,
                boundary_token=boundary_token,
                prefix_cache=exact_suffix_prefix.cache,
                timings={
                    "target_exact_prefix_prefill_s": exact_prefix_time,
                    "target_suffix_s": suffix_time,
                    "composed_transfer_s": exact_prefix_time + suffix_time,
                },
            )
            exact_suffix_row = _score_variant_row(
                sample=sample,
                variant="exact_suffix_control",
                boundary=boundary,
                ridge_lambda=None,
                state=exact_suffix_state,
                exact_state=exact_state,
                target_model=target_model,
                continuation=continuation,
                oracle_nll=oracle_nll,
                forced_steps=forced_steps,
                rollout_tokens=rollout_tokens,
            )
            _add_exact_suffix_errors(
                exact_suffix_row,
                candidate=exact_suffix_state,
                exact=exact_state,
                thresholds=thresholds or {},
            )
            rows.append(exact_suffix_row)
        except Exception as exc:
            rows.append(_error_row(sample, "exact_suffix_control", boundary, None, exc))

        try:
            _sync(target_device)
            ceiling_suffix_start = time.perf_counter()
            ceiling_prefix = execute_target_suffix_layers(
                target_model,
                boundary_hidden=exact_boundary_hidden,
                lower_cache=mapped_prefix_cache[:boundary],
                boundary=boundary,
                attention_mask=torch.ones_like(prefix),
                cache_position=prefix_positions,
                position_ids=prefix_positions.unsqueeze(0),
            )
            _sync(target_device)
            ceiling_suffix_time = time.perf_counter() - ceiling_suffix_start
            ceiling_state = _decode_boundary_from_prefix_cache(
                target_model,
                boundary_token=boundary_token,
                prefix_cache=ceiling_prefix.cache,
                timings={
                    "source_prefill_s": source_time,
                    "kv_mapping_s": mapping_time,
                    "target_suffix_s": ceiling_suffix_time,
                    "composed_transfer_s": source_time
                    + mapping_time
                    + ceiling_suffix_time,
                },
            )
            ceiling_row = _score_variant_row(
                sample=sample,
                variant="operational_causal_ceiling",
                boundary=boundary,
                ridge_lambda=None,
                state=ceiling_state,
                exact_state=exact_state,
                target_model=target_model,
                continuation=continuation,
                oracle_nll=oracle_nll,
                forced_steps=forced_steps,
                rollout_tokens=rollout_tokens,
            )
            ceiling_by_boundary[boundary] = ceiling_row
            rows.append(ceiling_row)
        except Exception as exc:
            rows.append(
                _error_row(sample, "operational_causal_ceiling", boundary, None, exc)
            )

        source_tap = hidden_maps.source_tap_for_boundary(boundary)
        _sync(source_device)
        _sync(target_device)
        hidden_transfer_start = time.perf_counter()
        source_hidden_on_target = source_hidden[source_tap].to(
            device=target_device, dtype=torch.float64
        )
        _sync(target_device)
        hidden_transfer_time = time.perf_counter() - hidden_transfer_start
        for lambda_ in ridge_lambdas:
            try:
                hidden_map = hidden_maps.map_for(
                    boundary=boundary, ridge_lambda=float(lambda_)
                )
                _sync(target_device)
                hidden_map_start = time.perf_counter()
                mapped_hidden = hidden_map.predict(source_hidden_on_target).to(
                    device=prefix.device,
                    dtype=exact_boundary_hidden.dtype,
                )
                _sync(target_device)
                hidden_map_time = (
                    hidden_transfer_time + time.perf_counter() - hidden_map_start
                )
                for variant, hidden in (
                    ("hidden_anchor", mapped_hidden),
                    (
                        "shuffled_mapped_hidden",
                        _deterministic_position_shuffle(mapped_hidden),
                    ),
                ):
                    _sync(target_device)
                    suffix_start = time.perf_counter()
                    suffix_prefix = execute_target_suffix_layers(
                        target_model,
                        boundary_hidden=hidden,
                        lower_cache=mapped_prefix_cache[:boundary],
                        boundary=boundary,
                        attention_mask=torch.ones_like(prefix),
                        cache_position=prefix_positions,
                        position_ids=prefix_positions.unsqueeze(0),
                    )
                    _sync(target_device)
                    suffix_time = time.perf_counter() - suffix_start
                    state = _decode_boundary_from_prefix_cache(
                        target_model,
                        boundary_token=boundary_token,
                        prefix_cache=suffix_prefix.cache,
                        timings={
                            "source_prefill_s": source_time,
                            "kv_mapping_s": mapping_time,
                            "hidden_mapping_s": hidden_map_time,
                            "target_suffix_s": suffix_time,
                            "composed_transfer_s": source_time
                            + mapping_time
                            + hidden_map_time
                            + suffix_time,
                        },
                    )
                    row = _score_variant_row(
                        sample=sample,
                        variant=cast(Variant, variant),
                        boundary=boundary,
                        ridge_lambda=float(lambda_),
                        state=state,
                        exact_state=exact_state,
                        target_model=target_model,
                        continuation=continuation,
                        oracle_nll=oracle_nll,
                        forced_steps=forced_steps,
                        rollout_tokens=rollout_tokens,
                    )
                    if variant == "hidden_anchor":
                        _add_gap_recovery(
                            row,
                            baseline_row=baseline_row,
                            ceiling_row=ceiling_by_boundary.get(boundary),
                        )
                    rows.append(row)
            except Exception as exc:
                rows.append(
                    _error_row(sample, "hidden_anchor", boundary, float(lambda_), exc)
                )
    return rows


def execute_target_suffix_layers(
    model: Any,
    *,
    boundary_hidden: Any,
    lower_cache: Sequence[Any],
    boundary: int,
    attention_mask: Any | None = None,
    cache_position: Any | None = None,
    position_ids: Any | None = None,
    cache_factory: Callable[[Sequence[tuple[Any, Any]]], Any] = create_dynamic_cache,
) -> SuffixExecutionResult:
    """Execute actual decoder layers ``boundary..end`` and return composed real KV.

    ``lower_cache`` must contain exactly the already-materialized target KV layers
    below ``boundary``. The function never creates upper-layer KV by regression.
    Upper KV is produced only by calling the target decoder layer modules.
    """
    torch = _torch()
    layers = _decoder_layers(model)
    if boundary < 0 or boundary > len(layers):
        raise ValueError("boundary is outside the target decoder depth")
    lower = tuple(
        (layer.keys, layer.values) for layer in normalise_cache_layers(lower_cache)
    )
    if len(lower) != boundary:
        raise ValueError("lower_cache must contain exactly boundary layers")
    if not torch.is_tensor(boundary_hidden):
        raise TypeError("boundary_hidden must be a real torch tensor")
    if boundary_hidden.ndim != 3:
        raise ValueError("boundary_hidden must have shape [batch, sequence, hidden]")
    batch, sequence = int(boundary_hidden.shape[0]), int(boundary_hidden.shape[1])
    if sequence <= 0:
        raise ValueError("boundary_hidden sequence must be non-empty")
    device = boundary_hidden.device
    cache_position = (
        torch.arange(sequence, device=device, dtype=torch.long)
        if cache_position is None
        else torch.as_tensor(cache_position, device=device, dtype=torch.long)
    )
    if cache_position.ndim != 1 or int(cache_position.numel()) != sequence:
        raise ValueError(
            "cache_position must be a 1D tensor matching the sequence length"
        )
    position_ids = (
        cache_position.unsqueeze(0).expand(batch, -1)
        if position_ids is None
        else torch.as_tensor(position_ids, device=device, dtype=torch.long)
    )
    if tuple(position_ids.shape) != (batch, sequence):
        raise ValueError("position_ids must have shape [batch, sequence]")
    if attention_mask is not None:
        attention_mask = torch.as_tensor(attention_mask, device=device)
    causal_mask = _target_causal_mask(
        model,
        boundary_hidden,
        attention_mask=attention_mask,
        cache_position=cache_position,
        position_ids=position_ids,
        key_length=sequence,
    )
    dynamic_cache = cache_factory(_move_legacy(lower, device=device))
    hidden_states = boundary_hidden
    position_embeddings = _rotary_position_embeddings(
        model, hidden_states, position_ids
    )
    for layer_index in range(boundary, len(layers)):
        layer = layers[layer_index]
        hidden_states = _call_decoder_layer(
            layer,
            hidden_states,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_values=dynamic_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            layer_index=layer_index,
        )
    full_cache = to_legacy_cache(dynamic_cache)
    if len(full_cache) != len(layers):
        raise HiddenAnchorBlocked(
            f"target suffix execution produced {len(full_cache)} cache layers, expected {len(layers)}"
        )
    logits = _lm_logits(model, hidden_states)
    return SuffixExecutionResult(
        hidden_states=hidden_states,
        logits=logits,
        cache=tuple(full_cache),
        cache_position=cache_position,
        attention_mask=causal_mask,
    )


def save_hidden_map_artifact(artifact: HiddenMapArtifact, path: str | Path) -> Path:
    """Save hidden maps as safetensors with deterministic JSON metadata."""
    from safetensors.torch import save_file

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, Any] = {}
    for index, item in enumerate(artifact.maps):
        tensors[f"maps.{index}.x_mean"] = item.ridge.x_mean.detach().cpu().contiguous()
        tensors[f"maps.{index}.y_mean"] = item.ridge.y_mean.detach().cpu().contiguous()
        tensors[f"maps.{index}.coef"] = item.ridge.coef.detach().cpu().contiguous()
    metadata = {
        "artifact_json": json.dumps(
            artifact.to_description(), sort_keys=True, separators=(",", ":")
        )
    }
    temporary = destination.with_name(f".{destination.name}.tmp")
    save_file(tensors, str(temporary), metadata=metadata)
    os.replace(temporary, destination)
    return destination


def load_hidden_map_artifact(
    path: str | Path, *, device: str = "cpu"
) -> HiddenMapArtifact:
    """Load hidden-boundary maps from safetensors."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(path), framework="pt") as handle:
        metadata = dict(handle.metadata() or {})
    if "artifact_json" not in metadata:
        raise ValueError("hidden map artifact missing artifact_json metadata")
    description = json.loads(metadata["artifact_json"])
    if description.get("format_version") != HIDDEN_MAP_FORMAT:
        raise ValueError("unsupported hidden map artifact format")
    tensors = load_file(str(path), device=device)
    maps: list[HiddenBoundaryMap] = []
    for item in description["maps"]:
        index = int(item["index"])
        regularization = float(item["ridge_lambda"])
        ridge = RidgeMap(
            x_mean=tensors[f"maps.{index}.x_mean"].to(dtype=torch.float64),
            y_mean=tensors[f"maps.{index}.y_mean"].to(dtype=torch.float64),
            coef=tensors[f"maps.{index}.coef"].to(dtype=torch.float64),
            regularization=regularization,
        )
        maps.append(
            HiddenBoundaryMap(
                source_tap=int(item["source_tap"]),
                target_boundary=int(item["target_boundary"]),
                ridge_lambda=regularization,
                ridge=ridge,
            )
        )
    return HiddenMapArtifact(
        source_model_id=str(description["source_model_id"]),
        source_revision=str(description["source_revision"]),
        target_model_id=str(description["target_model_id"]),
        target_revision=str(description["target_revision"]),
        source_taps=tuple(int(value) for value in description["source_taps"]),
        target_boundaries=tuple(
            int(value) for value in description["target_boundaries"]
        ),
        ridge_lambdas=tuple(float(value) for value in description["ridge_lambdas"]),
        maps=tuple(maps),
        sample_provenance=dict(description.get("sample_provenance", {})),
        mapper_provenance=dict(description.get("mapper_provenance", {})),
        metadata=dict(description.get("metadata", {})),
        format_version=str(description["format_version"]),
    )


def _hidden_maps_to_device(
    artifact: HiddenMapArtifact, *, device: str
) -> HiddenMapArtifact:
    """Return an equivalent artifact whose FP64 ridge tensors are device-resident."""
    torch = _torch()
    maps = tuple(
        HiddenBoundaryMap(
            source_tap=item.source_tap,
            target_boundary=item.target_boundary,
            ridge_lambda=item.ridge_lambda,
            ridge=RidgeMap(
                x_mean=item.ridge.x_mean.to(device=device, dtype=torch.float64),
                y_mean=item.ridge.y_mean.to(device=device, dtype=torch.float64),
                coef=item.ridge.coef.to(device=device, dtype=torch.float64),
                regularization=item.ridge.regularization,
            ),
        )
        for item in artifact.maps
    )
    return HiddenMapArtifact(
        source_model_id=artifact.source_model_id,
        source_revision=artifact.source_revision,
        target_model_id=artifact.target_model_id,
        target_revision=artifact.target_revision,
        source_taps=artifact.source_taps,
        target_boundaries=artifact.target_boundaries,
        ridge_lambdas=artifact.ridge_lambdas,
        maps=maps,
        sample_provenance=artifact.sample_provenance,
        mapper_provenance=artifact.mapper_provenance,
        metadata=artifact.metadata,
        format_version=artifact.format_version,
    )


def load_wikitext_samples(
    phase: HiddenAnchorProtocolPhase,
    *,
    tokenizer: Any,
    prefix_length: int,
    continuation_length: int,
) -> list[HiddenAnchorSample]:
    """Load protocol-pinned WikiText train chunks, never the reserved cfg test split."""
    from datasets import load_dataset

    if phase.split.lower() in {"test", "final"} or "test" in phase.split.lower():
        raise ValueError("hidden-anchor sweep refuses reserved test/final splits")
    kwargs: dict[str, Any] = {
        "path": phase.dataset_id,
        "name": phase.dataset_name,
        "split": phase.split,
    }
    if phase.revision is not None:
        kwargs["revision"] = phase.revision
    dataset: Any = load_dataset(
        **{key: value for key, value in kwargs.items() if value is not None}
    )
    text = "\n\n".join(
        str(row[phase.text_key]) for row in dataset if str(row[phase.text_key]).strip()
    )
    token_ids = [
        int(token) for token in tokenizer.encode(text, add_special_tokens=False)
    ]
    chunk_length = prefix_length + continuation_length
    samples: list[HiddenAnchorSample] = []
    for index in range(phase.count):
        # Protocol offsets are exclusive, matching the diagnostic replay loader:
        # offset 0 means begin with chunk 1, never the un-audited chunk 0.
        chunk_index = phase.chunk_offset + 1 + index
        offset = chunk_index * chunk_length
        chunk = tuple(token_ids[offset : offset + chunk_length])
        if len(chunk) != chunk_length:
            raise ValueError(
                f"protocol WikiText split only supplied {len(samples)} complete chunks"
            )
        prefix = chunk[:prefix_length]
        continuation = chunk[prefix_length:]
        digest = token_sha256(chunk)
        samples.append(
            HiddenAnchorSample(
                exact_id=f"{phase.dataset_id}:{phase.split}:token_offset:{offset}:{digest}",
                token_hash=digest,
                token_ids=chunk,
                prefix_ids=prefix,
                continuation_ids=continuation,
                token_offset=offset,
            )
        )
    return samples


def aggregate_sweep_results(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        key = json.dumps(
            {
                "variant": row.get("variant"),
                "boundary": row.get("boundary"),
                "ridge_lambda": row.get("ridge_lambda"),
            },
            sort_keys=True,
        )
        grouped.setdefault(key, []).append(row)
    aggregates: dict[str, Any] = {}
    metric_names = (
        "next_token_kl",
        "next_token_top1_agreement",
        "oracle_forced_32step_mean_kl",
        "oracle_forced_32step_top1_agreement",
        "kl32_gap_recovery",
        "exact_suffix_logit_max_abs_error",
        "exact_suffix_cache_max_abs_error",
        "continuation_nll",
        "continuation_ppl_ratio",
        "greedy_common_prefix_tokens",
        "source_prefill_s",
        "kv_mapping_s",
        "hidden_mapping_s",
        "target_suffix_s",
        "boundary_decode_s",
        "composed_transfer_s",
    )
    for key, items in sorted(grouped.items()):
        identity = json.loads(key)
        aggregate = dict(identity)
        aggregate["samples"] = len(items)
        for metric in metric_names:
            values = [
                float(row[metric])
                for row in items
                if isinstance(row.get(metric), int | float)
                and math.isfinite(float(row[metric]))
            ]
            if values:
                aggregate[f"{metric}_mean"] = sum(values) / len(values)
                aggregate[f"{metric}_se"] = _standard_error(values)
        aggregates[key] = aggregate
    return aggregates


def select_best_hidden_anchor(
    aggregates: Mapping[str, Mapping[str, Any]],
    *,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Select the lowest-KL candidate at an oracle-feasible boundary."""
    thresholds = thresholds or {}
    minimum_recovery = float(
        thresholds.get(
            "pilot_ceiling_gap_recovery", thresholds.get("min_kl32_gap_recovery", 0.8)
        )
    )
    baseline = next(
        (
            row
            for row in aggregates.values()
            if row.get("variant") == "mapped_baseline"
        ),
        None,
    )
    exact = next(
        (row for row in aggregates.values() if row.get("variant") == "exact_target"),
        None,
    )
    baseline_kl = (
        baseline.get("oracle_forced_32step_mean_kl_mean") if baseline else None
    )
    exact_kl = exact.get("oracle_forced_32step_mean_kl_mean") if exact else None
    feasible_boundaries: dict[int, dict[str, Any]] = {}
    if isinstance(baseline_kl, int | float) and isinstance(exact_kl, int | float):
        denominator = float(baseline_kl) - float(exact_kl)
        for row in aggregates.values():
            if row.get("variant") != "operational_causal_ceiling":
                continue
            boundary = row.get("boundary")
            ceiling_kl = row.get("oracle_forced_32step_mean_kl_mean")
            if not isinstance(boundary, int) or not isinstance(ceiling_kl, int | float):
                continue
            recovery = (
                (float(baseline_kl) - float(ceiling_kl)) / denominator
                if abs(denominator) > 1e-12
                else math.nan
            )
            feasible_boundaries[boundary] = {
                "oracle_boundary_gap_recovery": recovery,
                "passed_oracle_boundary_ceiling": recovery >= minimum_recovery,
                "oracle_forced_32step_mean_kl_mean": float(ceiling_kl),
            }
    candidates: list[Mapping[str, Any]] = []
    decisions: dict[str, Any] = {}
    for key, row in aggregates.items():
        if row.get("variant") != "hidden_anchor":
            continue
        recovery = row.get("kl32_gap_recovery_mean")
        kl32 = row.get("oracle_forced_32step_mean_kl_mean")
        boundary = row.get("boundary")
        ceiling = feasible_boundaries.get(int(boundary)) if isinstance(boundary, int) else None
        passed = bool(ceiling and ceiling["passed_oracle_boundary_ceiling"])
        decisions[key] = {
            "passed_oracle_boundary_ceiling": passed,
            "oracle_boundary_gap_recovery": (
                ceiling.get("oracle_boundary_gap_recovery") if ceiling else None
            ),
            "kl32_gap_recovery_mean": recovery,
            "oracle_forced_32step_mean_kl_mean": kl32,
        }
        if passed and isinstance(kl32, int | float):
            candidates.append(row)
    if not candidates:
        return {
            "selected": None,
            "reason": "no operational oracle boundary reached the protocol recovery ceiling",
            "oracle_boundaries": feasible_boundaries,
            "decisions": decisions,
        }
    selected = min(
        candidates,
        key=lambda row: (
            float(row.get("oracle_forced_32step_mean_kl_mean", math.inf)),
            -int(row.get("boundary", -1)),
            -float(row.get("ridge_lambda", -math.inf)),
        ),
    )
    return {
        "selected": {
            "boundary": selected.get("boundary"),
            "ridge_lambda": selected.get("ridge_lambda"),
            "kl32_gap_recovery_mean": selected.get("kl32_gap_recovery_mean"),
            "oracle_forced_32step_mean_kl_mean": selected.get(
                "oracle_forced_32step_mean_kl_mean"
            ),
            "next_token_top1_agreement_mean": selected.get(
                "next_token_top1_agreement_mean"
            ),
            "continuation_ppl_ratio_mean": selected.get("continuation_ppl_ratio_mean"),
        },
        "reason": "oracle boundary passed; chose lowest candidate KL@32 with larger-boundary/lambda tie-breaks",
        "oracle_boundaries": feasible_boundaries,
        "decisions": decisions,
    }


def write_progress(output_dir: Path, payload: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "progress.json", dict(payload))


def finalise(output_dir: Path, payload: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    final_path = output_dir / "final.json"
    if final_path.exists():
        existing = json.loads(final_path.read_text(encoding="utf-8"))
        if existing != dict(payload):
            raise ValueError(
                "final artifact is immutable and differs from requested result"
            )
        return
    write_artifact_json(final_path, dict(payload))


def _score_variant_row(
    *,
    sample: HiddenAnchorSample,
    variant: Variant,
    boundary: int | None,
    ridge_lambda: float | None,
    state: VariantState,
    exact_state: VariantState,
    target_model: Any,
    continuation: Any,
    oracle_nll: float,
    forced_steps: int,
    rollout_tokens: int,
) -> dict[str, Any]:
    forced_ref, forced_candidate, forced_tokens = oracle_forced_decode_logits(
        target_model,
        exact_state.logits,
        exact_state.cache,
        state.logits,
        state.cache,
        steps=forced_steps,
    )
    forced = oracle_forced_multistep_fidelity(
        forced_ref, forced_candidate, checkpoints=(forced_steps,)
    )
    checkpoint = forced["checkpoints"][forced_steps]
    nll = _score_continuation(target_model, state.logits, state.cache, continuation)
    oracle_rollout = _greedy_rollout(
        target_model, exact_state.logits, exact_state.cache, tokens=rollout_tokens
    )
    candidate_rollout = _greedy_rollout(
        target_model, state.logits, state.cache, tokens=rollout_tokens
    )
    row = {
        "status": "ok",
        "sample_id": sample.exact_id,
        "token_hash": sample.token_hash,
        "token_offset": sample.token_offset,
        "variant": variant,
        "boundary": boundary,
        "ridge_lambda": ridge_lambda,
        "next_token_kl": float(
            kl_divergence_from_logits(exact_state.logits, state.logits)
        ),
        "next_token_top1_agreement": float(
            top1_agreement(exact_state.logits, state.logits)
        ),
        "oracle_forced_32step_mean_kl": float(checkpoint["mean_kl_from_oracle"]),
        "oracle_forced_32step_top1_agreement": float(checkpoint["mean_top1_agreement"]),
        "oracle_forced_tokens": [int(token) for token in forced_tokens],
        "continuation_nll": float(nll),
        "exact_continuation_nll": float(oracle_nll),
        "continuation_ppl_ratio": math.exp(min(50.0, float(nll) - float(oracle_nll))),
        "greedy_common_prefix_tokens": _common_prefix(
            oracle_rollout, candidate_rollout
        ),
        "oracle_rollout_token_ids": oracle_rollout,
        "candidate_rollout_token_ids": candidate_rollout,
    }
    row.update({key: float(value) for key, value in state.timings.items()})
    return row


def _decode_boundary_from_prefix_cache(
    target_model: Any,
    *,
    boundary_token: Any,
    prefix_cache: Sequence[tuple[Any, Any]],
    timings: Mapping[str, float],
) -> VariantState:
    torch = _torch()
    legacy = tuple(prefix_cache)
    if not legacy:
        raise ValueError("prefix_cache must not be empty")
    prefix_length = int(legacy[0][0].shape[2])
    dynamic = create_dynamic_cache(_move_legacy(legacy, device=boundary_token.device))
    position = torch.tensor(
        [prefix_length], device=boundary_token.device, dtype=torch.long
    )
    with torch.inference_mode():
        _sync(boundary_token.device)
        start = time.perf_counter()
        output = target_model(
            input_ids=boundary_token,
            past_key_values=dynamic,
            cache_position=position,
            position_ids=position.unsqueeze(0),
            use_cache=True,
        )
        _sync(boundary_token.device)
        elapsed = time.perf_counter() - start
    merged = dict(timings)
    merged["boundary_decode_s"] = elapsed
    merged["composed_transfer_s"] = (
        float(merged.get("composed_transfer_s", 0.0)) + elapsed
    )
    return VariantState(
        logits=output.logits[:, -1, :].detach(),
        cache=_detach_legacy(to_legacy_cache(output.past_key_values)),
        timings={key: float(value) for key, value in merged.items()},
    )


def _add_gap_recovery(
    row: dict[str, Any],
    *,
    baseline_row: Mapping[str, Any],
    ceiling_row: Mapping[str, Any] | None,
) -> None:
    if ceiling_row is None:
        return
    baseline = float(baseline_row.get("oracle_forced_32step_mean_kl", math.nan))
    ceiling = float(ceiling_row.get("oracle_forced_32step_mean_kl", math.nan))
    candidate = float(row.get("oracle_forced_32step_mean_kl", math.nan))
    denominator = baseline - ceiling
    if math.isfinite(denominator) and abs(denominator) > 1e-12:
        row["kl32_gap_recovery"] = (baseline - candidate) / denominator
        row["kl32_gap_recovery_denominator"] = denominator


def _add_exact_suffix_errors(
    row: dict[str, Any],
    *,
    candidate: VariantState,
    exact: VariantState,
    thresholds: Mapping[str, float],
) -> None:
    torch = _torch()
    logit_error = float(
        torch.max(torch.abs(candidate.logits.float() - exact.logits.float()))
        .detach()
        .cpu()
    )
    cache_error = _cache_max_abs_error(candidate.cache, exact.cache)
    row["exact_suffix_logit_max_abs_error"] = logit_error
    row["exact_suffix_cache_max_abs_error"] = cache_error
    row["exact_suffix_logit_within_threshold"] = logit_error <= float(
        thresholds.get("exact_suffix_logit_max_abs_error", math.inf)
    )
    row["exact_suffix_cache_within_threshold"] = cache_error <= float(
        thresholds.get("exact_suffix_cache_max_abs_error", math.inf)
    )


def _cache_max_abs_error(candidate: Sequence[Any], exact: Sequence[Any]) -> float:
    torch = _torch()
    errors: list[float] = []
    cand_layers = normalise_cache_layers(candidate)
    exact_layers = normalise_cache_layers(exact)
    for cand, ref in zip(cand_layers, exact_layers, strict=True):
        errors.append(
            float(
                torch.max(torch.abs(cand.keys.float() - ref.keys.float()))
                .detach()
                .cpu()
            )
        )
        errors.append(
            float(
                torch.max(torch.abs(cand.values.float() - ref.values.float()))
                .detach()
                .cpu()
            )
        )
    return max(errors) if errors else 0.0


def _hidden_holdout_diagnostics(
    artifact: HiddenMapArtifact,
    *,
    holdout_source_rows: Mapping[int, Sequence[Any]],
    holdout_target_rows: Mapping[int, Sequence[Any]],
    device: Any,
) -> list[dict[str, Any]]:
    torch = _torch()
    rows: list[dict[str, Any]] = []
    for boundary in artifact.target_boundaries:
        source_tap = artifact.source_tap_for_boundary(boundary)
        if not holdout_source_rows[source_tap] or not holdout_target_rows[boundary]:
            continue
        x = torch.cat(tuple(holdout_source_rows[source_tap]), dim=0).to(
            device=device, dtype=torch.float64
        )
        y = torch.cat(tuple(holdout_target_rows[boundary]), dim=0).to(
            device=device, dtype=torch.float64
        )
        denom = torch.sqrt(torch.mean(y.square())).clamp_min(1e-12)
        for lambda_ in artifact.ridge_lambdas:
            pred = artifact.map_for(
                boundary=boundary, ridge_lambda=float(lambda_)
            ).predict(x)
            rmse = torch.sqrt(torch.mean((pred - y).square()))
            rows.append(
                {
                    "source_tap": source_tap,
                    "target_boundary": boundary,
                    "ridge_lambda": float(lambda_),
                    "holdout_rows": int(x.shape[0]),
                    "hidden_nrmse": float((rmse / denom).detach().cpu()),
                    "hidden_cosine": float(
                        torch.nn.functional.cosine_similarity(
                            pred.flatten(), y.flatten(), dim=0
                        )
                        .detach()
                        .cpu()
                    ),
                }
            )
    return rows


def _mapped_baseline_state(
    *,
    source_model: Any,
    target_model: Any,
    mapper: TransferMapArtifact,
    prefix: Any,
    source_rope: Any,
    target_rope: Any,
    source_prefill_time_s: float,
    device: str,
    source_device: str | None = None,
) -> VariantState:
    """Mapped baseline: decode the last prefix token from mapped prefix-minus-one KV."""
    torch = _torch()
    target_device = device
    source_device = source_device or target_device
    target_prefix_minus_one = prefix[:, :-1]
    source_prefix_minus_one = (
        target_prefix_minus_one
        if source_device == target_device
        else target_prefix_minus_one.to(device=source_device)
    )
    last = prefix[:, -1:]
    positions = torch.arange(
        target_prefix_minus_one.shape[1], device=prefix.device, dtype=torch.long
    )
    with torch.inference_mode():
        _sync(source_device)
        source_start = time.perf_counter()
        source_out = source_model(input_ids=source_prefix_minus_one, use_cache=True)
        _sync(source_device)
        source_time = time.perf_counter() - source_start
    _sync(source_device)
    _sync(target_device)
    map_start = time.perf_counter()
    mapped = _map_source_cache_to_target_device(
        to_legacy_cache(source_out.past_key_values),
        mapper,
        positions=positions,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=source_device,
        target_device=target_device,
    )
    _sync(source_device)
    _sync(target_device)
    map_time = time.perf_counter() - map_start
    mapped_cache = tuple((layer.keys, layer.values) for layer in mapped)
    dynamic = create_dynamic_cache(_move_legacy(mapped_cache, device=prefix.device))
    cache_position = torch.tensor(
        [target_prefix_minus_one.shape[1]], device=prefix.device, dtype=torch.long
    )
    with torch.inference_mode():
        _sync(target_device)
        decode_start = time.perf_counter()
        output = target_model(
            input_ids=last,
            past_key_values=dynamic,
            cache_position=cache_position,
            position_ids=cache_position.unsqueeze(0),
            use_cache=True,
        )
        _sync(target_device)
        decode_time = time.perf_counter() - decode_start
    return VariantState(
        logits=output.logits[:, -1, :].detach(),
        cache=_detach_legacy(to_legacy_cache(output.past_key_values)),
        timings={
            "source_prefill_s": source_time,
            "source_prefill_full_prefix_s": source_prefill_time_s,
            "kv_mapping_s": map_time,
            "mapped_boundary_decode_s": decode_time,
            "composed_transfer_s": source_time + map_time + decode_time,
        },
    )


def _error_row(
    sample: HiddenAnchorSample,
    variant: str,
    boundary: int | None,
    ridge_lambda: float | None,
    exc: BaseException,
) -> dict[str, Any]:
    return {
        "status": "error",
        "sample_id": sample.exact_id,
        "token_hash": sample.token_hash,
        "token_offset": sample.token_offset,
        "variant": variant,
        "boundary": boundary,
        "ridge_lambda": ridge_lambda,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def _calibration_tokenized_samples(
    cfg: Any,
    *,
    protocol: HiddenAnchorProtocol,
    tokenizer: Any,
    count: int,
) -> tuple[tuple[TokenizedSample, ...], DatasetSelectionManifest]:
    calibration = dict(protocol.raw.get("calibration", {}))
    dataset_id = str(calibration.get("dataset_id", cfg.data.calibration.dataset_id))
    dataset_name = calibration.get("dataset_name", cfg.data.calibration.name)
    split = str(calibration.get("dataset_split", cfg.data.calibration.split))
    text_key = str(calibration.get("text_key", cfg.data.calibration.text_key))
    revision = str(calibration.get("dataset_revision", cfg.data.calibration.revision))
    scan_limit = int(calibration.get("scan_limit", cfg.data.scan_limit))
    sequence_length = int(
        calibration.get("sequence_length", cfg.data.calibration_sequence_length)
    )
    # FineWeb rows vary widely in token length. Rank a bounded candidate pool
    # before tokenization, then retain exactly the protocol-pinned number of
    # 1,024-token samples. This mirrors the proven real-checkpoint capture path
    # and avoids materializing the multi-million-row split locally.
    candidate_count = min(count * 8, scan_limit)
    selection = load_and_select_dataset_samples(
        path=dataset_id,
        name=dataset_name,
        split=split,
        count=candidate_count,
        text_key=text_key,
        id_key=cfg.data.calibration.id_key,
        namespace="qwen3-hidden-anchor-calibration-v2",
        streaming=True,
        loader_kwargs={"revision": revision},
        max_rows=scan_limit,
    )
    samples = tokenize_samples(
        selection.samples,
        tokenizer,
        sequence_length=sequence_length,
        add_special_tokens=False,
        require_exact_length=True,
    )
    if len(samples) < count:
        raise ValueError(
            f"only {len(samples)} calibration samples remained after tokenization"
        )
    return tuple(samples[:count]), selection


def _call_decoder_layer(
    layer: Any,
    hidden_states: Any,
    *,
    attention_mask: Any,
    position_ids: Any,
    past_key_values: Any,
    cache_position: Any,
    position_embeddings: Any,
    layer_index: int,
) -> Any:
    try:
        output = layer(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            output_attentions=False,
            use_cache=True,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
    except TypeError as exc:
        raise HiddenAnchorBlocked(
            "target decoder layer call failed for layer "
            f"{layer_index} with locked Transformers 4.57 Qwen3 plural past_key_values signature"
        ) from exc
    if isinstance(output, tuple):
        return output[0]
    return output


def _qwen_causal_mask(
    hidden_states: Any,
    *,
    attention_mask: Any | None,
    cache_position: Any,
    key_length: int,
) -> Any:
    torch = _torch()
    batch, query_length = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    dtype = (
        hidden_states.dtype if torch.is_floating_point(hidden_states) else torch.float32
    )
    min_value = torch.finfo(dtype).min
    query_positions = cache_position.view(1, query_length, 1)
    key_positions = torch.arange(
        key_length, device=hidden_states.device, dtype=torch.long
    ).view(1, 1, key_length)
    blocked = key_positions > query_positions
    mask = torch.zeros(
        (batch, 1, query_length, key_length), device=hidden_states.device, dtype=dtype
    )
    mask = mask.masked_fill(blocked.unsqueeze(1), min_value)
    if attention_mask is not None:
        if attention_mask.ndim != 2 or attention_mask.shape[0] != batch:
            raise ValueError("attention_mask must have shape [batch, sequence]")
        visible = attention_mask[:, :key_length].to(device=hidden_states.device).bool()
        pad_blocked = ~visible.view(batch, 1, 1, key_length)
        mask = mask.masked_fill(pad_blocked, min_value)
    return mask


def _target_causal_mask(
    model: Any,
    hidden_states: Any,
    *,
    attention_mask: Any | None,
    cache_position: Any,
    position_ids: Any,
    key_length: int,
) -> Any:
    """Build the exact no-past prefill mask used by the installed target model.

    The lower-layer cache is already populated for the same prefix, but every
    suffix layer is processing that prefix for the first time. Passing the
    populated cache to ``create_causal_mask`` would incorrectly treat the prefix
    as past context. The no-past call also preserves the SDPA fast path, which
    returns ``None`` for an all-visible causal prefill. Tiny injected test models
    without a Transformers config retain the deterministic additive fallback.
    """

    backbone = getattr(model, "model", model)
    config = getattr(backbone, "config", None)
    if config is not None:
        try:
            from transformers.masking_utils import create_causal_mask

            return create_causal_mask(
                config=config,
                input_embeds=hidden_states,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=None,
                position_ids=position_ids,
            )
        except (ImportError, TypeError, ValueError) as exc:
            raise HiddenAnchorBlocked(
                "target model causal-mask construction failed for suffix prefill"
            ) from exc
    return _qwen_causal_mask(
        hidden_states,
        attention_mask=attention_mask,
        cache_position=cache_position,
        key_length=key_length,
    )


def _rotary_position_embeddings(
    model: Any, hidden_states: Any, position_ids: Any
) -> Any | None:
    backbone = getattr(model, "model", model)
    rotary = getattr(backbone, "rotary_emb", None)
    if rotary is None:
        return None
    try:
        return rotary(hidden_states, position_ids)
    except TypeError as exc:
        raise HiddenAnchorBlocked(
            "target model rotary_emb did not accept Qwen3 position_ids"
        ) from exc


def _lm_logits(model: Any, hidden_states: Any) -> Any:
    backbone = getattr(model, "model", model)
    norm = getattr(backbone, "norm", None)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise HiddenAnchorBlocked("target causal LM does not expose lm_head")
    final_hidden = norm(hidden_states) if norm is not None else hidden_states
    return lm_head(final_hidden)


def _hidden_tuple(output: Any, *, min_required: int) -> tuple[Any, ...]:
    hidden = getattr(output, "hidden_states", None)
    if hidden is None:
        raise RuntimeError("model output did not include hidden_states")
    result = tuple(hidden)
    if len(result) <= min_required:
        raise RuntimeError(
            f"model returned {len(result)} hidden states, need index {min_required}; "
            "ensure output_hidden_states=True and boundary/tap indices are valid"
        )
    return result


def _stride_hidden(hidden: Any, stride: int) -> Any:
    if hidden.ndim != 3:
        raise ValueError("hidden state must be [batch, sequence, hidden]")
    return (
        hidden[:, ::stride, :].reshape(-1, hidden.shape[-1]).to(dtype=_torch().float64)
    )


def _decoder_layers(model: Any) -> Sequence[Any]:
    backbone = getattr(model, "model", model)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise TypeError("target model does not expose a Qwen-like decoder layer stack")
    return cast(Sequence[Any], layers)


def _validate_retained_mapper(
    mapper: TransferMapArtifact, *, target_layers: int, require_k24: bool = True
) -> None:
    raw_k = mapper.metadata.get("k")
    try:
        k = int(raw_k)
    except (TypeError, ValueError) as exc:
        raise ValueError("mapper metadata k must be a positive integer") from exc
    if isinstance(raw_k, bool) or k <= 0:
        raise ValueError("mapper metadata k must be a positive integer")
    if require_k24 and k != 24:
        raise ValueError("hidden-boundary experiment requires retained mapper-k24")
    targets = {layer.target_layer for layer in mapper.layer_maps}
    expected = set(range(target_layers))
    if targets != expected:
        missing = sorted(expected - targets)
        extra = sorted(targets - expected)
        label = "mapper-k24" if require_k24 else f"explicit mapper-k{k}"
        raise ValueError(
            f"{label} does not cover all target layers; missing={missing}, extra={extra}"
        )


def _load_config_pin(
    pin: Any, runtime: Any, *, torch_dtype: Any, device: str | None = None
) -> Any:
    spec = PinnedCheckpoint(model_id=pin.model_id, revision=pin.revision)
    return load_pinned_checkpoint(
        spec,
        cache_dir=os.environ.get("HF_HUB_CACHE"),
        token=os.environ.get("HF_TOKEN"),
        torch_dtype=torch_dtype,
        device_map={"": 0 if device is None else device},
        local_files_only=runtime.local_files_only,
        extra_model_kwargs={"attn_implementation": runtime.attention_implementation},
    )


def _runtime_dtype(cfg: Any) -> Any:
    torch = _torch()
    return torch.bfloat16 if cfg.runtime.dtype == "bfloat16" else torch.float32


def _model_device(model: Any) -> Any:
    for parameter in model.parameters():
        return parameter.device
    return _torch().device("cuda" if _torch().cuda.is_available() else "cpu")


def _set_seed(torch: Any, seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _sync(device: Any) -> None:
    torch = _torch()
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)


def _empty_cuda(torch: Any) -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _move_legacy(
    cache: Sequence[tuple[Any, Any]], *, device: Any
) -> tuple[tuple[Any, Any], ...]:
    return tuple(
        (key.to(device=device), value.to(device=device)) for key, value in cache
    )


def _map_source_cache_to_target_device(
    source_cache: Any,
    mapper: TransferMapArtifact,
    *,
    positions: Any,
    source_rope: Any | None,
    target_rope: Any | None,
    source_device: Any,
    target_device: Any,
) -> Any:
    """Map source KV on the target device without running source RoPE there.

    For a same-device run this retains the original mapping path exactly. For a
    split-device run, source RoPE is removed while tensors are still colocated
    with the source model. Only cache layers selected by the mapper are copied to
    the target device, where the mapper coefficients and target RoPE reside.
    """

    torch = _torch()
    source_dev = torch.device(source_device)
    target_dev = torch.device(target_device)
    if source_dev == target_dev:
        return map_source_cache_to_target_cache(
            source_cache,
            mapper,
            positions=positions,
            source_rope=source_rope,
            target_rope=target_rope,
        )

    layers = normalise_cache_layers(source_cache)
    required_layers = {
        int(source_layer)
        for layer_map in mapper.layer_maps
        for source_layer in layer_map.source_layers
    }
    source_positions = torch.as_tensor(
        positions, device=source_dev, dtype=torch.long
    )
    prepared: list[tuple[Any, Any]] = []
    for layer_index, layer in enumerate(layers):
        if layer_index not in required_layers:
            prepared.append((layer.keys, layer.values))
            continue
        keys = layer.keys
        if source_rope is not None:
            keys = source_rope.strip_keys(
                keys, positions=source_positions, layer_index=layer_index
            )
        prepared.append(
            (
                keys.to(device=target_dev),
                layer.values.to(device=target_dev),
            )
        )
    target_positions = torch.as_tensor(
        positions, device=target_dev, dtype=torch.long
    )
    return map_source_cache_to_target_cache(
        tuple(prepared),
        mapper,
        positions=target_positions,
        source_rope=None,
        target_rope=target_rope,
    )


def _detach_legacy(cache: Sequence[tuple[Any, Any]]) -> tuple[tuple[Any, Any], ...]:
    return tuple((key.detach(), value.detach()) for key, value in cache)


def _deterministic_position_shuffle(hidden: Any) -> Any:
    if hidden.shape[1] <= 1:
        return hidden.clone()
    indices = _torch().arange(hidden.shape[1] - 1, -1, -1, device=hidden.device)
    return hidden.index_select(1, indices)


def _common_prefix(left: Sequence[int], right: Sequence[int]) -> int:
    count = 0
    for a, b in zip(left, right, strict=False):
        if int(a) != int(b):
            break
        count += 1
    return count


def _standard_error(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance / len(values))


def _resume_payload(
    output_dir: Path, run_identity: Mapping[str, Any]
) -> dict[str, Any] | None:
    progress_path = output_dir / "progress.json"
    final_path = output_dir / "final.json"
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("run_identity") != dict(run_identity):
            raise ValueError(
                "immutable resume mismatch: requested identity differs from progress.json"
            )
    if final_path.exists():
        final = json.loads(final_path.read_text(encoding="utf-8"))
        if final.get("run_identity") != dict(run_identity):
            raise ValueError(
                "immutable resume mismatch: requested identity differs from final.json"
            )
        return final
    return None


def _summary_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "schema_version",
        "status",
        "hidden_maps_path",
        "hidden_maps_sha256",
        "hidden_maps_digest",
        "selection",
        "failures",
    )
    return {key: payload[key] for key in keys if key in payload}


def _update_tensor_hash(digest: Any, tensor: Any) -> None:
    torch = _torch()
    cpu = tensor.detach().cpu().contiguous()
    digest.update(str(tuple(cpu.shape)).encode("utf-8"))
    digest.update(str(cpu.dtype).encode("utf-8"))
    if cpu.dtype == torch.bfloat16:
        digest.update(cpu.view(torch.int16).numpy().tobytes())
    else:
        digest.update(cpu.numpy().tobytes())


def _torch() -> Any:
    import torch

    return torch


def _parse_ints(value: str | Sequence[int]) -> tuple[int, ...]:
    if isinstance(value, str):
        items = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    else:
        items = tuple(int(part) for part in value)
    if not items:
        raise ValueError("expected at least one integer")
    return items


def _parse_floats(value: str | Sequence[float]) -> tuple[float, ...]:
    if isinstance(value, str):
        items = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    else:
        items = tuple(float(part) for part in value)
    if not items:
        raise ValueError("expected at least one float")
    return items


def _join_ints(values: Sequence[int]) -> str:
    return ",".join(str(int(value)) for value in values)


def _join_floats(values: Sequence[float]) -> str:
    return ",".join(format(float(value), ".12g") for value in values)


if __name__ == "__main__":
    raise SystemExit(main())
