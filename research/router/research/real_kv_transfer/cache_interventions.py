"""Real-checkpoint diagnostics for oracle KV-cache interventions.

WARNING: these helpers deliberately splice oracle target caches into mapped caches to
localize failures. Oracle cache splicing is diagnostic-only and is not a serving
method, because a production handoff does not have the target model's hidden cache.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

from .artifacts import write_artifact_json
from .cache_adapter import LegacyCache, load_cache_safetensors, slice_cache, to_legacy_cache
from .config import load_config
from .evaluate import kl_divergence_from_logits, mean_cosine_similarity, top1_agreement
from .mapper import load_mapper_artifact, map_source_cache_to_target_cache
from .modeling import QwenRotaryAdapter
from .pipeline import (
    RealKvTransferPipeline,
    capture_attention_outputs,
    decode_boundary,
    empty_cuda,
    model_device,
    runtime_dtype,
    torch_module,
)

CachePart = Literal["k", "v", "kv"]
Direction = Literal["single", "bottom_up", "top_down"]
DIAGNOSTIC_WARNING = (
    "Diagnostic only: oracle cache splicing localizes real-checkpoint cache-transfer "
    "errors. It is not a serving method and must not be used for production handoff."
)
SCHEMA_VERSION = "kv-transfer-oracle-cache-interventions/v1"


@dataclass(frozen=True, order=True)
class InterventionSpec:
    """Deterministic description of which oracle cache entries replace mapped entries."""

    direction: Direction
    part: CachePart
    target_layer: int

    @property
    def id(self) -> str:
        return f"{self.direction}:layer{self.target_layer}:{self.part}"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["id"] = self.id
        return payload


def replace_target_layer(
    mapped_cache: object,
    oracle_cache: object,
    *,
    target_layer: int,
    part: CachePart,
) -> LegacyCache:
    """Return mapped cache with K-only, V-only, or K/V from one oracle layer."""

    mapped = to_legacy_cache(mapped_cache)
    oracle = to_legacy_cache(oracle_cache)
    _validate_compatible(mapped, oracle, target_layer)
    layers = list(mapped)
    mapped_k, mapped_v = layers[target_layer]
    oracle_k, oracle_v = oracle[target_layer]
    if part == "k":
        layers[target_layer] = (oracle_k, mapped_v)
    elif part == "v":
        layers[target_layer] = (mapped_k, oracle_v)
    elif part == "kv":
        layers[target_layer] = (oracle_k, oracle_v)
    else:
        raise ValueError("part must be one of 'k', 'v', or 'kv'")
    return tuple(layers)


def cumulative_replacement(
    mapped_cache: object,
    oracle_cache: object,
    *,
    target_layer: int,
    part: CachePart,
    direction: Literal["bottom_up", "top_down"],
) -> LegacyCache:
    """Return a cumulative oracle replacement through ``target_layer``.

    ``bottom_up`` replaces layers ``0..target_layer``. ``top_down`` replaces
    ``target_layer..last``.
    """

    mapped = to_legacy_cache(mapped_cache)
    oracle = to_legacy_cache(oracle_cache)
    _validate_compatible(mapped, oracle, target_layer)
    if direction == "bottom_up":
        indices: Iterable[int] = range(0, target_layer + 1)
    elif direction == "top_down":
        indices = range(target_layer, len(mapped))
    else:
        raise ValueError("direction must be 'bottom_up' or 'top_down'")
    result: LegacyCache = mapped
    for index in indices:
        result = replace_target_layer(result, oracle, target_layer=index, part=part)
    return result


def deterministic_intervention_specs(layer_count: int) -> tuple[InterventionSpec, ...]:
    """Enumerate single-layer, bottom-up, and top-down K/V/KV specs deterministically."""

    if layer_count <= 0:
        raise ValueError("layer_count must be positive")
    return tuple(
        InterventionSpec(direction, part, layer)
        for direction in ("single", "bottom_up", "top_down")
        for part in ("k", "v", "kv")
        for layer in range(layer_count)
    )


def apply_intervention_spec(
    mapped_cache: object, oracle_cache: object, spec: InterventionSpec
) -> LegacyCache:
    if spec.direction == "single":
        return replace_target_layer(
            mapped_cache, oracle_cache, target_layer=spec.target_layer, part=spec.part
        )
    return cumulative_replacement(
        mapped_cache,
        oracle_cache,
        target_layer=spec.target_layer,
        part=spec.part,
        direction=spec.direction,
    )


def boundary_metrics(
    oracle_logits: object,
    candidate_logits: object,
    oracle_attention: Sequence[object] | None = None,
    candidate_attention: Sequence[object] | None = None,
    *,
    forced_multistep_kl: float | None = None,
) -> dict[str, float]:
    """Compute ranking metrics for one intervention boundary decode."""

    metrics = {
        "boundary_kl": kl_divergence_from_logits(oracle_logits, candidate_logits),
        "top1_agreement": top1_agreement(oracle_logits, candidate_logits),
    }
    if oracle_attention is not None and candidate_attention is not None:
        metrics["attention_cosine"] = float(
            mean_cosine_similarity(_stack_numpy(oracle_attention), _stack_numpy(candidate_attention))
        )
    if forced_multistep_kl is not None:
        if not math.isfinite(float(forced_multistep_kl)) or float(forced_multistep_kl) < 0.0:
            raise ValueError("forced_multistep_kl must be a non-negative finite float")
        metrics["oracle_forced_multistep_kl"] = float(forced_multistep_kl)
    return metrics


def aggregate_intervention_results(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate sample rows and rank specs by KL, top1, attention cosine, forced KL."""

    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        spec_id = str(row["spec_id"])
        metrics = row.get("metrics", row)
        bucket = grouped.setdefault(spec_id, {"spec_id": spec_id, "count": 0, "sums": {}})
        bucket["count"] += 1
        for key in ("boundary_kl", "top1_agreement", "attention_cosine", "oracle_forced_multistep_kl"):
            if key in metrics and metrics[key] is not None:
                bucket["sums"][key] = bucket["sums"].get(key, 0.0) + float(metrics[key])
    aggregates = []
    for bucket in grouped.values():
        count = int(bucket["count"])
        means = {key: value / count for key, value in bucket["sums"].items()}
        aggregates.append({"spec_id": bucket["spec_id"], "count": count, "mean_metrics": means})

    def ranked(metric: str, reverse: bool) -> list[dict[str, Any]]:
        eligible = [item for item in aggregates if metric in item["mean_metrics"]]
        return sorted(eligible, key=lambda item: (item["mean_metrics"][metric], item["spec_id"]), reverse=reverse)

    return {
        "count": len(rows),
        "specs": sorted(aggregates, key=lambda item: item["spec_id"]),
        "rankings": {
            "boundary_kl_lowest": ranked("boundary_kl", False),
            "top1_agreement_highest": ranked("top1_agreement", True),
            "attention_cosine_highest": ranked("attention_cosine", True),
            "oracle_forced_multistep_kl_lowest": ranked("oracle_forced_multistep_kl", False),
        },
    }


def load_progress(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"cannot resume incompatible progress file: {path}")
    return payload


def completed_sample_ids(progress: Mapping[str, Any] | None) -> set[str]:
    if not progress:
        return set()
    return {str(row["sample_id"]) for row in progress.get("samples", [])}


def run_cache_interventions(
    config_path: Path,
    run_dir: Path,
    output_path: Path,
    *,
    split: str = "selection",
    mapper_k: int | None = None,
    max_samples: int | None = None,
    resume: bool = True,
    forced_multistep_tokens: int = 0,
) -> dict[str, Any]:
    """Executable real-checkpoint runner using the existing pipeline/cache helpers."""

    if forced_multistep_tokens > 0:
        raise ValueError(
            "cache interventions do not synthesize multistep metrics; run the true "
            "oracle-forced diagnostic executor instead"
        )

    torch = torch_module()
    progress = load_progress(output_path) if resume else None
    rows: list[dict[str, Any]] = list(progress.get("samples", [])) if progress else []
    done = completed_sample_ids(progress)
    config = load_config(config_path)
    k = int(mapper_k if mapper_k is not None else config.transfer.k_candidates[0])
    pipeline = RealKvTransferPipeline(config, run_dir)
    loaded = pipeline.load_model(config.target)
    model = loaded.model
    model.eval()
    device = model_device(model)
    rotary = QwenRotaryAdapter(model)
    artifact = load_mapper_artifact(
        run_dir / "fit" / f"mapper-k{k}.safetensors", device=str(device), dtype=runtime_dtype(config)
    )
    manifest = json.loads((run_dir / "sample_ids.json").read_text(encoding="utf-8"))
    samples = list(manifest[split])
    if max_samples is not None:
        samples = samples[:max_samples]

    for sample_index, sample in enumerate(samples):
        sample_id = str(sample.get("exact_id") or sample.get("token_hash") or f"{split}:{sample_index}")
        if sample_id in done:
            continue
        tokens = torch.tensor([sample["token_ids"]], device=device, dtype=torch.long)
        if tokens.shape[1] < 2:
            raise ValueError("intervention samples must contain at least two tokens")
        source_cache = to_legacy_cache(
            load_cache_safetensors(
                run_dir / "captures" / "source" / split / f"{sample_index:05d}.safetensors"
            )
        )
        prefix_source = to_legacy_cache(slice_cache(source_cache, end=tokens.shape[1] - 1, preserve_type=False))
        positions = torch.arange(tokens.shape[1] - 1, device=device)
        mapped_layers = map_source_cache_to_target_cache(
            tuple((key.to(device=device), value.to(device=device)) for key, value in prefix_source),
            artifact,
            positions=positions,
            source_rope=None,
            target_rope=rotary,
        )
        mapped_cache = tuple((layer.keys, layer.values) for layer in mapped_layers)
        with capture_attention_outputs(model) as oracle_attention, torch.inference_mode():
            oracle_output = model(input_ids=tokens, use_cache=True)
        oracle_logits = oracle_output.logits[:, -1, :].detach()
        oracle_prefix = to_legacy_cache(slice_cache(oracle_output.past_key_values, end=tokens.shape[1] - 1, preserve_type=False))
        sample_rows = []
        for spec in deterministic_intervention_specs(len(mapped_cache)):
            hybrid = apply_intervention_spec(mapped_cache, oracle_prefix, spec)
            with capture_attention_outputs(model) as candidate_attention:
                decoded = decode_boundary(model, tokens[:, -1:], hybrid)
            metrics = boundary_metrics(
                oracle_logits.cpu().numpy(),
                decoded.logits[:, -1, :].detach().cpu().numpy(),
                oracle_attention,
                candidate_attention,
            )
            sample_rows.append({"spec_id": spec.id, "spec": spec.to_dict(), "metrics": metrics})
            del hybrid, decoded
        rows.append({"sample_id": sample_id, "sample_index": sample_index, "spec_results": sample_rows})
        flat_rows = [dict(item, sample_id=row["sample_id"]) for row in rows for item in row["spec_results"]]
        write_artifact_json(output_path, _payload("in_progress", rows, flat_rows, k, split, len(samples)))
        empty_cuda()

    flat_rows = [dict(item, sample_id=row["sample_id"]) for row in rows for item in row["spec_results"]]
    result = _payload("complete", rows, flat_rows, k, split, len(samples))
    write_artifact_json(output_path, result)
    empty_cuda()
    return result


def _payload(status: str, samples: list[dict[str, Any]], flat_rows: list[dict[str, Any]], k: int, split: str, expected: int) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "warning": DIAGNOSTIC_WARNING,
        "mapper_k": k,
        "split": split,
        "completed_samples": len(samples),
        "expected_samples": expected,
        "samples": samples,
        "aggregate": aggregate_intervention_results(flat_rows),
    }


def _validate_compatible(mapped: LegacyCache, oracle: LegacyCache, target_layer: int) -> None:
    if len(mapped) != len(oracle):
        raise ValueError("mapped and oracle caches must have the same layer count")
    if not 0 <= target_layer < len(mapped):
        raise ValueError("target_layer is out of range")
    for index, ((mk, mv), (ok, ov)) in enumerate(zip(mapped, oracle, strict=True)):
        if tuple(mk.shape) != tuple(ok.shape) or tuple(mv.shape) != tuple(ov.shape):
            raise ValueError(f"cache shapes differ at layer {index}")


def _stack_numpy(values: Sequence[object]) -> Any:
    import numpy as np

    arrays = []
    for value in values:
        if value is None:
            raise ValueError("attention output is missing")
        detach = getattr(value, "detach", None)
        if callable(detach):
            detached: Any = detach()
            value = detached.cpu().numpy()
        array = np.asarray(value, dtype=np.float64)
        # Oracle attention hooks observe the full-prefill sequence while an
        # intervention observes a one-token boundary decode. Compare the final
        # token representation from each path rather than flattening unequal
        # sequence lengths.
        if array.ndim >= 3:
            array = array[..., -1, :]
        arrays.append(array.reshape(-1))
    return np.stack(arrays, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="selection")
    parser.add_argument("--mapper-k", type=int)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--forced-multistep-tokens", type=int, default=0)
    args = parser.parse_args()
    print(DIAGNOSTIC_WARNING)
    run_cache_interventions(
        args.config,
        args.run_dir,
        args.output,
        split=args.split,
        mapper_k=args.mapper_k,
        max_samples=args.max_samples,
        resume=not args.no_resume,
        forced_multistep_tokens=args.forced_multistep_tokens,
    )


if __name__ == "__main__":
    main()
