"""Staged real-checkpoint oracle cache intervention diagnostics.

WARNING: oracle cache splicing is diagnostic-only. It localizes cache-transfer
failures at real checkpoints, but it is not a serving method because serving does
not have target-oracle hidden caches available to splice.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

from .cache_interventions import (
    DIAGNOSTIC_WARNING,
    InterventionSpec,
    apply_intervention_spec,
    boundary_metrics,
)
from .cache_adapter import slice_cache, to_legacy_cache
from .artifacts import write_artifact_json
from .mapper import load_mapper_artifact, map_source_cache_to_target_cache

SCHEMA_VERSION = "kv-transfer-diagnostic-interventions/v1"
DEFAULT_DATASET_SPLIT = "validation"
BASELINE_SPEC_ID = "mapped_baseline"
Stage = Literal["A", "B"]


@dataclass(frozen=True, order=True)
class DiagnosticSpec:
    """A deterministic stage-A/B intervention spec."""

    id: str
    direction: Literal["baseline", "single", "bottom_up", "top_down"]
    part: Literal["mapped", "k", "v", "kv"]
    target_layer: int | None
    oracle_replaced_layers: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mapped_baseline_spec() -> DiagnosticSpec:
    return DiagnosticSpec(BASELINE_SPEC_ID, "baseline", "mapped", None, 0)


def stage_a_specs(layer_count: int) -> tuple[DiagnosticSpec, ...]:
    """Baseline, all single-layer k/v/kv, and cumulative bottom/top kv specs."""

    if layer_count <= 0:
        raise ValueError("layer_count must be positive")
    specs = [mapped_baseline_spec()]
    for part in ("k", "v", "kv"):
        for layer in range(layer_count):
            specs.append(
                DiagnosticSpec(
                    id=f"single:layer{layer}:{part}",
                    direction="single",
                    part=part,
                    target_layer=layer,
                    oracle_replaced_layers=1,
                )
            )
    for layer in range(layer_count):
        specs.append(
            DiagnosticSpec(
                id=f"bottom_up:layer{layer}:kv",
                direction="bottom_up",
                part="kv",
                target_layer=layer,
                oracle_replaced_layers=layer + 1,
            )
        )
    for layer in range(layer_count):
        specs.append(
            DiagnosticSpec(
                id=f"top_down:layer{layer}:kv",
                direction="top_down",
                part="kv",
                target_layer=layer,
                oracle_replaced_layers=layer_count - layer,
            )
        )
    return tuple(specs)


def select_top_specs(aggregate: Mapping[str, Any], *, top_specs: int) -> tuple[str, ...]:
    """Select top intervention IDs by baseline-relative KL reduction."""

    if top_specs < 0:
        raise ValueError("top_specs must be non-negative")
    if top_specs == 0:
        return ()
    ranking = aggregate.get("rankings", {}).get("relative_kl_reduction_highest", [])
    selected = []
    for row in ranking:
        spec_id = str(row["spec_id"])
        if spec_id != BASELINE_SPEC_ID:
            selected.append(spec_id)
        if len(selected) >= top_specs:
            break
    return tuple(selected)


def apply_diagnostic_spec(mapped_cache: object, oracle_cache: object, spec: DiagnosticSpec) -> object:
    if spec.id == BASELINE_SPEC_ID:
        return to_legacy_cache(mapped_cache)
    if spec.target_layer is None or spec.part == "mapped" or spec.direction == "baseline":
        raise ValueError(f"invalid intervention spec: {spec}")
    return apply_intervention_spec(
        mapped_cache,
        oracle_cache,
        InterventionSpec(spec.direction, spec.part, spec.target_layer),
    )


def aggregate_stage_a(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate rows and rank by KL reduction relative to each sample baseline."""

    baseline_by_sample: dict[str, float] = {}
    for row in rows:
        if row.get("spec_id") == BASELINE_SPEC_ID and row.get("status") == "ok":
            baseline_by_sample[str(row["sample_id"])] = float(row["metrics"]["boundary_kl"])

    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        spec_id = str(row["spec_id"])
        sample_id = str(row["sample_id"])
        metrics = row["metrics"]
        baseline_kl = baseline_by_sample.get(sample_id)
        boundary_kl = float(metrics["boundary_kl"])
        reduction = 0.0 if baseline_kl in (None, 0.0) else (baseline_kl - boundary_kl) / baseline_kl
        bucket = grouped.setdefault(
            spec_id,
            {"spec_id": spec_id, "count": 0, "sums": {}, "oracle_replaced_layers": row.get("oracle_replaced_layers", 0)},
        )
        bucket["count"] += 1
        for key in ("boundary_kl", "top1_agreement", "attention_cosine"):
            if key in metrics and metrics[key] is not None:
                bucket["sums"][key] = bucket["sums"].get(key, 0.0) + float(metrics[key])
        bucket["sums"]["relative_kl_reduction"] = bucket["sums"].get("relative_kl_reduction", 0.0) + reduction

    specs = []
    for bucket in grouped.values():
        count = int(bucket["count"])
        layer_count = int(bucket["oracle_replaced_layers"])
        means = {key: value / count for key, value in bucket["sums"].items()}
        means["oracle_replaced_layer_count"] = layer_count
        specs.append(
            {
                "spec_id": bucket["spec_id"],
                "count": count,
                "oracle_replaced_layers": layer_count,
                "oracle_replaced_layer_count": layer_count,
                "mean_metrics": means,
            }
        )

    def rank(metric: str, reverse: bool) -> list[dict[str, Any]]:
        eligible = [row for row in specs if metric in row["mean_metrics"]]
        return sorted(eligible, key=lambda row: (row["mean_metrics"][metric], row["spec_id"]), reverse=reverse)

    return {
        "count": len(rows),
        "baseline_samples": len(baseline_by_sample),
        "specs": sorted(specs, key=lambda row: row["spec_id"]),
        "rankings": {
            "relative_kl_reduction_highest": rank("relative_kl_reduction", True),
            "boundary_kl_lowest": rank("boundary_kl", False),
            "top1_agreement_highest": rank("top1_agreement", True),
            "attention_cosine_highest": rank("attention_cosine", True),
        },
    }


def read_mapper_k(replay_path: Path | None, explicit_mapper_k: int | None) -> int:
    if explicit_mapper_k is not None:
        if explicit_mapper_k <= 0:
            raise ValueError("mapper k must be positive")
        return int(explicit_mapper_k)
    if replay_path is None:
        raise ValueError("mapper k must be supplied explicitly or via --replay")
    payload = json.loads(replay_path.read_text(encoding="utf-8"))
    # A complete k-replay artifact has a top-level baseline_k and a nested
    # selection.selected_k.  The selected candidate must take precedence or
    # interventions silently run against the old baseline mapper.
    selection = payload.get("selection")
    if isinstance(selection, Mapping):
        for key in ("selected_k", "k", "baseline_k"):
            if key in selection:
                return int(selection[key])
    for key in ("selected_k", "mapper_k", "baseline_k"):
        if key in payload:
            return int(payload[key])
    raise ValueError("replay JSON does not contain selected mapper k")


def load_progress(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION or "status" not in payload:
        raise ValueError("incompatible-resume: schema/status mismatch")
    return payload


def validate_run_options(*, count: int, oracle_checkpoints: Sequence[int], top_specs: int, forced_samples: int) -> tuple[int, ...]:
    if int(count) <= 0:
        raise ValueError("count must be positive")
    checkpoints = tuple(int(step) for step in oracle_checkpoints)
    if not checkpoints or any(step <= 0 for step in checkpoints):
        raise ValueError("oracle_checkpoints must be positive")
    if int(top_specs) < 0:
        raise ValueError("top_specs must be non-negative")
    if int(forced_samples) < 0:
        raise ValueError("forced_samples must be non-negative")
    return checkpoints


def sample_identity(sample: Mapping[str, Any], index: int) -> dict[str, str]:
    return {
        "sample_id": _sample_id(sample, index),
        "exact_id": str(sample.get("exact_id", "")),
        "token_hash": str(sample.get("token_hash") or sample.get("token_sha256") or ""),
    }


def completed_keys(progress: Mapping[str, Any] | None, stage: Stage) -> set[tuple[str, str]]:
    if not progress:
        return set()
    return {
        (str(row["sample_id"]), str(row["spec_id"]))
        for row in progress.get(f"stage_{stage.lower()}_rows", [])
        if row.get("status") == "ok"
    }


def _attention_boundary(values: Sequence[object]) -> list[object]:
    bounded = []
    for value in values:
        array = _as_numpy(value)
        if array.ndim >= 3:
            array = array[..., -1, :]
        bounded.append(array)
    return bounded


def _as_numpy(value: object) -> np.ndarray:
    detach = getattr(value, "detach", None)
    if callable(detach):
        detached: Any = detach()
        # NumPy has no bfloat16 dtype.  Real Qwen attention captures use the
        # runtime BF16 dtype, so cross the framework boundary in float64.
        value = detached.cpu().double().numpy()
    return np.asarray(value, dtype=np.float64)


def run_stage_b_forced(
    *,
    model: Any,
    oracle_logits: Any,
    oracle_cache: Any,
    candidate_logits: Any,
    candidate_cache: Any,
    checkpoints: Sequence[int],
    oracle_forced_fn: Callable[..., tuple[Any, Any, list[int]]],
    fidelity_fn: Callable[..., Mapping[str, Any]],
) -> dict[str, Any]:
    """Delegate TRUE oracle-forced decoding to diagnostic_execution."""

    if not checkpoints:
        raise ValueError("oracle_checkpoints must be non-empty")
    steps = max(int(step) for step in checkpoints)
    ref, cand, forced_tokens = oracle_forced_fn(
        model,
        oracle_logits,
        oracle_cache,
        candidate_logits,
        candidate_cache,
        steps=steps,
    )
    fidelity = fidelity_fn(ref, cand, checkpoints=tuple(int(step) for step in checkpoints))
    return {"oracle_forced_tokens": [int(token) for token in forced_tokens], "oracle_forced": fidelity}


class DiagnosticInterventionRunner:
    """Injectable staged runner. Production callers should use real checkpoint wrapper."""

    def __init__(
        self,
        *,
        samples: Sequence[Mapping[str, Any]],
        mapper_k: int,
        prepare_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        map_prefix_fn: Callable[[Mapping[str, Any]], object],
        decode_fn: Callable[[object, Mapping[str, Any]], Mapping[str, Any]],
        forced_fn: Callable[..., tuple[Any, Any, list[int]]],
        fidelity_fn: Callable[..., Mapping[str, Any]],
        output: Path,
        oracle_checkpoints: Sequence[int],
        top_specs: int,
        forced_samples: int,
        resume: bool = True,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        self.samples = list(samples)
        self.mapper_k = int(mapper_k)
        self.prepare_fn = prepare_fn
        self.map_prefix_fn = map_prefix_fn
        self.decode_fn = decode_fn
        self.forced_fn = forced_fn
        self.fidelity_fn = fidelity_fn
        self.output = output
        self.oracle_checkpoints = validate_run_options(count=len(self.samples), oracle_checkpoints=oracle_checkpoints, top_specs=top_specs, forced_samples=forced_samples)
        self.top_specs = int(top_specs)
        self.forced_samples = int(forced_samples)
        self.provenance = dict(provenance or {})
        self.sample_identities = [sample_identity(sample, i) for i, sample in enumerate(self.samples)]
        self.progress = load_progress(output) if resume else None
        if self.progress:
            self._validate_resume()

    def _validate_resume(self) -> None:
        assert self.progress is not None
        expected = {
            "mapper_k": self.mapper_k,
            "sample_identities": self.sample_identities,
            "oracle_checkpoints": list(self.oracle_checkpoints),
            "top_specs": self.top_specs,
            "forced_samples": self.forced_samples,
        }
        for key, value in expected.items():
            if self.progress.get(key) != value:
                raise ValueError(f"incompatible-resume: {key} mismatch")

    def run(self) -> dict[str, Any]:
        if self.progress and self.progress.get("status") == "complete":
            return dict(self.progress)
        stage_a_rows = list(self.progress.get("stage_a_rows", [])) if self.progress else []
        stage_b_rows = list(self.progress.get("stage_b_rows", [])) if self.progress else []
        done_a = completed_keys(self.progress, "A")
        layer_count: int | None = None
        for index, sample in enumerate(self.samples):
            sample_id = _sample_id(sample, index)
            prepared = self.prepare_fn(sample)
            mapped_cache = self.map_prefix_fn(prepared)
            oracle_cache = to_legacy_cache(prepared["oracle_prefix_cache"])
            layer_count = len(to_legacy_cache(mapped_cache))
            for spec in stage_a_specs(layer_count):
                if (sample_id, spec.id) in done_a:
                    continue
                stage_a_rows.append(self._boundary_row(sample_id, sample, prepared, mapped_cache, oracle_cache, spec, stage="A", retain_private=False))
            self._write("in_progress", stage_a_rows, stage_b_rows)
            del prepared, mapped_cache, oracle_cache

        if any(row.get("status") != "ok" for row in stage_a_rows):
            self._write("failed", stage_a_rows, stage_b_rows)
            raise RuntimeError("stage-A diagnostic intervention errors were recorded")
        aggregate = aggregate_stage_a(stage_a_rows)
        selected = (BASELINE_SPEC_ID,) + select_top_specs(aggregate, top_specs=self.top_specs)
        done_b = completed_keys(self.progress, "B")
        if layer_count is None and self.samples:
            first = self.prepare_fn(self.samples[0])
            layer_count = len(to_legacy_cache(self.map_prefix_fn(first)))
        spec_by_id = {spec.id: spec for spec in stage_a_specs(layer_count or 1)}
        for index, sample in enumerate(self.samples[: self.forced_samples]):
            sample_id = _sample_id(sample, index)
            prepared = self.prepare_fn(sample)
            mapped_cache = self.map_prefix_fn(prepared)
            oracle_cache = to_legacy_cache(prepared["oracle_prefix_cache"])
            for spec_id in selected:
                if (sample_id, spec_id) in done_b:
                    continue
                spec = spec_by_id[spec_id]
                row = self._boundary_row(sample_id, sample, prepared, mapped_cache, oracle_cache, spec, stage="B", retain_private=True)
                if row.get("status") == "ok":
                    forced = run_stage_b_forced(
                        model=prepared.get("target_model"),
                        oracle_logits=prepared["oracle_logits"],
                        oracle_cache=prepared["oracle_full_cache"],
                        candidate_logits=row.pop("_candidate_logits"),
                        candidate_cache=row.pop("_candidate_cache"),
                        checkpoints=self.oracle_checkpoints,
                        oracle_forced_fn=self.forced_fn,
                        fidelity_fn=self.fidelity_fn,
                    )
                    row["metrics"]["oracle_forced"] = forced["oracle_forced"]
                    row["oracle_forced_tokens"] = forced["oracle_forced_tokens"]
                stage_b_rows.append(row)
            self._write("in_progress", stage_a_rows, stage_b_rows)
            del prepared, mapped_cache, oracle_cache
        status = "complete" if all(row.get("status") == "ok" for row in stage_b_rows) else "failed"
        result = self._write(status, stage_a_rows, stage_b_rows)
        if status != "complete":
            raise RuntimeError("stage-B diagnostic intervention errors were recorded")
        return result

    def _boundary_row(self, sample_id: str, sample: Mapping[str, Any], prepared: Mapping[str, Any], mapped_cache: object, oracle_cache: object, spec: DiagnosticSpec, *, stage: Stage, retain_private: bool) -> dict[str, Any]:
        try:
            cache = apply_diagnostic_spec(mapped_cache, oracle_cache, spec)
            decoded = self.decode_fn(cache, prepared)
            oracle_attention = _attention_boundary(prepared.get("oracle_attentions", []))
            candidate_attention = _attention_boundary(decoded.get("attentions", []))
            metrics = boundary_metrics(
                prepared["oracle_logits"],
                decoded["logits"],
                oracle_attention or None,
                candidate_attention or None,
            )
            row = {
                "stage": stage,
                "status": "ok",
                "provenance": "fresh_validation_oracle_cache_intervention",
                "sample_id": sample_id,
                "token_hash": sample.get("token_hash") or sample.get("token_sha256"),
                "exact_id": sample.get("exact_id"),
                "spec_id": spec.id,
                "spec": spec.to_dict(),
                "oracle_replaced_layers": spec.oracle_replaced_layers,
                "oracle_replaced_layer_count": spec.oracle_replaced_layers,
                "metrics": metrics,
            }
            if retain_private:
                row["_candidate_logits"] = decoded.get("logits")
                row["_candidate_cache"] = decoded.get("cache")
            return row
        except Exception as exc:
            return {
                "stage": stage,
                "status": "error",
                "provenance": "fresh_validation_oracle_cache_intervention",
                "sample_id": sample_id,
                "token_hash": sample.get("token_hash") or sample.get("token_sha256"),
                "exact_id": sample.get("exact_id"),
                "spec_id": spec.id,
                "spec": spec.to_dict(),
                "oracle_replaced_layers": spec.oracle_replaced_layers,
                "oracle_replaced_layer_count": spec.oracle_replaced_layers,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def _write(self, status: str, stage_a_rows: list[dict[str, Any]], stage_b_rows: list[dict[str, Any]]) -> dict[str, Any]:
        clean_a = [{k: v for k, v in row.items() if not k.startswith("_")} for row in stage_a_rows]
        clean_b = [{k: v for k, v in row.items() if not k.startswith("_")} for row in stage_b_rows]
        aggregate = aggregate_stage_a(clean_a)
        aggregate["mapped_baseline_spec_id"] = BASELINE_SPEC_ID
        payload = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "warning": DIAGNOSTIC_WARNING,
            "mapper_k": self.mapper_k,
            "sample_identities": self.sample_identities,
            "oracle_checkpoints": list(self.oracle_checkpoints),
            "top_specs": self.top_specs,
            "forced_samples": self.forced_samples,
            "mapped_baseline_spec_id": BASELINE_SPEC_ID,
            "provenance": self.provenance,
            "stage_a_rows": clean_a,
            "stage_b_rows": clean_b,
            "stage_a_aggregate": aggregate,
            "aggregate": aggregate,
            "stage_b_count": len(clean_b),
        }
        write_artifact_json(self.output, payload)
        return payload


def _sample_id(sample: Mapping[str, Any], index: int) -> str:
    return str(sample.get("exact_id") or sample.get("token_hash") or sample.get("token_sha256") or f"sample-{index}")


def run_real_checkpoint_interventions(
    *,
    config: Path,
    run_dir: Path,
    replay: Path | None,
    output: Path,
    count: int,
    chunk_offset: int,
    dataset_split: str = DEFAULT_DATASET_SPLIT,
    mapper_k: int | None = None,
    top_specs: int = 8,
    forced_samples: int = 2,
    oracle_checkpoints: Sequence[int] = (1, 8, 32),
    resume: bool = True,
) -> dict[str, Any]:
    """Production H100-oriented runner wired to diagnostic_execution fresh loaders."""

    from . import diagnostic_execution as de
    from .config import load_config
    from .modeling import QwenRotaryAdapter
    from .pipeline import RealKvTransferPipeline, capture_attention_outputs, decode_boundary, model_device, runtime_dtype, torch_module

    dataset_split = de.validate_dataset_split(dataset_split)
    validate_run_options(count=count, oracle_checkpoints=oracle_checkpoints, top_specs=top_specs, forced_samples=forced_samples)
    resolved_k = read_mapper_k(replay, mapper_k)
    cfg = load_config(config)
    mapper_path = run_dir / "fit" / f"mapper-k{resolved_k}.safetensors"
    if not mapper_path.is_file():
        raise FileNotFoundError(
            f"missing fitted mapper artifact: {mapper_path}; run the prepare/fit phase first"
        )
    data = cfg.data
    if data is None:
        raise ValueError("diagnostic interventions require a config data section")
    pipeline = RealKvTransferPipeline(cfg, run_dir, enforce_acceptance_hardware=False)
    source = pipeline.load_model(cfg.source)
    target = pipeline.load_model(cfg.target)
    torch = torch_module()
    device = model_device(target.model)
    mapper = load_mapper_artifact(mapper_path, device=str(device), dtype=runtime_dtype(cfg))
    source_rope = QwenRotaryAdapter(source.model)
    target_rope = QwenRotaryAdapter(target.model)
    chunk_length = data.wikitext_prefix_length + data.wikitext_continuation_length
    chunks = de.load_diagnostic_validation_chunks(
        tokenizer=target.tokenizer,
        dataset_id=data.wikitext.dataset_id,
        name=data.wikitext.name,
        split=dataset_split,
        revision=data.wikitext.revision,
        text_key=data.wikitext.text_key,
        chunk_length=chunk_length,
        count=count,
        chunk_offset=chunk_offset,
        excluded_ids=de.load_excluded_sample_ids(run_dir),
    )
    samples = [chunk.to_sample() for chunk in chunks]

    def prepare(sample: Mapping[str, Any]) -> Mapping[str, Any]:
        tokens = torch.tensor([sample["tokens"]], device=device, dtype=torch.long)
        prefix = tokens[:, :-1]
        boundary = tokens[:, -1:]
        with torch.inference_mode():
            source_out = source.model(input_ids=prefix, use_cache=True)
        with capture_attention_outputs(target.model) as oracle_attn, torch.inference_mode():
            oracle_out = target.model(input_ids=tokens, use_cache=True)
        return {
            "target_model": target.model,
            "tokens": tokens,
            "boundary": boundary,
            "source_cache": to_legacy_cache(source_out.past_key_values),
            "oracle_logits": oracle_out.logits[:, -1, :].detach(),
            "oracle_full_cache": to_legacy_cache(oracle_out.past_key_values),
            "oracle_prefix_cache": slice_cache(oracle_out.past_key_values, end=tokens.shape[1] - 1, preserve_type=False),
            "oracle_attentions": list(oracle_attn),
        }

    def map_prefix(prepared: Mapping[str, Any]) -> object:
        positions = torch.arange(prepared["tokens"].shape[1] - 1, device=device)
        mapped = map_source_cache_to_target_cache(
            prepared["source_cache"], mapper, positions=positions, source_rope=source_rope, target_rope=target_rope
        )
        return tuple((layer.keys, layer.values) for layer in mapped)

    def decode(cache: object, prepared: Mapping[str, Any]) -> Mapping[str, Any]:
        with capture_attention_outputs(target.model) as attn:
            out = decode_boundary(target.model, prepared["boundary"], cache)
        return {"logits": out.logits[:, -1, :].detach(), "cache": to_legacy_cache(out.past_key_values), "attentions": list(attn)}

    runner = DiagnosticInterventionRunner(
        samples=samples,
        mapper_k=resolved_k,
        prepare_fn=prepare,
        map_prefix_fn=map_prefix,
        decode_fn=decode,
        forced_fn=de.oracle_forced_decode_logits,
        fidelity_fn=de.oracle_forced_multistep_fidelity,
        output=output,
        oracle_checkpoints=oracle_checkpoints,
        top_specs=top_specs,
        forced_samples=forced_samples,
        resume=resume,
        provenance={
            "dataset_id": data.wikitext.dataset_id,
            "dataset_name": data.wikitext.name,
            "dataset_revision": data.wikitext.revision,
            "source_dataset_split": dataset_split,
            "chunk_offset": int(chunk_offset),
            "count": int(count),
            "sample_hashes": [sample.get("token_hash") or sample.get("token_sha256") for sample in samples],
        },
    )
    return runner.run()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--chunk-offset", type=int, required=True)
    parser.add_argument("--dataset-split", default=DEFAULT_DATASET_SPLIT)
    parser.add_argument("--mapper-k", type=int)
    parser.add_argument("--top-specs", type=int, default=8)
    parser.add_argument("--forced-samples", type=int, default=2)
    parser.add_argument("--oracle-checkpoints", type=int, nargs="+", default=(1, 8, 32))
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    print(DIAGNOSTIC_WARNING)
    run_real_checkpoint_interventions(
        config=args.config,
        run_dir=args.run_dir,
        replay=args.replay,
        output=args.output,
        count=args.count,
        chunk_offset=args.chunk_offset,
        dataset_split=args.dataset_split,
        mapper_k=args.mapper_k,
        top_specs=args.top_specs,
        forced_samples=args.forced_samples,
        oracle_checkpoints=args.oracle_checkpoints,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
