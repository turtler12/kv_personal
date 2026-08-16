# pyright: reportMissingImports=false
"""Evaluation-only sequential one-GPU residual rollout for exact 30B siblings."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .artifacts import sha256_file, write_json_atomic
from .cache_adapter import to_legacy_cache
from .config import load_config
from .mapper import (
    CacheLayer,
    load_mapper_artifact,
    map_source_cache_to_target_cache,
    normalise_cache_layers,
)
from .modeling import QwenRotaryAdapter, load_pinned_checkpoint
from .residual_rollout import (
    _apply_residual_to_base,
    _direct_cache,
    _load_final_wikitext_samples,
    _model_pin,
    _oracle_forced_candidate_logits,
    _tensor_sha256,
    append_jsonl_atomic,
    load_residual_for_inference,
    mapper_provenance,
    oracle_forced_kl32,
    set_determinism,
    top1_agreement,
)

ROPE_COMPAT_FIELDS = (
    "rope_theta",
    "rope_scaling",
    "max_position_embeddings",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
)
VARIANTS = ("direct", "static_ridge", "direct_nn", "ridge_nn")


@dataclass(frozen=True, slots=True)
class SequentialEvalConfig:
    config: Path
    mapper: Path
    direct_residual_checkpoint: Path
    ridge_residual_checkpoint: Path
    output_dir: Path
    cache_dir: Path
    device: str | None = None
    final_samples: int = 28
    final_chunk_offset: int = 0
    rollout_steps: int = 32
    rank: int = 8
    residual_kind: Literal["linear", "quadratic"] = "linear"
    dtype: str | None = None
    local_files_only: bool | None = None
    seed: int = 20260815

    def __post_init__(self) -> None:
        if self.final_samples <= 0:
            raise ValueError("final_samples must be positive")
        if self.final_chunk_offset < 0:
            raise ValueError("final_chunk_offset must be non-negative")
        if self.rollout_steps <= 0:
            raise ValueError("rollout_steps must be positive")
        if self.rank <= 0:
            raise ValueError("rank must be positive")


def _config_fingerprint(model: Any) -> dict[str, Any]:
    cfg = getattr(model, "config", None)
    return {field: getattr(cfg, field, None) for field in ROPE_COMPAT_FIELDS}


def assert_manifest_compatible_with_target(
    manifest: dict[str, Any], target_model: Any
) -> None:
    source = manifest.get("source_config")
    if not isinstance(source, dict):
        raise ValueError("source cache manifest is missing source_config")
    target = _config_fingerprint(target_model)
    mismatches = [
        field for field in ROPE_COMPAT_FIELDS if source.get(field) != target.get(field)
    ]
    if mismatches:
        raise ValueError(
            "source cache and target RoPE configs differ; refusing exact-sibling stand-in: "
            + ", ".join(mismatches)
        )


def _atomic_save_safetensors(path: Path, tensors: dict[str, Any]) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    save_file(tensors, str(tmp))
    os.replace(tmp, path)


def _sample_cache_path(cache_dir: Path, sample_id: str) -> Path:
    safe = sample_id.replace("/", "_").replace(":", "_")
    return cache_dir / "source_caches" / f"{safe}.safetensors"


def _manifest_path(cache_dir: Path) -> Path:
    return cache_dir / "source_caches" / "manifest.json"


def capture_source_caches(
    args: SequentialEvalConfig, cfg: Any, runtime: Any
) -> dict[str, Any]:
    import torch

    device = args.device or runtime.device
    dtype_name = args.dtype or runtime.dtype
    local_only = (
        runtime.local_files_only
        if args.local_files_only is None
        else args.local_files_only
    )
    manifest_file = _manifest_path(args.cache_dir)
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if (
            manifest.get("complete") is True
            and len(manifest.get("samples", [])) == args.final_samples
        ):
            return manifest

    write_json_atomic(
        args.output_dir / "progress.json", {"status": "phase1_loading_source"}
    )
    source = load_pinned_checkpoint(
        _model_pin(cfg.source),
        torch_dtype=dtype_name,
        device_map={"": device},
        local_files_only=local_only,
    )
    source.model.eval().requires_grad_(False)
    samples = _load_final_wikitext_samples(
        cfg,
        source.tokenizer,
        count=args.final_samples,
        chunk_offset=args.final_chunk_offset,
    )
    rows: list[dict[str, Any]] = []
    for index, (sample_id, sample) in enumerate(samples):
        path = _sample_cache_path(args.cache_dir, sample_id)
        if not path.exists():
            prefix = sample[:, :-1].to(device)
            with torch.no_grad():
                out = source.model(input_ids=prefix, use_cache=True)
            tensors: dict[str, Any] = {"input_ids": sample.cpu().contiguous()}
            for layer_index, (keys, values) in enumerate(
                to_legacy_cache(out.past_key_values)
            ):
                tensors[f"layer_{layer_index:03d}_k"] = keys.detach().cpu().contiguous()
                tensors[f"layer_{layer_index:03d}_v"] = (
                    values.detach().cpu().contiguous()
                )
            _atomic_save_safetensors(path, tensors)
        rows.append(
            {
                "sample_id": sample_id,
                "path": str(path),
                "sha256": sha256_file(path),
                "input_sha256": _tensor_sha256(sample),
            }
        )
        write_json_atomic(
            args.output_dir / "progress.json",
            {
                "status": "phase1_capturing_source",
                "done": index + 1,
                "total": len(samples),
            },
        )
    manifest = {
        "schema_version": "real-kv-transfer-source-cache/v1",
        "complete": True,
        "config": str(args.config),
        "final_samples": args.final_samples,
        "final_chunk_offset": args.final_chunk_offset,
        "source_model": asdict(_model_pin(cfg.source)),
        "source_config": _config_fingerprint(source.model),
        "samples": rows,
    }
    write_json_atomic(manifest_file, manifest)
    del source
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manifest


def _load_source_cache(path: Path, device: str) -> tuple[Any, tuple[CacheLayer, ...]]:
    from safetensors.torch import load_file

    tensors = load_file(str(path), device=device)
    input_ids = tensors["input_ids"].long()
    layers = []
    index = 0
    while f"layer_{index:03d}_k" in tensors:
        layers.append(
            CacheLayer(
                keys=tensors[f"layer_{index:03d}_k"],
                values=tensors[f"layer_{index:03d}_v"],
            )
        )
        index += 1
    if not layers:
        raise ValueError(f"cache file has no layers: {path}")
    return input_ids, tuple(layers)


def summarize_rows(
    rows: Sequence[dict[str, Any]], *, provenance: dict[str, Any]
) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot summarize zero rows")

    def mean(name: str) -> float:
        return sum(float(row[name]) for row in rows) / len(rows)

    def se(name: str) -> float:
        values = [float(row[name]) for row in rows]
        if len(values) < 2:
            return 0.0
        avg = sum(values) / len(values)
        return math.sqrt(
            sum((value - avg) ** 2 for value in values)
            / (len(values) - 1)
            / len(values)
        )

    direct = mean("direct_kl32")
    summary: dict[str, Any] = {"n": len(rows), **provenance}
    for variant in VARIANTS:
        summary[f"{variant}_kl32"] = mean(f"{variant}_kl32")
        summary[f"{variant}_kl32_se"] = se(f"{variant}_kl32")
        summary[f"{variant}_top1"] = mean(f"{variant}_top1")
        summary[f"{variant}_wins"] = sum(
            float(row[f"{variant}_kl32"])
            == min(float(row[f"{other}_kl32"]) for other in VARIANTS)
            for row in rows
        )
        summary[f"{variant}_gap_recovery_vs_direct"] = (
            None if direct <= 0 else (direct - summary[f"{variant}_kl32"]) / direct
        )
    return summary


def deterministic_plot(output_dir: Path, summary: dict[str, Any]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    labels = list(VARIANTS)
    values = [summary[f"{variant}_kl32"] for variant in labels]
    errors = [summary[f"{variant}_kl32_se"] for variant in labels]
    plt.figure(figsize=(8, 4), dpi=120)
    plt.bar(labels, values, yerr=errors, capsize=4)
    plt.ylabel("Mean oracle-forced KL32")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_dir / "final-kl32.png")
    plt.close()


def evaluate_from_caches(
    args: SequentialEvalConfig, cfg: Any, runtime: Any, manifest: dict[str, Any]
) -> dict[str, Any]:
    import torch

    device = args.device or runtime.device
    dtype_name = args.dtype or runtime.dtype
    local_only = (
        runtime.local_files_only
        if args.local_files_only is None
        else args.local_files_only
    )
    target = load_pinned_checkpoint(
        _model_pin(cfg.target),
        torch_dtype=dtype_name,
        device_map={"": device},
        local_files_only=local_only,
    )
    target.model.eval().requires_grad_(False)
    assert_manifest_compatible_with_target(manifest, target.model)
    artifact_dtype = (
        torch.bfloat16 if dtype_name in {"bfloat16", "bf16"} else torch.float32
    )
    artifact = load_mapper_artifact(args.mapper, device=device, dtype=artifact_dtype)
    provenance = mapper_provenance(args.mapper) | {
        "direct_residual_checkpoint": str(args.direct_residual_checkpoint),
        "ridge_residual_checkpoint": str(args.ridge_residual_checkpoint),
        "direct_residual_sha256": sha256_file(args.direct_residual_checkpoint),
        "ridge_residual_sha256": sha256_file(args.ridge_residual_checkpoint),
        "rank": args.rank,
        "residual_kind": args.residual_kind,
        "rollout_steps": args.rollout_steps,
        "final_samples": args.final_samples,
        "final_chunk_offset": args.final_chunk_offset,
        "device": device,
    }
    direct_residual, direct_meta = load_residual_for_inference(
        args.direct_residual_checkpoint,
        torch=torch,
        device=device,
        dtype=torch.float32,
        base_mode="direct",
        feature_mode="base",
        mapper_digest=provenance["mapper_digest"],
    )
    ridge_residual, ridge_meta = load_residual_for_inference(
        args.ridge_residual_checkpoint,
        torch=torch,
        device=device,
        dtype=torch.float32,
        base_mode="ridge",
        feature_mode="base",
        mapper_digest=provenance["mapper_digest"],
    )
    provenance["direct_residual_metadata"] = direct_meta
    provenance["ridge_residual_metadata"] = ridge_meta
    for label, metadata in (("direct", direct_meta), ("ridge", ridge_meta)):
        architecture = metadata["architecture"]
        if architecture["rank"] != args.rank or architecture["kind"] != args.residual_kind:
            raise ValueError(
                f"{label} residual architecture does not match CLI rank/kind: "
                f"{architecture!r} vs rank={args.rank}, kind={args.residual_kind!r}"
            )
    target_rope = QwenRotaryAdapter(target.model)
    raw_path = args.output_dir / "final_rows.jsonl"
    done = set()
    rows: list[dict[str, Any]] = []
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add(row["sample_id"])
            rows.append(row)
    for index, item in enumerate(manifest["samples"]):
        if item["sample_id"] in done:
            continue
        input_ids, source_cache = _load_source_cache(Path(item["path"]), device)
        target_input = input_ids.to(device)
        prefix_len = target_input.shape[1] - 1
        boundary = target_input[:, -1:]
        positions = torch.arange(prefix_len, device=device)
        with torch.no_grad():
            oracle_prefill = target.model(input_ids=target_input, use_cache=True)
            direct_cache = _direct_cache(source_cache, len(artifact.layer_maps))
            ridge_cache = map_source_cache_to_target_cache(
                source_cache,
                artifact,
                positions=positions,
                source_rope=target_rope,
                target_rope=target_rope,
            )
            variant_caches = {
                "direct": direct_cache,
                "static_ridge": ridge_cache,
                "direct_nn": _apply_residual_to_base(
                    direct_cache,
                    direct_residual,
                    positions=positions,
                    base_mode="direct",
                    source_rope=target_rope,
                    target_rope=target_rope,
                ),
                "ridge_nn": _apply_residual_to_base(
                    ridge_cache,
                    ridge_residual,
                    positions=positions,
                    base_mode="ridge",
                    source_rope=target_rope,
                    target_rope=target_rope,
                ),
            }
            row = {"sample_id": item["sample_id"], "input_sha256": item["input_sha256"]}
            for variant, cache in variant_caches.items():
                oracle_logits, candidate_logits = _oracle_forced_candidate_logits(
                    target.model,
                    oracle_prefill.logits[:, -1, :],
                    oracle_prefill.past_key_values,
                    normalise_cache_layers(cache),
                    boundary,
                    steps=args.rollout_steps,
                )
                row[f"{variant}_kl32"] = float(
                    oracle_forced_kl32(candidate_logits, oracle_logits).item()
                )
                row[f"{variant}_top1"] = top1_agreement(candidate_logits, oracle_logits)
        append_jsonl_atomic(raw_path, row)
        rows.append(row)
        write_json_atomic(
            args.output_dir / "progress.json",
            {
                "status": "phase2_evaluating",
                "done": len(rows),
                "total": len(manifest["samples"]),
            },
        )
    summary = summarize_rows(rows, provenance=provenance)
    write_json_atomic(args.output_dir / "final_summary.json", summary)
    deterministic_plot(args.output_dir, summary)
    write_json_atomic(
        args.output_dir / "progress.json", {"status": "complete", "summary": summary}
    )
    return summary


def run(args: SequentialEvalConfig) -> dict[str, Any]:
    set_determinism(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    runtime = cfg.runtime
    if runtime is None:
        raise ValueError("config must include runtime")
    manifest = capture_source_caches(args, cfg, runtime)
    return evaluate_from_caches(args, cfg, runtime, manifest)


def parse_args(argv: Sequence[str] | None = None) -> SequentialEvalConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--direct-residual-checkpoint", type=Path, required=True)
    parser.add_argument("--ridge-residual-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--final-samples", type=int, default=28)
    parser.add_argument("--final-chunk-offset", type=int, default=0)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument(
        "--residual-kind", choices=("linear", "quadratic"), default="linear"
    )
    parser.add_argument("--dtype")
    parser.add_argument("--local-files-only", action="store_true", default=None)
    parser.add_argument("--seed", type=int, default=20260815)
    ns = parser.parse_args(argv)
    return SequentialEvalConfig(**vars(ns))


def main(argv: Sequence[str] | None = None) -> None:
    print(json.dumps(run(parse_args(argv)), sort_keys=True))


if __name__ == "__main__":
    main()
