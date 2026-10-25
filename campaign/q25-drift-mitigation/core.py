"""Deterministic configuration and evaluation helpers for the Q25 drift campaign."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

CAMPAIGN_SCHEMA = "q25-drift-mitigation/v1"
DEFAULT_BASE = Path("sweeps/1018_g2n8_3b.json")
VARIANT_ORDER = ("baseline-replay", "anchor-aware", "rollout-mlp")
SMOKE_VARIANTS = ("anchor-aware", "rollout-mlp")
RUN_FIELDS = {
    "method", "base", "learned_kind", "learned", "ridge_lambda", "k_candidates",
    "kv_nu", "kv_center_ridge", "kv_layer_override", "store_tag", "legacy_id",
    "legacy_v1_doc_order", "seed", "learned_corpus", "base_samples", "slug",
    "calib_key", "run_hash",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def base_identity(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    value = json.loads(raw)
    return {
        "path": path.as_posix(),
        "sha256": sha256_bytes(raw),
        "run_hash": value.get("run_hash"),
        "calib_key": value.get("calib_key"),
    }


def _derived_config(base: Mapping[str, Any], learned_updates: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Validate DistillStage knobs while preserving the frozen stage-1 calibration pin."""
    from dataclasses import replace
    from kvt.runconfig import BaseFit, DistillStage, RunConfig

    source_data = copy.deepcopy(dict(base))
    if source_data.get("learned_kind") != "DistillStage" or not source_data.get("learned"):
        raise ValueError("frozen base has no DistillStage")
    source = RunConfig(
        method=source_data["method"],
        base=BaseFit(**source_data["base"]),
        learned=DistillStage(**source_data["learned"]),
        ridge_lambda=source_data["ridge_lambda"],
        k_candidates=tuple(source_data["k_candidates"]),
        kv_nu=source_data["kv_nu"],
        kv_center_ridge=source_data["kv_center_ridge"],
        kv_layer_override=source_data.get("kv_layer_override"),
        store_tag=source_data["store_tag"],
        legacy_id=source_data.get("legacy_id", ""),
        legacy_v1_doc_order=source_data.get("legacy_v1_doc_order", False),
        seed=source_data.get("seed"),
    )
    learned = replace(source.learned, **dict(learned_updates))
    candidate = replace(source, learned=learned, store_tag=None)
    tag = f"q25-drift-{name}-{candidate.run_hash()[:8]}"
    candidate = replace(candidate, store_tag=tag)
    result = {
        **candidate._core(),
        "store_tag": candidate.tag(),
        "legacy_id": candidate.legacy_id,
        "learned_corpus": candidate.learned_corpus,
        "legacy_v1_doc_order": candidate.legacy_v1_doc_order,
        "base_samples": candidate.base.samples,
        "slug": candidate.slug(),
        # The typed run-config identity includes the learned stage. Stage-1 capture reuse is handled by
        # its own base-cache key, while the candidate must carry its rebuilt calibration key so strict
        # RunConfig.from_dict validation and mapper lookup agree.
        "calib_key": candidate.calib_key(),
        "run_hash": candidate.run_hash(),
    }
    return result


def build_variants(base: Mapping[str, Any], onpolicy_frac: float = 0.25) -> dict[str, dict[str, Any]]:
    if not 0.0 <= onpolicy_frac <= 1.0:
        raise ValueError("onpolicy_frac must be in [0, 1]")
    baseline = copy.deepcopy(dict(base))
    anchor = _derived_config(
        base,
        {"anchor_tokens": 128, "data": "corpus", "continuation_mode": "fixed"},
        "anchor",
    )
    rollout = _derived_config(
        base,
        {
            "adapter": "mlp",
            "train_roles": "value",
            "onpolicy_frac": float(onpolicy_frac),
            "loss_attn_out": 0.25,
            "loss_hidden": 0.1,
        },
        "rollout-mlp",
    )
    return {"baseline-replay": baseline, "anchor-aware": anchor, "rollout-mlp": rollout}


def build_smoke_variants(base: Mapping[str, Any], onpolicy_frac: float = 0.25) -> dict[str, dict[str, Any]]:
    """Small real-GPU fits that exercise the exact candidate mechanisms before a full 640-step run."""
    common = {
        "n_train": 16,
        "n_heldout": 4,
        "continuation": 128,
        "eff_batch": 1,
        "steps": 20,
        "eval_every": 5,
        "es_patience": 2,
    }
    anchor = _derived_config(
        base,
        {**common, "context_len": 2048, "anchor_tokens": 128, "data": "corpus", "continuation_mode": "fixed"},
        "smoke-anchor",
    )
    rollout = _derived_config(
        base,
        {
            **common,
            "context_len": 12288,
            "adapter": "mlp",
            "train_roles": "value",
            "onpolicy_frac": float(onpolicy_frac),
            "loss_attn_out": 0.25,
            "loss_hidden": 0.1,
        },
        "smoke-rollout-mlp",
    )
    return {"anchor-aware": anchor, "rollout-mlp": rollout}


MIN_TRANSFER_CONTEXT_TOKENS = 1024


def refresh_policy_config() -> dict[str, Any]:
    return {
        "schema": CAMPAIGN_SCHEMA,
        "policy": "adaptive-native-refresh",
        "baseline_behavior": {"policy": "disabled", "native_window": None},
        "routing": {
            "min_context_tokens": MIN_TRANSFER_CONTEXT_TOKENS,
            "native_decode": "requests without a reusable context, or with fewer context tokens "
                             "than min_context_tokens, decode natively on the receiver",
        },
        "tiers": {
            "low": {"max_risk": 0.33, "native_window": 128},
            "medium": {"max_risk": 0.66, "native_window": 512},
            "high": {"max_risk": 1.0, "native_window": 2048},
        },
        "risk": {
            "formula": "0.5*drift_score + 0.3*attention_divergence + 0.2*hidden_divergence",
            "clamp": [0.0, 1.0],
        },
    }


def risk_score(signals: Mapping[str, float]) -> float:
    required = ("drift_score", "attention_divergence", "hidden_divergence")
    missing = [key for key in required if key not in signals]
    if missing:
        raise ValueError(f"missing risk signals: {', '.join(missing)}")
    score = 0.5 * float(signals[required[0]]) + 0.3 * float(signals[required[1]]) + 0.2 * float(signals[required[2]])
    return min(1.0, max(0.0, score))


def route_request(*, context_tokens: int, reusable_context: bool = True,
                  signals: Mapping[str, float] | None = None, tier: str | None = None,
                  min_context_tokens: int = MIN_TRANSFER_CONTEXT_TOKENS) -> dict[str, Any]:
    """Deterministic transfer-or-native routing for one request.

    KV-cache transfer only pays off when a long context prefill can be amortized on the
    small sender. Requests without a reusable context (plain short prompts), or whose
    context is shorter than ``min_context_tokens``, are decoded natively on the receiver:
    their native prefill is already cheap and transfer would only add mapping error.
    Everything else uses the adaptive native-refresh window.
    """
    if context_tokens < 0:
        raise ValueError("context_tokens must be non-negative")
    if min_context_tokens < 1:
        raise ValueError("min_context_tokens must be positive")
    if not reusable_context or context_tokens < min_context_tokens:
        reason = "no reusable context" if not reusable_context else (
            f"context shorter than {min_context_tokens} tokens")
        return {"route": "native-decode", "reason": reason, "refresh": None}
    refresh = select_refresh(signals, tier=tier)
    # a refresh window that covers the whole context would degenerate into native decode
    if refresh["native_window"] is not None and refresh["native_window"] >= context_tokens:
        return {"route": "native-decode",
                "reason": "refresh window covers the whole context", "refresh": None}
    return {"route": "transfer", "reason": "reusable long context", "refresh": refresh}


def select_refresh(signals: Mapping[str, float] | None = None, *, tier: str | None = None,
                   enabled: bool = True) -> dict[str, Any]:
    if not enabled:
        return {"policy": "disabled", "risk_tier": None, "risk_score": None, "native_window": None}
    if tier is None:
        if signals is None:
            raise ValueError("signals are required when risk tier is not supplied")
        score = risk_score(signals)
        tier = "low" if score <= 0.33 else "medium" if score <= 0.66 else "high"
    else:
        score = risk_score(signals) if signals is not None else None
    windows = {"low": 128, "medium": 512, "high": 2048}
    if tier not in windows:
        raise ValueError("risk tier must be low, medium, or high")
    return {"policy": "adaptive-native-refresh", "risk_tier": tier, "risk_score": score,
            "native_window": windows[tier]}


def materialize(base_path: Path, output_dir: Path, onpolicy_frac: float = 0.25) -> dict[str, Any]:
    before = base_path.read_bytes()
    base = json.loads(before)
    variants = build_variants(base, onpolicy_frac)
    smoke = build_smoke_variants(base, onpolicy_frac)
    for name in VARIANT_ORDER:
        atomic_json(output_dir / f"{name}.json", variants[name])
    for name in SMOKE_VARIANTS:
        atomic_json(output_dir / f"smoke-{name}.json", smoke[name])
    policy = refresh_policy_config()
    atomic_json(output_dir / "adaptive-refresh.json", policy)
    manifest = {
        "schema": CAMPAIGN_SCHEMA,
        "base": base_identity(base_path),
        "onpolicy_frac": float(onpolicy_frac),
        "variants": {name: {"file": f"{name}.json", "run_hash": variants[name].get("run_hash")}
                     for name in VARIANT_ORDER},
        "smoke_variants": {name: {"file": f"smoke-{name}.json", "run_hash": smoke[name].get("run_hash")}
                           for name in SMOKE_VARIANTS},
        "evaluation_policy": "adaptive-refresh.json",
    }
    atomic_json(output_dir / "manifest.json", manifest)
    if base_path.read_bytes() != before:
        raise RuntimeError("frozen base changed while materializing")
    return manifest


def validate_materialized(base_path: Path, output_dir: Path) -> list[str]:
    errors: list[str] = []
    manifest = load_json(output_dir / "manifest.json")
    if manifest.get("schema") != CAMPAIGN_SCHEMA:
        errors.append("manifest schema mismatch")
    expected_identity = base_identity(base_path)
    if manifest.get("base") != expected_identity:
        errors.append("immutable base/provenance mismatch")
    expected = build_variants(load_json(base_path), float(manifest.get("onpolicy_frac", 0.25)))
    expected_smoke = build_smoke_variants(load_json(base_path), float(manifest.get("onpolicy_frac", 0.25)))
    for name in VARIANT_ORDER:
        path = output_dir / f"{name}.json"
        if not path.exists():
            errors.append(f"missing {path.name}")
        elif load_json(path) != expected[name]:
            errors.append(f"non-deterministic or modified config: {path.name}")
    for name in SMOKE_VARIANTS:
        path = output_dir / f"smoke-{name}.json"
        if not path.exists():
            errors.append(f"missing {path.name}")
        elif load_json(path) != expected_smoke[name]:
            errors.append(f"non-deterministic or modified config: {path.name}")
    if load_json(output_dir / "adaptive-refresh.json") != refresh_policy_config():
        errors.append("adaptive refresh policy mismatch")
    return errors


@dataclass(frozen=True)
class PromotionGates:
    min_quality_ratio: float = 0.99
    min_drift_reduction: float = 0.10
    max_latency_overhead: float = 0.15
    max_failure_rate: float = 0.01


def promotion_decision(metric: Mapping[str, Any], gates: PromotionGates = PromotionGates()) -> dict[str, Any]:
    checks = {
        "quality": float(metric["quality_ratio"]) >= gates.min_quality_ratio,
        "drift": float(metric["drift_reduction"]) >= gates.min_drift_reduction,
        "latency": float(metric["latency_overhead"]) <= gates.max_latency_overhead,
        "reliability": float(metric.get("failure_rate", 0.0)) <= gates.max_failure_rate,
    }
    return {"promote": all(checks.values()), "checks": checks}


def select_runs(stage: str, metrics: Iterable[Mapping[str, Any]] = ()) -> list[str]:
    if stage == "smoke":
        return list(VARIANT_ORDER)
    if stage != "promote":
        raise ValueError("stage must be smoke or promote")
    by_name = {str(row["variant"]): row for row in metrics}
    selected = ["baseline-replay"]
    selected.extend(name for name in VARIANT_ORDER[1:]
                    if name in by_name and promotion_decision(by_name[name])["promote"])
    return selected


def summarize_metrics(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["variant"]), []).append(row)
    result: dict[str, Any] = {"schema": CAMPAIGN_SCHEMA, "candidates": {}}
    fields = ("quality_ratio", "drift_reduction", "latency_overhead", "failure_rate")
    for name in sorted(grouped):
        samples = grouped[name]
        summary = {field: sum(float(item.get(field, 0.0)) for item in samples) / len(samples) for field in fields}
        summary["samples"] = len(samples)
        summary.update(promotion_decision(summary))
        result["candidates"][name] = summary
    result["promote_runs"] = select_runs("promote", [dict(value, variant=name)
                                                        for name, value in result["candidates"].items()])
    return result


def read_metrics(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    value = json.loads(path.read_text())
    if isinstance(value, dict):
        value = value.get("metrics", value.get("rows", []))
    if not isinstance(value, list):
        raise ValueError("metrics input must be a JSON list, {metrics: [...]}, or JSONL")
    return value
