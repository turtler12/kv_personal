#!/usr/bin/env python3
"""CPU-only analysis for paired mapped/native hidden-state captures.

Capture producers are intentionally decoupled from benchmark runners. They write a
compact NPZ per case/arm, while this module reads canonical cases and frozen arm
outputs without modifying either source.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA = "q25-hidden-state-capture-v1"


@dataclass(frozen=True)
class DiagnosticConfig:
    seed: int = 0
    max_cases: int | None = None
    max_tokens: int = 64
    max_layers: int | None = None
    sink_tokens: int = 4
    spectrum_rank: int = 16
    context_bins: int = 4

    def validate(self) -> None:
        for name in ("max_tokens", "sink_tokens", "spectrum_rank", "context_bins"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.max_cases is not None and self.max_cases < 1:
            raise ValueError("max_cases must be positive")
        if self.max_layers is not None and self.max_layers < 1:
            raise ValueError("max_layers must be positive")


def stable_indices(size: int, limit: int | None, seed: int, namespace: str) -> np.ndarray:
    """Select sorted indices by stable hash, independent of input outcomes."""
    if size < 0:
        raise ValueError("size must be non-negative")
    if limit is None or limit >= size:
        return np.arange(size, dtype=np.int64)
    ranked = sorted(range(size), key=lambda i: hashlib.sha256(f"{seed}:{namespace}:{i}".encode()).digest())
    return np.asarray(sorted(ranked[:limit]), dtype=np.int64)


def save_capture_npz(path: Path, *, metadata: Mapping[str, Any], **arrays: np.ndarray) -> None:
    """Write one deterministic, compressed capture without pickle objects."""
    payload = {name: np.asarray(value) for name, value in arrays.items() if value is not None}
    payload["metadata_json"] = np.asarray(json.dumps(dict(metadata), sort_keys=True, separators=(",", ":")))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def load_capture_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        record = {name: data[name].copy() for name in data.files if name != "metadata_json"}
        metadata = json.loads(str(data["metadata_json"].item()))
    if metadata.get("schema_version") != SCHEMA:
        raise ValueError(f"unsupported capture schema in {path}")
    record["metadata"] = metadata
    return record


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError(f"cosine shape mismatch: {a.shape} != {b.shape}")
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide(np.sum(a * b, axis=-1), denom, out=np.zeros_like(denom), where=denom > 0)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("CKA expects two matrices with equal sample counts")
    x, y = x - x.mean(0, keepdims=True), y - y.mean(0, keepdims=True)
    cross = np.linalg.norm(x.T @ y, "fro") ** 2
    denom = np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")
    return float(cross / denom) if denom else 0.0


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, float) - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=-1, keepdims=True)


def _entropy(prob: np.ndarray) -> np.ndarray:
    return -np.sum(prob * np.log(np.clip(prob, 1e-12, None)), axis=-1)


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _layer_token_rows(mapped: dict[str, Any], native: dict[str, Any], case: Mapping[str, Any], cfg: DiagnosticConfig) -> list[dict[str, Any]]:
    mh, nh = mapped["hidden"], native["hidden"]
    if mh.shape != nh.shape or mh.ndim != 3:
        raise ValueError("hidden arrays must have equal [layer, token, width] shape")
    layers = stable_indices(mh.shape[0], cfg.max_layers, cfg.seed, f"{case['id']}:layers")
    tokens = stable_indices(mh.shape[1], cfg.max_tokens, cfg.seed, f"{case['id']}:tokens")
    rows = []
    for layer in layers:
        cka = linear_cka(mh[layer, tokens], nh[layer, tokens])
        cos = cosine_rows(mh[layer, tokens], nh[layer, tokens])
        for j, token in enumerate(tokens):
            rows.append({"case_id": case["id"], "layer": int(layer), "token": int(token),
                         "token_fraction": float(token / max(1, mh.shape[1] - 1)),
                         "hidden_cosine": float(cos[j]), "hidden_cka": cka})
    return rows


def _kv_rows(mapped: dict[str, Any], native: dict[str, Any], case_id: str, cfg: DiagnosticConfig) -> list[dict[str, Any]]:
    rows = []
    for kind in ("key", "value"):
        if kind not in mapped or kind not in native:
            continue
        a, b = mapped[kind], native[kind]
        if a.shape != b.shape or a.ndim < 3:
            raise ValueError(f"{kind} arrays must have equal [layer, token, ...] shape")
        flat_a, flat_b = a.reshape(a.shape[0], a.shape[1], -1), b.reshape(b.shape[0], b.shape[1], -1)
        layers = stable_indices(a.shape[0], cfg.max_layers, cfg.seed, f"{case_id}:{kind}:layers")
        tokens = stable_indices(a.shape[1], cfg.max_tokens, cfg.seed, f"{case_id}:{kind}:tokens")
        for layer in layers:
            cos = cosine_rows(flat_a[layer, tokens], flat_b[layer, tokens])
            an, bn = np.linalg.norm(flat_a[layer, tokens], axis=-1), np.linalg.norm(flat_b[layer, tokens], axis=-1)
            ratios = np.divide(an, bn, out=np.full_like(an, np.nan), where=bn > 0)
            for j, token in enumerate(tokens):
                rows.append({"case_id": case_id, "kind": kind, "layer": int(layer), "token": int(token),
                             "cosine": float(cos[j]), "mapped_native_norm_ratio": float(ratios[j])})
    return rows


def _attention_rows(record: dict[str, Any], case_id: str, arm: str, sink_tokens: int) -> list[dict[str, Any]]:
    if "attention" not in record:
        return []
    attn = np.asarray(record["attention"], float)
    if attn.ndim == 4:  # layer, head, query, key
        attn = attn.mean(axis=1)
    if attn.ndim != 3:
        raise ValueError("attention must be [layer, query, key] or [layer, head, query, key]")
    sums = attn.sum(axis=-1, keepdims=True)
    prob = np.divide(attn, sums, out=np.zeros_like(attn), where=sums > 0)
    rows = []
    for layer in range(prob.shape[0]):
        rows.append({"case_id": case_id, "arm": arm, "layer": layer,
                     "entropy": float(_entropy(prob[layer]).mean()),
                     "sink_mass": float(prob[layer, :, :min(sink_tokens, prob.shape[-1])].sum(-1).mean())})
    return rows


def _logit_metrics(mapped: dict[str, Any], native: dict[str, Any]) -> dict[str, float] | None:
    if "logits" not in mapped or "logits" not in native:
        return None
    a, b = np.asarray(mapped["logits"], float), np.asarray(native["logits"], float)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("logits must have equal [token, vocabulary] shape")
    p, q = _softmax(a), _softmax(b)
    kl = np.sum(p * (np.log(np.clip(p, 1e-12, None)) - np.log(np.clip(q, 1e-12, None))), axis=-1)
    return {"top1_agreement": float(np.mean(a.argmax(-1) == b.argmax(-1))), "mapped_to_native_kl": float(kl.mean()),
            "logit_cosine": float(cosine_rows(a, b).mean())}


def _spectrum(records: Sequence[dict[str, Any]], rank: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for arm in ("mapped", "native"):
        matrices = [np.asarray(r[arm]["hidden"], float).reshape(-1, r[arm]["hidden"].shape[-1]) for r in records]
        x = np.concatenate(matrices, axis=0)
        x -= x.mean(0, keepdims=True)
        singular = np.linalg.svd(x, full_matrices=False, compute_uv=False)[:rank]
        variance = singular ** 2
        result[arm] = {"singular_values": singular.tolist(),
                       "explained_variance_ratio": (variance / max(float(variance.sum()), 1e-30)).tolist()}
    return result


def analyze_records(cases: Sequence[Mapping[str, Any]], arm_rows: Sequence[Mapping[str, Any]], captures: Mapping[str, Mapping[str, dict[str, Any]]], cfg: DiagnosticConfig) -> dict[str, Any]:
    """Analyze paired captures. Inputs are treated as immutable."""
    cfg.validate()
    output_by_case = {str(row["case_id"]): row for row in arm_rows if row.get("arm") == "transfer-3b-72b"}
    selected = stable_indices(len(cases), cfg.max_cases, cfg.seed, "cases")
    token_rows, kv_rows, attention_rows, case_rows, spectrum_records = [], [], [], [], []
    for index in selected:
        case = cases[int(index)]
        case_id = str(case.get("id", case.get("case_id")))
        pair = captures.get(case_id)
        if not pair or "mapped" not in pair or "native" not in pair:
            raise ValueError(f"missing mapped/native captures for {case_id}")
        mapped, native = pair["mapped"], pair["native"]
        local_case = dict(case, id=case_id)
        tr = _layer_token_rows(mapped, native, local_case, cfg)
        kr = _kv_rows(mapped, native, case_id, cfg)
        token_rows.extend(tr); kv_rows.extend(kr)
        attention_rows.extend(_attention_rows(mapped, case_id, "mapped", cfg.sink_tokens))
        attention_rows.extend(_attention_rows(native, case_id, "native", cfg.sink_tokens))
        output = output_by_case.get(case_id, {}).get("output", {})
        error = not bool(output.get("correct", output.get("score", 0.0) >= 1.0))
        context_length = int(mapped["metadata"].get("context_length", mapped["hidden"].shape[1]))
        lm = _logit_metrics(mapped, native)
        case_rows.append({"case_id": case_id, "task": case.get("task", case.get("dataset", "generic")),
                          "context_length": context_length, "error": error,
                          "hidden_cosine": _mean([r["hidden_cosine"] for r in tr]),
                          "hidden_cka": _mean([r["hidden_cka"] for r in tr]),
                          "key_cosine": _mean([r["cosine"] for r in kr if r["kind"] == "key"]),
                          "value_cosine": _mean([r["cosine"] for r in kr if r["kind"] == "value"]), **(lm or {})})
        spectrum_records.append(pair)
    conditioned = {}
    for error in (False, True):
        subset = [r for r in case_rows if r["error"] is error]
        conditioned["error" if error else "correct"] = {"n": len(subset), "hidden_cosine": _mean([r["hidden_cosine"] for r in subset if r["hidden_cosine"] is not None]),
                                                          "hidden_cka": _mean([r["hidden_cka"] for r in subset if r["hidden_cka"] is not None]),
                                                          "mapped_to_native_kl": _mean([r["mapped_to_native_kl"] for r in subset if "mapped_to_native_kl" in r])}
    lengths = np.asarray([r["context_length"] for r in case_rows])
    edges = np.unique(np.quantile(lengths, np.linspace(0, 1, cfg.context_bins + 1))) if len(lengths) else np.array([])
    trends = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        subset = [r for r in case_rows if lo <= r["context_length"] <= hi]
        trends.append({"min_context": int(lo), "max_context": int(hi), "n": len(subset),
                       "hidden_cosine": _mean([r["hidden_cosine"] for r in subset if r["hidden_cosine"] is not None]),
                       "key_cosine": _mean([r["key_cosine"] for r in subset if r["key_cosine"] is not None])})
    return {"schema_version": "q25-hidden-state-diagnostics-v1", "config": asdict(cfg), "cases": case_rows,
            "layer_tokens": token_rows, "kv": kv_rows, "attention": attention_rows,
            "error_conditioned": conditioned, "context_trends": trends,
            "spectrum": _spectrum(spectrum_records, cfg.spectrum_rank)}


def write_artifacts(report: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    arrays = {}
    for section in ("layer_tokens", "kv", "attention", "cases"):
        rows = report.get(section, [])
        if rows:
            for key in rows[0]:
                values = [row.get(key) for row in rows]
                if all(isinstance(v, (bool, int, float, np.number)) or v is None for v in values):
                    arrays[f"{section}__{key}"] = np.asarray([np.nan if v is None else v for v in values])
    np.savez_compressed(output_dir / "metrics.npz", **arrays)


def plot_report(report: Mapping[str, Any], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    token_rows = report["layer_tokens"]
    layers = sorted({r["layer"] for r in token_rows})
    axes[0, 0].plot(layers, [np.mean([r["hidden_cosine"] for r in token_rows if r["layer"] == l]) for l in layers], marker="o")
    axes[0, 0].set(title="Hidden-state agreement", xlabel="Target layer", ylabel="Cosine")
    kv = report["kv"]
    for kind in ("key", "value"):
        axes[0, 1].plot(layers, [np.mean([r["cosine"] for r in kv if r["layer"] == l and r["kind"] == kind]) for l in layers], marker="o", label=kind)
    axes[0, 1].set(title="KV agreement", xlabel="Target layer", ylabel="Cosine"); axes[0, 1].legend()
    for arm, style in (("mapped", "-"), ("native", "--")):
        axes[1, 0].plot(report["spectrum"][arm]["explained_variance_ratio"], style, label=arm)
    axes[1, 0].set(title="Representation spectrum", xlabel="Component", ylabel="Variance share"); axes[1, 0].legend()
    trends = report["context_trends"]
    axes[1, 1].plot([r["max_context"] for r in trends], [r["hidden_cosine"] for r in trends], marker="o")
    axes[1, 1].set(title="Context-length trend", xlabel="Context tokens", ylabel="Hidden cosine")
    for ax in axes.flat: ax.grid(alpha=.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
