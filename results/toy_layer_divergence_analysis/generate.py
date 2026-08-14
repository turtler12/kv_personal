from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))

from router.research.kv_transfer import (  # noqa: E402
    KvCache,
    LayerCache,
    ToyConfig,
    ToyDecoder,
    _apply_affine,
    _apply_rope,
    _fit_affine,
    _gelu,
    _merge_heads,
    _nrmse,
    _prompts,
    _rms_norm,
    _softmax,
    _split_heads,
    fit_cache_maps,
    map_cache,
)

OUT = Path(__file__).resolve().parent
SEED = 17
PERTURBATION = 0.12
TRAIN_PROMPTS = 192
TEST_PROMPTS = 48


@dataclass
class LayerTrace:
    normalized_input: np.ndarray
    post_attention: np.ndarray
    output: np.ndarray


def trace_forward(
    model: ToyDecoder, token_ids: Sequence[int]
) -> tuple[list[LayerTrace], KvCache]:
    ids = np.asarray(token_ids, dtype=np.int64)
    hidden = np.asarray(model.token_embedding[ids], dtype=np.float64)
    positions = np.arange(len(ids), dtype=np.float64)
    mask = np.triu(np.ones((len(ids), len(ids)), dtype=bool), k=1)
    traces: list[LayerTrace] = []
    caches: list[LayerCache] = []
    for layer in model.layers:
        normalized = _rms_norm(hidden)
        queries = _apply_rope(
            _split_heads(normalized @ layer.w_q, model.config), positions
        )
        keys = _apply_rope(
            _split_heads(normalized @ layer.w_k, model.config), positions
        )
        values = _split_heads(normalized @ layer.w_v, model.config)
        scores = np.einsum("thd,shd->hts", queries, keys, optimize=True)
        scores = scores / math.sqrt(model.config.head_dim)
        scores = np.where(mask[np.newaxis, :, :], -1e30, scores)
        probabilities = _softmax(scores, axis=-1)
        context = np.einsum("hts,shd->thd", probabilities, values, optimize=True)
        post_attention = hidden + _merge_heads(context) @ layer.w_o
        mlp_input = _rms_norm(post_attention)
        output = post_attention + _gelu(mlp_input @ layer.w_up) @ layer.w_down
        traces.append(LayerTrace(normalized, post_attention, output))
        caches.append(LayerCache(keys, values))
        hidden = output
    return traces, tuple(caches)


def mean_relative(pairs: list[tuple[np.ndarray, np.ndarray]]) -> float:
    return float(np.mean([_nrmse(observed, expected) for observed, expected in pairs]))


def flatten_traces(
    all_traces: list[list[LayerTrace]], layer: int, field: str
) -> np.ndarray:
    return np.concatenate(
        [getattr(trace[layer], field) for trace in all_traces], axis=0
    )


def canonical_keys(cache: KvCache, layer: int) -> np.ndarray:
    keys = cache[layer].keys
    positions = np.arange(keys.shape[0], dtype=np.float64)
    return _apply_rope(keys, -positions)


def cache_kind_error(
    observed: KvCache, expected: KvCache, layer: int, kind: str
) -> float:
    left = canonical_keys(observed, layer) if kind == "key" else observed[layer].values
    right = canonical_keys(expected, layer) if kind == "key" else expected[layer].values
    return _nrmse(left, right)


def recompute_target_cache_through(
    model: ToyDecoder,
    boundary_hidden: np.ndarray,
    base_cache: KvCache,
    *,
    start_layer: int,
    through_cache_layer: int,
) -> KvCache:
    """Actually compute a target-cache prefix from an exact shared boundary.

    Blocks before ``through_cache_layer`` are fully evaluated to construct the next
    target hidden state. At the final layer only K/V projections are needed.
    """
    if len(base_cache) != model.config.num_layers:
        raise ValueError("base cache layer count does not match target model")
    if not 0 <= start_layer <= through_cache_layer < model.config.num_layers:
        raise ValueError("recompute layer range is outside the target model")
    if boundary_hidden.ndim != 2 or boundary_hidden.shape[1] != model.config.d_model:
        raise ValueError("boundary hidden state must have shape [tokens, d_model]")
    if not boundary_hidden.shape[0]:
        raise ValueError("boundary hidden state must contain at least one token")
    expected_cache_shape = (
        boundary_hidden.shape[0],
        model.config.num_heads,
        model.config.head_dim,
    )
    if any(
        layer.keys.shape != expected_cache_shape
        or layer.values.shape != expected_cache_shape
        for layer in base_cache
    ):
        raise ValueError("base cache shape does not match the boundary sequence")
    hidden = np.asarray(boundary_hidden, dtype=np.float64)
    positions = np.arange(hidden.shape[0], dtype=np.float64)
    mask = np.triu(np.ones((len(hidden), len(hidden)), dtype=bool), k=1)
    layers = list(base_cache)
    for index in range(start_layer, through_cache_layer + 1):
        layer = model.layers[index]
        normalized = _rms_norm(hidden)
        queries = _apply_rope(
            _split_heads(normalized @ layer.w_q, model.config), positions
        )
        keys = _apply_rope(
            _split_heads(normalized @ layer.w_k, model.config), positions
        )
        values = _split_heads(normalized @ layer.w_v, model.config)
        layers[index] = LayerCache(keys, values)
        if index == through_cache_layer:
            break
        scores = np.einsum("thd,shd->hts", queries, keys, optimize=True)
        scores = scores / math.sqrt(model.config.head_dim)
        scores = np.where(mask[np.newaxis, :, :], -1e30, scores)
        probabilities = _softmax(scores, axis=-1)
        context = np.einsum("hts,shd->thd", probabilities, values, optimize=True)
        hidden = hidden + _merge_heads(context) @ layer.w_o
        mlp_input = _rms_norm(hidden)
        hidden = hidden + _gelu(mlp_input @ layer.w_up) @ layer.w_down
    return tuple(layers)


def main(output_dir: Path | None = None) -> None:
    out = output_dir or OUT
    out.mkdir(parents=True, exist_ok=True)
    config = ToyConfig()
    source = ToyDecoder.random(config, seed=SEED)
    target = source.perturbed(seed=SEED + 1, scale=PERTURBATION, shared_layers=1)
    rng = np.random.default_rng(SEED + 2)
    train = _prompts(rng, TRAIN_PROMPTS, config.vocab_size)
    test = _prompts(rng, TEST_PROMPTS, config.vocab_size)

    source_train_traces, source_train_caches = [], []
    target_train_traces, target_train_caches = [], []
    for prompt in train:
        st, sc = trace_forward(source, prompt)
        tt, tc = trace_forward(target, prompt)
        source_train_traces.append(st)
        source_train_caches.append(sc)
        target_train_traces.append(tt)
        target_train_caches.append(tc)
    maps = fit_cache_maps(source_train_caches, target_train_caches)

    source_test_traces, source_test_caches = [], []
    target_test_traces, target_test_caches = [], []
    mapped_test_caches = []
    for prompt in test:
        st, sc = trace_forward(source, prompt[:-1])
        tt, tc = trace_forward(target, prompt[:-1])
        source_test_traces.append(st)
        source_test_caches.append(sc)
        target_test_traces.append(tt)
        target_test_caches.append(tc)
        mapped_test_caches.append(map_cache(sc, maps))

    rows: list[dict[str, float | int]] = []
    for layer in range(config.num_layers):
        stage_errors = {}
        for field in ("normalized_input", "post_attention", "output"):
            stage_errors[field] = mean_relative(
                [
                    (getattr(s[layer], field), getattr(t[layer], field))
                    for s, t in zip(source_test_traces, target_test_traces, strict=True)
                ]
            )

        sx_train = flatten_traces(source_train_traces, layer, "normalized_input")
        tx_train = flatten_traces(target_train_traces, layer, "normalized_input")
        sx_test = flatten_traces(source_test_traces, layer, "normalized_input")
        tx_test = flatten_traces(target_test_traces, layer, "normalized_input")
        hidden_map = _fit_affine(sx_train, tx_train, ridge=1e-6)
        affine_hidden_error = _nrmse(_apply_affine(sx_test, hidden_map), tx_test)

        projection_key_pairs, projection_value_pairs = [], []
        for s_trace, t_trace in zip(
            source_test_traces, target_test_traces, strict=True
        ):
            sh = s_trace[layer].normalized_input
            th = t_trace[layer].normalized_input
            projection_key_pairs.append(
                (sh @ target.layers[layer].w_k, th @ target.layers[layer].w_k)
            )
            projection_value_pairs.append(
                (sh @ target.layers[layer].w_v, th @ target.layers[layer].w_v)
            )

        mapped_key = float(
            np.mean(
                [
                    cache_kind_error(m, t, layer, "key")
                    for m, t in zip(mapped_test_caches, target_test_caches, strict=True)
                ]
            )
        )
        mapped_value = float(
            np.mean(
                [
                    cache_kind_error(m, t, layer, "value")
                    for m, t in zip(mapped_test_caches, target_test_caches, strict=True)
                ]
            )
        )
        train_mapped = [map_cache(c, maps) for c in source_train_caches]
        train_key = float(
            np.mean(
                [
                    cache_kind_error(m, t, layer, "key")
                    for m, t in zip(train_mapped, target_train_caches, strict=True)
                ]
            )
        )
        train_value = float(
            np.mean(
                [
                    cache_kind_error(m, t, layer, "value")
                    for m, t in zip(train_mapped, target_train_caches, strict=True)
                ]
            )
        )

        canonical_train = np.concatenate(
            [
                canonical_keys(cache, layer).reshape(cache[layer].keys.shape[0], -1)
                for cache in source_train_caches
            ],
            axis=0,
        )
        condition_number = float(
            np.linalg.cond(np.c_[canonical_train, np.ones(len(canonical_train))])
        )
        rows.append(
            {
                "layer": layer,
                "input_hidden_error": stage_errors["normalized_input"],
                "post_attention_error": stage_errors["post_attention"],
                "post_mlp_error": stage_errors["output"],
                "affine_hidden_test_error": affine_hidden_error,
                "target_projection_key_error": mean_relative(projection_key_pairs),
                "target_projection_value_error": mean_relative(projection_value_pairs),
                "mapped_key_train_error": train_key,
                "mapped_key_test_error": mapped_key,
                "mapped_value_train_error": train_value,
                "mapped_value_test_error": mapped_value,
                "key_design_condition_number": condition_number,
            }
        )

    variants = {
        "raw source": lambda m, t: source_test_caches[m],
        "mapped": lambda m, t: mapped_test_caches[m],
        "+ true L2": lambda m, t: tuple(
            t[i] if i == 2 else mapped_test_caches[m][i] for i in range(4)
        ),
        "+ true L3": lambda m, t: tuple(
            t[i] if i == 3 else mapped_test_caches[m][i] for i in range(4)
        ),
        "+ true L2–L3": lambda m, t: tuple(
            t[i] if i >= 2 else mapped_test_caches[m][i] for i in range(4)
        ),
        "full target": lambda m, t: t,
    }
    intervention: list[dict[str, float | str]] = []
    for name, build in variants.items():
        errors, agreements = [], []
        for index, prompt in enumerate(test):
            expected = target.forward(prompt)[0][-1]
            cache = build(index, target_test_caches[index])
            logits = target.decode_token(prompt[-1], cache)
            errors.append(_nrmse(logits, expected))
            agreements.append(float(np.argmax(logits) == np.argmax(expected)))
        intervention.append(
            {
                "variant": name,
                "logit_error": float(np.mean(errors)),
                "top1_agreement": float(np.mean(agreements)),
            }
        )

    recomputation: list[dict[str, float | str]] = []
    for through_layer in (2, 3):
        errors, agreements, cache_errors = [], [], []
        for index, prompt in enumerate(test):
            cache = recompute_target_cache_through(
                target,
                source_test_traces[index][0].output,
                mapped_test_caches[index],
                start_layer=1,
                through_cache_layer=through_layer,
            )
            expected = target.forward(prompt)[0][-1]
            logits = target.decode_token(prompt[-1], cache)
            errors.append(_nrmse(logits, expected))
            agreements.append(float(np.argmax(logits) == np.argmax(expected)))
            cache_errors.append(
                cache_kind_error(cache, target_test_caches[index], through_layer, "key")
            )
            cache_errors.append(
                cache_kind_error(
                    cache, target_test_caches[index], through_layer, "value"
                )
            )
        recomputation.append(
            {
                "variant": f"recompute through L{through_layer}",
                "logit_error": float(np.mean(errors)),
                "top1_agreement": float(np.mean(agreements)),
                "anchor_cache_error": float(np.mean(cache_errors)),
            }
        )

    ridge_sweep: list[dict[str, float]] = []
    for ridge in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0):
        ridge_maps = fit_cache_maps(
            source_train_caches, target_train_caches, ridge=ridge
        )
        errors, agreements = [], []
        for index, prompt in enumerate(test):
            expected = target.forward(prompt)[0][-1]
            cache = map_cache(source_test_caches[index], ridge_maps)
            logits = target.decode_token(prompt[-1], cache)
            errors.append(_nrmse(logits, expected))
            agreements.append(float(np.argmax(logits) == np.argmax(expected)))
        ridge_sweep.append(
            {
                "ridge": ridge,
                "logit_error": float(np.mean(errors)),
                "top1_agreement": float(np.mean(agreements)),
            }
        )

    with (out / "layer_diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "cache_interventions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(intervention[0]))
        writer.writeheader()
        writer.writerows(intervention)
    with (out / "ridge_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ridge_sweep[0]))
        writer.writeheader()
        writer.writerows(ridge_sweep)
    with (out / "suffix_recomputation.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(recomputation[0]))
        writer.writeheader()
        writer.writerows(recomputation)
    (out / "analysis.json").write_text(
        json.dumps(
            {
                "layers": rows,
                "interventions": intervention,
                "suffix_recomputation": recomputation,
                "ridge_sweep": ridge_sweep,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["svg.hashsalt"] = "toy-layer-divergence-v1"
    colors = {
        "input": "#457b9d",
        "attention": "#f4a261",
        "mlp": "#e63946",
        "key": "#6a4c93",
        "value": "#2a9d8f",
    }
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    fig.suptitle(
        "Why Deeper Toy KV Maps Fail, and What Selective Recompute Buys",
        fontsize=19,
        weight="bold",
    )
    layers = np.arange(4)

    ax = axes[0, 0]
    for key, label, color in [
        ("input_hidden_error", "Layer input", colors["input"]),
        ("post_attention_error", "After attention", colors["attention"]),
        ("post_mlp_error", "After MLP", colors["mlp"]),
    ]:
        ax.plot(
            layers,
            [100 * float(r[key]) for r in rows],
            marker="o",
            linewidth=2.5,
            label=label,
            color=color,
        )
    ax.set_title(
        "A. Divergence is created inside changed blocks", loc="left", weight="bold"
    )
    ax.set_xlabel("Layer")
    ax.set_ylabel("Source–target relative L2 difference (%)")
    ax.set_xticks(layers)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    width = 0.34
    ax.bar(
        layers - width / 2,
        [100 * float(r["mapped_key_test_error"]) for r in rows],
        width,
        label="Mapped keys",
        color=colors["key"],
    )
    ax.bar(
        layers + width / 2,
        [100 * float(r["mapped_value_test_error"]) for r in rows],
        width,
        label="Mapped values",
        color=colors["value"],
    )
    ax.set_title(
        "B. Both K and V inherit deeper-state divergence", loc="left", weight="bold"
    )
    ax.set_xlabel("Layer")
    ax.set_ylabel("Held-out relative L2 error (%) ↓")
    ax.set_xticks(layers)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    ax.plot(
        layers,
        [100 * float(r["affine_hidden_test_error"]) for r in rows],
        marker="o",
        linewidth=2.5,
        label="Best affine hidden-state map",
        color=colors["mlp"],
    )
    ax.plot(
        layers,
        [100 * float(r["target_projection_key_error"]) for r in rows],
        marker="s",
        linewidth=2.2,
        label="Same target Wk, different hidden state",
        color=colors["key"],
    )
    ax.plot(
        layers,
        [100 * float(r["target_projection_value_error"]) for r in rows],
        marker="^",
        linewidth=2.2,
        label="Same target Wv, different hidden state",
        color=colors["value"],
    )
    ax.set_title(
        "C. Projection mismatch is not the main bottleneck", loc="left", weight="bold"
    )
    ax.set_xlabel("Layer")
    ax.set_ylabel("Held-out relative L2 error (%) ↓")
    ax.set_xticks(layers)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1, 1]
    names = [str(r["variant"]) for r in intervention]
    agreements = [100 * float(r["top1_agreement"]) for r in intervention]
    logit_errors = [100 * float(r["logit_error"]) for r in intervention]
    bars = ax.bar(
        np.arange(len(names)),
        logit_errors,
        color=["#e76f51", "#2a9d8f", "#8ecae6", "#8ecae6", "#457b9d", "#334e68"],
    )
    ax.set_title(
        "D. Layer 3 has the largest individual logit impact", loc="left", weight="bold"
    )
    ax.set_ylabel("Target-logit relative L2 error (%) ↓")
    ax.set_ylim(0, max(logit_errors) * 1.22)
    ax.set_xticks(np.arange(len(names)), names, rotation=20, ha="right")
    for bar, error, agreement in zip(bars, logit_errors, agreements, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            error + max(logit_errors) * 0.025,
            f"{error:.2f}%\n({agreement:.1f}% top-1)",
            ha="center",
            fontsize=8,
            weight="bold",
        )

    fig.text(
        0.5,
        0.002,
        "Seed 17, α=0.12, 192 training prompts, 48 disjoint held-out prompts. ‘True layer’ interventions are diagnostic oracles, not free runtime operations.",
        ha="center",
        fontsize=9,
        color="#52616b",
    )
    fig.savefig(out / "layer_divergence_analysis.png", dpi=200, bbox_inches="tight")
    fig.savefig(
        out / "layer_divergence_analysis.svg",
        dpi=200,
        bbox_inches="tight",
        metadata={"Date": None},
    )
    plt.close(fig)


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diagnose toy KV-cache layer divergence and evaluate cache anchors."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUT,
        help="Directory for JSON, CSV, PNG, and SVG artifacts",
    )
    args = parser.parse_args(argv)
    main(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
