"""Worker-3 layer-selection sizing probe (results/manifold-20261015/PLAN.md).

Cheap ANALYSIS-ONLY probe of source->target layer correspondence for the 72B-target
source sweep: does greedy (data-driven) source-layer selection diverge from the
relative-depth band the champion nu4 mappers actually use?

For source q25-7B (28L) / q25-14B (48L) vs target q25-72B (80L):
  * capture RoPE-stripped content-space K and V on 32 identical FineWeb docs,
    L2048, stride 16 -- the EXACT capture path every kvt stage-1 fit uses
    (kvt.capstore.cached_capture -> kvt.calibration.capture_content_cache);
  * per (source layer s, target layer t, kind in {K, V}): linear CKA between the
    flattened per-position feature matrices [n, heads*dim] (fp32 on the GPU);
  * 14B only (8 KV heads == target's 8): the same-head ridge R^2 probe that layer
    selection already implements (kvt.layer_selection.score_source_target_layer_matrix,
    regularization 1e-6 = kvt.learn._LAYER_SCORING_REGULARIZATION);
  * analysis vs the nu=4 relative-depth window (kvt.layer_selection.relative_depth_scores
    + select_top_k_source_layers -- the exact band kvt.distill.fit_relative_depth_base
    assigns): per-target-layer top-4 overlap fraction, heatmaps, overlap-vs-depth,
    argmax-depth-vs-diagonal.

Modes (so the 72B capture can run as its own sharded job):
  capture  --model M [--device cuda:0]            one model's capture into the store
  grids    --source M [--target q25-72B] --out F  grids from STORED captures (no model load)
  analyze  --grids F [F ...] --outdir D [--nu 4]  npz -> PNGs + summary JSON (CPU, local)

Tokens are selected once with the TARGET tokenizer and re-derived with each model's own
tokenizer; capture/grids assert the ids are identical (shared-tokenizer gate, same spirit
as tools/tok_gate.py and the (batch, seq) assertion in kvt.learn._train_captures).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TARGET_DEFAULT = "q25-72B"
NU_DEFAULT = 4
RIDGE_REG = 1e-6  # kvt.learn._LAYER_SCORING_REGULARIZATION
PROBE_DOCS = 32
PROBE_LEN = 2048
PROBE_STRIDE = 16


def probe_spec():
    """The probe's calibration: 32 FineWeb-Edu docs x 2048 tokens, capture stride 16.

    Same corpus/selection machinery as the fineweb-2k preset (first 32 eligible docs of
    the same deterministic ranking); doc-count/stride/length as the PLAN specifies."""
    from kvt.calibration import CalibrationSpec

    return CalibrationSpec(sequence_length=PROBE_LEN, capture_stride=PROBE_STRIDE,
                           train_sequences=PROBE_DOCS, selection_prompts=0, scan_limit=20_000)


def probe_tokens(model: str) -> list[list[int]]:
    """The probe docs tokenized with ``model``'s tokenizer. Callers compare token ids across
    models with :func:`assert_identical_tokens` (the pair shares one tokenizer, so the capture
    rows of all models align position-by-position)."""
    from kvt.calibration import select_calibration_tokens
    from kvt.registry import load_tokenizer

    train, _sel = select_calibration_tokens(probe_spec(), load_tokenizer(model))
    if len(train) != PROBE_DOCS:
        raise RuntimeError(f"{model}: selected {len(train)} docs, wanted {PROBE_DOCS}")
    return train


def assert_identical_tokens(a: list[list[int]], b: list[list[int]], *, names: str) -> None:
    if len(a) != len(b) or any(x != y for x, y in zip(a, b)):
        raise RuntimeError(f"token ids differ between {names}: the tokenizers are NOT shared")


def flatten_positions(layer_cache):
    """[1, heads, n, dim] -> [n, heads*dim] (per-position feature matrix)."""
    b, h, n, d = layer_cache.shape
    if b != 1:
        raise ValueError(f"expected batch 1, got {b}")
    return layer_cache.permute(0, 2, 1, 3).reshape(n, h * d)


def linear_cka_grid(src, tgt, *, device="cpu"):
    """Linear CKA grid [target_layers, source_layers] in fp32 on ``device``.

    ``src`` [S, 1, Hs, n, ds], ``tgt`` [T, 1, Ht, n, dt]. Per layer the feature matrix is
    the flattened per-position cache [n, heads*dim], column-centered; then
    CKA(X, Y) = ||Yc^T Xc||_F^2 / (||Xc^T Xc||_F * ||Yc^T Yc||_F).
    The feature-space form equals the centered-Gram HSIC form for linear kernels and only
    ever materializes [p, q] cross-Grams (p, q <= 1024 here), never [n, n]."""
    import torch

    def centered(cache):
        out = []
        for layer in range(cache.shape[0]):
            x = flatten_positions(cache[layer]).to(device=device, dtype=torch.float32)
            out.append(x - x.mean(dim=0, keepdim=True))
        return out

    xs, ys = centered(src), centered(tgt)
    x_norms = [torch.linalg.matrix_norm(x.T @ x) for x in xs]
    y_norms = [torch.linalg.matrix_norm(y.T @ y) for y in ys]
    grid = torch.empty(len(ys), len(xs), dtype=torch.float64)
    for t, y in enumerate(ys):
        for s, x in enumerate(xs):
            cross = (y.T @ x).square().sum()
            denom = x_norms[s] * y_norms[t]
            grid[t, s] = (cross / denom.clamp_min(torch.finfo(torch.float32).tiny)).double()
    if not torch.isfinite(grid).all():
        raise ValueError("non-finite CKA grid")
    return grid.cpu().numpy()


def ridge_r2_grids(src_k, src_v, tgt_k, tgt_v, *, device="cpu"):
    """(key_r2, value_r2) grids [T, S] from the SAME same-head ridge probe layer selection
    uses (kvt.layer_selection.score_source_target_layer_matrix, fp32 solve, reg 1e-6).
    Requires matching KV-head counts (14B: 8 == 72B's 8)."""
    import numpy as np
    import torch

    from kvt.layer_selection import score_source_target_layer_matrix

    tensors = [c.to(device=device, dtype=torch.float32) for c in (src_k, src_v, tgt_k, tgt_v)]
    scores = score_source_target_layer_matrix(*tensors, regularization=RIDGE_REG)
    n_src, n_tgt = int(src_k.shape[0]), int(tgt_k.shape[0])
    key = np.full((n_tgt, n_src), np.nan)
    value = np.full((n_tgt, n_src), np.nan)
    for sc in scores:
        key[sc.target_layer, sc.source_layer] = sc.key_r2
        value[sc.target_layer, sc.source_layer] = sc.value_r2
    if np.isnan(key).any() or np.isnan(value).any():
        raise RuntimeError("ridge grid has holes")
    return key, value


def relative_depth_windows(n_src: int, n_tgt: int, nu: int) -> list[tuple[int, ...]]:
    """Per target layer, the nu-wide relative-depth band the champion mappers use
    (kvt.distill.fit_relative_depth_base: relative_depth_scores + select_top_k_source_layers)."""
    from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers

    scores = relative_depth_scores(n_src, n_tgt)
    return [select_top_k_source_layers(scores, target_layer=t, k=nu) for t in range(n_tgt)]


def top_k_by_score(row, k: int) -> tuple[int, ...]:
    """Top-k source layers of one grid row, descending score, ties -> lower index
    (same tie rule as kvt.layer_selection.select_top_k_source_layers)."""
    order = sorted(range(len(row)), key=lambda s: (-float(row[s]), s))
    return tuple(order[:k])


def overlap_analysis(grid, windows, *, nu: int):
    """Per target layer: top-nu greedy picks, overlap fraction with the window, and the
    metric gain mean(top-nu scores) - mean(window scores)."""
    rows = []
    for t, window in enumerate(windows):
        row = grid[t]
        top = top_k_by_score(row, nu)
        overlap = len(set(top) & set(window)) / nu
        gain = float(sum(row[s] for s in top) / nu - sum(row[s] for s in window) / nu)
        rows.append({"target_layer": t, "top": list(top), "window": list(window),
                     "overlap": overlap, "gain": gain, "argmax": int(top[0]),
                     "best": float(row[top[0]])})
    return rows


# ----------------------------------------------------------------------------- modes


def _stored_capture(model: str, tokens, *, device: str):
    """Load a stored capture WITHOUT loading the model (grids mode must stay model-free)."""
    from kvt import capstore

    h, _fields = capstore.capture_key(model, tokens, stride=PROBE_STRIDE, dtype="bfloat16", device=device)
    hit = capstore.load(h)
    if hit is None:
        raise SystemExit(f"no stored capture for {model} (key {h}); run `capture --model {model}` first")
    print(f"layer_probe: stored capture {model} {tuple(hit[0].shape)} (key {h})", flush=True)
    return hit[0], hit[1]


def cmd_capture(args) -> None:
    from kvt.capstore import cached_capture

    tokens = probe_tokens(args.model)
    if args.model != args.target:
        assert_identical_tokens(tokens, probe_tokens(args.target), names=f"{args.model} and {args.target}")
    keys, _values = cached_capture(args.model, tokens, stride=PROBE_STRIDE, dtype="bfloat16",
                                   device=args.device)
    print(f"layer_probe: captured {args.model} -> {tuple(keys.shape)}", flush=True)


def cmd_grids(args) -> None:
    import numpy as np

    tokens = probe_tokens(args.target)
    assert_identical_tokens(probe_tokens(args.source), tokens, names=f"{args.source} and {args.target}")
    src_k, src_v = _stored_capture(args.source, tokens, device=args.device)
    tgt_k, tgt_v = _stored_capture(args.target, tokens, device=args.device)
    if int(src_k.shape[3]) != int(tgt_k.shape[3]):
        raise RuntimeError("source/target captures disagree on row count")

    out = {
        "source": args.source, "target": args.target,
        "source_layers": int(src_k.shape[0]), "target_layers": int(tgt_k.shape[0]),
        "source_kv_heads": int(src_k.shape[2]), "target_kv_heads": int(tgt_k.shape[2]),
        "rows": int(src_k.shape[3]), "docs": PROBE_DOCS, "length": PROBE_LEN, "stride": PROBE_STRIDE,
        "cka_K": linear_cka_grid(src_k, tgt_k, device=args.device),
        "cka_V": linear_cka_grid(src_v, tgt_v, device=args.device),
    }
    print("layer_probe: CKA grids done", flush=True)
    if out["source_kv_heads"] == out["target_kv_heads"]:
        out["r2_K"], out["r2_V"] = ridge_r2_grids(src_k, src_v, tgt_k, tgt_v, device=args.device)
        print("layer_probe: ridge R^2 grids done", flush=True)
    else:
        print(f"layer_probe: KV heads differ ({out['source_kv_heads']} vs {out['target_kv_heads']}); "
              "skipping same-head ridge R^2 (as specified)", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"layer_probe: wrote {args.out}", flush=True)


def _plot_heatmap(ax, grid, title: str, windows):
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap="viridis", interpolation="nearest")
    for t, window in enumerate(windows):
        lo, hi = min(window), max(window)
        ax.plot([lo - 0.5, hi + 0.5], [t, t], color="white", linewidth=0.4, alpha=0.35)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("source layer")
    ax.set_ylabel("target layer")
    return im


def cmd_analyze(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    outdir = Path(args.outdir)
    figures = outdir / "figures"
    raw = outdir / "raw"
    figures.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    summary: dict = {"nu": args.nu, "pairs": {}}

    for path in args.grids:
        z = np.load(path, allow_pickle=False)
        source, target = str(z["source"]), str(z["target"])
        n_src, n_tgt = int(z["source_layers"]), int(z["target_layers"])
        windows = relative_depth_windows(n_src, n_tgt, args.nu)
        metrics = {"cka_K": z["cka_K"], "cka_V": z["cka_V"]}
        if "r2_K" in z.files:
            metrics["r2_K"], metrics["r2_V"] = z["r2_K"], z["r2_V"]
        pair_name = f"{source}-to-{target}"
        pair_sum: dict = {"source_layers": n_src, "target_layers": n_tgt, "metrics": {}}

        fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.4), squeeze=False)
        for ax, (name, grid) in zip(axes[0], metrics.items()):
            im = _plot_heatmap(ax, grid, f"{pair_name} {name}", windows)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle(f"{pair_name}: source-layer affinity (white bars = nu{args.nu} relative-depth window)",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(figures / f"layer_probe_heatmaps_{pair_name}.png", dpi=160)
        plt.close(fig)

        fig2, (ax_ov, ax_am) = plt.subplots(1, 2, figsize=(10, 4.2))
        diag = [t * (n_src - 1) / (n_tgt - 1) for t in range(n_tgt)]
        ax_am.plot(range(n_tgt), diag, "k--", linewidth=1, label="proportional depth")
        for name, grid in metrics.items():
            rows = overlap_analysis(grid, windows, nu=args.nu)
            pair_sum["metrics"][name] = {
                "per_target": rows,
                "mean_overlap": float(np.mean([r["overlap"] for r in rows])),
                "mean_gain": float(np.mean([r["gain"] for r in rows])),
                "max_gain": float(np.max([r["gain"] for r in rows])),
            }
            ax_ov.plot([r["target_layer"] for r in rows], [r["overlap"] for r in rows],
                       marker=".", linewidth=1, label=name)
            ax_am.plot([r["target_layer"] for r in rows], [r["argmax"] for r in rows],
                       marker=".", linewidth=0.8, alpha=0.8, label=f"argmax {name}")
        ax_ov.set_ylim(-0.05, 1.05)
        ax_ov.set_xlabel("target layer")
        ax_ov.set_ylabel(f"top-{args.nu} overlap with nu{args.nu} window")
        ax_ov.legend(fontsize=7)
        ax_ov.set_title(f"{pair_name}: greedy-vs-window overlap")
        ax_am.set_xlabel("target layer")
        ax_am.set_ylabel("best source layer")
        ax_am.legend(fontsize=7)
        ax_am.set_title(f"{pair_name}: argmax source depth vs diagonal")
        fig2.tight_layout()
        fig2.savefig(figures / f"layer_probe_overlap_{pair_name}.png", dpi=160)
        plt.close(fig2)

        summary["pairs"][pair_name] = pair_sum
        print(f"layer_probe: analyzed {pair_name}: " + ", ".join(
            f"{m} overlap {v['mean_overlap']:.2f} gain {v['mean_gain']:+.4f}"
            for m, v in pair_sum["metrics"].items()), flush=True)

    (raw / "layer_probe_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"layer_probe: wrote {raw / 'layer_probe_summary.json'}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="layer_probe", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)

    cap = sub.add_parser("capture", help="capture one model's probe docs into the store")
    cap.add_argument("--model", required=True)
    cap.add_argument("--target", default=TARGET_DEFAULT)
    cap.add_argument("--device", default="cuda:0")
    cap.set_defaults(fn=cmd_capture)

    gr = sub.add_parser("grids", help="CKA (+ ridge R^2) grids from stored captures")
    gr.add_argument("--source", required=True)
    gr.add_argument("--target", default=TARGET_DEFAULT)
    gr.add_argument("--device", default="cuda:0")
    gr.add_argument("--out", required=True)
    gr.set_defaults(fn=cmd_grids)

    an = sub.add_parser("analyze", help="npz grids -> heatmaps, overlap curves, summary JSON")
    an.add_argument("--grids", nargs="+", required=True)
    an.add_argument("--outdir", required=True)
    an.add_argument("--nu", type=int, default=NU_DEFAULT)
    an.set_defaults(fn=cmd_analyze)

    args = ap.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
