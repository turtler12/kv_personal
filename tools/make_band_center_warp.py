"""Generate BAND-CENTER-WARP stage-1 layer overrides (1016 round-2 bandwarp arm).

Follow-up to the 1016_warp free-set arm (WORKER4-RESULTS.md): greedy per-layer top-4
source sets lose badly despite better KL/NRMSE, implicating the relative-depth band's
CONTIGUITY (neighbouring target layers reading overlapping source neighbourhoods) as
load-bearing. This tool keeps the band EXACTLY as in
``kvt.distill.fit_relative_depth_base`` (the ``nu`` source layers nearest a center,
ties -> lower index) but shifts each target layer's band center ``c(t)`` by the
probe's measured S-curve depth offset (WORKER3-RESULTS.md,
``raw/layer_probe_summary.json``), preserving contiguity AND inter-layer overlap
while correcting systematic depth misalignment.

Offset construction per target layer t:
  1. raw(t)      = argmax_source_depth(t) - c(t), c(t) = t*(S-1)/(T-1)
     (argmax from the probe metric: cka_K for 7B -- no same-head R² exists for a
     4-KV-head source -- and r2_K for 14B, matching worker-4's metric choices).
  2. smooth(t)   = mean of raw over the +/-3 target-layer window (edges truncated).
  3. clamp(t)    = clip(smooth, -MAX_SHIFT, +MAX_SHIFT), MAX_SHIFT = 6.
  4. The warped band for t = the ``width`` source layers nearest c(t)+clamp(t)
     (same nearest-k, ties->lower rule as the unwarped band), expressed as its
     integer start index.
  5. Monotone overlap repair (forward pass): start(t) is clipped into
     [start(t-1) + max(0, u(t)-1), start(t-1) + u(t)+1], where u(t) is the UNWARPED
     band's start increment (0 or 1). This guarantees, by construction:
       - starts are non-decreasing ("monotone-ish" warp),
       - warped overlap(t-1,t) = width - dstart >= unwarped overlap - 1.

Output JSON (worker-4's documented export format, consumed via
``RunConfig.kv_layer_override`` / ``KVT_LAYER_OVERRIDE`` -- no kvt code change):
``{"pair":..., "metric":..., "layers": {target: [source layers]}}`` with each
target's band listed NEAREST-THE-SHIFTED-CENTER-FIRST (the same order the band
formula itself would emit), so a recipe with ``kv_nu < width`` consumes the
correctly shifted contiguous nu-band (e.g. the 14B rank64 recipe's nu=2).

Usage:
  python tools/make_band_center_warp.py \
      --probe results/manifold-20261015/raw/layer_probe_summary.json \
      --out-dir sweeps/overrides \
      [--emit-config PAIR BASE_SWEEP OUT_SWEEP]...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

WIDTH = 4           # band width of the emitted override (= the champion's nu4 band)
MAX_SHIFT = 6.0     # clamp for the smoothed center offset, in source layers
SMOOTH_HALF = 3     # +/- target layers in the moving-average window

# pair -> (probe metric, output file stem). cka_K for 7B: the 7B source has 4 KV heads
# != 72B's 8, so the probe has no same-head ridge R^2 for it (WORKER3-RESULTS.md); K-kind
# over V-kind because deep-layer V affinity is low/unstable everywhere. r2_K for 14B:
# R^2 is the quantity a ridge fit can exploit and exists there (8 == 8 heads).
PAIR_METRICS = {
    "q25-7B-to-q25-72B": ("cka_K", "bandwarp_q25-7B_ckaK"),
    "q25-14B-to-q25-72B": ("r2_K", "bandwarp_q25-14B_r2K"),
}


def proportional_center(t: int, source_layers: int, target_layers: int) -> float:
    """c(t) of kvt.layer_selection.relative_depth_scores, verbatim."""
    return 0.0 if target_layers == 1 else t * (source_layers - 1) / (target_layers - 1)


def band_start(center: float, source_layers: int, width: int = WIDTH) -> int:
    """Start index of the ``width`` source layers nearest ``center`` (ties -> lower index),
    i.e. the contiguous band select_top_k_source_layers(relative_depth_scores)(k=width) picks."""
    ranked = sorted(range(source_layers), key=lambda s: (abs(s - center), s))[:width]
    band = sorted(ranked)
    assert band == list(range(band[0], band[0] + width)), f"nearest-{width} not contiguous at c={center}"
    return band[0]


def band_layers(center: float, start: int, width: int = WIDTH) -> list[int]:
    """The band [start, start+width) ordered nearest-``center``-first (ties -> lower index),
    so 'first nu listed layers' reproduces the shifted nu-band for any nu <= width."""
    return sorted(range(start, start + width), key=lambda s: (abs(s - center), s))


def smoothed_offsets(raw: list[float], half: int = SMOOTH_HALF, clamp: float = MAX_SHIFT) -> list[float]:
    out = []
    for t in range(len(raw)):
        window = raw[max(0, t - half): t + half + 1]
        m = sum(window) / len(window)
        out.append(max(-clamp, min(clamp, m)))
    return out


def make_override(per_target: list[dict], source_layers: int, target_layers: int,
                  width: int = WIDTH) -> tuple[dict[str, list[int]], dict]:
    """Returns (layers mapping, diagnostics). per_target: probe rows with target_layer/argmax."""
    rows = sorted(per_target, key=lambda r: int(r["target_layer"]))
    assert [int(r["target_layer"]) for r in rows] == list(range(target_layers))
    centers = [proportional_center(t, source_layers, target_layers) for t in range(target_layers)]
    raw = [float(r["argmax"]) - centers[t] for t, r in enumerate(rows)]
    offs = smoothed_offsets(raw)

    unwarped_starts = [band_start(c, source_layers, width) for c in centers]
    desired = [band_start(min(max(c + o, 0.0), source_layers - 1), source_layers, width)
               for c, o in zip(centers, offs)]

    # Monotone overlap repair: keep warped start increments within [max(0, u-1), u+1]
    # of the previous warped start, where u is the unwarped increment.
    starts = [desired[0]]
    for t in range(1, target_layers):
        u = unwarped_starts[t] - unwarped_starts[t - 1]
        lo = starts[-1] + max(0, u - 1)
        hi = starts[-1] + u + 1
        starts.append(min(max(desired[t], lo), hi))
    starts = [min(max(s, 0), source_layers - width) for s in starts]

    layers = {str(t): band_layers(centers[t] + offs[t], starts[t], width) for t in range(target_layers)}
    diag = {
        "raw_offsets": [round(x, 3) for x in raw],
        "smoothed_clamped_offsets": [round(x, 3) for x in offs],
        "unwarped_starts": unwarped_starts,
        "warped_starts": starts,
        "repaired_targets": [t for t in range(target_layers) if starts[t] != desired[t]],
        "shifted_targets": sum(1 for t in range(target_layers) if starts[t] != unwarped_starts[t]),
    }
    return layers, diag


def validate(layers: dict[str, list[int]], source_layers: int, target_layers: int,
             width: int = WIDTH) -> None:
    """The CPU contract: contiguous, width, in range, monotone, overlap >= unwarped - 1."""
    unwarped = [band_start(proportional_center(t, source_layers, target_layers), source_layers, width)
                for t in range(target_layers)]
    prev = None
    for t in range(target_layers):
        band = sorted(layers[str(t)])
        assert len(band) == width, f"t={t}: width {len(band)} != {width}"
        assert band == list(range(band[0], band[0] + width)), f"t={t}: not contiguous: {band}"
        assert 0 <= band[0] and band[-1] < source_layers, f"t={t}: out of range: {band}"
        if prev is not None:
            u_overlap = width - (unwarped[t] - unwarped[t - 1])
            w_overlap = width - abs(band[0] - prev)
            assert band[0] >= prev, f"t={t}: non-monotone start {band[0]} < {prev}"
            assert w_overlap >= u_overlap - 1, \
                f"t={t}: overlap {w_overlap} < unwarped {u_overlap} - 1"
        prev = band[0]


def emit_config(base_path: Path, out_path: Path, layers: dict[str, list[int]]) -> str:
    """BASE sweep config + kv_layer_override -> OUT (canonical identity recomputed by kvt)."""
    import sys

    repo = str(Path(__file__).resolve().parents[1])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from kvt.runconfig import RunConfig

    d = json.loads(base_path.read_text())
    for k in ("calib_key", "run_hash", "slug"):
        d.pop(k, None)
    d["kv_layer_override"] = layers
    d["store_tag"] = None
    rc = RunConfig.from_dict(d)
    out_path.write_text(json.dumps(rc.to_dict(), indent=1, sort_keys=True) + "\n")
    return rc.run_hash()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", type=Path,
                    default=Path("results/manifold-20261015/raw/layer_probe_summary.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("sweeps/overrides"))
    ap.add_argument("--emit-config", nargs=3, action="append", default=[],
                    metavar=("PAIR", "BASE_SWEEP", "OUT_SWEEP"),
                    help="also write BASE_SWEEP + override for PAIR as OUT_SWEEP")
    args = ap.parse_args()

    probe = json.loads(args.probe.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    overrides: dict[str, dict[str, list[int]]] = {}
    for pair, (metric, stem) in PAIR_METRICS.items():
        pd = probe["pairs"][pair]
        S, T = int(pd["source_layers"]), int(pd["target_layers"])
        layers, diag = make_override(pd["metrics"][metric]["per_target"], S, T)
        validate(layers, S, T)
        overrides[pair] = layers
        out = args.out_dir / f"{stem}.json"
        out.write_text(json.dumps({
            "pair": pair, "metric": metric, "width": WIDTH,
            "scheme": "band-center-warp",
            "provenance": f"{args.probe} (worker-3 probe); contiguous width-{WIDTH} relative-depth band "
                          f"with center c(t) shifted by the smoothed (+/-{SMOOTH_HALF} MA, clamp +/-{int(MAX_SHIFT)}) "
                          f"argmax-depth offset from {metric}; monotone overlap repair "
                          f"(overlap >= unwarped - 1). tools/make_band_center_warp.py",
            "diagnostics": diag,
            "layers": layers,
        }, indent=1, sort_keys=False) + "\n")
        print(f"{pair} [{metric}]: {diag['shifted_targets']}/{T} targets shifted, "
              f"{len(diag['repaired_targets'])} repaired -> {out}")

    for pair, base, out in args.emit_config:
        rh = emit_config(Path(base), Path(out), overrides[pair])
        print(f"config {out} (run_hash {rh}) from {base}")


if __name__ == "__main__":
    main()
