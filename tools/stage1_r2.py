"""Held-out per-layer R^2 of a stage-1 (ridge) base map on the run's SELECTION docs (disjoint from the base train docs).

    python tools/stage1_r2.py --prefill ernie-0.3B --decode ernie-21B --run-config RC.json --mapper <file> \
        [--docs 8] [--device cuda:0] [--out r2.json]

Captures both models' content caches (keys RoPE-stripped, kvt.calibration.capture_content_cache) of the first --docs
selection docs at the run's capture stride, maps the source capture through the artifact (per target layer: the
selected source layers' heads concatenated in the fit's design order, x @ W + b) and reports, per target layer and
kind, R^2 = 1 - SSE / SST (SST around the per-feature mean of the held-out rows) and the relative error ||e|| / ||y||.
Diagnostic only (never a selection criterion).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--mapper", required=True)
    ap.add_argument("--docs", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch

    from kvt.calibration import capture_content_cache, select_calibration_tokens
    from kvt.mapper import load_mapper_artifact
    from kvt.registry import load_model, load_tokenizer
    from kvt.runconfig import RunConfig

    spec = RunConfig.from_dict(json.loads(Path(a.run_config).read_text())).calibration_spec()
    _train, sel = select_calibration_tokens(spec, load_tokenizer(a.prefill))
    sel = sel[:a.docs]
    caps = {}
    for role, name in (("src", a.prefill), ("tgt", a.decode)):
        m = load_model(name, device=a.device)
        caps[role] = capture_content_cache(m.model, sel, stride=spec.capture_stride, dtype="bfloat16", device="cpu")
        del m
        torch.cuda.empty_cache()
    art = load_mapper_artifact(a.mapper, device="cpu")
    sk, sv = caps["src"]
    tk, tv = caps["tgt"]
    rows = []
    for lm in sorted(art.layer_maps, key=lambda x: x.target_layer):
        rec = {"layer": lm.target_layer, "source_layers": list(lm.source_layers)}
        for kind, src, tgt, maps in (("key", sk, tk, lm.key_maps), ("value", sv, tv, lm.value_maps)):
            feats = torch.cat([src[li, 0].permute(1, 0, 2).reshape(src.shape[3], -1) for li in lm.source_layers],
                              dim=1).float().to(a.device)
            w = torch.cat([h.weights for h in maps], dim=1).float().to(a.device)
            xm = maps[0].x_mean.float().to(a.device)
            ym = torch.cat([h.y_mean for h in maps]).float().to(a.device)
            pred = (feats - xm) @ w + ym
            y = tgt[lm.target_layer, 0].permute(1, 0, 2).reshape(tgt.shape[3], -1).float().to(a.device)
            sse = (pred - y).pow(2).sum().item()
            sst = (y - y.mean(0, keepdim=True)).pow(2).sum().item()
            rec[f"{kind}_r2"] = 1.0 - sse / sst
            rec[f"{kind}_rel_err"] = ((pred - y).norm() / y.norm()).item()
        rows.append(rec)
        print(f"layer {lm.target_layer:3d}  K R2 {rec['key_r2']:.3f}  V R2 {rec['value_r2']:.3f}  "
              f"(K rel {rec['key_rel_err']:.3f}, V rel {rec['value_rel_err']:.3f})", flush=True)
    mean = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
    summary = {"pair": f"{a.prefill}->{a.decode}", "mapper": a.mapper, "docs": len(sel), "rows": int(tk.shape[3]),
               "mean_key_r2": mean("key_r2"), "mean_value_r2": mean("value_r2"), "layers": rows}
    print(f"mean K R2 {summary['mean_key_r2']:.3f}  mean V R2 {summary['mean_value_r2']:.3f}  ({len(sel)} held-out docs, "
          f"{summary['rows']} rows)", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
