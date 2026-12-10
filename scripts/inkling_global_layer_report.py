"""Draw per-layer error from paired documents and genuine Small continuation queries."""

import argparse
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.inkling_official_inventory import read, sha

NAMES = {
    "ridge": "Mini ridge",
    "transition": "Token-transition correction",
    "rotation": "Orthogonal alignment alone",
    "calibrated": "Calibrated key alignment",
    "readout": "Passage-trained values",
}
COLORS = {
    "ridge": "#a4aaac",
    "transition": "#4795b1",
    "rotation": "#bc8961",
    "calibrated": "#184e71",
    "readout": "#215e72",
}


def draw(d, typ, variants, metric, out):
    layers = list(range(6, 49, 6))
    ids = [r["uid"] for r in d["results"]]
    assert len(ids) == len(set(ids)) == d["n"] == 32
    indices = np.random.default_rng(20261210).integers(0, len(ids), size=(2000, len(ids)))
    fig, ax = plt.subplots(figsize=(8.8, 4.2), layout="constrained")
    all_data = {}
    for variant in variants:
        vals = np.array([[doc["layers"][f"{v}/{typ}/{variant}"][metric] for v in layers] for doc in d["results"]])
        centers = vals.mean(0)
        lo, hi = np.quantile(vals[indices].mean(1), [0.025, 0.975], axis=0)
        assert np.allclose(centers, [d["mean"][f"{v}/{typ}/{variant}"][metric] for v in layers], rtol=1e-5)
        ax.fill_between(layers, lo, hi, color=COLORS[variant], alpha=0.066 if len(variants) > 3 else 0.09, linewidth=0)
        ax.plot(layers, centers, "-o", color=COLORS[variant], label=NAMES[variant], lw=2, ms=5)
        all_data[variant] = dict(mean=centers.tolist(), lo=lo.tolist(), hi=hi.tolist())
    names = {
        "keys": ["Relative squared key error", "Attention KL (nats)", "Passage-only attention KL (nats)"],
        "values": [
            "Relative squared value error",
            "Relative squared readout error",
            "Passage-only relative squared readout error",
        ],
    }
    ax.set_xlabel("Small global attention layer")
    ax.set_ylabel(names[typ][metric])
    ax.set_xticks(layers)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e5e6e4")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncols=2, fontsize=9)
    if metric == 1:
        fig.savefig(out.with_suffix(".png"), dpi=160)
    stream = io.StringIO()
    fig.savefig(stream, format="svg")
    plt.close(fig)
    return "<svg" + stream.getvalue().split("<svg", 1)[1], all_data


def main(a):
    d = read(a.data)
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    for typ, variants in [
        ("keys", ("ridge", "transition", "rotation", "calibrated")),
        ("values", ("ridge", "transition", "readout")),
    ]:
        base = out / f"global-{typ}-calibration"
        images = []
        data = {}
        for m in range(3):
            image, series = draw(d, typ, variants, m, base)
            images.append(image)
            data[d[typ][m]] = series
        tabs = [
            "Cache-vector error",
            "Full attention KL" if typ == "keys" else "Full readout error",
            "Passage-only KL" if typ == "keys" else "Passage-only readout error",
        ]
        buttons = "".join(
            f'<button role="tab" aria-selected="{str(i == 1).lower()}" onclick="show({i})">{label}</button>'
            for i, label in enumerate(tabs)
        )
        panels = "".join(
            f'<section role="tabpanel" {"hidden" if i != 1 else ""}>{pic}</section>' for i, pic in enumerate(images)
        )
        definition = (
            "Attention KL measures how much the predicted keys change the native attention distribution at actual Small queries. The full distribution includes the opening, suffix and attention sink. Passage-only KL renormalizes over translated positions."
            if typ == "keys"
            else "Readout error measures how much predicted values change what Small reads. Native Small keys and queries set the attention weights. The passage-only measurement renormalizes over translated positions."
        )
        base.with_suffix(
            ".html"
        ).write_text(f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{typ.capitalize()} by layer | Inkling</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;color:#263d48;max-width:980px;margin:38px auto;padding:0 18px}}h1{{font:36px Georgia}}button{{font:inherit;margin:4px 7px 6px 0;background:#f1f4f5;color:#214458;border:1px solid #a6bdc8;border-radius:4px;padding:5px 11px}}button[aria-selected=true]{{background:#194e6c;color:white}}svg{{width:100%;height:auto}}small{{color:#52626a}}a{{color:#195c7f}}</style><h1>Global {typ} by layer</h1><p>{definition}</p><div role="tablist">{buttons}</div>{panels}<p>32 calibration documents. Each point gives equal weight to documents and KV heads. Shading shows a 95% interval from 2,000 document-bootstrap draws. Lower values indicate closer agreement with native Small. The eight displayed layers retain the entire prefix. This experiment changes global cache state only.</p><p><a href="{base.name}.png">Download the default graph</a> · <a href="{base.name}.json">All plotted values and intervals</a></p><script>function show(n){{document.querySelectorAll('[role=tabpanel]').forEach((x,i)=>x.hidden=i!==n);document.querySelectorAll('[role=tab]').forEach((x,i)=>x.setAttribute('aria-selected',i===n))}}</script>''')
        base.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    n=32,
                    layers=list(range(6, 49, 6)),
                    source_sha256=sha(a.data),
                    weights=d["geometry"] if typ == "keys" else d["value_weights"],
                    metrics=data,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    main(p.parse_args())
