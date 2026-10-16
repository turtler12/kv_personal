"""Plots of report 1015 from /root/why_long/{p0,p1}.json (tools/why_long_p0.py, tools/why_long_p1.py).

    python tools/why_long_plots.py --out plots      # 1015_why_F_position.png, 1015_why_exposure.png, 1015_why_kv.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from why_long_output import OUT  # noqa: E402

COL = {"kvlingo_old": "#2a78d6", "reason_nat4k": "#eb6834", "fineweb1k": "#1baf7a", "task": "#6250d6",
       "A": "#52514e", "null": "#a3a29c", "oracle": "#e87ba4"}
LAB = {"kvlingo_old": "generic (old KVLingo)", "reason_nat4k": "generic (reasoning chat)", "fineweb1k":
       "generic (FineWeb 1k)", "task": "task map", "A": "1.7B native", "null": "null map", "oracle": "oracle"}
BENCH = {"zebralogic": "ZebraLogic", "quality_d50q10_think": "QuALITY (thinking)", "deveval": "DevEval",
         "qmsum": "QMSum"}


def _style(plt) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e5e0", "grid.linewidth": 0.6})


def f_position(P0: dict, out: Path) -> Path:
    import matplotlib.pyplot as plt

    benches = [b for b in BENCH if b in P0["tf"]]
    fig, axes = plt.subplots(1, len(benches), figsize=(3.2 * len(benches), 3.0), sharey=True)
    for ax, b in zip(np.atleast_1d(axes), benches):
        s = P0["tf"][b]
        for arm in ("kvlingo_old", "reason_nat4k", "fineweb1k", "task"):
            d = s[arm]["F_pos"]
            keys = list(d)
            x = np.arange(len(keys))
            ax.plot(x, [d[k]["est"] for k in keys], marker="o", ms=4, lw=2, color=COL[arm], label=LAB[arm])
            ax.fill_between(x, [d[k]["lo"] for k in keys], [d[k]["hi"] for k in keys], color=COL[arm], alpha=.12, lw=0)
            ax.set_xticks(x, [k.strip("()").replace(", ", "–") for k in keys], fontsize=7)
        ax.set_title(f"{BENCH[b]} (n={s['n_items']})", fontsize=9)
        ax.set_xlabel("response position")
    np.atleast_1d(axes)[0].set_ylabel("fraction of context information lost\n(KL_map − KL_8B) / (KL_q-only − KL_8B)")
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Normalised by context dependence, generic maps lose MORE of the context later in the response",
                 fontsize=10)
    fig.tight_layout()
    p = out / "1015_why_F_position.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def exposure(P0: dict, P1: dict, out: Path) -> Path:
    import matplotlib.pyplot as plt

    benches = [b for b in ("zebralogic", "quality_d50q10_think", "deveval") if b in P0["onpolicy"]]
    fig, axes = plt.subplots(1, len(benches), figsize=(3.4 * len(benches), 3.0), sharey=True)
    for ax, b in zip(np.atleast_1d(axes), benches):
        c2 = P0["onpolicy"][b]["onpolicy_vs_tf_kl"]
        for arm in ("kvlingo_old", "reason_nat4k", "fineweb1k", "task"):
            if arm not in c2:
                continue
            keys = [k for k in c2[arm] if k.startswith("pos")]
            x = np.arange(len(keys))
            ax.plot(x, [c2[arm][k]["ratio"]["est"] for k in keys], marker="o", ms=4, lw=2, color=COL[arm],
                    label=LAB[arm])
            ax.fill_between(x, [c2[arm][k]["ratio"]["lo"] for k in keys], [c2[arm][k]["ratio"]["hi"] for k in keys],
                            color=COL[arm], alpha=.12, lw=0)
            names = {"pos0": "0–64", "pos64": "64–256", "pos256": "256–1k", "pos1024": "1k–2k"}
            ax.set_xticks(x, [names[k] for k in keys], fontsize=7)
        ax.axhline(1, color="#52514e", lw=1, ls="--")
        ax.set_title(BENCH[b], fontsize=9)
        ax.set_xlabel("position")
    np.atleast_1d(axes)[0].set_ylabel("KL on own trajectory ÷ KL on 8B's response\n(same items)")
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Exposure amplification: on their own trajectories, generic maps' per-token KL grows vs teacher forcing",
                 fontsize=10)
    fig.tight_layout()
    p = out / "1015_why_exposure.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def kv(P1: dict, out: Path) -> Path:
    import matplotlib.pyplot as plt

    benches = [b for b in ("zebralogic", "deveval") if P1["kl"].get(b) and "KgVn" in P1["kl"][b]]
    arms = [("native_split", "8B"), ("KgVn", "generic K"), ("KnVg", "generic V"), ("reason_nat4k", "generic K+V"),
            ("KtVg", "task K + gen V"), ("KgVt", "gen K + task V"), ("task", "task K+V"),
            ("Kiso", "K noise\n|K err|"), ("Viso", "V noise\n|V err|"), ("Kres", "K err\nshuffled"),
            ("Vres", "V err\nshuffled")]
    fig, axes = plt.subplots(1, len(benches), figsize=(max(8.0, 5.2 * len(benches)), 3.4))
    for ax, b in zip(np.atleast_1d(axes), benches):
        s = P1["kl"][b]
        a = [x for x in arms if x[0] in s]
        y = [s[k]["kl"]["est"] for k, _ in a]
        err = np.array([[s[k]["kl"]["est"] - s[k]["kl"]["lo"], s[k]["kl"]["hi"] - s[k]["kl"]["est"]] for k, _ in a]).T
        cmap = {"native_split": "#52514e", "KgVn": "#2a78d6", "Kiso": "#2a78d6", "Kres": "#2a78d6",
                "KnVg": "#eb6834", "Viso": "#eb6834", "Vres": "#eb6834", "reason_nat4k": "#0b0b0b",
                "KtVg": "#6250d6", "KgVt": "#6250d6", "task": "#6250d6"}
        col = [cmap[k] for k, _ in a]
        ax.bar(np.arange(len(a)), y, 0.7, color=col, yerr=err, error_kw={"lw": .8, "ecolor": "#52514e"})
        ax.set_xticks(np.arange(len(a)), [n for _, n in a], fontsize=6.5, rotation=40, ha="right")
        ax.set_yscale("log")
        ax.set_title(f"{BENCH[b]} (n={s['n_items']}): teacher-forced KL", fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("token-mean KL(8B ‖ arm)")
    fig.suptitle("Generic KEYS cost more KL than generic values; keys are far more sensitive per unit of error",
                 fontsize=9)
    fig.tight_layout()
    p = out / "1015_why_kv.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "plots"))
    a = ap.parse_args()
    _style(plt)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P0 = json.loads((OUT / "p0.json").read_text())
    P1 = json.loads((OUT / "p1.json").read_text())
    for p in (f_position(P0, out), exposure(P0, P1, out), kv(P1, out)):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
