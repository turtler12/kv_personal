#!/usr/bin/env python3
"""1006 overnight HeteroFold / KVLingo sweep helper (see scratchpads/1006_scratchpad.md).

Config ids parse to (method, calibration preset, learn flags) -- adding a sweep point needs no edit:
  ridge          canonical ridge (k-selected on held-out FineWeb), fineweb-1k
  hf_d<N>        HeteroFold-1k, attention-calibration docs N (N=50 -> plain fineweb-1k)
  hf4k_d50       HeteroFold-4k (fineweb-4k preset, 50 docs)
  kv_r<R>_d<D>   KVLingo-1k: low-rank residual rank R, self-distillation docs D
                 (R=16, D=200 -> plain fineweb-1k; else preset fineweb-1k-kv-r<R>-d<D>)
All training is FineWeb-only; base fits always use the standard fineweb-1k 50 docs.

Subcommands (run on the node, from ~/kv_cache, inside the kvt venv):
  jobs <cfg..> --pair 1.7B-4B --what fit,needle,short,long   print runner lines (id<TAB>timeout<TAB>cmd)
  require <cfg> --pair 1.7B-4B                               exit 1 unless the cfg's mapper is selected
  summary [--pair 1.7B-4B] [--cfgs ..]                       markdown tables from the caches + fit logs
  plots   [--pair 1.7B-4B] [--cfgs ..]                       needle-vs-length + sweep panels -> plots dir
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_plot import ci, native_vals, sel_digest, transfer_vals  # noqa: E402

Q = Path("/lambda/nfs/OT/kvt/q1006")
PLOTS = Path("/lambda/nfs/OT/kvt/plots")
BASELINES = ["ridge", "hf_d50", "hf4k_d50"]
NEEDLE = ["needle_1k", "needle_8k", "needle_32k"]  # screening lengths
NEEDLE_ALL = ["needle_1k", "needle_2k", "needle_4k", "needle_8k", "needle_16k", "needle_32k"]
SHORT = ["hellaswag", "piqa", "arc_challenge"]
LONG = ["quality", "contractnli", "bamboo_paperqa_16k"]
KV = "uv run -q --project research/kv-transfer python -m kvt"
PY = "uv run -q --project research/kv-transfer python"


def parse(cfg: str) -> dict:
    if cfg == "ridge":
        return dict(method="ridge", calib="fineweb-1k", learn=[], family="ridge", docs=50)
    if cfg == "hf4k_d50":
        return dict(method="heterofold", calib="fineweb-4k", learn=[], family="hf4k", docs=50)
    m = re.fullmatch(r"hf_d(\d+)", cfg)
    if m:
        n = int(m[1])
        return dict(method="heterofold", family="hf", docs=n,
                    calib="fineweb-1k" if n == 50 else f"fineweb-1k-docs{n}",
                    learn=[] if n == 50 else ["--attn-cal-train", str(n)])
    m = re.fullmatch(r"kv_r(\d+)_d(\d+)", cfg)
    if m:
        r, d = int(m[1]), int(m[2])
        default = (r, d) == (16, 200)
        return dict(method="ridge_distill", family="kv", rank=r, docs=d,
                    calib="fineweb-1k" if default else f"fineweb-1k-kv-r{r}-d{d}",
                    learn=[] if default else ["--distill-rank", str(r), "--distill-docs", str(d)])
    raise SystemExit(f"unknown cfg id {cfg!r}")


def job_lines(cfg: str, a: str, b: str, what: list[str]) -> list[str]:
    c = parse(cfg)
    base = f"--prefill {a} --decode {b} --map-method {c['method']} --calibration {c['calib']}"
    guard = f"{PY} tools/sweep1006.py require {cfg} --pair {a}-{b} && "
    out = []
    for w in what:
        jid = f"{cfg}__{w}__{a}-{b}"
        if w == "fit":
            cmd, t = f"{KV} learn {base} {' '.join(c['learn'])}".rstrip(), 4800
        elif w == "needle":
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {' '.join(NEEDLE)} --transfer-split ctx --gpus all", 3600
        elif w == "needleall":
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {' '.join(NEEDLE_ALL)} --transfer-split ctx --gpus all", 5400
        elif w == "short":
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {' '.join(SHORT)} --option-format text --examples 500 --gpus all", 5400
        elif w == "long":
            cmd, t = guard + f"{KV} evaluate-benchmark {base} --benchmarks {' '.join(LONG)} --option-format letters --transfer-split ctx --examples 500 --gpus all", 7200
        else:
            raise SystemExit(f"unknown job kind {w!r}")
        out.append(f"{jid}\t{t}\t{cmd}")
    return out


def _vals(cfg, a, b, bench, split):
    c = parse(cfg)
    key = f"{bench}_abcd" if (split and not bench.startswith("needle")) else bench
    return transfer_vals(a, b, c["method"], c["calib"], key, "A->B(ctx)" if split else "A->B", split)


def _nat(model, bench, split):
    key = f"{bench}_abcd" if (split and not bench.startswith("needle")) else bench
    return native_vals(model, key, split)


def fit_info(cfg: str, a: str, b: str) -> str:
    log = Q / "logs" / f"{cfg}__fit__{a}-{b}.log"
    if not log.exists():
        return ""
    txt = log.read_text(errors="ignore")
    base = re.findall(r"base \(step -1\) heldout KL=([0-9.]+)", txt)
    best = re.findall(r"best heldout KL=([0-9.]+) @ step (-?\d+)", txt)
    if base or best:
        s = f"KL base {base[-1]}" if base else ""
        if best:
            s += f" → best {best[-1][0]} @ step {best[-1][1]}"
        return s
    layers = re.findall(r"layer \d+/\d+ best heldout loss=[0-9.]+ @ epoch (-?\d+)", txt)
    if layers:
        imp = sum(int(e) >= 0 for e in layers)
        return f"{imp}/{len(layers)} layers beat base"
    return ""


def fmt(v: np.ndarray) -> str:
    return f"{v.mean():.3f}" if len(v) else "—"


def summary(a: str, b: str, cfgs: list[str]) -> str:
    rows = ["## %s→%s" % (a, b), ""]
    # needle
    hdr = "| config | " + " | ".join(n.split("_")[1] for n in NEEDLE) + " | pooled [95% CI] | fit |"
    rows += ["### needle (ctx, 10/length)", "", hdr, "|" + "---|" * (len(NEEDLE) + 3)]
    for tag, model in (("S→S native " + a, a), ("G→G native " + b, b)):
        per = [_nat(model, n, True) for n in NEEDLE]
        pooled = np.concatenate([v for v in per if len(v)]) if any(len(v) for v in per) else np.array([])
        rows.append(f"| {tag} | " + " | ".join(fmt(v) for v in per) + f" | {fmt(pooled)} | |")
    for cfg in cfgs:
        per = [_vals(cfg, a, b, n, True) for n in NEEDLE]
        if not any(len(v) for v in per):
            continue
        pooled = np.concatenate([v for v in per if len(v)])
        lo, hi = ci(pooled)
        rows.append(f"| {cfg} | " + " | ".join(fmt(v) for v in per)
                    + f" | {pooled.mean():.3f} [{lo:.2f},{hi:.2f}] | {fit_info(cfg, a, b)} |")
    # QA
    for title, benches, split in (("short QA (full arm, 500)", SHORT, False),
                                  ("long QA (ctx arm, letters, 500/84)", LONG, True)):
        rows += ["", f"### {title}", "",
                 "| config | " + " | ".join(benches) + " | mean | mean Δ vs A→A |",
                 "|" + "---|" * (len(benches) + 3)]
        nat_a = [_nat(a, x, split) for x in benches]
        nat_b = [_nat(b, x, split) for x in benches]
        aa = np.mean([v.mean() for v in nat_a]) if all(len(v) for v in nat_a) else np.nan
        for tag, nat in (("A→A native " + a, nat_a), ("B→B native " + b, nat_b)):
            if all(len(v) for v in nat):
                m = np.mean([v.mean() for v in nat])
                rows.append(f"| {tag} | " + " | ".join(fmt(v) for v in nat) + f" | {m:.3f} | {m - aa:+.3f} |")
        for cfg in cfgs:
            vs = [_vals(cfg, a, b, x, split) for x in benches]
            if not any(len(v) for v in vs):
                continue
            m = np.mean([v.mean() for v in vs]) if all(len(v) for v in vs) else np.nan
            rows.append(f"| {cfg} | " + " | ".join(fmt(v) for v in vs)
                        + f" | {m:.3f} | {m - aa:+.3f} |")
    return "\n".join(rows)


def plots(a: str, b: str, cfgs: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS.mkdir(parents=True, exist_ok=True)
    fams = {"hf": ("HeteroFold", plt.cm.RdPu), "kv": ("KVLingo", plt.cm.Greens),
            "ridge": ("Ridge", None), "hf4k": ("HeteroFold-4k", None)}
    lens = [int(n.split("_")[1][:-1]) for n in NEEDLE]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, fam_set in zip(axes, (("ridge", "hf", "hf4k"), ("ridge", "kv"))):
        for tag, model, shade in (("S→S", a, "0.6"), ("G→G", b, "0.1")):
            ax.plot(lens, [(_nat(model, n, True).mean() if len(_nat(model, n, True)) else np.nan)
                           for n in NEEDLE], "-", color=shade, lw=2.2, label=f"{tag} native {model}")
        chosen = [c for c in cfgs if parse(c)["family"] in fam_set]
        for i, cfg in enumerate(chosen):
            per = [_vals(cfg, a, b, n, True) for n in NEEDLE]
            if not any(len(v) for v in per):
                continue
            fam = parse(cfg)["family"]
            cmap = fams[fam][1]
            color = {"ridge": "#eb6834", "hf4k": "#118ab2"}.get(fam) or cmap(0.35 + 0.6 * (i + 1) / (len(chosen) + 1))
            ax.plot(lens, [v.mean() if len(v) else np.nan for v in per], "-o", color=color, lw=1.6, ms=5, label=cfg)
        ax.axhline(0.1, ls=":", color="0.6"); ax.set_xscale("log", base=2)
        ax.set_xticks(lens); ax.set_xticklabels([f"{l}k" for l in lens]); ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("context length"); ax.grid(True, alpha=0.25); ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("needle retrieval accuracy (ctx arm)")
    axes[0].set_title(f"needle {a}→{b}: HeteroFold sweep"); axes[1].set_title(f"needle {a}→{b}: KVLingo sweep")
    fig.tight_layout(); out = PLOTS / f"needle_{a}-{b}_sweep1006.png"
    fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig); print(f"wrote {out}")


def require(cfg: str, a: str, b: str) -> None:
    c = parse(cfg)
    if sel_digest(a, b, c["method"], c["calib"]) is None:
        print(f"REQUIRE FAILED: no selected {c['method']} mapper for {cfg} ({c['calib']}) {a}->{b}", flush=True)
        raise SystemExit(1)


def default_cfgs() -> list[str]:
    seen = list(BASELINES)
    jobs = Q / "jobs.txt"
    if jobs.exists():
        for line in jobs.read_text().splitlines():
            if line and not line.startswith("#"):
                cfg = line.split("\t", 1)[0].split("__", 1)[0]
                if cfg not in seen:
                    seen.append(cfg)
    return seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jobs", "require", "summary", "plots"])
    ap.add_argument("cfgs", nargs="*")
    ap.add_argument("--pair", default="1.7B-4B")
    ap.add_argument("--what", default="fit,needle")
    args = ap.parse_args()
    a, b = args.pair.split("-")
    if args.cmd == "jobs":
        for cfg in args.cfgs:
            for line in job_lines(cfg, a, b, args.what.split(",")):
                print(line)
    elif args.cmd == "require":
        require(args.cfgs[0], a, b)
    elif args.cmd == "summary":
        print(summary(a, b, args.cfgs or default_cfgs()))
    else:
        plots(a, b, args.cfgs or default_cfgs())


if __name__ == "__main__":
    main()
