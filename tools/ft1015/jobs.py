#!/usr/bin/env python3
"""1015 queue lines (tools/ft1015/worker.sh format "id<TAB>cmd"; each job runs on ONE GPU as cuda:0).

    python tools/ft1015/jobs.py cv-deveval                 # F1 / F2 / F-KD repo-CV fits + their held-out-fold evals
    python tools/ft1015/jobs.py refit-deveval --family dv_f1 --target gold --mode full --lr 1e-05 --epoch 2 --seeds 0 1 2
    python tools/ft1015/jobs.py t-deveval ...              # task map variants (kvt learn) + k=4 evals
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

REPO = "/opt/kv_cache"
P = "/opt/kv-venv/bin/python"
SEEDS = "1 2 3 4"
GEN = {"deveval": "--retry-oob-from 1024 --max-new 4096", "qmsum": "--retry-oob-from 512 --max-new 1024"}
N_EVAL = {"deveval": 500, "qmsum": 274}
FAMILIES = {  # family -> (target, mode, lrs, extra train flags)
    "f1": ("gold", "full", ("5e-06", "1e-05", "2e-05"), ""),
    "f2": ("gold", "lora", ("0.0001", "0.0003"), ""),
    "fkd": ("8b_s0", "full", ("5e-06", "1e-05", "2e-05"), "--kd"),
    # 2026-10-16 standardised F-KD: the 8B's FINISHED responses only (out-of-budget / looped targets dropped)
    "fkdf": ("8b_s0", "full", ("5e-06", "1e-05", "2e-05"), "--kd --finished-only"),
}


def train_cmd(bench: str, target: str, mode: str, lr: str, out: str, extra: str = "", fold: int | None = None,
              seed: int = 0, base: str = "1.7B", epochs: int = 3) -> str:
    return (f"{P} -m kvt.sft_small train --bench {bench} --target {target} --mode {mode} --lr {lr} --epochs {epochs} "
            f"--seed {seed} --base {base} --out {out}" + (f" --fold {fold}" if fold is not None else "")
            + (f" {extra}" if extra else ""))


def eval_cmd(bench: str, arms: str, n: int, prefill: str = "1.7B", jid: str = "", seeds: str = SEEDS) -> str:
    """kvt.reason k=4 eval + a line for the scorer loop (tools/ft1015/scorer_loop.sh; DevEval benches)."""
    b = bench.split("_")[0]
    labels = " ".join(x if not x.startswith("--") else "" for x in arms.split()).split()
    if arms.startswith("--cfg"):
        labels = [f"A->B@{x}" for x in arms.split()[1:]]
    cmd = (f"{P} -m kvt.reason --bench {bench} --prefill {prefill} --decode 8B {arms} --examples {n} --batch auto "
           f"--seeds {seeds} {GEN[b]} --device cuda:0")
    if b == "deveval":
        cmd += f" && echo '{jid}|{bench}|{prefill}-8B|{' '.join(labels)}' >> /root/ft1015/q/toscore.txt"
    return cmd


def cv_deveval(families: list[str], lrs: list[str] | None = None, seeds: str = "1", id_prefix: str = "",
               folds: tuple[int, ...] = (0, 1, 2, 3)) -> list[str]:
    """Repo-CV fits (pool minus fold f) + their held-out-fold evals at sampling ``seeds`` (2026-10-16: k = 1, seed 1);
    the fold checkpoints' weights are deleted after their generations (the sft.json records stay)."""
    out = []
    for fam in families:
        target, mode, flrs, extra = FAMILIES[fam]
        for lr in lrs or flrs:
            for f in folds:
                name = f"dv_{fam}_lr{lr}_f{f}"
                arms = "--arms " + " ".join(f"A@sft:{name}-ep{e}" for e in (1, 2, 3))
                cmd = (train_cmd("deveval", target, mode, lr, name, extra, fold=f) + " && "
                       + eval_cmd(f"deveval_cv{f}", arms, 130, jid=name, seeds=seeds)
                       + f" && rm -f ${{KVT_SFT_ROOT:?}}/{name}-ep*/model.safetensors")
                out.append(f"{id_prefix}{name}\t{cmd}")
    return out


def cv_native(seeds: str = "1", id_prefix: str = "") -> list[str]:
    """Native A on the CV folds (reference row of the CV table)."""
    return [f"{id_prefix}cvA_f{f}\t" + eval_cmd(f"deveval_cv{f}", "--arms A", 130, jid=f"{id_prefix}cvA_f{f}", seeds=seeds)
            for f in range(4)]


def refit(bench: str, family: str, target: str, mode: str, lr: str, epochs: list[int], seeds: list[int],
          extra: str = "", base: str = "1.7B", keep: bool = True) -> list[str]:
    out = []
    for s in seeds:
        name = f"{family}_lr{lr}_s{s}"
        arms = "--arms " + " ".join(f"A@sft:{name}-ep{e}" for e in epochs)
        cmd = train_cmd(bench, target, mode, lr, name, extra, seed=s, base=base) + " && " + eval_cmd(
            bench, arms, N_EVAL[bench], prefill=base, jid=name)
        if not keep:
            cmd += f" && rm -f /dev/shm/ft1015/{name}-ep*/model.safetensors"
        out.append(f"{name}\t{cmd}")
    return out


def t_configs(bench: str, variants: list[dict], outdir: str) -> list[str]:
    """Write one run-config JSON per variant (fields replaced on the bench's KVLingo task config) and emit fit + eval
    jobs. variant: {"name", "lr"?, "seed"?, "trace_target"?, "trace_loss"?}."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from kvt.runconfig import RunConfig

    base = RunConfig.from_dict(json.loads((Path(__file__).resolve().parents[2]
                                           / f"sweeps/1013_task_{bench}_kvlingo.json").read_text()))
    out = []
    for v in variants:
        learned = base.learned
        for k in ("lr", "trace_target", "trace_loss"):
            if k in v:
                learned = replace(learned, **{k: v[k]})
        rc = replace(base, learned=learned, seed=v.get("seed", base.seed))
        rc = replace(rc, store_tag=None)
        rc = RunConfig.from_dict({**rc.to_dict()})
        rid = f"rc-{rc.run_hash()}"
        p = Path(outdir) / f"1015_task_{bench}_{v['name']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rc.to_dict(), indent=1, sort_keys=True) + "\n")
        print(f"# {v['name']}: {rid} {rc.slug()}", file=sys.stderr)
        fit = f"{P} -m kvt --device cuda:0 learn --prefill 1.7B --decode 8B --run-config {REPO}/{p} --fit-device cuda:0"
        out.append(f"t_{bench}_{v['name']}\t{fit} && "
                   f"{eval_cmd(bench, '--cfg ' + rid, N_EVAL[bench], jid='t_' + bench + '_' + v['name'])}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cv-deveval")
    c.add_argument("--families", nargs="+", default=["f1", "fkdf"])
    c.add_argument("--lrs", nargs="+", default=None)
    c.add_argument("--seeds", default="1", help="sampling seeds of the fold evals (space-separated)")
    c.add_argument("--id-prefix", default="", help="queue job id prefix (job ids are never reused)")
    c.add_argument("--native", action="store_true", help="also native A on the 4 folds")
    r = sub.add_parser("refit")
    r.add_argument("--bench", required=True)
    r.add_argument("--family", required=True)
    r.add_argument("--target", required=True)
    r.add_argument("--mode", required=True)
    r.add_argument("--lr", required=True)
    r.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 3])
    r.add_argument("--seeds", type=int, nargs="+", default=[0])
    r.add_argument("--extra", default="")
    r.add_argument("--base", default="1.7B")
    t = sub.add_parser("t")
    t.add_argument("--bench", required=True)
    t.add_argument("--variants", required=True, help="JSON list")
    t.add_argument("--outdir", default="sweeps")
    a = ap.parse_args()
    if a.cmd == "cv-deveval":
        lines = cv_deveval(a.families, a.lrs, a.seeds, a.id_prefix) + (cv_native(a.seeds, a.id_prefix) if a.native
                                                                         else [])
    elif a.cmd == "refit":
        lines = refit(a.bench, a.family, a.target, a.mode, a.lr, a.epochs, a.seeds, a.extra, a.base)
    else:
        lines = t_configs(a.bench, json.loads(a.variants), a.outdir)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
