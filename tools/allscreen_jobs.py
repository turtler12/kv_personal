#!/usr/bin/env python3
"""Queue lines for the all-eval screen of generic 1.7B->8B maps (tools/allscreen_table.py: arms, benchmarks, screen
sizes, stores). Format of the why_long pod queue (/root/r3/queue3.txt): ``name<TAB>command``; worker3.sh runs each
command with ``bash -c`` in /opt/kv_cache after sourcing /root/r3/env3.sh, CUDA_VISIBLE_DEVICES set by the worker.

Every arm x benchmark cell that already covers its screen with the same settings is skipped (thinking off: rows in
/root/r4/cache under the arm's label + digest; kvt.reason: a default-settings first pass covering the first N items and
a retry for every out-of-budget item among them; DevEval also needs its pass_k scores -- a generated but unscored cell
gets a score-only line). Partly covered cells are queued as they are: both harnesses compute only the missing items.

Commands (results LOCAL only; nothing is written to /workspace):
  thinking off  ``kvt evaluate-benchmark --prefill 1.7B --decode 8B (--run-config /root/r4/<NAME>.json | --mapper-file
                <rc>) --benchmarks ... --option-format text --examples 50`` (short) / ``--option-format letters
                --transfer-split ctx --examples 200`` (long; BAMBOO / LongBench v2 cap at 84 / 97) with
                KVT_CACHE_ROOT=/root/r4/cache KVT_RUN_ROOT=/root/r4/runs and the local store roots; one line per map arm
                and group (natives A->A / B->B come with the first one; a flock per group keeps two GPUs from
                computing the same natives twice);
  thinking on   ``python -m kvt.reason --bench <b> --prefill 1.7B --decode 8B --examples N --batch auto --seed 0
                --retry-oob-from 4096 --max-new 8192 --arms <A | B | 'A->B@file:<name>'>`` (KVT_REASON_ROOT=
                /dev/shm/why_long_store/reason, KVT_REASON_MAPPER_ROOT = the map file's directory);
  DevEval       the same with ``--retry-oob-from 1024 --max-new 4096 --examples 500``, then
                ``python -m kvt.gen_deveval score <first> [<retry>] --workers 16`` (KVT_DEVEVAL_ROOT=
                /root/deveval_work/logs_local; harness /root/deveval).
Default map apply path (no KVT_MAP_FUSED / KVT_MAP_FP32). Order: cheap groups first (short QA, long QA letters,
thinking-on 50s, DevEval, LongHealth-think 100, QuALITY-think 200); within a group natives first, then NAME, G4, best,
old. GPU-time estimates (stderr; minutes on one H200) come from the why_long pod's run3.log (G4 / G1n8 / G2n8 rows,
2026-10-16); they are rough (+-50%), the long-context thinking-on rates are extrapolated from QuALITY-think by length.

    python tools/allscreen_jobs.py --name G4                 # queue lines on stdout, estimates on stderr
    python tools/allscreen_jobs.py --name G4 --no-skip       # every line, ignoring what exists
    python tools/allscreen_jobs.py files --bench deveval --arm 'A->B@file:G4'   # result files of one arm (scoring)
"""

from __future__ import annotations

import argparse
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import allscreen_table as T  # noqa: E402

PY = "/opt/kv-venv/bin/python"
LOCKS = T.R4 / "locks"
DEVEVAL_ROOT = "/root/deveval_work/logs_local"
GROUP_ORDER = ("short", "long", "think50", "dev", "think100", "think200")

# ---- GPU-time model (minutes, one H200). Thinking off: evaluate-benchmark, per benchmark at the screen size.
LOAD_MIN = 1.0  # model loads per evaluate-benchmark process
OFF_MAP_MIN = {"hellaswag": 0.2, "piqa": 0.2, "arc_challenge": 0.2, "quality_d50q10": 0.4,
               "contractnli_d50q10": 0.4, "bamboo_paperqa_16k": 0.3, "longhealth_test": 0.4, "longbench2_28k": 1.5}
OFF_NATIVE_FACTOR = 1.5  # A->A + B->B on top of the map arm (8B prefills the documents itself)
# kvt.reason: seconds per item for a MAP arm (first pass + retry), measured / extrapolated; natives scale it.
REASON_LOAD_MIN = 1.5  # model load + CUDA-graph compile
REASON_S_PER_ITEM = {"quality_d50q10_think": 1.6, "contractnli_d50q10_think": 1.8, "bamboo_paperqa_16k_think": 2.2,
                     "longhealth_test_think": 2.8, "longbench2_28k_think": 6.0, "deveval": 0.75, "zebralogic": 4.9}
NATIVE_FACTOR = {"A": 0.6, "B": 1.0}
SCORE_MIN = 1.5  # DevEval pass_k scoring of one arm (CPU, 16 workers; the GPU idles)


@dataclass
class Job:
    name: str
    cmd: str
    est_min: float
    group: str
    what: str

    def line(self) -> str:
        return f"{self.name}\t{self.cmd}"


def _group(b: T.Bench) -> str:
    if b.group in ("short", "long", "dev"):
        return b.group
    return f"think{b.n}"


def _short(bench: str) -> str:
    return {"hellaswag": "hs", "piqa": "piqa", "arc_challenge": "arc", "quality_d50q10": "qual",
            "contractnli_d50q10": "cnli", "bamboo_paperqa_16k": "bam", "longhealth_test": "lh",
            "longbench2_28k": "lb2", "quality_d50q10_think": "qthink", "contractnli_d50q10_think": "cnlithink",
            "bamboo_paperqa_16k_think": "bamthink", "longhealth_test_think": "lhthink",
            "longbench2_28k_think": "lb2think", "deveval": "dev", "zebralogic": "zebra"}[bench]


# ================================================================================================== commands
def off_cmd(arm: T.MapArm, benches: list[str], group: str) -> str:
    env = (f"HF_DATASETS_OFFLINE=1 KVT_CACHE_ROOT={T.CACHE_ROOT} KVT_RUN_ROOT={T.RUN_ROOT} "
           f"KVT_MAPPER_ROOT={T.LOCAL_STORE}/mappers KVT_RUNCONFIG_ROOT={T.LOCAL_STORE}/runconfigs "
           f"KVT_REASON_MAPPER_ROOT={arm.file_root}")
    src = f"--run-config {arm.rc_json}" if arm.rc_json is not None else f"--mapper-file {arm.file}"
    tail = ("--option-format text --examples 50" if group == "short"
            else "--option-format letters --transfer-split ctx --examples 200")
    return (f"mkdir -p {T.RUN_ROOT} {LOCKS} && {env} flock {LOCKS}/allscreen_off_{group}.lock {PY} -m kvt "
            f"evaluate-benchmark --prefill 1.7B --decode 8B {src} --benchmarks {' '.join(benches)} {tail}")


def reason_cmd(b: T.Bench, arm_label: str, file_root: Path | None) -> str:
    env = f"KVT_REASON_ROOT={T.REASON_ROOT}" + (f" KVT_REASON_MAPPER_ROOT={file_root}" if file_root else "")
    first, mx = T.FIRST_MAX_NEW[b.regime], T.MAX_NEW[b.regime]
    gen = (f"{env} {PY} -m kvt.reason --bench {b.name} --prefill 1.7B --decode 8B --examples {b.n} --batch auto "
           f"--seed 0 --retry-oob-from {first} --max-new {mx} --arms {shlex.quote(arm_label)}")
    return gen + (" && " + score_cmd(b, arm_label) if b.regime == "gen" else "")


def score_cmd(b: T.Bench, arm_label: str) -> str:
    files = f"$({PY} tools/allscreen_jobs.py files --bench {b.name} --arm {shlex.quote(arm_label)})"
    return (f"KVT_REASON_ROOT={T.REASON_ROOT} OMP_NUM_THREADS=4 KVT_DEVEVAL_ROOT={DEVEVAL_ROOT} {PY} -m "
            f"kvt.gen_deveval score {files} --workers 16")


# ================================================================================================== jobs
def jobs(name: str | None, *, skip: bool = True) -> list[Job]:
    arms = T.map_arms(name)
    notes: list[str] = []
    benches = tuple(b for b in T.BENCHES if b.group != "info")
    bds = T.load_all(arms, benches=benches, notes=notes) if skip else {}
    out: list[Job] = []

    def missing(b: T.Bench, key: str, scored: bool = False) -> int:
        """Items of the screen this cell still lacks (screen N when nothing can be read): thinking off = rows;
        kvt.reason = generations (+ missing retries); ``scored`` = DevEval items without a pass_k score."""
        bd = bds.get(b.name)
        if bd is None or bd.status != "ok":
            return b.n
        if b.regime == "off" or scored:
            return bd.N - bd.cover(key)
        return T.generated_missing(bd, key)

    def screen_n(b: T.Bench) -> int:
        bd = bds.get(b.name)
        return bd.N if bd is not None and bd.status == "ok" else b.n

    # ---- thinking off: one evaluate-benchmark line per (group, map arm) with the benches it still lacks
    for group in ("short", "long"):
        gb = [b for b in benches if b.group == group]
        natives_todo = {b.name for b in gb if missing(b, "A") > 0 or missing(b, "B") > 0}
        per_arm = [(arm, [b.name for b in gb if missing(b, arm.key) > 0]) for arm in arms]
        if natives_todo and not any(bl for _a, bl in per_arm):  # natives lacking although every map is done
            per_arm[0] = (arms[0], sorted(natives_todo))
        for arm, bl in per_arm:
            if not bl:
                continue
            nat = [x for x in bl if x in natives_todo]
            natives_todo -= set(nat)
            est = LOAD_MIN + sum(OFF_MAP_MIN[x] * (1 + OFF_NATIVE_FACTOR * (x in nat)) for x in bl)
            what = f"{group} QA off: {', '.join(bl)} ({arm.key}{'; + natives ' + ', '.join(nat) if nat else ''})"
            out.append(Job(f"as_{group}_{arm.key}", off_cmd(arm, bl, group), est, group, what))
    # ---- kvt.reason: one line per (bench, arm); natives first
    for b in benches:
        if b.regime == "off":
            continue
        for key, label, root in ([("A", "A", None), ("B", "B", None)]
                                 + [(a.key, a.reason_arm, a.file_root) for a in arms]):
            m = missing(b, key)
            factor = NATIVE_FACTOR.get(key, 1.0)
            jid = f"as_{_short(b.name)}_{key}"
            if m > 0:
                est = REASON_LOAD_MIN + m * REASON_S_PER_ITEM[b.name] * factor / 60 + (SCORE_MIN if b.regime == "gen"
                                                                                       else 0)
                out.append(Job(jid, reason_cmd(b, label, root), est, _group(b),
                               f"{b.name} {key}: {m}/{screen_n(b)} items"))
            elif b.regime == "gen" and missing(b, key, scored=True) > 0:
                out.append(Job(jid + "_score", score_cmd(b, label), SCORE_MIN, _group(b),
                               f"{b.name} {key}: score only (CPU)"))
    out.sort(key=lambda j: GROUP_ORDER.index(j.group))  # stable: natives / NAME / G4 / best / old within a group
    for n in notes:
        print(f"[allscreen_jobs] note: {n}", file=sys.stderr)
    return out


def files_of(bench: str, arm_label: str) -> list[Path]:
    b = next(x for x in T.BENCHES if x.name == bench)
    f = T.reason_files(bench, T.FIRST_MAX_NEW[b.regime]).get(arm_label)
    if f is None:
        raise SystemExit(f"no {bench} result file for arm {arm_label} under {T.REASON_ROOT}")
    return [f.first] + ([f.retry] if f.retry else [])


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "files":
        ap = argparse.ArgumentParser(prog="tools/allscreen_jobs.py files")
        ap.add_argument("--bench", required=True)
        ap.add_argument("--arm", required=True, help="A | B | A->B@file:<name>")
        a = ap.parse_args(argv[1:])
        print(" ".join(str(p) for p in files_of(a.bench, a.arm)))
        return 0
    ap = argparse.ArgumentParser(prog="tools/allscreen_jobs.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default=None, help="the extra canonical map (/root/r4/maps/<NAME>.safetensors + "
                                                  "/root/r4/<NAME>.json)")
    ap.add_argument("--no-skip", action="store_true", help="emit every line (do not read the caches)")
    a = ap.parse_args(argv)
    js = jobs(a.name, skip=not a.no_skip)
    print("\n".join(j.line() for j in js))
    tot = sum(j.est_min for j in js)
    print(f"\n[allscreen_jobs] {len(js)} lines, estimated {tot:.0f} GPU-min = {tot / 60:.1f} GPU-h "
          f"(~{tot / 120:.1f} h wall on 2 GPUs):", file=sys.stderr)
    for j in js:
        print(f"  {j.est_min:5.1f} min  {j.name:24s} {j.what}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
