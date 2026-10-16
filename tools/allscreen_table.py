#!/usr/bin/env python3
"""All-eval screen of generic 1.7B->8B KV maps from the LOCAL caches of the why_long pod: per-benchmark accuracy,
paired deltas vs 1.7B and a macro table per supergroup with "gap closed" (report 1014 "All-eval screen" conventions,
``tools/generic_screen.py``: same bootstrap, same macro / gap-closed definition, same W / T / L rule).

Arms: 1.7B (A) and 8B (B) natives, the old generic map rc-a11b3dc31fd7 ("old"), the best old generic map
rc-3ba4e6d11ff0 ("best", reasoning-chat natural4k), G4 (rc-5b5b6b1655f9) and one more canonical map NAME (``--name``;
mapper file /root/r4/maps/<NAME>.safetensors + run config /root/r4/<NAME>.json in the local store /root/r4/store).

Benchmarks (screen = the FIRST N items of each eval's canonical order, so every comparison is paired on identical
questions; arms with more items are cut to the screen):

  short QA, reasoning off       hellaswag, piqa, arc_challenge                   50 each (option text)
  long QA, reasoning off        quality_d50q10, contractnli_d50q10, bamboo_paperqa_16k, longhealth_test,
                                longbench2_28k                                   200 (capped: BAMBOO 84, LongBench v2 97;
                                                                                 letters, --transfer-split ctx)
  long QA, reasoning on         quality_d50q10_think 200, longhealth_test_think 100, contractnli_d50q10_think /
                                bamboo_paperqa_16k_think / longbench2_28k_think 50 (kvt.reason, seed 0, first pass
                                4,096 new tokens + the out-of-budget retry at 8,192, merged)
  DevEval, reasoning off        deveval 500 pass@1 (kvt.reason first pass 1,024 + retry 4,096; scored by
                                ``python -m kvt.gen_deveval score``)
  (info only) zebralogic 200    shown when present; not queued, not in a macro

Where results are read (never /workspace):
  thinking off: $KVT_CACHE_ROOT-style tree at /root/r4/cache (``--cache-root``): natives by model id; G4 / NAME by the
    arm label ``A->B(ctx)@rc-<hash>`` + the local store's selected mapper digest; old / best by ``A->B(ctx)@file:<rc>``
    (``kvt evaluate-benchmark --mapper-file``, the staged copies in /dev/shm/why_long_maps);
  kvt.reason: /dev/shm/why_long_store/reason (``--reason-root``): natives model-keyed (``native/<model>/``), maps as file
    arms ``A->B@file:<name>``. Only result files with the default settings count (seed 0, the bench's default sampling,
    no map_fused / map_fp32 / key_renorm / prefill LoRA).

Statistics (as tools/generic_screen.py): 95% CIs from ``reason_ci.ClusterBoot`` (10,000 resamples, seed 0) of whole
documents (long QA: the document; LongHealth: patient; BAMBOO: paper; DevEval: repository; short QA: the item); paired
deltas on the common prefix; an arm covering fewer than N items is partial (own n shown, left out of the macro).
Macro (complete benchmarks only, stratified bootstrap: benchmark j of the supergroup resampled within itself with seed
j): mean over benchmarks of (arm - A); gap closed = sum_b(arm - A) / sum_b(B - A) of the per-benchmark means;
W / T / L vs A = per-benchmark 95% CI excludes 0 above / not / below.

    python tools/allscreen_table.py --name G4 [--out /root/r4/allscreen_G4.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import generic_screen as GS  # noqa: E402  (BenchData, macro, off_order: the 1014 screen's code)
import reason_ci as RC  # noqa: E402

PAIR = "1.7B-8B"
A_MODEL, B_MODEL = "1.7B", "8B"
R4 = Path("/root/r4")
CACHE_ROOT = R4 / "cache"  # evaluate-benchmark results (KVT_CACHE_ROOT)
RUN_ROOT = R4 / "runs"  # evaluate-benchmark run dirs (KVT_RUN_ROOT; default would be /workspace)
LOCAL_STORE = R4 / "store"  # mappers/ + runconfigs/ of the r4 maps (G4, NAME)
R4_MAPS = R4 / "maps"  # file copies of the r4 maps (kvt.reason file arms)
OLD_MAPS = Path("/dev/shm/why_long_maps")  # file copies of rc-a11b3dc31fd7 / rc-3ba4e6d11ff0 (same digests as the stores)
REASON_ROOT = Path("/dev/shm/why_long_store/reason")  # KVT_REASON_ROOT

FIRST_MAX_NEW = {"on": 4096, "gen": 1024}
MAX_NEW = {"on": 8192, "gen": 4096}
EXCLUDED_SETTINGS = ("map_fused", "map_fp32", "key_renorm", "prefill_lora", "sft_digest")
OFF_SHORT = GS.OFF_SHORT


@dataclass(frozen=True)
class Bench:
    name: str
    regime: str  # off | on | gen
    n: int  # screen size (capped at the eval size when the data is read)
    group: str  # short | long | think | dev | info


SUPER = (("short", "short QA · reasoning off (HellaSwag, PIQA, ARC-C; 50 each)"),
         ("long", "long QA · reasoning off (letters; QuALITY, ContractNLI, BAMBOO, LongHealth, LongBench v2; 200 capped)"),
         ("think", "long QA · reasoning on (QuALITY 200, LongHealth 100, ContractNLI / BAMBOO / LongBench v2 50)"),
         ("dev", "DevEval · reasoning off (500, pass@1)"),
         ("info", "info only (not queued, no macro)"))
BENCHES = (
    Bench("hellaswag", "off", 50, "short"), Bench("piqa", "off", 50, "short"), Bench("arc_challenge", "off", 50, "short"),
    Bench("quality_d50q10", "off", 200, "long"), Bench("contractnli_d50q10", "off", 200, "long"),
    Bench("bamboo_paperqa_16k", "off", 200, "long"), Bench("longhealth_test", "off", 200, "long"),
    Bench("longbench2_28k", "off", 200, "long"),
    Bench("quality_d50q10_think", "on", 200, "think"), Bench("contractnli_d50q10_think", "on", 50, "think"),
    Bench("bamboo_paperqa_16k_think", "on", 50, "think"), Bench("longhealth_test_think", "on", 100, "think"),
    Bench("longbench2_28k_think", "on", 50, "think"),
    Bench("deveval", "gen", 500, "dev"),
    Bench("zebralogic", "on", 200, "info"),
)


# ================================================================================================== arms
@dataclass(frozen=True)
class MapArm:
    key: str  # column / job-id key
    label: str
    file: str  # kvt.reason file arm A->B@file:<file> (KVT_REASON_MAPPER_ROOT=file_root)
    file_root: Path
    rc_json: Path | None = None  # evaluate-benchmark --run-config (local store); None -> --mapper-file <file>

    @property
    def reason_arm(self) -> str:
        return f"A->B@file:{self.file}"

    def rc(self) -> Any:
        from kvt.runconfig import RunConfig

        if self.rc_json is None:
            return None
        if not self.rc_json.exists():
            raise SystemExit(f"{self.key}: run config {self.rc_json} not found")
        return RunConfig.from_dict(json.loads(self.rc_json.read_text()))

    def rc_name(self) -> str | None:
        rc = self.rc()
        return None if rc is None else f"rc-{rc.run_hash()}"

    def off_label(self, split: bool) -> str:
        at = f"@{self.rc_name()}" if self.rc_json is not None else f"@file:{self.file}"
        return ("A->B(ctx)" if split else "A->B") + at


def map_arms(name: str | None) -> list[MapArm]:
    """NAME first (the new arm), then G4, best old generic, old generic (NAME == G4 -> one G4 arm)."""
    arms = [MapArm("G4", "G4 (rc-5b5b6b1655f9)", "G4", R4_MAPS, R4 / "G4.json"),
            MapArm("best", "best old generic (rc-3ba4e6d11ff0)", "rc-3ba4e6d11ff0", OLD_MAPS),
            MapArm("old", "old generic (rc-a11b3dc31fd7)", "rc-a11b3dc31fd7", OLD_MAPS)]
    if name and name not in {a.key for a in arms}:
        arms.insert(0, MapArm(name, name, name, R4_MAPS, R4 / f"{name}.json"))
    return arms


# ================================================================================================== thinking off
def _row_correct(v: dict) -> float | None:
    c = v.get("correct")
    if c is None and v.get("choice_nll") is not None:
        gold = v.get("answer_index", v.get("gold"))
        c = None if gold is None else int(np.argmin(v["choice_nll"])) == gold
    return None if c is None else float(c)


def _rows(path: Path, want: dict) -> dict[str, dict[str, float]]:
    """mapper digest (None for natives) -> {exact_id: correct} of the cache rows matching ``want``."""
    out: dict[str, dict[str, float]] = {}
    for r in GS._cache_json(path).values():
        c = r.get("components", {})
        if all(c.get(k) == v for k, v in want.items()):
            val = _row_correct(r.get("value", {}))
            if val is not None:
                out.setdefault(c.get("mapper_digest"), {})[c["exact_id"]] = val
    return out


def selected_digest(arm: MapArm, store: Path = LOCAL_STORE) -> str | None:
    """The local store's selected mapper digest of an rc arm (what evaluate-benchmark keys its rows by)."""
    from kvt import store as S

    rc = arm.rc()
    spec = rc.calibration_spec()
    sel = S.selection_path(A_MODEL, B_MODEL, lam=0.01, stride=spec.capture_stride, standardize=False,
                           calib_key=spec.key(), method=rc.method).relative_to(S.MAPPER_ROOT)
    p = store / "mappers" / sel
    return json.loads(p.read_text()).get("selected_digest") if p.exists() else None


def off_data(bench: Bench, arms: list[MapArm], cache_root: Path = CACHE_ROOT, notes: list[str] | None = None
             ) -> GS.BenchData:
    from kvt.registry import resolve

    order, cl = GS.off_order(bench.name)
    bd = GS.BenchData(bench.name, "off", order, cl, min(bench.n, len(order)))
    split = bench.name not in OFF_SHORT
    key = f"{bench.name}_abcd" if split else bench.name
    want = {"benchmark": key, "dtype": "bfloat16"}
    if split:
        want["prefill"] = "amortized-ctx-v1"
    for k, model in (("A", A_MODEL), ("B", B_MODEL)):
        got = _rows(cache_root / "native" / model / f"{key}.json",
                    {**want, "arm": "native", "model_id": resolve(model).model_id})
        if got:
            bd.scores[k] = max(got.values(), key=len)
    for arm in arms:
        got = _rows(cache_root / "transfer" / f"{A_MODEL}-to-{B_MODEL}" / f"{key}.json",
                    {**want, "arm": arm.off_label(split)})
        if arm.rc_json is not None:
            d = selected_digest(arm)
            got = {d: got[d]} if d in got else {}
        elif len(got) > 1 and notes is not None:
            notes.append(f"{bench.name} {arm.key}: rows of {len(got)} mapper digests; used the one with most rows")
        if got:
            bd.scores[arm.key] = max(got.values(), key=len)
    return bd


# ================================================================================================== kvt.reason
def reason_files(bench: str, first_max_new: int, *, seed: int = 0, root: Path = REASON_ROOT) -> dict[str, RC.ArmFiles]:
    """reason_ci.discover with an explicit root and a settings filter: arm label -> first-pass file (max_new ==
    first_max_new, seed, default sampling, none of EXCLUDED_SETTINGS) + its matching out-of-budget retry file."""
    from kvt import reason as R

    rb = RC.load_bench(bench)
    sampling = R.SAMPLING if rb.thinking else R.SAMPLING_NOTHINK
    files = [(p, False) for p in sorted((root / bench / f"{A_MODEL}-to-{B_MODEL}").glob("*.jsonl"))]
    for m in (A_MODEL, B_MODEL):
        files += [(p, True) for p in sorted((root / bench / "native" / m).glob("*.jsonl"))]
    firsts: dict[str, list] = {}
    retries: dict[str, list] = {}
    for p, model_keyed in files:
        if p.name.endswith(".scores.jsonl"):
            continue
        st = RC._header(p).get("settings")
        if (not isinstance(st, dict) or st.get("seed") != seed or st.get("sampling") != sampling
                or st.get("version") != R.REASON_VERSION or any(k in st for k in EXCLUDED_SETTINGS)
                or (st.get("native") not in (None, "full"))):
            continue
        arm = RC.arm_of(st, A_MODEL, B_MODEL)
        if arm is None:
            continue
        if "retry_of_max_new" in st:
            if int(st["retry_of_max_new"]) == first_max_new:
                retries.setdefault(arm, []).append((p, st))
        elif int(st.get("max_new", -1)) == first_max_new:
            firsts.setdefault(arm, []).append((model_keyed, RC._n_rows(p), p.stat().st_mtime, p, st))
    out: dict[str, RC.ArmFiles] = {}
    for arm, cands in firsts.items():
        cands.sort(key=lambda c: c[:3], reverse=True)
        _mk, _n, _t, p, st = cands[0]
        notes = tuple(f"also {c[3].name} ({c[1]} rows; not used)" for c in cands[1:])
        rs = sorted(((RC._n_rows(rp), rp) for rp, rst in retries.get(arm, []) if RC._core(rst) == RC._core(st)),
                    key=lambda x: x[0], reverse=True)
        out[arm] = RC.ArmFiles(first=p, first_settings=st, retry=rs[0][1] if rs else None, notes=notes)
    return out


def deveval_scores(first: Path, retry: Path | None, order: list[str]) -> tuple[dict[str, float], int]:
    """pass (0/1) over the longest SCORED prefix of ``order`` (kvt.gen_deveval.arm_scores; binary search on the
    prefix length) and the number of generated-but-unscored items in ``order``."""
    from kvt import gen_deveval as D
    from kvt import reason as R

    def get(k: int) -> dict | None:
        try:
            return D.arm_scores(first, retry, ids=order[:k])
        except KeyError:
            return None

    lo, hi = 0, len(order)
    if get(hi) is None:
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if get(mid) is not None else (lo, mid - 1)
        hi = lo
    rows = get(hi) or {}
    gen = R.read_results(first)
    unscored = sum(1 for i in order if i in gen) - len(rows)
    return {i: float(r["pass"]) for i, r in rows.items()}, max(0, unscored)


def reason_data(bench: Bench, arms: list[MapArm], root: Path = REASON_ROOT, notes: list[str] | None = None
                ) -> GS.BenchData:
    from kvt import reason as R

    rb = RC.load_bench(bench.name)
    items = rb.load()
    items = items[:min(RC.FULL_N.get(bench.name, len(items)), len(items))]
    by_id = {it.id: it for it in items}
    order = [it.id for it in items]
    bd = GS.BenchData(bench.name, bench.regime, order, {it.id: RC.item_cluster(bench.name, it) for it in items},
                      min(bench.n, len(order)))
    files = reason_files(bench.name, FIRST_MAX_NEW[bench.regime], root=root)
    for key, label in [("A", "A"), ("B", "B")] + [(a.key, a.reason_arm) for a in arms]:
        f = files.get(label)
        if f is None:
            continue
        if notes is not None and f.notes:
            notes.append(f"{bench.name} {key}: " + "; ".join(f.notes))
        first = {i: r for i, r in R.read_results(f.first, rb, by_id).items() if i in by_id}
        retry = R.read_results(f.retry, rb, by_id) if f.retry else {}
        rows = R.merge_retry(first, retry)
        if bench.regime == "gen":  # score = DevEval pass (scored prefix only); outcomes = what was generated
            s, unscored = deveval_scores(f.first, f.retry, order[:bd.N])
            if unscored and notes is not None:
                notes.append(f"{bench.name} {key}: {unscored} generated items not scored yet (kvt.gen_deveval score)")
            bd.scores[key] = s
        else:
            bd.scores[key] = {i: float(r["correct"]) for i, r in rows.items()}
        bd.outcomes[key] = {i: r["outcome"] for i, r in rows.items()}
        bd.retry_pending[key] = {i for i, r in rows.items() if r["first_outcome"] == "out_of_budget" and not r["retried"]}
    return bd


def load_all(arms: list[MapArm], *, cache_root: Path = CACHE_ROOT, reason_root: Path = REASON_ROOT,
             benches: tuple[Bench, ...] = BENCHES, notes: list[str] | None = None) -> dict[str, GS.BenchData]:
    out = {}
    for b in benches:
        try:
            out[b.name] = (off_data(b, arms, cache_root, notes) if b.regime == "off"
                           else reason_data(b, arms, reason_root, notes))
        except Exception as e:  # noqa: BLE001  (a missing dataset / unregistered bench -> pending, reported)
            out[b.name] = GS.BenchData(b.name, b.regime, [], {}, 0, status=f"pending ({type(e).__name__}: {e})")
        print(f"[allscreen] {b.name}: {out[b.name].status}; cover "
              + ", ".join(f"{k}={out[b.name].cover(k)}" for k in ["A", "B"] + [a.key for a in arms]),
              file=sys.stderr, flush=True)
    return out


def pending_retry(bd: GS.BenchData, key: str) -> int:
    return len(bd.retry_pending.get(key, set()) & set(bd.order[:bd.N]))


def generated_missing(bd: GS.BenchData, key: str) -> int:
    """kvt.reason cells: screen items without a (merged) generation, plus out-of-budget items whose retry is missing."""
    return bd.N - RC._prefix_cover(bd.order[:bd.N], bd.outcomes.get(key) or {}) + pending_retry(bd, key)


# ================================================================================================== report
def _cell_acc(bd: GS.BenchData, key: str, n_boot: int) -> str:
    st, n = bd.acc(key, n_boot)
    if st is None:
        return "pending" + (f" ({n}/{bd.N})" if n else "")
    tags = ([f"n={n}/{bd.N}"] if n < bd.N else []) + (["retry pending"] if pending_retry(bd, key) else [])
    return st.fmt(signed=False) + (f" ({'; '.join(tags)})" if tags else "")


def _cell_delta(bd: GS.BenchData, key: str, n_boot: int) -> str:
    if bd.cover(key) < GS.MIN_N or bd.cover("A") < GS.MIN_N:
        return "pending"
    d, n = bd.delta(key, "A", n_boot)
    return GS.fmt(d, n, bd.N, G=bd.n_clusters(n))


def render(bds: dict[str, GS.BenchData], arms: list[MapArm], *, n_boot: int, notes: list[str],
           benches: tuple[Bench, ...] = BENCHES) -> str:
    cols = [("A", "1.7B"), ("B", "8B")] + [(a.key, a.key) for a in arms]
    keys = [c[0] for c in cols]
    arm_txt = "; ".join(f"`{a.key}` = {a.label} (kvt.reason `{a.reason_arm}` from {a.file_root}; thinking off "
                        + (f"`--run-config {a.rc_json}` = `{a.rc_name()}`, store {LOCAL_STORE}" if a.rc_json
                           else f"`--mapper-file {a.file}`") + ")" for a in arms)
    out = ["# All-eval screen: generic 1.7B→8B maps", "",
           "Screen = the first N items of each eval's canonical order (short QA 50; long QA letters 200 capped at the "
           "eval size; thinking on: QuALITY 200, LongHealth 100, ContractNLI / BAMBOO / LongBench v2 50, first pass "
           "4,096 + out-of-budget retry 8,192, seed 0; DevEval 500 pass@1, first pass 1,024 + retry 4,096). "
           f"Arms: {arm_txt}. Results: {CACHE_ROOT} (thinking off), {REASON_ROOT} (kvt.reason). 95% CIs: "
           f"{n_boot:,} cluster-bootstrap resamples of whole documents / patients / papers / repositories (short QA: "
           "items), seed 0; * = CI excludes 0.", ""]
    # ---- per-benchmark accuracy
    out += ["## Accuracy per benchmark [95% CI]", "",
            "| benchmark | N (clusters) | " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for g, gname in SUPER:
        rows = [b for b in benches if b.group == g]
        if not rows:
            continue
        out.append(f"| **{gname}** |" + " |" * (len(cols) + 1))
        for b in rows:
            bd = bds[b.name]
            if bd.status != "ok":
                out.append(f"| {b.name} | — | " + " | ".join("pending" for _ in cols) + " |")
                continue
            G = bd.n_clusters(bd.N)
            few = ": too few" if G < GS.FEW_CLUSTERS else ""
            out.append(f"| {b.name} | {bd.N} ({G} {RC.cluster_noun(b.name)}{few}) | "
                       + " | ".join(_cell_acc(bd, k, n_boot) for k in keys) + " |")
    # ---- paired deltas vs 1.7B
    dcols = [c for c in cols if c[0] != "A"]
    out += ["", "## Paired Δ vs 1.7B [95% CI] (common prefix; (n=k) when shorter than the screen)", "",
            "| benchmark | " + " | ".join(c[1] for c in dcols) + " |", "|" + "---|" * (len(dcols) + 1)]
    for g, gname in SUPER:
        rows = [b for b in benches if b.group == g]
        if not rows:
            continue
        out.append(f"| **{gname}** |" + " |" * len(dcols))
        for b in rows:
            bd = bds[b.name]
            out.append(f"| {b.name} | " + " | ".join(("pending" if bd.status != "ok" else _cell_delta(bd, k, n_boot))
                                                     for k, _ in dcols) + " |")
    # ---- macro per supergroup
    out += ["", "## Macro per supergroup (complete benchmarks only; stratified bootstrap; gap closed = Σ(arm − 1.7B) / "
            "Σ(8B − 1.7B) of the per-benchmark means)", "",
            "| supergroup | arm | benchmarks | macro acc | macro Δ vs 1.7B [95% CI] | gap closed [95% CI] | "
            "W / T / L vs 1.7B |", "|---|---|---|---|---|---|---|"]
    for g, gname in SUPER:
        if g == "info":
            continue
        group = [(j, bds[b.name]) for j, b in enumerate([b for b in benches if b.group == g])]
        tot = len(group)
        for k, lab in dcols:
            done = [(j, bd) for j, bd in group if bd.status == "ok" and all(bd.complete(x) for x in (k, "A", "B"))]
            if not done:
                out.append(f"| {gname.split(' (')[0]} | {lab} | 0/{tot} | pending | | | |")
                continue
            acc = np.mean([bd.vec(k, bd.N).mean() for _j, bd in done])
            dA = GS.macro(done, [(1.0, k), (-1.0, "A")], n_boot=n_boot)
            if k == "B":
                gtxt = "1 (reference)"
            else:
                gap = GS.macro(done, [(1.0, k), (-1.0, "A")], [(1.0, "B"), (-1.0, "A")], n_boot=n_boot)
                bma = GS.macro(done, [(1.0, "B"), (-1.0, "A")], n_boot=n_boot)
                gtxt = gap.fmt(signed=False) + ("" if bma.sig else " (8B − 1.7B n.s.)")
            w = t = lo = 0
            for _j, bd in done:
                d, _n = bd.delta(k, "A", n_boot)
                if d is not None and d.sig:
                    w, lo = w + (d.est > 0), lo + (d.est < 0)
                else:
                    t += 1
            out.append(f"| {gname.split(' (')[0]} | {lab} | {len(done)}/{tot} | {acc:.3f} | {dA.fmt()} | {gtxt} | "
                       f"{w} / {t} / {lo} |")
    if notes:
        out += ["", "Notes: " + "; ".join(notes)]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/allscreen_table.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default=None, help="the extra canonical map (/root/r4/maps/<NAME>.safetensors + "
                                                  "/root/r4/<NAME>.json); G4 or omitted = only the fixed arms")
    ap.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    ap.add_argument("--reason-root", type=Path, default=REASON_ROOT)
    ap.add_argument("--n-boot", type=int, default=RC.N_BOOT)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    arms = map_arms(a.name)
    notes: list[str] = []
    bds = load_all(arms, cache_root=a.cache_root, reason_root=a.reason_root, notes=notes)
    text = render(bds, arms, n_boot=a.n_boot, notes=notes)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
        print(f"[allscreen] wrote {a.out}", file=sys.stderr)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
