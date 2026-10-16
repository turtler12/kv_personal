#!/usr/bin/env python3
"""Screen NEW generic KV-cache maps on every eval of the 1013 sweep (1.7B->8B) at reduced item counts, against the
natives, the old (1013) generic KVLingo map and the task-specific KVLingo map of each benchmark.

Screen size (defaults; ``--off-n/--off-long-n/--on-n/--gen-n`` override): 50 items for the short thinking-off evals,
thinking on and generation; 500 (the 1013 size; capped at the eval's size) for the LONG thinking-off evals, whose rows
are listed document by document (50 rows = 3-5 documents; the eval is cheap, one context prefill per document). Queue
ids: off_<bench>_<short> (short off), off<N>_<bench>_<short> (long off, e.g. off500_), on_ / gen_. Every eval is the FIRST
N items of the benchmark's canonical order, so a screen is a prefix of the 1013 runs and every comparison is paired on
identical questions (arms that have MORE items, e.g. the natives' full sets, are cut to the common prefix):

* thinking off: hellaswag, piqa, arc_challenge (option text), quality_d50q10, contractnli_d50q10,
  bamboo_paperqa_16k, longhealth_test, longbench2_28k (letters, ctx split) -- ``kvt evaluate-benchmark --examples N``;
* thinking on: zebralogic, the five long-QA *_think evals -- ``kvt.reason --examples N`` first pass at 4,096
  new tokens + the out-of-budget retry at 8,192 (merged, ``kvt.reason.merge_retry``);
* generation (thinking off): deveval, qmsum -- scored after generation; read through a PLUGGABLE loader
  (``GEN_LOADERS`` / ``--gen-loader bench=module:function``) and skipped as "pending" while absent.

Why a prefix is paired with the 1013 runs (checked in code): ``kvt.benchmarks.spec.load_benchmark_rows(spec, examples=N)``
returns ``sorted(candidates, key=selection_key)[:N]`` for plain specs, and ``rows[:N]`` of the fixed document-ordered list
for grouped specs (``_whole_documents`` / ``_sampled_documents``, which select with count = all eligible rows first);
``kvt.reason.run`` scores ``items[:examples]`` of ``bench.load()``. ``verify-prefix`` re-checks this on the data.

Stores: natives / old generic / task maps from the 1013 shared store (``--shared``), new cfgs from the experiment store
(``--new-store``). A native is read from whichever store covers more of the screen prefix (ties -> shared).

    # queue lines (coordinator format id|deps|cmd, helpers of /root/dcq/ov/env_ov.sh)
    python tools/generic_screen.py jobs --cfg kvlingo_pre1k_sup1k --cfg kvlingo_pre8k_sup1k [--with-fit] \\
        [--skip-queued /root/dcq/ov/jobs.txt] [--skip-done] [--gen] [--helpers]
    # report (ON the pod: reads both stores)
    python tools/generic_screen.py report --cfg kvlingo_pre1k_sup1k --cfg kvlingo_pre8k_sup1k \\
        --contrast kvlingo_pre8k_sup1k:kvlingo_pre1k_sup1k --out /workspace/lambda_OT/kvt_dc_h200/generic_screen.md
    # check that --examples N is a prefix of the 1013 order on the data (CPU, datasets offline)
    python tools/generic_screen.py verify-prefix

Statistics: paired differences on the longest common prefix of the two arms (capped at the screen N); 95% CIs from
``reason_ci.ClusterBoot`` (whole documents / patients / papers / puzzles / repositories / meetings; short QA: items;
10,000 resamples, seed 0). An arm covering fewer than N items is "partial" (its own n is shown; left out of the summary
statistics). Supergroup summaries (complete arms only): macro mean over the supergroup's benchmarks, gap closed
sum_b(map - A) / sum_b(B - A) of the per-benchmark means, and wins / ties / losses vs A (a win or loss only when the 95%
CI excludes 0); their CIs resample clusters WITHIN each benchmark (stratified; benchmark j of the supergroup uses seed j).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import reason_ci as RC  # noqa: E402

PAIR = "1.7B-8B"
SHARED = Path("/workspace/lambda_OT/kvt")
NEW_STORE = Path("/workspace/lambda_OT/kvt_dc_h200")
CFG_DIR = Path("/workspace/lambda_OT/kvt_distillctx/configs")
CFGS_1013 = SHARED / "q1013/analysis/cfgs.json"
OLD_GENERIC = "rc-a11b3dc31fd7"  # 1013 generic KVLingo (ridge rc-9e9550b4a812, HeteroFold rc-aba17df13c7f)
TASK_KVLINGO = {  # 1013 task KVLingo maps (fallback when the cfgs file is absent); thinking-on evals only
    "zebralogic": "rc-d20f4e599ee7", "quality": "rc-15cdc8b30cb2", "contractnli": "rc-6c99947b58e6",
    "longhealth": "rc-6a531035888f", "bamboo": "rc-743302a6dd78", "longbench2": "rc-2b7995768d0c"}

OFF_SHORT = ("hellaswag", "piqa", "arc_challenge")
OFF_LONG = ("quality_d50q10", "contractnli_d50q10", "bamboo_paperqa_16k", "longhealth_test", "longbench2_28k")
ON_BENCHES = ("zebralogic", "quality_d50q10_think", "contractnli_d50q10_think", "bamboo_paperqa_16k_think",
              "longhealth_test_think", "longbench2_28k_think")
GEN_BENCHES = ("deveval", "qmsum")
GEN_BUDGET = {"deveval": (1024, 4096), "qmsum": (512, 1024)}  # (first pass, out-of-budget retry): 1014 brief §1
SUPER = (  # the plot's supergroups (tools/plot_1013_p1.py) + the 1014 generation group
    ("short context · reasoning off", "off", OFF_SHORT),
    ("short context · reasoning on", "on", ("zebralogic",)),
    ("long context · reasoning off", "off", OFF_LONG),
    ("long context · reasoning on", "on", ON_BENCHES[1:]),
    ("generation · reasoning off", "gen", GEN_BENCHES),
)
SCREEN_N = {"off": 50, "offlong": 500, "on": 50, "gen": 50}  # 2026-10-15 spec: long thinking-off = the 1013 size
OFF_POOL = 500  # the 1013 thinking-off runs: --examples 500 (the canonical order these screens are a prefix of)
MIN_N = 10  # fewer paired items -> no statistic ("pending")
FEW_CLUSTERS = 10  # fewer bootstrap clusters (documents) behind a number -> flagged "too few documents"
FIRST_MAX_NEW = 4096


def short_name(cfg: str) -> str:
    """Job-id / column name of a cfg: the coordinator's scheme drops the 'kvlingo_' prefix."""
    return cfg[len("kvlingo_"):] if cfg.startswith("kvlingo_") else cfg


# ================================================================================================== queue lines
HELPERS = r"""# thinking off (1013 commands, first N items): already in /root/dcq/ov/env_ov.sh
offj() { local fmt="letters --transfer-split ctx"; case $1 in hellaswag|piqa|arc_challenge) fmt="text";; esac
  step flock /root/dcq/off_$1.lock $PY -m kvt evaluate-benchmark --prefill 1.7B --decode 8B --run-config $C/$2.json --benchmarks $1 --option-format $fmt --examples $3 --gpus all; }
# thinking on, first pass 4096 + out-of-budget retry 8192 (already in env_ov.sh as evj)
evj() { step $PY -m kvt.reason --bench $1 --prefill 1.7B --decode 8B --cfg $(rc $2) --examples $3 --batch auto --seed 0 --retry-oob-from 4096 --max-new 8192; }
# generation (thinking off; 1014 brief §1 budgets): SUGGESTED, add to env_ov.sh once deveval / qmsum are registered
genj() { local f=1024 m=4096; case $1 in qmsum) f=512; m=1024;; esac
  step $PY -m kvt.reason --bench $1 --prefill 1.7B --decode 8B --cfg $(rc $2) --examples $3 --batch auto --seed 0 --retry-oob-from $f --max-new $m; }
# scorej <bench> <cfg>: PLACEHOLDER -- the 1014 scorer (DevEval tests / QMSum judge) writes <result>.scores.jsonl"""


def job_lines(cfgs: list[str], *, off_n: int = SCREEN_N["off"], off_long_n: int = SCREEN_N["offlong"],
              on_n: int = SCREEN_N["on"],
              gen_n: int = SCREEN_N["gen"], regimes: tuple[str, ...] = ("off", "on", "gen"), with_fit: bool = False,
              after: str = "", gen_live: bool = False) -> list[str]:
    """Queue lines ``id|deps|cmd`` (ids off_<bench>_<short> (short off), off<N>_<bench>_<short> (long off, N =
    ``off_long_n``), on_<bench>_<short>, gen_<bench>_<short>; short = cfg without 'kvlingo_'; the coordinator's scheme). Generation lines are commented out ("#PENDING ") unless
    ``gen_live`` (their scorer and the genj helper are placeholders)."""
    out = []
    for cfg in cfgs:
        s = short_name(cfg)
        deps = [d for d in after.split(",") if d]
        if with_fit:
            out.append(f"fit_{s}|{','.join(deps)}|fitj {cfg}")
            deps = [f"fit_{s}"]
        dep = ",".join(deps)
        if "off" in regimes:
            out += [f"off_{b}_{s}|{dep}|offj {b} {cfg} {off_n}" for b in OFF_SHORT]
            out += [f"off{off_long_n}_{b}_{s}|{dep}|offj {b} {cfg} {off_long_n}" for b in OFF_LONG]
        if "on" in regimes:
            out += [f"on_{b}_{s}|{dep}|evj {b} {cfg} {on_n}" for b in ON_BENCHES]
        if "gen" in regimes:
            pre = "" if gen_live else "#PENDING "
            for b in GEN_BENCHES:
                out.append(f"{pre}gen_{b}_{s}|{dep}|genj {b} {cfg} {gen_n}")
                out.append(f"{pre}score_{b}_{s}|gen_{b}_{s}|scorej {b} {cfg}")
    return out


def queued_ids(path: Path) -> set[str]:
    ids = set()
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            ids.add(line.split("|", 1)[0].strip())
    return ids


# ================================================================================================== arms / stores
@dataclass(frozen=True)
class Arm:
    key: str  # table key: "A", "B", "old", "task", or the cfg name
    label: str
    kind: str  # native | old | task | new
    cfg: str | None = None  # rc-<hash> of a map
    store: Path | None = None  # None (natives) = whichever store covers more of the prefix

    @property
    def reason_arm(self) -> str:
        return self.key if self.kind == "native" else f"A->B@{self.cfg}"


def cfg_rc(name: str, cfg_dir: Path = CFG_DIR) -> str:
    """'kvlingo_pre1k_sup1k' -> rc-<run_hash> of <cfg_dir>/<name>.json; rc-<hash> passes through."""
    if name.startswith("rc-"):
        return name
    from kvt.runconfig import RunConfig

    return "rc-" + RunConfig.from_dict(json.loads((cfg_dir / f"{name}.json").read_text())).run_hash()


def task_maps(cfgs_file: Path | None) -> dict[str, str]:
    """task short name -> 1013 task KVLingo rc (cfgs.json of the plot; fallback: the hashes above)."""
    if cfgs_file and cfgs_file.exists():
        block = json.loads(cfgs_file.read_text()).get(PAIR, {}).get("kvlingo", {})
        got = {k.split(":", 1)[1]: v for k, v in block.items() if k.startswith("task:") and v}
        if got:
            return got
    return dict(TASK_KVLINGO)


def task_of(bench: str, regime: str, tmaps: dict[str, str]) -> str | None:
    """Task maps are evaluated with thinking on (1013 §3.2) and, for the 1014 benchmarks, on their gen eval."""
    if regime == "off":
        return None
    return tmaps.get(RC.short_bench(bench))


@contextmanager
def reason_root(store: Path):
    old = os.environ.get("KVT_REASON_ROOT")
    os.environ["KVT_REASON_ROOT"] = str(store / "reason")
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("KVT_REASON_ROOT", None)
        else:
            os.environ["KVT_REASON_ROOT"] = old


# ================================================================================================== bench data (pure)
@dataclass
class BenchData:
    """One benchmark's per-item scores. ``order`` = the canonical item order (the screen = order[:N]); ``scores[key]``
    = {item id: score in [0, 1]} of an arm (any items; only its prefix cover counts)."""
    bench: str
    regime: str
    order: list[str]
    clusters: dict[str, str]
    N: int
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    outcomes: dict[str, dict[str, str]] = field(default_factory=dict)  # thinking on: outcome after the retry
    retry_pending: dict[str, set] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    status: str = "ok"
    _boots: dict = field(default_factory=dict, repr=False)

    def cover(self, key: str) -> int:
        """Prefix cover of an arm within the screen: number of leading items of order[:N] it has."""
        have = self.scores.get(key) or {}
        return RC._prefix_cover(self.order[:self.N], have)

    def complete(self, key: str) -> bool:
        return self.N > 0 and self.cover(key) >= self.N

    def boot(self, n: int, seed: int = RC.BOOT_SEED, n_boot: int = RC.N_BOOT) -> RC.ClusterBoot:
        k = (n, seed, n_boot)
        if k not in self._boots:
            self._boots[k] = RC.ClusterBoot([self.clusters[i] for i in self.order[:n]], n_boot=n_boot, seed=seed)
        return self._boots[k]

    def n_clusters(self, n: int) -> int:
        """Bootstrap clusters (documents) among the first n items."""
        return len({self.clusters[i] for i in self.order[:n]})

    def vec(self, key: str, n: int) -> np.ndarray:
        return np.array([float(self.scores[key][i]) for i in self.order[:n]])

    def paired_n(self, *keys: str) -> int:
        """Longest common prefix of the arms (capped at the screen N)."""
        return min([self.N] + [self.cover(k) for k in keys])

    def acc(self, key: str, n_boot: int = RC.N_BOOT) -> tuple[RC.Stat | None, int]:
        n = self.cover(key)
        if n < MIN_N:
            return None, n
        return self.boot(n, n_boot=n_boot).mean(self.vec(key, n)), n

    def delta(self, x: str, y: str, n_boot: int = RC.N_BOOT) -> tuple[RC.Stat | None, int]:
        """x - y, paired on their common prefix."""
        n = self.paired_n(x, y)
        if n < MIN_N:
            return None, n
        return self.boot(n, n_boot=n_boot).mean(self.vec(x, n) - self.vec(y, n)), n


def macro(bds: list[tuple[int, BenchData]], terms: list[tuple[float, str]], den: list[tuple[float, str]] | None = None,
          n_boot: int = RC.N_BOOT) -> RC.Stat:
    """Stratified statistic over benchmarks (each on its full screen N, resampled within itself; benchmark at
    supergroup position j uses seed j): mean_b sum_t c_t * mean_b(arm_t), or the ratio of the two sums over b when
    ``den`` is given (gap closed). Resamples with a zero denominator are dropped."""
    if not bds:
        return RC.NAN_STAT
    num_pt, den_pt = 0.0, 0.0
    num_bt, den_bt = np.zeros(n_boot), np.zeros(n_boot)
    for j, bd in bds:
        b = bd.boot(bd.N, seed=RC.BOOT_SEED + j, n_boot=n_boot)
        for coef, k in terms:
            v = bd.vec(k, bd.N)
            num_pt += coef * v.mean()
            num_bt += coef * (b.W @ b._sums(v)) / b.wcnt
        for coef, k in (den or []):
            v = bd.vec(k, bd.N)
            den_pt += coef * v.mean()
            den_bt += coef * (b.W @ b._sums(v)) / b.wcnt
    if den is None:
        return b._stat(num_pt / len(bds), num_bt / len(bds))
    with np.errstate(divide="ignore", invalid="ignore"):
        return b._stat(num_pt / den_pt if den_pt != 0 else float("nan"), num_bt / den_bt)


# ================================================================================================== loaders (pod)
_JSON: dict[Path, Any] = {}


def _cache_json(path: Path) -> dict:
    if path not in _JSON:
        try:
            _JSON[path] = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, json.JSONDecodeError):
            _JSON[path] = {}
    return _JSON[path]


def _rowvals(path: Path, want: dict) -> dict[str, float]:
    """exact_id -> correct (0/1) of the cache rows matching ``want`` (kvt.analysis._rowvals, memoised file read)."""
    out = {}
    for r in _cache_json(path).values():
        if all(r["components"].get(k) == v for k, v in want.items()) and r["value"].get("correct") is not None:
            out[r["components"]["exact_id"]] = float(r["value"]["correct"])
    return out


def _load_rc(cfg: str, stores: list[Path], cfg_dir: Path) -> Any:
    from kvt.runconfig import RunConfig

    for s in stores:
        p = s / "runconfigs" / f"{cfg}.json"
        if p.exists():
            return RunConfig.from_dict(json.loads(p.read_text()))
    for p in sorted(cfg_dir.glob("*.json")) if cfg_dir.exists() else []:
        try:
            rc = RunConfig.from_dict(json.loads(p.read_text()))
        except Exception:  # noqa: BLE001
            continue
        if f"rc-{rc.run_hash()}" == cfg:
            return rc
    raise KeyError(f"{cfg}: run config not found in {[str(s) for s in stores]} / {cfg_dir}")


def off_rows(store: Path, arm: Arm, bench: str, cfg_dir: Path) -> dict[str, float]:
    """Thinking-off cache rows of one arm in one store (explicit paths; no env / module-root switching): natives by
    model id, maps by the store's CURRENTLY selected mapper digest + arm label (kvt.analysis.qa_rows semantics)."""
    from kvt import store as S
    from kvt.analysis import arm_label
    from kvt.registry import resolve

    a, b = RC.split_pair(PAIR)
    split = bench not in OFF_SHORT
    key = f"{bench}_abcd" if split else bench
    want = {"benchmark": key, "dtype": "bfloat16"}
    if split:
        want["prefill"] = "amortized-ctx-v1"
    if arm.kind == "native":
        model = a if arm.key == "A" else b
        want.update(arm="native", model_id=resolve(model).model_id)
        return _rowvals(store / "cache" / "native" / model.replace("/", "_") / f"{key}.json", want)
    rc = _load_rc(arm.cfg, [store, SHARED, NEW_STORE], cfg_dir)
    spec = rc.calibration_spec()
    sel = S.selection_path(a, b, lam=0.01, stride=spec.capture_stride, standardize=False, calib_key=spec.key(),
                           method=rc.method).relative_to(S.MAPPER_ROOT)
    selp = store / "mappers" / sel
    digest = json.loads(selp.read_text()).get("selected_digest") if selp.exists() else None
    if digest is None:
        return {}
    want.update(arm=arm_label("A->B(ctx)" if split else "A->B", arm.cfg), mapper_digest=digest)
    return _rowvals(store / "cache" / "transfer" / f"{S._pair(a, b)}" / f"{key}.json", want)


_ORDER: dict[str, tuple[list[str], dict[str, str]]] = {}


def off_order(bench: str) -> tuple[list[str], dict[str, str]]:
    """Canonical order of a thinking-off eval exactly as the 1013 runs selected it (load_benchmark_rows, examples=500,
    letters spec for long QA) and the bootstrap clusters (long QA: hash of the document = kvt.analysis.doc_clusters;
    short QA: the item)."""
    if bench not in _ORDER:
        from kvt.benchmarks import get_specs, load_benchmark_rows
        from kvt.benchmarks.spec import with_letter_options

        spec = get_specs([bench])[0]
        if bench not in OFF_SHORT:
            spec = with_letter_options(spec)
        rows = load_benchmark_rows(spec, examples=OFF_POOL)
        ids = [r.exact_id for r in rows]
        if bench in OFF_SHORT:
            cl = {i: i for i in ids}
        else:
            cl = {r.exact_id: hashlib.sha1((r.context or r.prompt).encode()).hexdigest()[:12] for r in rows}
        _ORDER[bench] = (ids, cl)
    return _ORDER[bench]


_FOUND: dict[tuple, dict] = {}


def think_rows(store: Path, arm: Arm, bench: str, items: dict, first_max_new: int = FIRST_MAX_NEW) -> dict | None:
    """Merged (first pass + out-of-budget retry) kvt.reason rows of one arm in one store, None when absent."""
    from kvt import reason as R

    k = (str(store), bench, first_max_new)
    if k not in _FOUND:
        with reason_root(store):
            _FOUND[k] = RC.discover(bench, PAIR, first_max_new=first_max_new, seed=0)
    f = _FOUND[k].get(arm.reason_arm)
    if f is None:
        return None
    rb = RC.load_bench(bench)
    first = {i: r for i, r in R.read_results(f.first, rb, items).items() if i in items}
    retry = R.read_results(f.retry, rb, items) if f.retry else {}
    return R.merge_retry(first, retry)


# ---------------------------------------------------------------------------------------------------- generation
def _scores_file(result: Path) -> Path | None:
    for p in (result.with_suffix(".scores.jsonl"), result.parent / (result.name + ".scores.jsonl")):
        if p.exists():
            return p
    return None


def _read_scores(p: Path | None) -> dict[str, float]:
    out = {}
    if p is None:
        return out
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        i = r.get("id", r.get("item_id"))
        v = next((r[k] for k in ("score", "recall", "pass", "pass@1", "correct") if r.get(k) is not None), None)
        if i is not None and v is not None and not r.get("missing"):
            out[str(i)] = float(v)
    return out


def default_gen_loader(bench: str, arms: list[Arm], ctx: dict) -> dict[str, dict[str, float]]:
    """PROVISIONAL default (the 1014 scorer is being written concurrently): per arm, the kvt.reason result files
    (first pass at the bench's first budget + its retry), each with a ``.scores.jsonl`` next to it (rows ``id`` +
    ``score`` / ``recall`` / ``pass``; ``missing`` rows skipped); retried items take the retry's score."""
    first_new = GEN_BUDGET[bench][0]
    out: dict[str, dict[str, float]] = {}
    for arm in arms:
        for store in ([arm.store] if arm.store else [ctx["shared"], ctx["new_store"]]):
            k = (str(store), bench, first_new)
            if k not in _FOUND:
                with reason_root(store):
                    _FOUND[k] = RC.discover(bench, PAIR, first_max_new=first_new, seed=0)
            f = _FOUND[k].get(arm.reason_arm)
            if f is None:
                continue
            s = _read_scores(_scores_file(f.first))
            if f.retry:
                s.update(_read_scores(_scores_file(f.retry)))
            if len(s) > len(out.get(arm.key, {})):
                out[arm.key] = s
    return out


def _module_arm_scores(fn: Callable, first: Path, retry: Path | None, order: list[str]) -> dict[str, float]:
    """``kvt.gen_<bench>.arm_scores(first, retry, ids)`` (raises when an item is unscored) -> {id: score} over the
    longest scored prefix of ``order`` (binary search on the prefix length). Score = ``score`` / ``recall`` / ``pass``."""
    def get(k: int) -> dict | None:
        try:
            return fn(first, retry, ids=order[:k])
        except KeyError:
            return None

    lo, hi = 0, len(order)
    if get(hi) is None:
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if get(mid) is not None else (lo, mid - 1)
        hi = lo
    rows = get(hi) or {}
    val = lambda r: next(float(r[k]) for k in ("score", "recall", "pass") if r.get(k) is not None)  # noqa: E731
    return {i: val(r) for i, r in rows.items()}


def module_gen_loader(bench: str, arms: list[Arm], ctx: dict) -> dict[str, dict[str, float]]:
    """The bench's own analyzer API when it exists (``kvt.gen_deveval.arm_scores``: first pass + retry merged, each
    item's score looked up by id + text sha + arm), else :func:`default_gen_loader`."""
    try:
        fn = getattr(importlib.import_module(f"kvt.gen_{bench}"), "arm_scores")
    except (ImportError, AttributeError):
        return default_gen_loader(bench, arms, ctx)
    first_new = GEN_BUDGET[bench][0]
    order = [it.id for it in RC.load_bench(bench).load()][:ctx.get("gen_n", SCREEN_N["gen"])]
    out: dict[str, dict[str, float]] = {}
    for arm in arms:
        for store in ([arm.store] if arm.store else [ctx["shared"], ctx["new_store"]]):
            k = (str(store), bench, first_new)
            if k not in _FOUND:
                with reason_root(store):
                    _FOUND[k] = RC.discover(bench, PAIR, first_max_new=first_new, seed=0)
            f = _FOUND[k].get(arm.reason_arm)
            if f is None:
                continue
            s = _module_arm_scores(fn, f.first, f.retry, order)
            if len(s) > len(out.get(arm.key, {})):
                out[arm.key] = s
    return out


# bench -> loader(bench, arms, ctx) -> {arm key: {item id: score in [0, 1]}}; override: --gen-loader bench=mod:func
GEN_LOADERS: dict[str, Callable[[str, list[Arm], dict], dict[str, dict[str, float]]]] = {
    b: module_gen_loader for b in GEN_BENCHES}


def collect_bench(bench: str, regime: str, arms: list[Arm], ctx: dict, n: int) -> BenchData:
    """Load every arm of one benchmark (natives from the store covering more of the prefix; ties -> shared)."""
    if regime == "off":
        try:
            order, cl = off_order(bench)
        except Exception as e:  # noqa: BLE001
            return BenchData(bench, regime, [], {}, 0, status=f"pending (item order unavailable: {type(e).__name__}: {e})")
        bd = BenchData(bench, regime, order, cl, min(n, len(order)))
        for arm in arms:
            stores = [arm.store] if arm.store else [ctx["shared"], ctx["new_store"]]
            best = None
            for s in stores:
                try:
                    r = off_rows(s, arm, bench, ctx["cfg_dir"])
                except Exception as e:  # noqa: BLE001
                    bd.notes.append(f"{arm.label} ({s.name}): {type(e).__name__}: {e}")
                    continue
                if r and (best is None or RC._prefix_cover(order[:bd.N], r) > RC._prefix_cover(order[:bd.N], best[1])):
                    best = (s, r)
            if best:
                bd.scores[arm.key] = best[1]
                if arm.kind == "native":
                    bd.notes.append(f"{arm.key} from {best[0]}")
        return bd
    try:
        rb = RC.load_bench(bench)
    except KeyError as e:
        return BenchData(bench, regime, [], {}, 0, status=f"pending (benchmark not registered: {e.args[0]})")
    items = rb.load()
    full = min(RC.FULL_N.get(bench, len(items)), len(items))
    items = items[:full]
    by_id = {it.id: it for it in items}
    order = [it.id for it in items]
    bd = BenchData(bench, regime, order, {it.id: RC.item_cluster(bench, it) for it in items}, min(n, len(order)))
    if regime == "gen":
        loader = ctx["gen_loaders"].get(bench)
        if loader is None:
            bd.status = "pending (no generation loader)"
            return bd
        try:
            got = loader(bench, arms, ctx)
        except Exception as e:  # noqa: BLE001
            bd.status = f"pending (generation loader failed: {type(e).__name__}: {e})"
            return bd
        bd.scores = {k: {i: float(v) for i, v in d.items()} for k, d in (got or {}).items()}
        return bd
    for arm in arms:
        stores = [arm.store] if arm.store else [ctx["shared"], ctx["new_store"]]
        best = None
        for s in stores:
            rows = think_rows(s, arm, bench, by_id)
            if rows and (best is None or RC._prefix_cover(order[:bd.N], rows) > RC._prefix_cover(order[:bd.N], best[1])):
                best = (s, rows)
        if best:
            rows = best[1]
            bd.scores[arm.key] = {i: float(r["correct"]) for i, r in rows.items()}
            bd.outcomes[arm.key] = {i: r["outcome"] for i, r in rows.items()}
            bd.retry_pending[arm.key] = {i for i, r in rows.items() if r["first_outcome"] == "out_of_budget"
                                         and not r["retried"]}
            if arm.kind == "native":
                bd.notes.append(f"{arm.key} from {best[0]}")
    return bd


# ================================================================================================== report
def fmt(st: RC.Stat | None, n: int, N: int, signed: bool = True, G: int | None = None) -> str:
    """A statistic; '(n=k)' when on fewer items than the screen; '(G documents: too few documents)' when G < 10."""
    if st is None:
        return "pending" + (f" ({n}/{N})" if n else "")
    s = st.fmt(signed=signed)
    tags = ([f"n={n}"] if n < N else []) + ([f"{G} clusters: too few documents"] if G is not None
                                             and G < FEW_CLUSTERS else [])
    return s + (f" ({'; '.join(tags)})" if tags else "")


def bench_arms(bench: str, regime: str, new: list[Arm], tmaps: dict[str, str]) -> list[Arm]:
    a, b = RC.split_pair(PAIR)
    arms = [Arm("A", f"{a} (A)", "native"), Arm("B", f"{b} (B)", "native"),
            Arm("old", "old generic KVLingo (1013)", "old", OLD_GENERIC, SHARED)]
    t = task_of(bench, regime, tmaps)
    if t:
        arms.append(Arm("task", "task KVLingo (1013)", "task", t, SHARED))
    return arms + new


def render_bench(bd: BenchData, arms: list[Arm], n_boot: int) -> list[str]:
    head = f"### {bd.bench} ({bd.regime}; first {bd.N} items)"
    if bd.status != "ok":
        return [head, "", f"_{bd.status}_", ""]
    G = len(set(bd.clusters[i] for i in bd.order[:bd.N]))
    on = bd.regime == "on"
    warn = (f" **Only {G} clusters: the document-clustered CIs are unreliable (too few documents in this prefix).**"
            if G < FEW_CLUSTERS else "")
    lines = [head, "", f"screen n={bd.N}, {G} {RC.cluster_noun(bd.bench)}; Δ paired on the common prefix of the two "
             "arms ((n=k) when shorter than the screen); * = 95% CI excludes 0." + warn, ""]
    refs = [("A", "Δ vs A"), ("B", "Δ vs B"), ("old", "Δ vs old generic"), ("task", "Δ vs task")]
    hdr = "| arm | n | acc [95% CI] | " + " | ".join(r[1] for r in refs) + " |" + (" looped / out of budget |" if on else "")
    lines += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    keys = {a.key for a in arms}
    for arm in arms:
        lab = arm.label + (f" (`{arm.cfg}`)" if arm.kind in ("old", "task") else
                           f" (`{arm.cfg}`)" if arm.kind == "new" and arm.cfg != arm.key else "")
        st, n = bd.acc(arm.key, n_boot)
        if st is None:
            cells = [str(n) if n else "0", "pending" + (f" ({n}/{bd.N})" if n else "")] + [""] * len(refs)
            lines.append(f"| {lab} | " + " | ".join(cells) + " |" + (" |" if on else ""))
            continue
        g = bd.n_clusters(n)
        few = "; too few documents" if g < FEW_CLUSTERS else ""
        cells = [f"{n}" + ("" if n >= bd.N else f"/{bd.N} (partial)") + f" ({g} {RC.cluster_noun(bd.bench)}{few})",
                 st.fmt(signed=False)]
        for rk, _ in refs:
            if rk == arm.key or rk not in keys:
                cells.append("—" if rk not in keys else "")
                continue
            d, dn = bd.delta(arm.key, rk, n_boot)
            cells.append(fmt(d, dn, bd.N, G=bd.n_clusters(dn)) if bd.cover(rk) else "pending")
        if on:
            oc = [bd.outcomes[arm.key][i] for i in bd.order[:n]]
            rp = len(bd.retry_pending.get(arm.key, set()) & set(bd.order[:n]))
            cells.append(f"{oc.count('looped')} / {oc.count('out_of_budget')}" + (f" ({rp} retry pending)" if rp else ""))
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    lines.append("")
    if bd.notes:
        lines += ["Notes: " + "; ".join(bd.notes), ""]
    return lines


def summary(bds: dict[str, BenchData], arms_of: dict[str, list[Arm]], new: list[Arm], n_boot: int) -> list[str]:
    a, b = RC.split_pair(PAIR)
    cols = [("A", a), ("B", b), ("old", "old generic"), ("task", "task KVLingo")] + [(x.key, short_name(x.key)) for x in new]
    lines = ["## Summary: accuracy per benchmark (n = screen size (clusters); † = partial, own n; \"too few documents\" "
             f"= fewer than {FEW_CLUSTERS} bootstrap clusters behind the number, CIs unreliable)", "",
             "| benchmark | n | " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for sname, regime, benches in SUPER:
        lines.append(f"| **{sname}** |" + " |" * (len(cols) + 1))
        for bench in benches:
            bd = bds[bench]
            if bd.status != "ok":
                lines.append(f"| {bench} | — | " + " | ".join("pending" for _ in cols) + " |")
                continue
            keys = {x.key for x in arms_of[bench]}
            cells = []
            for k, _ in cols:
                if k not in keys:
                    cells.append("—")
                    continue
                c = bd.cover(k)
                if c < MIN_N:
                    cells.append("pending" + (f" ({c}/{bd.N})" if c else ""))
                else:
                    v = bd.vec(k, c).mean()
                    g = bd.n_clusters(c)
                    cells.append(f"{v:.3f}" + ("" if c >= bd.N else f" †{c}")
                                 + (f" ({g} docs: too few documents)" if g < FEW_CLUSTERS else ""))
            G = len(set(bd.clusters[i] for i in bd.order[:bd.N]))
            nc = f"{bd.N} ({G} {RC.cluster_noun(bench)}{': too few documents' if G < FEW_CLUSTERS else ''})"
            lines.append(f"| {bench} | {nc} | " + " | ".join(cells) + " |")
    lines += ["", "## Supergroups: complete benchmarks only (stratified bootstrap; gap closed = Σ(map − A) / Σ(B − A) "
              "of the per-benchmark means)", "",
              "| supergroup | arm | benchmarks | macro acc | macro Δ vs A [95% CI] | gap closed [95% CI] | "
              "W / T / L vs A |", "|---|---|---|---|---|---|---|"]
    for sname, _regime, benches in SUPER:
        for arm_key, arm_lab in [("old", "old generic"), ("task", "task KVLingo")] + [(x.key, short_name(x.key)) for x in new]:
            have = [(j, bds[bn]) for j, bn in enumerate(benches) if bds[bn].status == "ok"
                    and arm_key in {x.key for x in arms_of[bn]}]
            tot = len(have)
            if not tot:
                continue
            done = [(j, bd) for j, bd in have if all(bd.complete(k) for k in (arm_key, "A", "B"))]
            if not done:
                lines.append(f"| {sname} | {arm_lab} | 0/{tot} | pending | | | |")
                continue
            acc = np.mean([bd.vec(arm_key, bd.N).mean() for _j, bd in done])
            dA = macro(done, [(1.0, arm_key), (-1.0, "A")], n_boot=n_boot)
            gap = macro(done, [(1.0, arm_key), (-1.0, "A")], [(1.0, "B"), (-1.0, "A")], n_boot=n_boot)
            bma = macro(done, [(1.0, "B"), (-1.0, "A")], n_boot=n_boot)
            w = t = lo = 0
            for _j, bd in done:
                d, _n = bd.delta(arm_key, "A", n_boot)
                if d is not None and d.sig:
                    w, lo = w + (d.est > 0), lo + (d.est < 0)
                else:
                    t += 1
            gtxt = gap.fmt(signed=False) + ("" if bma.sig else " (B − A n.s.)")
            lines.append(f"| {sname} | {arm_lab} | {len(done)}/{tot} | {acc:.3f} | {dA.fmt()} | {gtxt} | {w} / {t} / {lo} |")
    lines.append("")
    return lines


def contrasts(bds: dict[str, BenchData], pairs: list[tuple[str, str]], n_boot: int) -> list[str]:
    if not pairs:
        return []
    lines = ["## Paired contrasts (x − y; common prefix per benchmark; supergroup = macro mean over benchmarks where "
             "both are complete, stratified bootstrap)", ""]
    for x, y in pairs:
        lines += [f"### {short_name(x)} − {short_name(y)}", "", "| benchmark | n | Δ [95% CI] |", "|---|---|---|"]
        for sname, _regime, benches in SUPER:
            done = []
            for j, bench in enumerate(benches):
                bd = bds[bench]
                if bd.status != "ok" or x not in bd.scores or y not in bd.scores:
                    lines.append(f"| {bench} | | pending |")
                    continue
                d, n = bd.delta(x, y, n_boot)
                lines.append(f"| {bench} | {n} | {fmt(d, n, bd.N, G=bd.n_clusters(n))} |")
                if bd.complete(x) and bd.complete(y):
                    done.append((j, bd))
            if done:
                m = macro(done, [(1.0, x), (-1.0, y)], n_boot=n_boot)
                lines.append(f"| **{sname}** (macro, {len(done)}/{len(benches)}) | | **{m.fmt()}** |")
        lines.append("")
    return lines


def report(cfgs: list[str], *, contrast: list[str], ctx: dict, sizes: dict[str, int], n_boot: int) -> str:
    tmaps = task_maps(ctx.get("cfgs_file"))
    new = [Arm(c, short_name(c), "new", cfg_rc(c, ctx["cfg_dir"]), ctx["new_store"]) for c in cfgs]
    alias = {"A": "A", "B": "B", "old": "old", "task": "task", **{c: c for c in cfgs},
             **{short_name(c): c for c in cfgs}}
    pairs = []
    for c in contrast:
        x, _, y = c.partition(":")
        if x not in alias or y not in alias:
            raise SystemExit(f"--contrast {c}: arms must be among A, B, old, task or a --cfg ({', '.join(cfgs)})")
        pairs.append((alias[x], alias[y]))
    bds, arms_of = {}, {}
    for _sname, regime, benches in SUPER:
        for bench in benches:
            arms_of[bench] = bench_arms(bench, regime, new, tmaps)
            size = sizes["offlong"] if bench in OFF_LONG else sizes[regime]
            bds[bench] = collect_bench(bench, regime, arms_of[bench], ctx, size)
            print(f"[generic_screen] {bench}: {bds[bench].status}; cover "
                  + ", ".join(f"{a.key}={bds[bench].cover(a.key)}" for a in arms_of[bench]), file=sys.stderr, flush=True)
    a, b = RC.split_pair(PAIR)
    out = [f"# Generic-map screen, {a}→{b} (all 1013 evals at reduced n)", "",
           f"Screen: thinking off first {sizes['off']} (short) / {sizes['offlong']} (long QA, capped at the eval size), "
           f"thinking on first {sizes['on']} (4,096 + out-of-budget retry "
           f"8,192), generation first {sizes['gen']} items of each eval's canonical order (a prefix of the 1013 runs). "
           f"New cfgs ({ctx['new_store']}): " + ", ".join(f"`{x.key}` = `{x.cfg}`" for x in new)
           + f". Natives / old generic `{OLD_GENERIC}` / task KVLingo maps: {ctx['shared']}. 95% CIs: "
           f"{n_boot:,} bootstrap resamples of whole documents (seed 0).", ""]
    out += summary(bds, arms_of, new, n_boot)
    out += contrasts(bds, pairs, n_boot)
    for sname, _regime, benches in SUPER:
        out += [f"## {sname}", ""]
        for bench in benches:
            out += render_bench(bds[bench], arms_of[bench], n_boot)
    return "\n".join(out)


# ================================================================================================== verify-prefix
def verify_prefix(n_off: int, n_on: int) -> list[str]:
    """--examples N == the first N of the 1013 order (examples=500 for thinking off; all items for thinking on)."""
    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_letter_options

    out = []
    for bench in OFF_SHORT + OFF_LONG:
        spec = get_specs([bench])[0]
        if bench not in OFF_SHORT:
            spec = with_letter_options(spec)
        full = [r.exact_id for r in load_benchmark_rows(spec, examples=OFF_POOL)]
        part = [r.exact_id for r in load_benchmark_rows(spec, examples=n_off)]
        out.append(f"off {bench:28s} first {n_off}: {'PREFIX OK' if part == full[:len(part)] else 'MISMATCH'} "
                   f"({len(part)} of {len(full)})")
    for bench in ON_BENCHES + GEN_BENCHES:
        try:
            items = RC.load_bench(bench).load()
        except KeyError:
            out.append(f"on  {bench:28s} not registered (skipped)")
            continue
        out.append(f"on  {bench:28s} kvt.reason scores items[:{n_on}] of load() (by construction); "
                   f"{len(items)} items, first ids {[it.id for it in items[:2]]}")
    return out


def verify_prefix_long(n: int) -> list[str]:
    """Clusters (documents) in the first n rows of each long thinking-off eval."""
    out = []
    for bench in OFF_LONG:
        order, cl = off_order(bench)
        out.append(f"off {bench:28s} first {min(n, len(order))} rows: {len({cl[i] for i in order[:n]})} documents "
                   f"(first 50 rows: {len({cl[i] for i in order[:50]})})")
    return out


# ================================================================================================== CLI
def _gen_loaders(specs: list[str]) -> dict:
    loaders = dict(GEN_LOADERS)
    for s in specs:
        bench, _, target = s.partition("=")
        mod, _, fn = target.partition(":")
        loaders[bench] = getattr(importlib.import_module(mod), fn)
    return loaders


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/generic_screen.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs", help="queue lines id|deps|cmd (env_ov.sh helpers)")
    j.add_argument("--cfg", action="append", required=True, help="config name under the cfg dir (repeatable)")
    j.add_argument("--off-n", type=int, default=SCREEN_N["off"], help="short thinking-off evals")
    j.add_argument("--off-long-n", type=int, default=SCREEN_N["offlong"], help="long-QA thinking-off evals")
    j.add_argument("--on-n", type=int, default=SCREEN_N["on"])
    j.add_argument("--gen-n", type=int, default=SCREEN_N["gen"])
    j.add_argument("--regimes", default="off,on,gen")
    j.add_argument("--with-fit", action="store_true", help="add fit_<short>|<after>|fitj <cfg>; evals wait for it")
    j.add_argument("--after", default="", help="extra deps (comma list) of the first job per cfg")
    j.add_argument("--gen", action="store_true", help="emit the generation lines live (default: '#PENDING ' comments)")
    j.add_argument("--skip-queued", type=Path, help="drop ids already in this queue file")
    j.add_argument("--skip-done", action="store_true", help="drop evals whose results already cover N (reads stores)")
    j.add_argument("--helpers", action="store_true", help="print the bash helper definitions first")
    r = sub.add_parser("report", help="Markdown screen report")
    r.add_argument("--cfg", action="append", required=True)
    r.add_argument("--contrast", action="append", default=[], help="x:y (cfg names, short names, A, B, old, task)")
    r.add_argument("--out", type=Path)
    r.add_argument("--off-n", type=int, default=SCREEN_N["off"], help="short thinking-off evals")
    r.add_argument("--off-long-n", type=int, default=SCREEN_N["offlong"], help="long-QA thinking-off evals")
    r.add_argument("--on-n", type=int, default=SCREEN_N["on"])
    r.add_argument("--gen-n", type=int, default=SCREEN_N["gen"])
    r.add_argument("--n-boot", type=int, default=RC.N_BOOT)
    r.add_argument("--gen-loader", action="append", default=[], help="bench=module:function (see GEN_LOADERS)")
    v = sub.add_parser("verify-prefix", help="check --examples N = the first N of the 1013 order")
    v.add_argument("--off-n", type=int, default=SCREEN_N["off"], help="short thinking-off evals")
    v.add_argument("--off-long-n", type=int, default=SCREEN_N["offlong"], help="long-QA thinking-off evals")
    v.add_argument("--on-n", type=int, default=SCREEN_N["on"])
    for p in (j, r):
        p.add_argument("--shared", type=Path, default=SHARED)
        p.add_argument("--new-store", type=Path, default=NEW_STORE)
        p.add_argument("--cfg-dir", type=Path, default=CFG_DIR)
        p.add_argument("--cfgs-1013", type=Path, default=CFGS_1013, help="the plot's cfgs.json (task map hashes)")
    a = ap.parse_args(argv)
    if a.cmd == "verify-prefix":
        print("\n".join(verify_prefix(a.off_n, a.on_n) + verify_prefix_long(a.off_long_n)))
        return 0
    ctx = {"shared": a.shared, "new_store": a.new_store, "cfg_dir": a.cfg_dir, "cfgs_file": a.cfgs_1013,
           "gen_loaders": _gen_loaders(getattr(a, "gen_loader", [])), "gen_n": a.gen_n}
    if a.cmd == "jobs":
        lines = job_lines(a.cfg, off_n=a.off_n, off_long_n=a.off_long_n, on_n=a.on_n, gen_n=a.gen_n, regimes=tuple(a.regimes.split(",")),
                          with_fit=a.with_fit, after=a.after, gen_live=a.gen)
        if a.skip_queued:
            have = queued_ids(a.skip_queued)
            lines = [ln for ln in lines if ln.removeprefix("#PENDING ").split("|", 1)[0] not in have]
        if a.skip_done:
            lines = [ln for ln in lines if not _done(ln, ctx, a)]
        if a.helpers:
            print(HELPERS)
        print("\n".join(lines))
        return 0
    text = report(a.cfg, contrast=a.contrast, ctx=ctx, sizes={"off": a.off_n, "offlong": a.off_long_n, "on": a.on_n, "gen": a.gen_n},
                  n_boot=a.n_boot)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
        print(f"[generic_screen] wrote {a.out}", file=sys.stderr)
    print(text)
    return 0


def _done(line: str, ctx: dict, a: Any) -> bool:
    """An off_/on_ job whose cfg already covers its screen N in the new store."""
    jid, _deps, cmd = line.removeprefix("#PENDING ").split("|", 2)
    parts = cmd.split()
    if parts[0] not in ("offj", "evj"):
        return False
    bench, cfg, n = parts[1], parts[2], int(parts[3])
    arm = Arm(cfg, short_name(cfg), "new", cfg_rc(cfg, ctx["cfg_dir"]), ctx["new_store"])
    bd = collect_bench(bench, "off" if parts[0] == "offj" else "on", [arm], ctx, n)
    return bd.status == "ok" and bd.complete(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
