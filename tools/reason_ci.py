#!/usr/bin/env python3
"""Thinking-on (kvt.reason) analysis for the 1013 sweep: PAIRED differences with 95% bootstrap CIs that resample WHOLE
DOCUMENTS (patients for LongHealth, papers for BAMBOO, puzzles for ZebraLogic -- one item per puzzle, so per item).

Per benchmark + pair it reads arms A, B, Bq (native, model-keyed files: reason/<bench>/native/<model>/...) and every
mapped arm ``A->B@<cfg>`` (reason/<bench>/<A>-to-<B>/...). Each arm = its first pass at ``--first-max-new`` (4096)
MERGED with its out-of-budget retry (``kvt.reason.merge_retry``; the retry set has ``retry_of_max_new`` = 4096);
first-pass numbers are reported too. Answers are re-extracted from the stored text (``kvt.reason.read_results``).

Pairing: every compared arm is scored on the SAME items -- the first N items of the benchmark's fixed item order
(``--examples N``; default: the largest prefix every non-pending arm covers, at least the 100-item screen). An arm that
covers fewer is listed as "pending (k/N)" and left out of every comparison. "n=100 (screen)" marks n < the full set.

Statistics (pure numpy, all from ONE set of cluster resamples, fixed seed, 10,000 resamples): accuracy per arm;
map - A, map - B; gap closed (map - A) / (B - A) when B - A's CI excludes 0 (ratio CI from the same resamples);
method vs method (KVLingo - HeteroFold, KVLingo - ridge, HeteroFold - ridge) per map kind; task - generic per method;
the matched LoRA arms (``A@lora:<name>``: A fine-tuned on the task's traces, generating alone; kvt/reason_sft.py task
mode): LoRA - A per rank and KVLingo task - LoRA r3, HeteroFold task - LoRA r3, KVLingo task - LoRA r32 (descriptive);
outcome breakdown (correct / wrong / unparseable / looped / out_of_budget) before and after the retry; ContractNLI
confusion matrix + balanced accuracy (with CI) per arm. The resampling scheme is the one of
``kvt.analysis.paired_delta`` (rng.integers(0, G, (n_boot, G)) over the G clusters), so a difference's CI equals
``paired_delta``'s at the same seed / n_boot.

    # native gate (B - A, paired, document-clustered); thinking-off benchmarks go through tools/sweep1006.py loaders
    python tools/reason_ci.py --native-gate --pair 1.7B-8B zebralogic quality_d50q10_think hellaswag quality_d50q10
    # one thinking-on table (maps from the sweep's cfg JSON, or --map LABEL=CFG, or every A->B@ arm found)
    python tools/reason_ci.py quality_d50q10_think --pair 1.7B-8B --cfgs cfgs1013.json [--examples 100] [--json out.json]

cfg JSON: {"<A>-<B>": {"<method>": {"generic": "<cfg>", "task:<key>": "<cfg>"}}}; methods ridge / heterofold / kvlingo
(cfg = rc-<hash> / legacy id / file:<name>), and the LoRA arms as methods "lora_r<rank>" whose cfg is "lora:<name>"
(task keys only), e.g. {"1.7B-8B": {"lora_r3": {"task:zebralogic": "lora:lora_r3_task_zebralogic"}, "lora_r32":
{"task:zebralogic": "lora:lora_r32_task_zebralogic"}}} -> rows "A + LoRA r3 (task)" / "A + LoRA r32 (task)" (arm
A@lora:<name>) on that task's eval benchmark. A LoRA whose fit selected step 0 (= A; no weights, no eval) is listed as
"selected step 0 = A (not evaluated)".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

N_BOOT = 10_000
BOOT_SEED = 0
FIRST_MAX_NEW = 4096
SCREEN = 100
THINK_BENCHES = ("zebralogic", "quality_d50q10_think", "contractnli_d50q10_think", "bamboo_paperqa_16k_think",
                 "longhealth_test_think", "longbench2_28k_think")
FULL_N = {"zebralogic": 200, "zebralogic_cot": 200}  # canonical eval set = the first 200 items of the fixed order
#                                                      (others: every item); zebralogic_cot = zebralogic's items (1018)
TINY_TASK = {"longhealth", "bamboo", "longbench2"}  # task maps trained on tiny data (sweep 3.2 flags)
METHODS = ("ridge", "HeteroFold", "KVLingo")
_METHOD_ALIASES = {"ridge": "ridge", "heterofold": "HeteroFold", "hf": "HeteroFold", "kvlingo": "KVLingo",
                   "ridge_distill": "KVLingo", "kv": "KVLingo"}
CONTRASTS = (("KVLingo", "HeteroFold"), ("KVLingo", "ridge"), ("HeteroFold", "ridge"))
TASK_VS_LORA = (("KVLingo", "LoRA r3"), ("HeteroFold", "LoRA r3"), ("KVLingo", "LoRA r32"))  # task map - LoRA (descr.)
CONTRACTNLI_LETTERS = {"A": "No", "B": "Yes", "C": "Not mentioned"}  # option order of kvt/benchmarks/contractnli.py
OUTCOMES = ("correct", "wrong", "unparseable", "looped", "out_of_budget")


def norm_method(m: str) -> str:
    lo = re.fullmatch(r"\s*lora[ _-]?r(\d+)\s*", m, flags=re.IGNORECASE)
    if lo:
        return f"LoRA r{int(lo.group(1))}"
    return _METHOD_ALIASES.get(m.strip().lower(), m)


def lora_rank(method: str) -> int:
    m = re.fullmatch(r"LoRA r(\d+)", method)
    return int(m.group(1)) if m else 10**9


def lora_record(name: str) -> dict | None:
    """The fit record <name>.lora.json of an A@lora:<name> arm (kvt/reason_sft.py), None when absent/unreadable."""
    from kvt.reason import reason_mapper_path

    p = reason_mapper_path(name).with_suffix(".lora.json")
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def short_bench(name: str) -> str:
    """'quality_d50q10_think' / 'quality' -> 'quality'; 'longbench2_28k' -> 'longbench2' (task-map keys match on this)."""
    return name.split(":", 1)[-1].split("_")[0]


def cluster_noun(bench: str) -> str:
    if short_bench(bench) == "qmsum":  # 1014 generation, reasoning off: clusters = meetings (meta["document"])
        return "meetings"
    return {"zebralogic": "puzzles", "longhealth": "patients", "bamboo": "papers", "gsminf16k": "problems",
            "logiqa2": "passages", "deveval": "repos", "bcb": "library groups", "math500": "problems"}.get(
        short_bench(bench), "items" if short_bench(bench) in ("hellaswag", "piqa", "arc") else "documents")


# ------------------------------------------------------------------------------------------------------ bootstrap
@dataclass
class Stat:
    est: float
    lo: float
    hi: float
    n: int = 0
    clusters: int = 0

    @property
    def sig(self) -> bool:
        """95% CI excludes 0 (for a difference)."""
        return bool(self.lo > 0 or self.hi < 0)

    def fmt(self, signed: bool = True, digits: int = 3) -> str:
        if not np.isfinite(self.est):
            return "—"
        f = f"{{:{'+' if signed else ''}.{digits}f}}"
        lo = f.format(self.lo) if np.isfinite(self.lo) else "?"
        hi = f.format(self.hi) if np.isfinite(self.hi) else "?"
        return f"{f.format(self.est)} [{lo}, {hi}]" + (" *" if signed and self.sig else "")

    def to_dict(self) -> dict:
        return {"est": self.est, "lo": self.lo, "hi": self.hi, "n": self.n, "clusters": self.clusters,
                "sig": self.sig}


NAN_STAT = Stat(float("nan"), float("nan"), float("nan"))


class ClusterBoot:
    """Cluster bootstrap over ONE fixed item list. Every statistic uses the SAME resamples (joint CIs for differences,
    ratios, balanced accuracy). A resample draws G clusters with replacement (``rng.integers(0, G, (n_boot, G))``,
    numpy default_rng(seed)) -- the scheme of kvt.analysis.paired_delta; cluster order = first appearance in the item
    list. Resample statistics come from cluster sums: W [n_boot, G] (how often each cluster is drawn) @ sums [G]."""

    def __init__(self, clusters: list[str], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> None:
        keys = list(dict.fromkeys(clusters))
        index = {k: i for i, k in enumerate(keys)}
        self.idx = np.array([index[c] for c in clusters], dtype=np.int64)
        self.n, self.G, self.n_boot = len(clusters), len(keys), n_boot
        if self.G == 0:
            self.W = np.zeros((n_boot, 0))
        else:
            pick = np.random.default_rng(seed).integers(0, self.G, (n_boot, self.G))
            flat = (np.arange(n_boot, dtype=np.int64)[:, None] * self.G + pick).ravel()
            del pick
            self.W = np.bincount(flat, minlength=n_boot * self.G).reshape(n_boot, self.G).astype(np.float64)
        self.cnt = np.bincount(self.idx, minlength=self.G).astype(np.float64)
        self.wcnt = self.W @ self.cnt

    def _sums(self, v: Any) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)
        if v.shape != (self.n,):
            raise ValueError(f"expected {self.n} per-item values, got shape {v.shape}")
        return np.bincount(self.idx, weights=v, minlength=self.G)

    def _stat(self, point: float, boots: np.ndarray) -> Stat:
        boots = boots[np.isfinite(boots)]
        if not len(boots) or not np.isfinite(point):
            return Stat(float(point), float("nan"), float("nan"), self.n, self.G)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return Stat(float(point), float(lo), float(hi), self.n, self.G)

    def mean(self, v: Any) -> Stat:
        """Item-weighted mean of ``v`` (a paired difference when ``v`` = x - y)."""
        if self.n == 0:
            return NAN_STAT
        s = self._sums(v)
        return self._stat(s.sum() / self.cnt.sum(), (self.W @ s) / self.wcnt)

    def ratio(self, num: Any, den: Any) -> Stat:
        """sum(num) / sum(den), e.g. gap closed = sum(map - A) / sum(B - A); resamples with a zero denominator are
        dropped from the percentiles."""
        if self.n == 0:
            return NAN_STAT
        sn, sd = self._sums(num), self._sums(den)
        with np.errstate(divide="ignore", invalid="ignore"):
            boots = (self.W @ sn) / (self.W @ sd)
            point = sn.sum() / sd.sum() if sd.sum() != 0 else float("nan")
        return self._stat(point, boots)

    def balanced_accuracy(self, correct: Any, gold: list[str]) -> Stat:
        """Mean over gold classes of the per-class recall (a no-answer counts as wrong); resamples where a class is
        absent average over the classes present."""
        if self.n == 0:
            return NAN_STAT
        correct = np.asarray(correct, dtype=np.float64)
        classes = sorted(set(gold))
        num, den = [], []
        for c in classes:
            ind = np.array([g == c for g in gold], dtype=np.float64)
            num.append(self._sums(correct * ind))
            den.append(self._sums(ind))
        num, den = np.stack(num, 1), np.stack(den, 1)  # [G, C]
        with np.errstate(divide="ignore", invalid="ignore"):
            rec = (self.W @ num) / (self.W @ den)  # [n_boot, C]
            boots = np.nanmean(rec, axis=1)
            point = float(np.mean(num.sum(0) / den.sum(0)))
        return self._stat(point, boots)


# ------------------------------------------------------------------------------------------------------ items / files
def item_cluster(bench: str, item: Any) -> str:
    """Bootstrap cluster of a thinking-on item: the patient / paper / document / puzzle it belongs to. Explicit meta
    keys win; ZebraLogic -> the puzzle id (one item per puzzle); otherwise the document = hash of the item's context
    (QuALITY article, ContractNLI contract, BAMBOO paper, LongHealth record, LongBench v2 context)."""
    meta = getattr(item, "meta", None) or {}
    for k in ("patient", "paper", "document", "doc", "puzzle"):
        if meta.get(k):
            return f"{k}:{meta[k]}"
    if bench.startswith("zebralogic"):
        return "puzzle:" + str(item.id).split("#")[0]
    return "doc:" + hashlib.sha1(str(item.context).encode()).hexdigest()[:12]


def _reason_root() -> Path:
    from kvt import reason as R

    return R._reason_root()


def _header(path: Path) -> dict:
    try:
        with path.open() as f:
            return json.loads(f.readline())
    except (OSError, json.JSONDecodeError):
        return {}


def _n_rows(path: Path) -> int:
    try:
        return max(0, path.read_bytes().count(b"\n") - 1)
    except OSError:
        return 0


_PASS_KEYS = {"max_new", "retry_of_max_new", "context_cap", "batch"}


def _core(settings: dict) -> str:
    """Settings that a retry must share with its first pass (everything but the budget fields and the batch)."""
    return json.dumps({k: v for k, v in settings.items() if k not in _PASS_KEYS}, sort_keys=True)


def arm_of(settings: dict, a_model: str, b_model: str) -> str | None:
    """Arm label of a result file: natives (model-keyed) -> A / Aq / B / Bq relative to the pair; transfer -> its arm."""
    if "native" in settings:
        model = settings.get("model")
        letter = "B" if model == b_model else "A" if model == a_model else None
        if letter is None:
            return None
        return letter + ("q" if settings["native"] == "qonly" else "")
    arm = settings.get("arm")
    if arm is None:
        return None
    if settings.get("key_renorm") and not arm.startswith("A->B@file:"):
        arm += "+kn"
    return arm


@dataclass
class ArmFiles:
    first: Path | None = None
    first_settings: dict | None = None
    retry: Path | None = None
    notes: tuple[str, ...] = ()


def discover(bench: str, pair: str, *, first_max_new: int = FIRST_MAX_NEW, seed: int = 0) -> dict[str, ArmFiles]:
    """arm -> its first-pass file (max_new == first_max_new, seed) and the matching out-of-budget retry file.
    Model-keyed native files win over the former pair-keyed ones; several candidates -> the one with most rows."""
    a_model, b_model = split_pair(pair)
    root = _reason_root() / bench
    files = [(p, False) for p in sorted((root / f"{a_model}-to-{b_model}").glob("*.jsonl"))]
    for m in dict.fromkeys((a_model, b_model)):
        files += [(p, True) for p in sorted((root / "native" / m).glob("*.jsonl"))]
    firsts: dict[str, list] = {}
    retries: dict[str, list] = {}
    for p, model_keyed in files:
        st = _header(p).get("settings")
        if not isinstance(st, dict) or st.get("seed", seed) != seed:
            continue
        arm = arm_of(st, a_model, b_model)
        if arm is None:
            continue
        if "retry_of_max_new" in st:
            if int(st["retry_of_max_new"]) == first_max_new:
                retries.setdefault(arm, []).append((p, st))
        elif int(st.get("max_new", -1)) == first_max_new:
            firsts.setdefault(arm, []).append((model_keyed, _n_rows(p), p.stat().st_mtime, p, st))
    out: dict[str, ArmFiles] = {}
    for arm, cands in firsts.items():
        cands.sort(key=lambda c: c[:3], reverse=True)
        _mk, _n, _t, p, st = cands[0]
        notes = tuple(f"also {c[3].name} ({c[1]} rows; not used)" for c in cands[1:])
        rs = sorted(((_n_rows(rp), rp) for rp, rst in retries.get(arm, []) if _core(rst) == _core(st)),
                    key=lambda x: x[0], reverse=True)
        out[arm] = ArmFiles(first=p, first_settings=st, retry=rs[0][1] if rs else None, notes=notes)
    return out


def split_pair(pair: str) -> tuple[str, str]:
    for sep in ("->", "-to-", "→"):  # explicit separators first (1018: names with dashes, e.g. ernie-0.3B-to-ernie-21B)
        if sep in pair:
            a, b = (x.strip() for x in pair.split(sep, 1))
            if a and b:
                return a, b
    m = re.fullmatch(r"\s*(\S+?)\s*(?:->|-to-|→|-)\s*(\S+)\s*", pair)
    if not m:
        raise ValueError(f"pair must look like 1.7B-8B, got {pair!r}")
    return m.group(1), m.group(2)


def load_bench(bench: str) -> Any:
    from kvt import reason as R

    if bench not in R.REASON_BENCHES:
        import importlib

        try:
            importlib.import_module("kvt.reason_benches")
        except Exception as e:  # noqa: BLE001  (surface it as "not registered", with the reason)
            raise KeyError(f"{bench} (kvt.reason_benches failed to import: {type(e).__name__}: {e})") from e
    return R.REASON_BENCHES[bench]


# ------------------------------------------------------------------------------------------------------ map specs
@dataclass(frozen=True)
class MapSpec:
    method: str  # ridge | HeteroFold | KVLingo (or any other label) | "LoRA r<rank>" (kind "lora") | FT label (kind "ft")
    kind: str  # "generic" | "task" | "lora" (A + a LoRA trained on the task's traces; A generates alone) | "ft" (A fully
    #            fine-tuned on the task, kvt/sft_small.py; A generates alone)
    cfg: str  # rc-<hash> / legacy id / file:<name> | lora:<name> | sft:<checkpoint name>

    @property
    def label(self) -> str:
        return f"A + {self.method} (task)" if self.kind in ("lora", "ft") else f"{self.method} {self.kind}"

    @property
    def arm(self) -> str:
        if self.cfg.startswith("lora:"):
            return f"A@lora:{self.cfg[len('lora:'):]}"
        if self.cfg.startswith("sft:"):
            return f"A@sft:{self.cfg[len('sft:'):]}"
        return f"A->B@{self.cfg}"


def maps_from_cfgs(cfgs: dict, pair: str, bench: str | None) -> list[MapSpec]:
    """The sweep's cfg JSON {pair: {method: {"generic": cfg, "task:<bench>": cfg}}} -> the maps scored on ``bench``
    (generic always; task only for the matching benchmark; bench None = thinking off -> generic only). A cfg
    "lora:<name>" (method "lora_r<rank>", task keys only) is the A + LoRA arm (kind "lora", arm A@lora:<name>)."""
    a, b = split_pair(pair)
    block = None
    for k, v in cfgs.items():
        try:
            if split_pair(k) == (a, b):
                block = v
        except ValueError:
            continue
    if not block:
        return []
    out = []
    for method, kinds in block.items():
        m = norm_method(method)
        for kind, cfg in (kinds or {}).items():
            if not cfg:
                continue
            is_lora = cfg.startswith("lora:")
            is_ft = cfg.startswith("sft:")  # 1015: A + full fine-tune (task) arm A@sft:<name>
            if kind == "generic":
                if is_lora or is_ft:
                    raise ValueError(f"{method}: a LoRA / FT arm is task-specific (task:<key>), not generic")
                out.append(MapSpec(m, "generic", cfg))
            elif kind.startswith("task") and bench is not None and short_bench(kind) == short_bench(bench):
                out.append(MapSpec(m, "lora" if is_lora else "ft" if is_ft else "task", cfg))
    order = {m: i for i, m in enumerate(METHODS)}
    kinds = {"generic": 0, "task": 1, "lora": 2, "ft": 3}
    return sorted(out, key=lambda s: (kinds.get(s.kind, 3), order.get(s.method, 99), lora_rank(s.method), s.method))


def parse_map_args(vals: list[str]) -> list[MapSpec]:
    """--map 'KVLingo generic=rc-abc' (label = '<method> <generic|task>')."""
    out = []
    for v in vals:
        label, _, cfg = v.partition("=")
        parts = label.split()
        method = norm_method(parts[0]) if parts else cfg
        kind = parts[1] if len(parts) > 1 else "generic"
        out.append(MapSpec(method, kind, cfg))
    return out


# ------------------------------------------------------------------------------------------------------ analysis
def _prefix_cover(order: list[str], have: dict) -> int:
    n = 0
    for i in order:
        if i not in have:
            break
        n += 1
    return n


_CLASS_ORDER = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "No", "Yes", "Not mentioned")


def _class_key(c: str) -> tuple:
    return (_CLASS_ORDER.index(c), "") if c in _CLASS_ORDER else (len(_CLASS_ORDER), c)


def _confusion(golds: list[str], preds: list[Any], names: dict | None = None) -> dict:
    classes = sorted(set(golds) | {p for p in preds if p is not None}, key=_class_key)
    cols = classes + ["(none)"]
    m = {g: {c: 0 for c in cols} for g in sorted(set(golds), key=_class_key)}
    for g, p in zip(golds, preds):
        m[g][p if p is not None else "(none)"] += 1
    return {"rows": sorted(set(golds), key=_class_key), "cols": cols, "matrix": m, "names": names or {}}


def compare(arms: dict[str, dict], ids: list[str], clusters: list[str], maps: list[MapSpec], *,
            n_boot: int = N_BOOT, boot_seed: int = BOOT_SEED, gold: dict | None = None,
            names: dict | None = None) -> dict:
    """The shared statistics of one benchmark on the paired item list ``ids``. ``arms``: label -> {"correct":
    {id: 0/1}, optional "first": {id: 0/1}, "pred": {id: label or None}}; labels "A", "B", "Bq" and each map's
    ``arm`` key. Returns a JSON-able dict (Stat.to_dict)."""
    boot = ClusterBoot(clusters, n_boot=n_boot, seed=boot_seed)
    vec = {k: np.array([float(v["correct"][i]) for i in ids]) for k, v in arms.items()}
    res: dict[str, Any] = {"n": len(ids), "clusters": boot.G, "arms": {}, "contrasts": [], "task_vs_generic": [],
                           "lora_contrasts": []}
    bma = boot.mean(vec["B"] - vec["A"]) if "A" in vec and "B" in vec else NAN_STAT
    res["b_minus_a"] = bma.to_dict()
    for k, v in arms.items():
        r: dict[str, Any] = {"acc": boot.mean(vec[k]).to_dict()}
        if "first" in v:
            r["acc_first"] = boot.mean([float(v["first"][i]) for i in ids]).to_dict()
        if k != "A" and "A" in vec:
            r["d_vs_A"] = boot.mean(vec[k] - vec["A"]).to_dict()
        if k != "B" and "B" in vec:
            r["d_vs_B"] = boot.mean(vec[k] - vec["B"]).to_dict()
        if k.startswith("A->B@") and bma.sig:
            r["gap_closed"] = boot.ratio(vec[k] - vec["A"], vec["B"] - vec["A"]).to_dict()
        if gold is not None and "pred" in v:
            g = [gold[i] for i in ids]
            p = [v["pred"].get(i) for i in ids]
            r["confusion"] = _confusion(g, p, names)
            r["balanced_acc"] = boot.balanced_accuracy(vec[k], g).to_dict()
        res["arms"][k] = r
    by = {(m.method, m.kind): m for m in maps if m.arm in vec}
    for kind in ("generic", "task"):
        for x, y in CONTRASTS:
            if (x, kind) in by and (y, kind) in by:
                d = boot.mean(vec[by[(x, kind)].arm] - vec[by[(y, kind)].arm])
                res["contrasts"].append({"kind": kind, "label": f"{x} − {y}", "stat": d.to_dict()})
    for m in METHODS + tuple(sorted({s.method for s in maps} - set(METHODS))):
        if (m, "task") in by and (m, "generic") in by:
            d = boot.mean(vec[by[(m, "task")].arm] - vec[by[(m, "generic")].arm])
            res["task_vs_generic"].append({"method": m, "stat": d.to_dict()})
    loras = sorted((m for m in maps if m.kind == "lora" and m.arm in vec), key=lambda m: lora_rank(m.method))
    for m in loras:  # the matched LoRA arm vs A, then the task maps vs it (descriptive: ties are ties, no verdict)
        if "A" in vec:
            res["lora_contrasts"].append({"label": f"{m.method} − A", "stat": boot.mean(vec[m.arm] - vec["A"]).to_dict()})
    lora_by = {m.method: m for m in loras}
    for x, lo in TASK_VS_LORA:
        if (x, "task") in by and lo in lora_by:
            d = boot.mean(vec[by[(x, "task")].arm] - vec[lora_by[lo].arm])
            res["lora_contrasts"].append({"label": f"{x} task − {lo}", "stat": d.to_dict()})
    return res


def analyze_think(bench: str, pair: str, maps: list[MapSpec] | None = None, *, examples: int | None = None,
                  n_boot: int = N_BOOT, boot_seed: int = BOOT_SEED, first_max_new: int = FIRST_MAX_NEW,
                  seed: int = 0, natives: tuple[str, ...] = ("A", "B", "Bq")) -> dict:
    """Thinking-on analysis of one benchmark + pair (see the module docstring). ``maps`` None = every A->B@ arm found."""
    from kvt import reason as R

    a_model, b_model = split_pair(pair)
    out: dict[str, Any] = {"bench": bench, "pair": f"{a_model}-{b_model}", "regime": "on", "status": "ok",
                           "noun": cluster_noun(bench), "rows": [], "pending": [], "notes": [], "n_boot": n_boot,
                           "boot_seed": boot_seed, "first_max_new": first_max_new}
    try:
        b = load_bench(bench)
    except KeyError as e:
        why = e.args[0] if e.args and "failed to import" in str(e.args[0]) else bench
        out["status"] = f"pending (benchmark {why} not registered)"
        return out
    items = b.load()
    full_n = min(FULL_N.get(bench, len(items)), len(items))
    order = [it.id for it in items][:full_n]
    by_id = {it.id: it for it in items}
    found = discover(bench, pair, first_max_new=first_max_new, seed=seed)
    if maps is None:
        maps = [MapSpec(a[len("A->B@"):], "map", a[len("A->B@"):]) for a in sorted(found) if a.startswith("A->B@")]
    wanted = [(k, k, None) for k in natives] + [(m.label, m.arm, m) for m in maps]
    loaded: dict[str, dict] = {}
    for label, arm, m in wanted:
        f = found.get(arm)
        if f is None:
            continue
        first = R.read_results(f.first, b, by_id)
        first = {i: r for i, r in first.items() if i in by_id}
        retry = R.read_results(f.retry, b, by_id) if f.retry else {}
        loaded[arm] = {"first": first, "merged": R.merge_retry(first, retry), "files": f, "has_retry": bool(retry)}
        out["notes"] += [f"{label}: {n}" for n in f.notes]
    cover = {arm: _prefix_cover(order, d["first"]) for arm, d in loaded.items()}
    screen = min(SCREEN, full_n)
    if examples:
        n = min(examples, full_n)
    else:
        ok = [c for c in cover.values() if c >= screen]
        n = min(ok) if ok else 0
    out.update({"n": n, "full_n": full_n, "screen": 0 < n < full_n})
    ids = order[:n]
    included = {arm for arm, c in cover.items() if n and c >= n}
    for label, arm, m in wanted:
        if arm not in included:
            have = len(loaded[arm]["first"]) if arm in loaded else 0
            status = f"pending ({cover.get(arm, 0)}/{n or screen} items)" if have else "pending"
            if m is not None and m.kind == "lora" and not have:
                rec = lora_record(m.cfg[len("lora:"):])
                if rec is not None and rec.get("selected_step_0") == "A":
                    status = "selected step 0 = A (not evaluated)"
            out["pending"].append({"label": label, "arm": arm, "have": have, "status": status})
    if not ids or not included:
        out["status"] = "pending"
        return out
    is_cnli = short_bench(bench) == "contractnli"
    arms_in = {}
    for label, arm, m in wanted:
        if arm in included:
            d = loaded[arm]
            arms_in[arm] = {"correct": {i: d["merged"][i]["correct"] for i in ids},
                            "first": {i: d["first"][i]["correct"] for i in ids},
                            "pred": {i: (d["merged"][i]["pred"] if d["merged"][i]["outcome"] in ("correct", "wrong")
                                         else None) for i in ids}}
    clusters = [item_cluster(bench, by_id[i]) for i in ids]
    gold = {i: str(by_id[i].answer) for i in ids} if is_cnli else None
    stats = compare(arms_in, ids, clusters, [m for _l, _a, m in wanted if m is not None], n_boot=n_boot,
                    boot_seed=boot_seed, gold=gold, names=CONTRACTNLI_LETTERS if is_cnli else None)
    out.update({k: stats[k] for k in ("clusters", "b_minus_a", "contrasts", "task_vs_generic", "lora_contrasts")})
    for label, arm, m in wanted:
        if arm not in included:
            continue
        d = loaded[arm]
        first_oc = [d["first"][i]["outcome"] for i in ids]
        after_oc = [d["merged"][i]["outcome"] for i in ids]
        row = {"label": label, "arm": arm, "method": m.method if m else None, "kind": m.kind if m else "native",
               "cfg": m.cfg if m else None, **stats["arms"][arm],
               "outcomes_first": {o: first_oc.count(o) for o in OUTCOMES},
               "outcomes_after": {o: after_oc.count(o) for o in OUTCOMES},
               "retry_pending": sum(1 for i in ids if d["first"][i]["outcome"] == "out_of_budget"
                                    and not d["merged"][i]["retried"]),
               "file": str(d["files"].first), "retry_file": str(d["files"].retry) if d["files"].retry else None}
        out["rows"].append(row)
    return out


def native_gate(bench: str, pair: str, *, examples: int | None = None, n_boot: int = N_BOOT,
                boot_seed: int = BOOT_SEED, first_max_new: int = FIRST_MAX_NEW, seed: int = 0) -> dict:
    """Paired, document-clustered B - A. Thinking-on benchmarks (kvt.reason) use the merged first pass + retry;
    any other name is a thinking-off benchmark (tools/sweep1013_report.py -> tools/sweep1006.py loaders)."""
    try:
        load_bench(bench)
        think = True
    except KeyError:
        think = False
    if think:
        res = analyze_think(bench, pair, [], examples=examples, n_boot=n_boot, boot_seed=boot_seed,
                            first_max_new=first_max_new, seed=seed, natives=("A", "B"))
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import sweep1013_report as rep

        res = rep.analyze_off(bench, pair, [], n_boot=n_boot, boot_seed=boot_seed, natives=("A", "B"))
    have = {r["label"] for r in res.get("rows", [])}
    if not {"A", "B"} <= have:
        res["gate"] = "pending"
    else:
        res["gate"] = "headroom" if Stat(**{k: res["b_minus_a"][k] for k in ("est", "lo", "hi")}).sig else "no headroom"
    return res


# ------------------------------------------------------------------------------------------------------ Markdown
def n_label(res: dict) -> str:
    if not res.get("n"):
        return "n=0"
    if res.get("screen"):
        return f"n={res['n']} (screen)"
    if res.get("regime") == "off" and res["n"] < res.get("full_n", 0):
        return f"n={res['n']} of {res['full_n']} (partial: rows still missing)"
    return f"n={res['n']}"


def _s(d: dict | None, signed: bool = True) -> str:
    if not d:
        return ""
    return Stat(d["est"], d["lo"], d["hi"]).fmt(signed=signed)


def _oc(c: dict) -> str:
    return " / ".join(str(c.get(o, 0)) for o in OUTCOMES)


def render(res: dict, *, title_level: str = "####") -> list[str]:
    """Markdown of one benchmark's result (thinking on or off): main table, contrasts, outcomes, ContractNLI."""
    a, b = split_pair(res["pair"])
    regime = "thinking on" if res["regime"] == "on" else "thinking off"
    head = f"{title_level} {res['bench']} — {a}→{b}, {regime}"
    if res["status"] != "ok":
        return [head, "", f"_{res['status']}_", ""]
    on = res["regime"] == "on"
    bma = Stat(**{k: res["b_minus_a"][k] for k in ("est", "lo", "hi")})
    gate = ("" if bma.sig else " → no headroom (gap closed not computed)") if np.isfinite(bma.est) else \
        "pending (A or B missing)"
    lines = [head, "",
             f"{n_label(res)} of {res['full_n']}, {res['clusters']} {res['noun']}; paired on identical questions; "
             f"95% CIs: {res.get('n_boot', N_BOOT):,} bootstrap resamples of whole {res['noun']} "
             f"(seed {res.get('boot_seed', BOOT_SEED)}); * = CI excludes 0. B − A = {_s(res['b_minus_a']) or '—'}"
             + gate, ""]
    hdr = "| arm | acc [95% CI] |" + (f" first pass @{res.get('first_max_new', FIRST_MAX_NEW)} |" if on else "") + \
          " Δ vs A | Δ vs B | gap closed (map − A)/(B − A) |"
    lines += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for r in res["rows"]:
        lab = r["label"] + (f" (`{r['cfg']}`)" if r.get("cfg") else "")
        lines.append(f"| {lab} | {_s(r['acc'], False)} |" + (f" {_s(r.get('acc_first'), False)} |" if on else "")
                     + f" {_s(r.get('d_vs_A'))} | {_s(r.get('d_vs_B'))} | {_s(r.get('gap_closed'), False)} |")
    for p in res["pending"]:
        lab = p["label"] + (f" (`{p['arm'][len('A->B@'):]}`)" if p["arm"].startswith("A->B@") else
                            f" (`lora:{p['arm'][len('A@lora:'):]}`)" if p["arm"].startswith("A@lora:") else "")
        lines.append(f"| {lab} | {p['status']} |" + (" |" if on else "") + " | | |")
    lines.append("")
    if res.get("contrasts") or res.get("task_vs_generic") or res.get("lora_contrasts"):
        lines += ["| paired contrast | Δ acc [95% CI] |", "|---|---|"]
        lines += [f"| {c['label']} ({c['kind']}) | {_s(c['stat'])} |" for c in res["contrasts"]]
        lines += [f"| {t['method']}: task − generic | {_s(t['stat'])} |" for t in res["task_vs_generic"]]
        lines += [f"| {c['label']} (A + LoRA arm; descriptive) | {_s(c['stat'])} |" for c in res.get("lora_contrasts", [])]
        lines.append("")
    if on:
        lines += ["Outcomes (" + " / ".join(OUTCOMES) + "), first pass → after retry:", "",
                  "| arm | first pass | after retry | retries pending |", "|---|---|---|---|"]
        for r in res["rows"]:
            lines.append(f"| {r['label']} | {_oc(r['outcomes_first'])} | {_oc(r['outcomes_after'])} | "
                         f"{r['retry_pending'] or ''} |")
        lines.append("")
    conf = [r for r in res["rows"] if "confusion" in r]
    if conf:
        names = conf[0]["confusion"].get("names") or {}
        lines += ["Confusion (rows = gold, columns = prediction) and balanced accuracy (a one-class predictor ≈ "
                  f"{1 / max(len(conf[0]['confusion']['rows']), 1):.2f}):", ""]
        cols = conf[0]["confusion"]["cols"]
        nm = lambda c: f"{c} ({names[c]})" if c in names else c  # noqa: E731
        lines += ["| arm | gold | " + " | ".join(nm(c) for c in cols) + " | balanced acc [95% CI] |",
                  "|" + "---|" * (len(cols) + 3)]
        for r in conf:
            cm = r["confusion"]
            for j, g in enumerate(cm["rows"]):
                lines.append(f"| {r['label'] if j == 0 else ''} | {nm(g)} | "
                             + " | ".join(str(cm["matrix"][g].get(c, 0)) for c in cols)
                             + f" | {_s(r['balanced_acc'], False) if j == 0 else ''} |")
        lines.append("")
    if res.get("notes"):
        lines += ["Notes: " + "; ".join(res["notes"]), ""]
    return lines


def gate_line(res: dict) -> str:
    if res.get("gate") == "pending" or res.get("status") != "ok":
        st = res.get("status", "pending")
        if st == "ok":
            st = "pending (" + ", ".join(p["label"] for p in res.get("pending", [])) + " missing)"
        return f"{res['bench']:28s} {res['pair']}  " + (st if st.startswith("pending") else f"pending ({st})")
    return (f"{res['bench']:28s} {res['pair']}  B − A = {_s(res['b_minus_a'])}  {n_label(res)}, {res['clusters']} "
            f"{res['noun']}  → {res['gate']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/reason_ci.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("benches", nargs="+")
    ap.add_argument("--pair", required=True, help="A-B, e.g. 1.7B-8B")
    ap.add_argument("--native-gate", action="store_true", help="only B - A (paired, clustered); 'no headroom' if n.s.")
    ap.add_argument("--cfgs", help="sweep cfg JSON {pair: {method: {generic: rc-.., task:<bench>: rc-..}}}; LoRA arms: "
                                   "{pair: {lora_r3: {task:<bench>: lora:<name>}}}")
    ap.add_argument("--map", action="append", default=[], help="'<method> <generic|task>=<cfg>' (repeatable)")
    ap.add_argument("--examples", type=int, default=None, help="score the first N items (default: common prefix)")
    ap.add_argument("--first-max-new", type=int, default=FIRST_MAX_NEW)
    ap.add_argument("--seed", type=int, default=0, help="generation seed of the result files")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    ap.add_argument("--json", help="also write every number as JSON here")
    a = ap.parse_args(argv)
    results = []
    for bench in a.benches:
        if a.native_gate:
            res = native_gate(bench, a.pair, examples=a.examples, n_boot=a.n_boot, boot_seed=a.boot_seed,
                              first_max_new=a.first_max_new, seed=a.seed)
            print(gate_line(res), flush=True)
        else:
            maps = None
            if a.cfgs:
                maps = maps_from_cfgs(json.loads(Path(a.cfgs).read_text()), a.pair, bench)
            if a.map:
                maps = (maps or []) + parse_map_args(a.map)
            res = analyze_think(bench, a.pair, maps, examples=a.examples, n_boot=a.n_boot, boot_seed=a.boot_seed,
                                first_max_new=a.first_max_new, seed=a.seed)
            print("\n".join(render(res)), flush=True)
        results.append(res)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(results, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
