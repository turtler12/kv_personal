"""One-knob sweeps over typed run configs (kvt/runconfig.py) -> validated points + queue job lines.

A sweep = a BASE RunConfig + ONE axis (a dotted field path) + values, plus optional COUPLINGS that the experiment
design requires (each one declared, named and printed -- never implicit):

    from kvt.sweeps import Sweep
    from kvt.runconfig import from_legacy_id
    base = from_legacy_id("kv_r16_d500_v2@fineweb-16k-s16")             # or a RunConfig built field by field
    sw = Sweep("kv-distill-docs", base, "learned.n_train", [200, 500, 1000],
               couplings=("fixed_passes_per_doc",))                      # more docs at the SAME epochs
    sw.check()          # raises unless every point differs from the base ONLY in the axis (+ declared couplings)
    print(sw.table())   # value | slug | samples | passes/doc ... and the held-fixed settings
    for line in sw.jobs(pairs=["1.7B-8B"], evals=["n2", "long_longhealth"]): print(line)   # tools/qmulti.py lines

Axes are any leaf of RunConfig: ``base.n_train``, ``base.context_len``, ``base.stride``, ``base.corpus``,
``learned.n_train``, ``learned.context_len``, ``learned.epochs``, ``learned.steps``, ...

Couplings (the owner's sweep rules):
* ``fixed_passes_per_doc`` -- scaling learned-stage docs keeps passes per doc fixed: KVLingo steps scale with
  ``learned.n_train`` (HeteroFold epochs are already per doc, so nothing changes there).
* ``fixed_base_samples`` -- equal-data context sweeps: ``base.n_train`` = base samples / samples per doc, so only the
  split between documents and tokens per document changes (the "context length or more data?" grid).
* ``draw_equals_context`` -- KVLingo distillation docs are drawn among docs reaching the context (D<k> references).
  At the base's own context a base with ``draw_len`` 0 keeps 0 (same eligibility, same docs -> its stored slot).
* ``fixed_learned_tokens`` -- equal-data learned-stage context sweeps: ``learned.n_train`` = the base's learned
  docs x context / the point's context (must divide exactly), so only docs vs tokens per doc changes. Combine with
  ``fixed_passes_per_doc`` (KVLingo: equal total distillation tokens processed) and ``draw_equals_context``.
Corpus swaps (``base.corpus``) move the learned stage too: HeteroFold calibrates on the base corpus, KVLingo distils on
the base corpus for domain / eval-matched pools and on FineWeb otherwise (``RunConfig.learned_corpus``, in the slug).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .runconfig import BaseFit, RunConfig, register, registry_root
from .registry import split_pair

NEEDLE_SCREEN = ["needle2s_1k", "needle2s_8k", "needle2s_16k", "needle2s_32k"]
NEEDLE_CONFIRM = ["needle2c_1k", "needle2c_2k", "needle2c_4k", "needle2c_8k", "needle2c_16k", "needle2c_32k"]
COUPLINGS = ("fixed_passes_per_doc", "fixed_base_samples", "draw_equals_context", "fixed_learned_tokens")


def get(rc: RunConfig, path: str) -> Any:
    obj: Any = rc
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def vary(rc: RunConfig, path: str, value: Any) -> RunConfig:
    """Copy of ``rc`` with the leaf at ``path`` set to ``value`` (store tag reset to the collision-proof one)."""
    head, _, leaf = path.rpartition(".")
    if not head:
        return dataclasses.replace(rc, **{leaf: value}, store_tag=None, legacy_id="", _preset="", _flags=())
    sub = getattr(rc, head)
    if sub is None:
        raise ValueError(f"{path}: the base run has no {head} stage")
    return dataclasses.replace(rc, **{head: dataclasses.replace(sub, **{leaf: value})}, store_tag=None,
                               legacy_id="", _preset="", _flags=())


def leaves(rc: RunConfig) -> dict[str, Any]:
    out = {f"base.{k}": v for k, v in dataclasses.asdict(rc.base).items()}
    if rc.learned is not None:
        out.update({f"learned.{k}": v for k, v in dataclasses.asdict(rc.learned).items()})
    for k in ("method", "ridge_lambda", "k_candidates", "kv_nu", "kv_center_ridge", "legacy_v1_doc_order", "seed"):
        out[k] = getattr(rc, k)
    return out


def diff(a: RunConfig, b: RunConfig) -> dict[str, tuple[Any, Any]]:
    la, lb = leaves(a), leaves(b)
    return {k: (la.get(k), lb.get(k)) for k in sorted(set(la) | set(lb)) if la.get(k) != lb.get(k)}


@dataclass
class Sweep:
    name: str
    base: RunConfig
    axis: str
    values: list[Any]
    couplings: tuple[str, ...] = ()
    notes: str = ""
    _points: list[RunConfig] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        bad = set(self.couplings) - set(COUPLINGS)
        if bad:
            raise ValueError(f"unknown couplings {bad}; known: {COUPLINGS}")
        get(self.base, self.axis)  # the axis must exist on the base run

    # -- points ---------------------------------------------------------------------------------------------
    def coupled(self) -> set[str]:
        out = set()
        if "fixed_passes_per_doc" in self.couplings and self.base.method == "ridge_distill":
            out.add("learned.steps")
        if "fixed_base_samples" in self.couplings:
            out.add("base.n_train")
        if "draw_equals_context" in self.couplings:
            out.add("learned.draw_len")
        if "fixed_learned_tokens" in self.couplings:
            out.add("learned.n_train")
        return out

    def point(self, value: Any) -> RunConfig:
        rc = vary(self.base, self.axis, value)
        if "fixed_learned_tokens" in self.couplings:
            if rc.learned is None:
                raise ValueError("fixed_learned_tokens needs a learned stage")
            tokens = self.base.learned.n_train * self.base.learned.context_len
            if tokens % rc.learned.context_len:
                raise ValueError(f"{self.axis}={value}: {tokens} learned tokens is not a whole number of "
                                 f"{rc.learned.context_len}-token docs")
            rc = vary(rc, "learned.n_train", tokens // rc.learned.context_len)
        if "fixed_passes_per_doc" in self.couplings and rc.method == "ridge_distill" and rc.learned is not None:
            steps = self.base.learned.passes_per_doc * rc.learned.n_train / rc.learned.eff_batch
            if abs(steps - round(steps)) > 1e-9:
                raise ValueError(f"{self.axis}={value}: fixed passes/doc needs {steps} steps (not an integer)")
            rc = vary(rc, "learned.steps", int(round(steps)))
        if "fixed_base_samples" in self.couplings:
            samples = self.base.base.samples
            per_doc = len(range(0, rc.base.context_len, rc.base.stride))
            if samples % per_doc:
                raise ValueError(f"{self.axis}={value}: {samples} samples is not a whole number of "
                                 f"{per_doc}-sample docs")
            rc = vary(rc, "base.n_train", samples // per_doc)
        if "draw_equals_context" in self.couplings:
            if not hasattr(rc.learned, "draw_len"):
                raise ValueError("draw_equals_context applies to KVLingo distillation only")
            same = rc.learned.context_len == self.base.learned.context_len and self.base.learned.draw_len == 0
            rc = vary(rc, "learned.draw_len", 0 if same else rc.learned.context_len)
        return self.base if not diff(self.base, rc) else rc  # the base's own point keeps its (legacy) store slot

    def points(self) -> list[RunConfig]:
        if not self._points:
            self._points = [self.point(v) for v in self.values]
        return self._points

    # -- validation -------------------------------------------------------------------------------------------
    def check(self) -> None:
        """Every point differs from the base ONLY in the axis and the declared couplings."""
        allowed = {self.axis} | self.coupled()
        for v, rc in zip(self.values, self.points()):
            extra = set(diff(self.base, rc)) - allowed
            if extra:
                raise ValueError(f"{self.name}: point {self.axis}={v} also changes {sorted(extra)} -- not one knob")
        keys = [rc.calib_key() for rc in self.points()]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{self.name}: two points share a store key")

    def held_fixed(self) -> dict[str, Any]:
        moving = {self.axis} | self.coupled()
        return {k: v for k, v in leaves(self.base).items() if k not in moving}

    def table(self) -> str:
        self.check()
        lines = [f"## sweep {self.name}: {self.axis} in {self.values}"
                 + (f" (couplings: {', '.join(self.couplings)})" if self.couplings else ""),
                 "", "| value | base samples | passes/doc | slug |", "|---|---|---|---|"]
        for v, rc in zip(self.values, self.points()):
            ppd = f"{rc.learned.passes_per_doc:.1f}" if hasattr(rc.learned, "passes_per_doc") else "-"
            lines.append(f"| {v} | {rc.base.samples} | {ppd} | {rc.slug()} |")
        lines += ["", "held fixed: " + ", ".join(f"{k}={v}" for k, v in self.held_fixed().items())]
        if self.notes:
            lines += ["", self.notes]
        return "\n".join(lines)

    # -- execution ----------------------------------------------------------------------------------------------
    def jobs(self, pairs: list[str], evals: list[str], *, examples: int, fit_device: str, eval_timeout: int = 3600,
             python: str = "uv run -q --project research/kv-transfer python") -> list[str]:
        """tools/qmulti.py job lines (``id<TAB>timeout<TAB>cmd``): one fit per point and pair, then the requested evals
        of that point (``examples`` questions per QA benchmark). Eval kinds: n2 (needle screen), n2c (needle confirm),
        long_<bench> (letters, ctx split), short_<bench> (option text). ``fit_device`` (e.g. "cuda:0" or "cpu") is
        passed to every fit: never mix CPU and GPU statistics inside one sweep.

        A point identical to an EXISTING run of the pair (same run_hash as a live config record in the store, e.g. the
        base point or any campaign fit) replays that run's legacy command + preset name, so its mapper AND eval rows
        (arm labels) are reused; other points run through their registered typed config (rc-<run_hash>). A legacy
        base whose historical slot holds a LEGACY-V1-DOC-ORDER fit (learned stage drawn before the 10-07 doc-order
        change) is re-fitted under the current order in a fresh rc- slot: replaying its preset would reuse (or collide
        with) the old-order mapper and silently add a second varied setting. Generate the lines on the machine that
        runs them (they read the store and embed the registry path)."""
        self.check()
        out = []
        for pair in pairs:
            a, b = split_pair(pair)
            existing = _live_records(a, b)
            v1_presets = _v1_presets(a, b)
            for rc in self.points():
                if rc._preset and rc._preset in v1_presets:
                    rc = dataclasses.replace(rc, store_tag=None, legacy_id="", _preset="", _flags=())
                rec = existing.get(rc.run_hash())
                if rec is not None and rec.get("calibration_preset"):  # reuse the stored run's slot + labels
                    flags = " ".join(rec.get("flags") or [])
                    fit_args = f"--map-method {rec['method']} --calibration {rec['calibration_preset']} {flags}".strip()
                    eval_args = f"--map-method {rec['method']} --calibration {rec['calibration_preset']}"
                    name = (rec.get("legacy_ids") or [rec.get("legacy_id") or rc.legacy_id or rec["calibration_preset"]])[0]
                elif rc._preset:  # the legacy base, not fitted for this pair yet: keep its historical slot
                    method, preset, flags = rc.learn_args()
                    fit_args = f"--map-method {method} --calibration {preset} {' '.join(flags)}".strip()
                    eval_args = f"--map-method {method} --calibration {preset}"
                    name = rc.legacy_id or preset
                else:
                    name = register(rc)
                    fit_args = eval_args = f"--run-config {registry_root() / (name + '.json')}"
                pre = f"export HF_DATASETS_OFFLINE=1; {python} -m kvt"
                out.append(f"{name}__fit__{pair}\t{fit_timeout(rc, b)}\t{pre} learn --prefill {a} --decode {b} {fit_args} "
                           f"--fit-device {fit_device}")
                for e in evals:
                    if e == "n2":
                        tail = f"--benchmarks {' '.join(NEEDLE_SCREEN)} --transfer-split ctx"
                    elif e == "n2c":
                        tail = f"--benchmarks {' '.join(NEEDLE_CONFIRM)} --transfer-split ctx"
                    elif e.startswith("long_"):
                        tail = f"--benchmarks {e[5:]} --option-format letters --transfer-split ctx --examples {examples}"
                    elif e.startswith("short_"):
                        tail = f"--benchmarks {e[6:]} --option-format text --examples {examples}"
                    else:
                        raise ValueError(f"unknown eval kind {e!r}")
                    out.append(f"{name}__{e}__{pair}\t{eval_timeout}\t{pre} evaluate-benchmark --prefill {a} "
                               f"--decode {b} {eval_args} {tail} --gpus all")
        return out


def _live_records(prefill: str, decode: str) -> dict[str, dict]:
    """run_hash -> config record of every LIVE (not archived) mapper slot of the pair (kvt/store.py config_path)."""
    from .store import pair_dir

    out: dict[str, dict] = {}
    d = pair_dir(prefill, decode)
    if not d.exists():
        return out
    for f in d.glob("selection-*.config.json"):
        try:
            rec = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if rec.get("run_hash") and not rec.get("legacy_v1_doc_order"):
            out.setdefault(rec["run_hash"], rec)
    return out


def _v1_presets(prefill: str, decode: str) -> set[str]:
    """Preset names of live slots of the pair holding a legacy-v1-doc-order fit (kvt/index.py statuses)."""
    from .store import pair_dir

    out: set[str] = set()
    d = pair_dir(prefill, decode)
    for f in (d.glob("selection-*.config.json") if d.exists() else ()):
        try:
            rec = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if rec.get("legacy_v1_doc_order") and rec.get("calibration_preset"):
            out.add(rec["calibration_preset"])
    return out


# bf16 weight bytes of the receivers (= kvt.reason.MODEL_BYTES; duplicated so this module stays torch-free)
_DECODE_BYTES = {"0.6B": 1.5e9, "1.7B": 4.1e9, "4B": 8.1e9, "8B": 16.4e9, "14B": 29.6e9, "32B": 65.6e9,
                 "ernie-0.3B": 0.72e9, "ernie-21B": 43.6e9}  # ERNIE: from the configs (0.3B tied embeddings; 21B MoE)


def fit_timeout(rc: RunConfig, decode: str | None = None) -> int:
    """Queue timeout (s) for one fit, scaled like the campaign's: KVLingo distillation >= 16k context ~1500 s per k
    tokens of context (32k -> ~13 h ceiling); HeteroFold calibration >= 16k ~ context/2 s; otherwise 4 h. All of these
    were sized for an 8B decode model: with ``decode`` given, a bigger receiver scales the timeout by its weight bytes
    relative to the 8B (14B x1.8, 32B x4.0; never below the 8B value)."""
    if rc.learned is not None and rc.learned.context_len >= 16384:
        per_k = rc.learned.context_len // 1024
        t = max(14400, 1500 * per_k) if rc.method == "ridge_distill" else max(14400, rc.learned.context_len // 2)
    else:
        t = 14400
    if decode is not None:
        t = int(t * max(1.0, _DECODE_BYTES.get(decode, _DECODE_BYTES["8B"]) / _DECODE_BYTES["8B"]))
    return t


def load_spec(d: dict[str, Any]) -> Sweep:
    """The Sweep of a spec dict (sweeps/*.json: name, base = {"legacy_id": ...} or a RunConfig dict, axis, values,
    couplings, notes)."""
    from .runconfig import from_legacy_id

    base = from_legacy_id(d["base"]["legacy_id"]) if "legacy_id" in d["base"] else RunConfig.from_dict(d["base"])
    return Sweep(d["name"], base, d["axis"], d["values"], tuple(d.get("couplings", ())), d.get("notes", ""))


def main(argv: list[str] | None = None) -> int:
    """python -m kvt.sweeps show|jobs <sweep.json>  (JSON: name, base (RunConfig dict or {"legacy_id": ...}),
    axis, values, couplings, pairs, evals)."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m kvt.sweeps")
    ap.add_argument("cmd", choices=["show", "jobs"])
    ap.add_argument("spec")
    args = ap.parse_args(argv)
    d = json.loads(Path(args.spec).read_text())
    sw = load_spec(d)
    if args.cmd == "show":
        print(sw.table())
    else:
        missing = [k for k in ("pairs", "evals", "examples", "fit_device") if k not in d]
        if missing:
            raise SystemExit(f"sweep spec needs {missing} (no defaults)")
        print("\n".join(sw.jobs(d["pairs"], d["evals"], examples=d["examples"], fit_device=d["fit_device"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["Sweep", "BaseFit", "vary", "diff", "leaves", "load_spec", "COUPLINGS"]
