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
* ``draw_equals_context`` -- learned-stage docs are drawn among docs reaching the context (D<k> references).
Corpus swaps (``base.corpus``) carry the learned stage's corpus along by construction (it always uses the base corpus).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .runconfig import BaseFit, RunConfig, register, registry_root

NEEDLE_SCREEN = ["needle2s_1k", "needle2s_8k", "needle2s_16k", "needle2s_32k"]
NEEDLE_CONFIRM = ["needle2c_1k", "needle2c_2k", "needle2c_4k", "needle2c_8k", "needle2c_16k", "needle2c_32k"]
COUPLINGS = ("fixed_passes_per_doc", "fixed_base_samples", "draw_equals_context")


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
        return out

    def point(self, value: Any) -> RunConfig:
        rc = vary(self.base, self.axis, value)
        if "fixed_passes_per_doc" in self.couplings and rc.method == "ridge_distill" and rc.learned is not None:
            b = self.base.learned
            steps = b.steps * rc.learned.n_train / b.n_train
            if steps != int(steps):
                raise ValueError(f"{self.axis}={value}: fixed passes/doc needs {steps} steps (not an integer)")
            rc = vary(rc, "learned.steps", int(steps))
        if "fixed_base_samples" in self.couplings:
            samples = self.base.base.samples
            per_doc = len(range(0, rc.base.context_len, rc.base.stride))
            if samples % per_doc:
                raise ValueError(f"{self.axis}={value}: {samples} samples is not a whole number of "
                                 f"{per_doc}-sample docs")
            rc = vary(rc, "base.n_train", samples // per_doc)
        if "draw_equals_context" in self.couplings and rc.learned is not None:
            rc = vary(rc, "learned.draw_len", rc.learned.context_len)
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
    def jobs(self, pairs: list[str], evals: list[str], *, python: str = "uv run -q --project research/kv-transfer python",
             fit_timeout: int = 14400, eval_timeout: int = 3600) -> list[str]:
        """tools/qmulti.py job lines (``id\\ttimeout\\tcmd``): one fit per point and pair (via the registered run
        config), then the requested evals of that point. Eval kinds: n2 (needle screen), n2c (needle confirm),
        long_<bench> (letters, ctx split), short_<bench> (option text)."""
        self.check()
        out = []
        for rc in self.points():
            name = register(rc)
            cfg_path = registry_root() / f"{name}.json"
            for pair in pairs:
                a, b = pair.split("-")
                pre = f"export HF_DATASETS_OFFLINE=1; {python} -m kvt"
                out.append(f"{name}__fit__{pair}\t{fit_timeout}\t{pre} learn --prefill {a} --decode {b} "
                           f"--run-config {cfg_path}")
                for e in evals:
                    if e == "n2":
                        tail = f"--benchmarks {' '.join(NEEDLE_SCREEN)} --transfer-split ctx"
                    elif e == "n2c":
                        tail = f"--benchmarks {' '.join(NEEDLE_CONFIRM)} --transfer-split ctx"
                    elif e.startswith("long_"):
                        tail = f"--benchmarks {e[5:]} --option-format letters --transfer-split ctx --examples 500"
                    elif e.startswith("short_"):
                        tail = f"--benchmarks {e[6:]} --option-format text --examples 500"
                    else:
                        raise ValueError(f"unknown eval kind {e!r}")
                    out.append(f"{name}__{e}__{pair}\t{eval_timeout}\t{pre} evaluate-benchmark --prefill {a} "
                               f"--decode {b} --run-config {cfg_path} {tail} --gpus all")
        return out


def main(argv: list[str] | None = None) -> int:
    """python -m kvt.sweeps show|jobs <sweep.json>  (JSON: name, base (RunConfig dict or {"legacy_id": ...}),
    axis, values, couplings, pairs, evals)."""
    import argparse

    from .runconfig import from_legacy_id

    ap = argparse.ArgumentParser(prog="python -m kvt.sweeps")
    ap.add_argument("cmd", choices=["show", "jobs"])
    ap.add_argument("spec")
    args = ap.parse_args(argv)
    d = json.loads(Path(args.spec).read_text())
    base = from_legacy_id(d["base"]["legacy_id"]) if "legacy_id" in d["base"] else RunConfig.from_dict(d["base"])
    sw = Sweep(d["name"], base, d["axis"], d["values"], tuple(d.get("couplings", ())), d.get("notes", ""))
    if args.cmd == "show":
        print(sw.table())
    else:
        print("\n".join(sw.jobs(d.get("pairs", ["1.7B-8B"]), d.get("evals", ["n2"]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["Sweep", "BaseFit", "vary", "diff", "leaves", "COUPLINGS"]
