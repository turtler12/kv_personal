"""Fixture result trees for the scoring / analysis tests (agent I): result RowLogs and score files written exactly where
``kvt.analysis.results`` derives them from the real configs (``configs/``)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from kvt.analysis.results import SCORE_KEY_FIELDS, result_base, score_path
from kvt.config.keys import arm_fields, result_key
from kvt.config.load import load_globals
from kvt.config.schema import BackendId, EvalSpec, ModelSpec
from kvt.evals.base import RESULTS_FORMAT, SCORES_FORMAT, ArmId, ResultRow, ScoreRow
from kvt.store.rowlog import RowLog, shard_path

BENCH_VERSION = "vtest"
RULES = load_globals()


def row(id: str, *, doc: str = "d0", pass_: str = "first", text: str | None = "x<|im_end|>", finish: str | None = "stop",
        correct: bool | None = None, looped: bool = False, pred: str | None = None, gold: str | None = None,
        served: Mapping[str, str] | None = None, max_new: int | None = 4096, think_closed: bool = True) -> ResultRow:
    gen = finish is not None
    return ResultRow(id=id, doc=doc, arm="arm", pass_=pass_, pred=pred, gold=gold, correct=correct, score=None,  # type: ignore[arg-type]
                     finish=finish, looped=looped, think_closed=think_closed, think_tokens=0, gen_tokens=10 if gen else 0,  # type: ignore[arg-type]
                     prompt_tokens=100, context_tokens=80, max_new=max_new if gen else None, text=text if gen else None,
                     gen_ids=None, option_nll=None, option_mass=None, sampler="continuous-v1" if gen else None,
                     served=dict(served or {"gpu": "NVIDIA H200", "tf": "5.20.1", "torch": "2.9.1"}))


def native(model: str, label: str, kind: str = "native") -> ArmId:
    return ArmId(kind=kind, label=label, model=model, backend=BackendId(kind="hf"))  # type: ignore[arg-type]


def mapped(pair: str, source: str, receiver: str, *, label: str = "map:sup1k", digest: str = "0123456789abcdef",
           key: str = "fedcba9876543210") -> ArmId:
    return ArmId(kind="mapped", label=label, model=receiver, backend=BackendId(kind="hf"), source=source, pair=pair,
                 map_digest=digest, map_dtype="bf16", map_run_key=key)


def header(spec: EvalSpec, arm: ArmId, models: Mapping[str, ModelSpec], *, gpu: str = "NVIDIA H200",
           commit: str = "dd434e7e", shard: int | None = None, n_shards: int = 1) -> dict[str, object]:
    af = arm_fields(arm, models)
    return {"format": RESULTS_FORMAT,
            "result_key": result_key(spec=spec, bench_version=BENCH_VERSION, items="eval", arm=af,
                                     sampling=models[arm.model].sampling, rules=RULES),
            "eval_id": spec.id, "bench": spec.bench, "bench_version": BENCH_VERSION, "items": "eval",
            "protocol": spec.protocol(), "arm": af, "arm_label": arm.label, "shard": shard, "n_shards": n_shards,
            "code_commit": commit, "env": {"gpu": gpu, "tf": "5.20.1", "torch": "2.9.1", "host": "pod-1"},
            "served_pin": None, "created": "2026-10-20T01:02:03Z"}


def write_result(root: Path, spec: EvalSpec, arm: ArmId, models: Mapping[str, ModelSpec], rows: Iterable[ResultRow],
                 *, shard: int | None = None, n_shards: int = 1, **kw: str) -> Path:
    """Write rows to the arm's result file (or one shard of it); returns the BASE path."""
    base = result_base(spec, arm, models=models, rules=RULES, bench_version=BENCH_VERSION, root=root)
    path = base if shard is None else shard_path(base, shard)
    with RowLog(path, header(spec, arm, models, shard=shard, n_shards=n_shards, **kw)) as log:
        for r in rows:
            log.append(r.to_json())
    return base


def write_scores(base: Path, scorer: str, rows: Sequence[ScoreRow], *, lock: str | None = None) -> Path:
    path = score_path(base, scorer)
    head = {"format": SCORES_FORMAT, "result_key": base.name.removesuffix(".jsonl"), "scorer": scorer,
            "harness_lock": lock, "settings": dict(RULES.scorers.get(scorer.split("@")[0], {})),
            "created": "2026-10-20T01:02:03Z"}
    with RowLog(path, head, key_fields=SCORE_KEY_FIELDS) as log:
        for r in rows:
            log.append(r.to_json())
    return path


def link_venv(env: Path) -> Path:
    """A scorer environment whose ``venv`` is the repo's own .venv (symlinked; tests only)."""
    env.mkdir(parents=True, exist_ok=True)
    venv = Path(__file__).resolve().parents[2] / ".venv"
    if not venv.exists():          # a synced test tree (podtest): the running interpreter's venv
        import sys

        venv = Path(sys.prefix)
    (env / "venv").symlink_to(venv, target_is_directory=True)
    return env
