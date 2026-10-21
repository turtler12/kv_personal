"""rekey_results.py on a fixture tree: old-id result stems (base + shard + scores, with sidecars) are re-keyed to
exactly the path / key / header the NEW kvt code plans (``kvt.config.keys.result_key`` + ``kvt.paths.result_rel``),
rows unchanged; a dry run writes nothing; the originals are archived, never deleted; a header written under another
key rule, or a protocol the new registry does not reproduce, is refused. Run on the pod:
``python -m pytest scratchpads/cleanup/migrate_data/test_rekey_results.py``."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import pytest

from kvt import paths
from kvt.config.keys import plain, result_globals, result_key
from kvt.config.load import load_evals, load_globals

sys.path.insert(0, str(Path(__file__).parent))
import rekey_results as R  # noqa: E402

REG = load_evals()
RULES = load_globals()
ARM = {"kind": "native", "model": {"hf_id": "Qwen/Qwen3-8B", "revision": "x"}, "backend": {"kind": "hf"}}


def _line(obj: dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def _put(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.with_name(path.name + ".sha256").write_text(f"{hashlib.sha256(data).hexdigest()}  {path.name}\n")


def _old_stem(root: Path, old: str, *, protocol: dict | None = None) -> tuple[str, bytes]:
    """An old-id result stem as the old code wrote it: header (key over the OLD id), a shard, a score file."""
    spec = REG.evals[R.OLD2NEW[old]]
    header = {"format": "kvt-results-v1", "result_key": "", "eval_id": old, "bench": spec.bench, "bench_version": "v1",
              "items": "eval" if spec.mode != "traces" else "task_train",
              "protocol": protocol or spec.protocol(), "arm": ARM, "arm_label": "native:qwen3-8b", "shard": None,
              "n_shards": 1, "globals": plain(RULES.part(*result_globals(spec)))}
    key = R.result_key(header, old)
    header["result_key"] = key
    rows = _line({"rid": "a|first", "id": "a", "text": "x"}) + _line({"rid": "b|first", "id": "b", "text": "y"})
    d = root / "results" / old / "native" / "qwen3-8b"
    _put(d / f"{key}.jsonl", _line({"header": header}) + rows)
    _put(d / f"{key}.shard0.jsonl", _line({"header": {**header, "shard": 0}}) + rows)
    if spec.scorer is not None:
        _put(d / f"{key}.scores" / "letter@v1.jsonl",
             _line({"header": {"format": "kvt-scores-v1", "result_key": key, "scorer": "letter@v1"}}) + rows)
    return key, rows


def _planned(new_id: str, items: str) -> str:
    """What the NEW code plans for this (eval, arm): its result key."""
    spec = REG.evals[new_id]
    return result_key(spec=spec, bench_version="v1", items=items, arm=ARM, rules=RULES)   # type: ignore[arg-type]


@pytest.mark.parametrize("old", ["arc", "zebralogic", "quality_off", "deveval", "zebralogic_cot", "quality_traces"])
def test_rekey_to_what_the_new_code_plans(tmp_path: Path, old: str) -> None:
    key, rows = _old_stem(tmp_path, old)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file())
    dry = R.convert(tmp_path, apply=False, registry=REG)
    assert not dry.refused and dry.stems == 1 and dry.moves
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()) == before   # nothing written
    rep = R.convert(tmp_path, apply=True, registry=REG)
    assert not rep.refused and len(rep.moves) == len(dry.moves)
    new_id = R.OLD2NEW[old]
    spec = REG.evals[new_id]
    items = "eval" if spec.mode != "traces" else "task_train"
    new_key = _planned(new_id, items)
    base = tmp_path / paths.result_rel(new_id, "native/qwen3-8b", new_key)
    for f in (base, base.with_name(f"{new_key}.shard0.jsonl")):
        data = f.read_bytes()
        header = json.loads(data.split(b"\n", 1)[0])["header"]
        assert (header["eval_id"], header["result_key"]) == (new_id, new_key) and data.split(b"\n", 1)[1] == rows
        assert f.with_name(f.name + ".sha256").read_text() == f"{hashlib.sha256(data).hexdigest()}  {f.name}\n"
    if spec.scorer is not None:
        sc = base.with_name(f"{new_key}.scores") / "letter@v1.jsonl"
        assert json.loads(sc.read_bytes().split(b"\n", 1)[0])["header"]["result_key"] == new_key
    assert not (tmp_path / "results" / old).exists()                                       # old tree emptied
    archived = tmp_path / R.ARCHIVE / "results" / old / "native" / "qwen3-8b" / f"{key}.jsonl"
    assert archived.exists() and archived.with_name(f"{key}.jsonl.sha256").exists()       # never deleted
    assert R.convert(tmp_path, apply=True, registry=REG).moves == []                       # idempotent


def test_refusals(tmp_path: Path) -> None:
    key, _ = _old_stem(tmp_path, "arc")
    f = tmp_path / "results" / "arc" / "native" / "qwen3-8b" / f"{key}.jsonl"
    data = f.read_bytes()
    _put(f, data.replace(b'"bench_version":"v1"', b'"bench_version":"v2"', 1))           # key no longer recomputes
    rep = R.convert(tmp_path, apply=True, registry=REG)
    assert rep.moves == [] and "does not recompute" in rep.refused[0][1]
    other = tmp_path / "o"
    spec = REG.evals["arc@off"]
    _old_stem(other, "arc", protocol={**spec.protocol(), "seed": 1})                     # not the new registry's
    rep = R.convert(other, apply=True, registry=REG)
    assert rep.moves == [] and "another bench / protocol" in rep.refused[0][1]
    third = tmp_path / "g"
    _old_stem(third, "arc")
    loop = dataclasses.replace(RULES, evals=dataclasses.replace(RULES.evals, context_cap=1))
    rep = R.convert(third, apply=True, registry=REG, rules=loop)                     # generated under other globals
    assert rep.moves == [] and "globals sections differ" in rep.refused[0][1]


def test_registry_reproduces_every_old_protocol() -> None:
    """Every old id has a new eval (the converter's precondition); the dataset / think axes are the new id's."""
    for new in R.OLD2NEW.values():
        spec = REG.evals[new]
        dataset, _, mode = new.partition("@")
        assert spec.dataset == dataset and (mode == "traces") == (spec.mode == "traces")
        if mode != "traces":
            assert spec.think == mode
    assert dataclasses.is_dataclass(spec)


def test_shards_only_stem_and_leftover_tmp(tmp_path: Path) -> None:
    """A stem still being written (shards + scores, no base file yet) converts from a shard's header; a writer's
    ``.tmp`` file is reported once and left alone."""
    key, _ = _old_stem(tmp_path, "zebralogic")
    d = tmp_path / "results" / "zebralogic" / "native" / "qwen3-8b"
    (d / f"{key}.jsonl").unlink()
    (d / f"{key}.jsonl.sha256").unlink()
    (d / f".{key}.shard1.jsonl.sha256.host.1.tmp").write_text("x")
    rep = R.convert(tmp_path, apply=True, registry=REG)
    assert not rep.refused and len(rep.moves) == 2 and len(rep.left) == 1
    new_key = _planned("zebralogic@on", "eval")
    base = tmp_path / paths.result_rel("zebralogic@on", "native/qwen3-8b", new_key)
    assert base.with_name(f"{new_key}.shard0.jsonl").exists()
    assert (base.with_name(f"{new_key}.scores") / "letter@v1.jsonl").exists()
