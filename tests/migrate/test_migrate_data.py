"""``kvt migrate`` kind ``data``: the legacy built self-study file becomes the contexts pin of
``configs/prompts/generic-selfstudy-v1.toml`` that ``kvt.data.prompts.load_prompt_set`` reads (pin manifest, sha and
provenance checked), reproducing every legacy prompt byte for byte. Needs the reference copy of the volume."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from kvt import paths
from kvt.config.load import load_model
from kvt.data.prompts import load_prompt_set
from kvt.migrate import driver
from kvt.migrate.spec import load_manifest
from kvt.models.chat import for_spec

REF = Path.home() / "kvt_data_ref" / "kvt"


def test_prompt_set_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    man = load_manifest()
    (ps,) = man.prompt_sets
    if not (REF / ps.path).exists():
        pytest.skip(f"{REF / ps.path} not on this node")
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    man = dataclasses.replace(man, legacy_root=REF, studies=(), answers=(), stats=(), spots=())
    rep = driver.run("apply", ["data"], manifest=man, out_root=paths.hot_root(), mirror=False)
    assert [e["status"] for e in rep["data"]] == ["ok"], rep
    pset = load_prompt_set(ps.name)
    legacy = [json.loads(x) for x in (REF / ps.path).read_bytes().split(b"\n") if x.strip()]
    head = for_spec(load_model(ps.head_model)).head
    assert [head + r.context + r.instruction for r in pset.rows] == [r["prefix"] for r in legacy]
    rep = driver.run("verify", ["data"], manifest=man, out_root=paths.hot_root(), mirror=False)
    assert [e["status"] for e in rep["data"]] == ["ok"]
