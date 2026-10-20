"""DECISIONS #16: ``configs/prompts/generic-selfstudy-v1.toml`` + its contexts pin reproduce every stored legacy prompt
of ``~/kvt_data_ref/kvt/reasoning_corpus/generic-selfstudy-v1.jsonl`` byte for byte (the Qwen3 ``prefix`` = chat head +
assembled user text), with the same per-row thinking flags. The contexts pin is converted from that
file (``contexts_from_legacy``, the SCHEMAS.md section 13 pin build), so this pins the TOML's templates, the
assignment rule and the assembly."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from g_data_util import write_pin

from kvt.config.load import load_model, load_prompts, to_dict
from kvt.data.prompts import contexts_from_legacy, load_prompt_set
from kvt.models.chat import for_spec

REF = Path.home() / "kvt_data_ref" / "kvt" / "reasoning_corpus" / "generic-selfstudy-v1.jsonl"


def test_generic_selfstudy_v1_equals_legacy(roots) -> None:
    if not REF.exists():
        pytest.skip(f"{REF} not on this node")
    payload = REF.read_bytes()
    cfg = load_prompts("generic-selfstudy-v1")
    assert hashlib.sha256(payload).hexdigest() == cfg.provenance.derived_from["sha256"]
    legacy = [json.loads(x) for x in payload.split(b"\n") if x.strip()]
    head = for_spec(load_model("qwen3-8b")).head
    write_pin(roots, cfg.contexts.pin, contexts_from_legacy(cfg, legacy, head), provenance=to_dict(cfg.provenance),
              file=cfg.contexts.file)
    pset = load_prompt_set("generic-selfstudy-v1")
    assert [r.id for r in pset.rows] == [r["id"] for r in legacy] and len(pset.rows) == 1380
    bad = [r.id for r, old in zip(pset.rows, legacy, strict=True)
           if head + r.context + r.instruction != old["prefix"] or r.thinking != old["thinking"]]
    assert bad == []
