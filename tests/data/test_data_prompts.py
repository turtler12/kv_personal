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


# the prompt_sha of every Qwen3 prompt set as its answer sets on the pod recorded it (policy/*/header.json): the chat
# row history field (lily-merge decision 6b) re-keys nothing (rows without a history hash as before)
PROMPT_SHAS = {"generic-selfstudy-v1": "7ddff239c36d1cb5", "generic-selfstudy-L32k-qwen3-v1": "b7fb64d4c0fcd28d",
               "generic-selfstudy-chain-qwen3-v1": "7eddbab1e26ddfbc",
               "generic-selfstudy-copy-qwen3-v1": "47946aba19f872d0",
               "generic-selfstudy-tasks-qwen3-v1": "7b3935e9648e7461",
               "generic-selfstudy-tasks-qwen3-v2": "c1e8fb4f922162b1",
               # lily-merge track C (built on the pod 2026-10-23; the Qwen3.8 set's contexts equal the Qwen3.5 set's)
               "generic-selfstudy-v2-mistral-128b": "2ce700c871ec4a13", "generic-selfstudy-v2-glm5.3": "7f66d2f6fa62bd1c",
               "generic-selfstudy-v2-qwen3.5": "754e1c0792512e6a", "generic-selfstudy-v2-qwen3.8": "754e1c0792512e6a",
               "generic-selfstudy-tasks-qwen3-v3": "f87d5d1977ff8c5a"}


@pytest.mark.parametrize("name", sorted(PROMPT_SHAS))
def test_prompt_sha_goldens_on_the_real_pins(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    real = os.environ.get("KVT_TEST_REAL_HOT")
    if real is None or not (Path(real) / "data" / name).is_dir():
        pytest.skip("KVT_TEST_REAL_HOT (a hot root with the real prompt-set pins) not set")
    monkeypatch.setenv("KVT_HOT", real)
    assert load_prompt_set(name).sha == PROMPT_SHAS[name]
