"""A stage-2 multichat row (kvt/data/multichat.py ``stage2_rows``; D43) is laid out EXACTLY like an MRCR v2 eval
prompt (``kvt.evals.protocol.build_prompt`` on an item whose history = the row's messages and whose question = the
row's final user turn): the same ids, the history (markers included) = the mapped prefix (``context_len``), the final
user turn + assistant opening native, the receiver's chat head native under ``mapped = "context_only"`` (D27 / D28).
Needs the receivers' tokenizer files in the local HF cache (skipped otherwise)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from g_data_util import PROMPT_PROV, tokenizer, write_pin, write_prompt_set

from kvt.config.load import load_evals, load_model
from kvt.config.schema import SelfStudyData
from kvt.data import multichat as MC
from kvt.data.examples import selfstudy_prompts
from kvt.data.prompts import load_prompt_set
from kvt.evals.base import BenchItem
from kvt.evals.protocol import build_prompt
from kvt.models import chat
from kvt.models.chat import Message as M

HIST = [{"role": "user", "content": "Write a haiku about the sea."},
        {"role": "assistant", "content": "Waves fold into foam,\nsalt wind combs the quiet dunes,\ngulls write on the tide."},
        {"role": "user", "content": "Now one about mountains, please. "},
        {"role": "assistant", "content": "Stone shoulders in cloud,\nsnow keeps the oldest silence,\npines lean into dawn."}]


@pytest.mark.parametrize("kind", ["followup", "refer"])
@pytest.mark.parametrize("model", ["qwen3-8b", "gemma-4-31b", "mistral-128b", "qwen3.8-27b"])
def test_multichat_row_is_an_mrcr_v2_prompt(roots: Path, tmp_path: Path, model: str, kind: str) -> None:
    receiver, tok = load_model(model), tokenizer(model)
    ask = ("And a last one about the desert at night." if kind == "followup"
           else dict(MC.REFER_TEMPLATES)["repeat"].format(nth=MC.ordinal(2)))
    cfg_root = tmp_path / "configs"
    rows = [{"id": f"web:{i}", "family": "web", "thinking": False, "context": f"Paragraph {i}. " * 20,
             "instruction": "Summarize the text above."} for i in range(3)] \
        + [{"id": f"multichat:wildchat:{i}#2", "family": "multichat", "thinking": False, "context": "x",
            "instruction": ask} for i in range(3)]
    write_prompt_set(roots, cfg_root, "mc", rows)
    path = roots / "data" / "mc" / "contexts.jsonl"
    pin_rows = [json.loads(x) for x in path.read_text().splitlines()]
    for r in pin_rows:
        if r["family"] == "multichat":
            r["context"], r["messages"] = "", HIST
    write_pin(roots, "mc", pin_rows, provenance=dict(PROMPT_PROV), file="contexts.jsonl")
    pset = load_prompt_set("mc", root=cfg_root)
    data = SelfStudyData(prompts="mc", mapped="context_only", n_train=3, n_heldout=3, prompt_cap=8000,  # type: ignore[arg-type]
                         context_len=9000, answers_cap=64)
    built = selfstudy_prompts(data, pset, receiver, tok)
    ex = next(e for e in (*built.train, *built.heldout) if e.id.startswith("multichat:"))
    spec = load_evals().evals["mrcr@off"]
    item = BenchItem(id="x", doc="d", context="", question=ask, options=(), gold="", meta={},
                     history=tuple(M(m["role"], m["content"]) for m in HIST))
    p = build_prompt(spec, item, receiver, tok, qonly=False)
    fmt = chat.for_spec(receiver, tok)
    tail = chat.tail_ids(fmt, tok, bool(ex.thinking))
    assert not p.thinking and not ex.thinking
    assert list(p.ids) == [*ex.prefix, *ex.cont, *tail]                  # identical ids
    assert p.context_len == len(ex.prefix)                                # history (with its markers) = mapped
    assert list(ex.prefix[: ex.head]) == chat.encode(tok, fmt.head_for(False)) and ex.head > 0   # head native (D27)
    assert list(ex.cont) == chat.encode(tok, fmt.user_open + ask)         # the final user turn native
