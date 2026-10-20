"""Legacy policy answers -> answer sets. The local group stores were written by the OLD code (``mixed_thinking_requests``
+ ``policy_store_path`` over real Qwen3-8B token ids); the new prompt builder must reproduce the store FILE NAME keys
(exact old prompt ids, seeds, sampling, stop ids and caps) or the conversion fails. The GLM contract is converted
into a legacy multi-provider set with prompt-order seeds."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from kvt.config.keys import h16, plain
from kvt.config.load import load_endpoints, load_model, load_pair
from kvt.config.schema import BackendId, Sampling
from kvt.data.base import PromptRow, PromptSet
from kvt.data.prompts import prompt_sha
from kvt.gen.answers import plan_header, prompt_ids
from kvt.migrate import answers as A
from kvt.store.rowlog import read_rowlog
from tests.migrate.k_fixtures import LEGACY, expect

SAMPLING = {"think": Sampling(temperature=0.6, top_p=0.95, top_k=20),
            "nothink": Sampling(temperature=0.7, top_p=0.8, top_k=20)}


def _tok(name: str):  # noqa: ANN202
    from huggingface_hub import constants

    from kvt.models import registry

    try:
        return registry.load_tokenizer(load_model(name), cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"{name} tokenizer files not cached: {type(e).__name__}")


def _prompt_set(rows: list[dict]) -> PromptSet:
    prs = tuple(PromptRow(**r) for r in rows)
    return PromptSet(name="generic-selfstudy-v1", sha=prompt_sha(prs), rows=prs)


def _convert(rows: list[dict] | None = None) -> A.MigratedSet:
    receiver = load_model("qwen3-8b")
    return A.convert_group_stores(receiver=receiver, tok=_tok("qwen3-8b"),
                                  prompt_set=_prompt_set(rows or expect()["policy"]["rows"]),
                                  store_dir=LEGACY / "policy_answers" / "8B" / "cap40", cap=40, sampling=SAMPLING,
                                  served={"revision": receiver.revision})


def test_group_stores_reproduce_the_old_store_keys() -> None:
    ms = _convert()
    h = ms.header
    assert h.index_rule == "legacy_fit_order(n_train=4,n_heldout=2)"
    assert ms.seed_index == {"row-2": 0, "row-3": 1, "row-4": 2, "row-5": 3, "row-0": 4, "row-1": 5}
    assert list(h.tail_ids["think"]) == expect()["policy"]["tails"]["think"]
    assert list(h.tail_ids["nothink"]) == expect()["policy"]["tails"]["nothink"]
    assert [r.rid for r in ms.rows] == [f"row-{i}" for i in range(6)]
    for r in ms.rows:
        assert r.thinking == (int(r.rid[-1]) % 2 == 0)
        assert (r.finish == "stop") == (r.ids[-1] in h.stop_ids)
        assert len(r.ids) <= h.cap - len(h.tail_ids["think" if r.thinking else "nothink"])
    receiver = load_model("qwen3-8b")
    planned = plan_header(receiver, BackendId(kind="hf"), prompt_set=h.prompt_set, prompt_sha=h.prompt_sha, cap=40,
                          sampling=SAMPLING, index_rule=h.index_rule, tok=_tok("qwen3-8b"))
    assert replace(planned, created="", notes=()) == replace(h, created="", notes=())


def test_changed_prompt_is_refused() -> None:
    rows = [dict(r) for r in expect()["policy"]["rows"]]
    rows[3]["context"] += " (edited)"
    with pytest.raises(A.AnswerMigrationError, match="store key"):
        _convert(rows)


def test_write_set(tmp_path: Path) -> None:
    ms = _convert()
    base = A.write_set(ms, root=tmp_path)
    head, rows = read_rowlog(base / "rows.jsonl")
    assert head["answers_key"] == ms.header.answers_key and len(rows) == 6
    assert rows["row-2"]["prompt_sha"] == ms.rows[2].prompt_sha
    idx = json.loads((base / "index_map.json").read_text())
    assert idx["seed_index"]["row-0"] == 4
    A.write_set(ms, root=tmp_path)   # re-running is a no-op
    assert len(read_rowlog(base / "rows.jsonl")[1]) == 6
    assert json.loads((base / "header.json").read_text())["answers_key"] == ms.header.answers_key


def test_glm_contract_multi_provider(tmp_path: Path) -> None:
    tok = _tok("glm5.3")
    receiver = load_model("glm5.3")
    endpoints = load_endpoints()
    declared = load_pair("glm4.7-flash__glm5.3").backends.legacy["answers"]
    from kvt.models import chat

    fmt = chat.for_spec(receiver)
    tail = chat.tail_ids(fmt, tok, True)
    stop = sorted(chat.stop_ids(fmt, tok))
    rows = expect()["policy"]["rows"]
    turns = {str(i): [100 + i, 200 + i, stop[0]] if i % 2 else list(range(300, 300 + 40 - len(tail)))
             for i in range(len(rows))}
    contract = tmp_path / "glm5.3_cap1024.json"
    contract.write_text(json.dumps({"decode": "glm5.3", "chat_family": "glm5_high", "cont_len": 40, "rows": turns}))
    Path(str(contract) + ".manifest.json").write_text(json.dumps({
        "tail_ids": tail, "stop_ids": stop, "served_models": ["z-ai/glm-5.3-20260816"],
        "row_provider": {str(i): ("z-ai/fp8 (Z.AI)" if i < 3 else "sail-research/fp8 (SAIL)") for i in range(6)}}))
    ms = A.convert_glm_contract(receiver=receiver, tok=tok, prompt_set=_prompt_set(rows), contract=contract, cap=40,
                                sampling=SAMPLING, endpoints=endpoints, declared=declared)
    h = ms.header
    assert h.backend == A.legacy_backend(declared, endpoints)
    assert h.index_rule == "prompt_order" and h.seed_rule["fn"] == "provider"
    assert all(r.thinking for r in ms.rows)                       # GLM-5.3 thinking rule "always"
    assert ms.rows[0].finish == "length" and ms.rows[1].finish == "stop"
    assert ms.rows[4].served["provider"] == "sail-research"
    assert h.notes and "legacy-multi-provider" in h.notes[0]
    assert ms.rows[2].prompt_sha == h16(list(prompt_ids(h, _prompt_set(rows).rows[2], tok)))
    assert plain(h.backend)["kind"] == "legacy-multi-provider"
