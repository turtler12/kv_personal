"""task:<bench> doc sets equal the old ``task_corpus.documents`` by token id on the real frozen task files (golden
from ~/kvt_ref: length, sha, head and tail of every doc), the token-cap stop rule, and the count / length refusals."""

from __future__ import annotations

import hashlib
import json

import pytest
from g_data_util import RULES, golden

from kvt.config.load import load_model
from kvt.config.schema import DocSetConfig
from kvt.data.corpora import stage1_docs
from kvt.data.sources import TaskSource
from kvt.models.chat import for_spec

GOLD = golden("task_docs")


def sha(ids) -> str:  # noqa: ANN001
    return hashlib.sha256(json.dumps([int(i) for i in ids], separators=(",", ":")).encode()).hexdigest()[:16]


def cfg(bench: str, n_train: int, n_select: int, **kw) -> DocSetConfig:
    base = {"source": "task", "name": bench, "families": {}, "n_train": n_train, "n_select": n_select,
            "context_len": 32768, "stride": 1, "scan_limit": 0, "token_cap": 6_553_600}
    return DocSetConfig(**{**base, **kw})


@pytest.mark.parametrize("bench", sorted(GOLD))
def test_task_docs_equal_old(task_hot, qwen_tok, bench) -> None:
    g = GOLD[bench]
    ds = stage1_docs(cfg(bench, len(g["train"]), len(g["val"])), load_model("qwen3-1.7b"), load_model("qwen3-8b"),
                     qwen_tok, RULES.docs)
    for docs, want in ((ds.train, g["train"]), (ds.select, g["val"])):
        got = [{"id": d.id, "n": len(d.ids), "sha": sha(d.ids), "head": list(d.ids[:8]), "tail": list(d.ids[-4:])}
               for d in docs]
        assert got == want
    capped = TaskSource(RULES.docs, for_spec(load_model("qwen3-8b"))).select(
        cfg(bench, len(g["capped_40000"]), len(g["val"]), token_cap=40_000), qwen_tok, ())
    assert [d.id for d in capped.train] == g["capped_40000"]


def test_task_refusals(task_hot, qwen_tok) -> None:
    g = GOLD["bamboo"]
    src = TaskSource(RULES.docs, for_spec(load_model("qwen3-8b")))
    with pytest.raises(ValueError, match="the config says"):
        src.select(cfg("bamboo", len(g["train"]) + 1, len(g["val"])), qwen_tok, ())
    with pytest.raises(ValueError, match="never truncated"):
        src.select(cfg("bamboo", len(g["train"]), len(g["val"]), context_len=1000), qwen_tok, ())
