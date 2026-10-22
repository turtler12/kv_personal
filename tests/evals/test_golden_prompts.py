"""Item ids, order, clusters, gold letters and prompt token ids equal the OLD loaders (golden files written by
``tests/golden/H-evals/capture_old.py`` from ~/kvt_ref). Real data from this node's caches (``data_env``); benches
whose data is not cached here (HellaSwag, PIQA, ARC, QMSum, DevEval, BCB) are listed in ``MISSING.json`` and run on
the pod."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from h_evals_util import RULES, tokenizer

from kvt.config.load import load_evals, load_model
from kvt.evals.benches import bench
from kvt.evals.protocol import build_prompt, eval_items

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "H-evals"
TOKENIZER_MODEL = {"qwen3": "qwen3-8b", "mistral3": "mistral-128b", "ernie4_5": "ernie-21b"}

LONG = {"quality_d50q10": "quality", "contractnli_d50q10": "contractnli", "bamboo_paperqa_16k": "bamboo",
        "longhealth_test": "longhealth", "longbench2_28k": "longbench2"}
# (golden file, eval id, item set, qonly)
CASES = [(f"letters_{b}_qwen3", f"{e}@off", "eval", False) for b, e in LONG.items()]
CASES += [(f"chat_{b}_think_qwen3", f"{e}@on", "eval", False) for b, e in LONG.items()]
CASES += [("letters_quality_d50q10_mistral3", "quality@off", "eval", False),
          ("letters_quality_d50q10_ernie4_5", "quality@off", "eval", False),
          ("letters_quality_d50q10_qonly_qwen3", "quality@off", "eval", True),
          ("chat_quality_d50q10_think_qonly_qwen3", "quality@on", "eval", True),
          ("chat_zebralogic_qwen3", "zebralogic@on", "eval", False),
          ("chat_zebralogic_cot_mistral3", "zebralogic@off", "eval", False),
          ("chat_math500_qwen3", "math500@off", "eval", False),
          ("chat_math500_think_qwen3", "math500@on", "eval", False)]
CASES += [(f"task_{t}_{s}_qwen3", f"{t}@traces", f"task_{s}", False)
          for t in ("quality", "contractnli", "longhealth", "bamboo", "math500")     # no ZebraLogic / LongBench v2 pool
          for s in ("train", "val")]
# fair-evals: LongBench v2 (all 503 questions, no 28k rule) and ZebraLogic (every grid size) hold the old items among
# more, in a new order: their goldens check that every old item is still there, matched by the dataset's own id
# (LongBench ``_id``, the 4th field of the exact id; ZebraLogic's row id), with the identical prompt.
SUPERSET = {"longbench2@off": lambda i: i.split(":")[3], "longbench2@on": lambda i: i.split(":")[3],
            "zebralogic@on": lambda i: i, "zebralogic@off": lambda i: i}


def ids_sha(ids) -> str:  # noqa: ANN001
    return hashlib.sha256(json.dumps([int(i) for i in ids], separators=(",", ":")).encode()).hexdigest()[:16]


@pytest.fixture(scope="module")
def registry():
    return load_evals()


@pytest.mark.parametrize(("golden", "eval_id", "which", "qonly"), CASES, ids=[c[0] for c in CASES])
def test_items_and_prompts_equal_old(golden, eval_id, which, qonly, registry, data_env, seeded_tokcache, qwen_tok):
    g = json.loads((GOLDEN / f"{golden}.json").read_text())
    spec = registry.evals[eval_id]
    model_name = TOKENIZER_MODEL[g["tokenizer"]]
    model, tok = load_model(model_name), tokenizer(model_name)
    items = eval_items(spec, bench(spec.bench), which, qwen_tok, rules=RULES)
    if eval_id in SUPERSET:
        key = SUPERSET[eval_id]
        by = {key(it.id): it for it in items}
        assert len(items) > len(g["ids"]) and all(key(i) in by for i in g["ids"])
        items = [by[key(i)] for i in g["ids"]]
    else:
        assert [it.id for it in items] == g["ids"]
    for gi, it in zip(g["items"], items, strict=False):
        p = build_prompt(spec, it, model, tok, qonly=qonly)
        assert (len(p.ids), ids_sha(p.ids), list(p.ids[:8])) == (gi["n"], gi["sha"], gi["head"]), it.id
        assert list(p.ids[gi["split"]:]) == gi["rest"], it.id
        if spec.mode == "choice" or not qonly:      # chat qonly prefills nothing (the old Bq prefix was the head)
            assert p.context_len == gi["split"], it.id
        if "options" in gi:
            assert [list(o) for o in p.options] == gi["options"], it.id
        if which == "eval" and not qonly:           # old qonly rows clustered on the placeholder
            assert it.doc == gi["doc"], it.id
        if which == "eval" and gi.get("gold"):
            assert it.gold == gi["gold"], it.id


def test_missing_benches_are_listed():
    missing = json.loads((GOLDEN / "MISSING.json").read_text())["not_cached_on_hpc"]
    assert {"hellaswag", "piqa", "arc_challenge", "qmsum", "deveval", "bcb"} <= set(missing)


def test_task_questions_end_with_the_configured_instruction(registry, data_env):
    """Task-split files store rendered chat questions; they must carry the traces eval's configured instruction."""
    for name in ("quality", "contractnli", "longhealth", "bamboo"):
        spec = registry.evals[f"{name}_traces"]
        for part in ("task_train", "task_val"):
            for it in eval_items(spec, bench(spec.bench), part, None, rules=RULES)[:20]:
                assert it.question.endswith(spec.prompt.chat_instruction), (name, it.id)
    spec = registry.evals["math500@traces"]
    q = spec.prompt.question.format_map({})
    assert all(it.question == q for it in eval_items(spec, bench("math500"), "task_val", None, rules=RULES)[:20])
