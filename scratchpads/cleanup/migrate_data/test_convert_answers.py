"""Tests of convert_answers.py (run once on the pod, not part of the main suite):

* a converted partial set is a fresh prompt-order set: same key as ``plan_header`` plans for the pair's backend;
* the answers step resumes it: only missing rids are generated, from their prompt-order seeds, and the stored rows'
  bytes, the header and the index map are untouched (a tiny fake generator, no model);
* the GLM contract keeps only rows of the pinned endpoint whose old prompt is the new one;
* (real data, skipped without it) the qwen3-8b legacy store converts to the key the ladder pipeline plans.

    cd <repo> && KVT_HOT=... python -m pytest scratchpads/cleanup/migrate_data/test_convert_answers.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import convert_answers as C  # noqa: E402

from kvt import paths  # noqa: E402
from kvt.config import keys  # noqa: E402
from kvt.config.load import load_endpoints, load_globals, load_model  # noqa: E402
from kvt.config.schema import BackendId  # noqa: E402
from kvt.data.base import PromptRow, PromptSet  # noqa: E402
from kvt.engine.base import item_seed  # noqa: E402
from kvt.gen import answers as GA  # noqa: E402
from kvt.gen.base import GenResult  # noqa: E402

RULES = load_globals()
LEGACY = Path("/root/kvt_data_ref/kvt")


def _tok(name: str):  # noqa: ANN202
    from kvt.models.registry import load_tokenizer

    try:
        return load_tokenizer(load_model(name))
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"{name} tokenizer files not available: {type(e).__name__}")


@pytest.fixture
def hot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    return tmp_path / "hot"


def _pset(n: int = 6) -> PromptSet:
    rows = tuple(PromptRow(id=f"r{i}", context=f"Document {i}: the sky is blue.\n\n", instruction=f"Question {i}?",
                           thinking=i % 2 == 0, family="chat") for i in range(n))
    return PromptSet(name="toy", sha="0" * 16, rows=rows)


def _planned(name: str, backend: BackendId, pset: PromptSet, cap: int = 40) -> C.Planned:
    recv, tok = load_model(name), _tok(name)
    h = GA.plan_header(recv, backend, prompt_set=pset.name, prompt_sha=pset.sha, cap=cap, index_rule=GA.PROMPT_ORDER,
                       rules=RULES, tok=tok)
    return C.Planned(header=h, rows=pset.rows, receiver=recv, tok=tok, backend=backend, pset=pset,
                     endpoint=backend.endpoint)


class FakeGenerator:
    """Answers every request with ids derived from its seed (a stop id at the end); records what it was asked."""

    def __init__(self, backend: BackendId, stop: int) -> None:
        self.backend, self.stop, self.asked = backend, stop, []

    def run(self, reqs, sink, *, done):  # noqa: ANN001, ANN201
        for r in reqs:
            self.asked.append((r.row_id, r.seed, r.max_new))
            ids = (100 + r.seed % 50, 200 + r.seed % 7, self.stop)
            sink(GenResult(row_id=r.row_id, ids=ids, text="", finish="stop", prompt_tokens=len(r.prompt_ids),
                           prompt_tokens_local=len(r.prompt_ids), gen_tokens=3, served={"revision": "x"}))

    def close(self) -> None:
        pass


def test_partial_set_resumes_only_missing_rows(hot: Path) -> None:
    pset = _pset()
    p = _planned("qwen3-8b", BackendId(kind="hf"), pset)
    h = p.header
    index = GA.extend_seed_index({}, [r.id for r in pset.rows])
    stop = h.stop_ids[0]
    kept = {}
    for i in (0, 2, 5):
        prow = pset.rows[i]
        flag = prow.thinking
        kept[prow.id] = C.new_row(p, prow, [11, 12, stop], thinking=flag, seed_index=index[prow.id],
                                  served={"revision": "old"}, prompt=GA.prompt_ids(h, prow, p.tok, thinking=flag),
                                  split_reasoning=False)
    base = C.place(p, kept, index)
    assert base == paths.hot(paths.policy_rel("qwen3-8b", h.answers_key))
    before = (base / "rows.jsonl").read_bytes()
    head_before, map_before = (base / "header.json").read_bytes(), (base / "index_map.json").read_bytes()
    assert json.loads(map_before) == {"rule": "prompt_order", "seed_index": {f"r{i}": i for i in range(6)}}

    # the answers step: index = extend(read_index_map), then ensure_answers (kvt/pipeline/steps.py AnswersBody.run)
    step_index = GA.extend_seed_index(GA.read_index_map(h), [r.id for r in pset.rows])
    assert step_index == index
    gen = FakeGenerator(BackendId(kind="hf"), stop)
    GA.ensure_answers(h, pset.rows, step_index, receiver=p.receiver, generator=gen, tok=p.tok, reask=RULES.reask)
    assert [a[0] for a in gen.asked] == ["r1", "r3", "r4"]
    assert all(seed == item_seed(0, str(int(rid[1:]))) for rid, seed, _ in gen.asked)
    after = (base / "rows.jsonl").read_bytes()
    assert after.startswith(before)                       # stored rows untouched, new rows appended
    assert (base / "header.json").read_bytes() == head_before and (base / "index_map.json").read_bytes() == map_before
    rows = GA.read_answers(h)
    assert sorted(rows) == [f"r{i}" for i in range(6)]
    assert keys.plain(rows["r2"]) == keys.plain(kept["r2"])
    gen2 = FakeGenerator(BackendId(kind="hf"), stop)    # a rerun generates nothing
    GA.ensure_answers(h, pset.rows, step_index, receiver=p.receiver, generator=gen2, tok=p.tok, reask=RULES.reask)
    assert gen2.asked == [] and (base / "rows.jsonl").read_bytes() == after


def test_placed_key_is_the_fresh_key(hot: Path) -> None:
    pset = _pset()
    p = _planned("qwen3-8b", BackendId(kind="hf"), pset)
    base = C.place(p, {}, GA.extend_seed_index({}, [r.id for r in pset.rows]))
    stored = json.loads((base / "header.json").read_text())
    assert stored["index_rule"] == "prompt_order" and stored["answers_key"] == p.header.answers_key
    assert not any("legacy" in json.dumps(v).lower() for v in stored.values())


def test_glm_contract_keeps_pinned_endpoint_rows(hot: Path, tmp_path: Path) -> None:
    pset = _pset()
    eps = load_endpoints()
    p = _planned("glm5.3", BackendId(kind="openrouter", endpoint=eps["glm5.3-zai-fp8"]), pset)
    h = p.header
    stop = sorted(h.stop_ids)
    budget = h.cap - len(h.tail_ids["think"])
    legacy = tmp_path / "legacy"
    (legacy / "reasoning_corpus").mkdir(parents=True)
    old = []
    for i, r in enumerate(pset.rows):
        text = r.context + r.instruction + (" (edited)" if i == 3 else "")
        old.append({"id": r.id, "prefix": C.QWEN3_USER_HEAD + text})
    (legacy / C.LEGACY_PROMPTS).write_text("".join(json.dumps(o) + "\n" for o in old))
    turns = {"0": [5, 6, 154827], "1": [7] * budget, "2": [8, 9, 154827], "3": [5, 154827], "4": [5, 6], "5": [1, 154827]}
    contract = legacy / "glm.json"
    contract.write_text(json.dumps({"cont_len": h.cap, "rows": turns, "sampling": {
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "reasoning": {"effort": "high"}}}))
    prov = {"0": "z-ai/fp8 (Z.AI)", "1": "z-ai/fp8 (Z.AI)", "2": "sail-research/fp8 (Sail Research)",
            "3": "z-ai/fp8 (Z.AI)", "4": "z-ai/fp8 (Z.AI)", "5": "z-ai/fp8 (Z.AI)"}
    Path(f"{contract}.manifest.json").write_text(json.dumps({
        "tail_ids": list(h.tail_ids["think"]), "stop_ids": stop, "served_models": ["z-ai/glm-5.3"],
        "row_provider": prov}))
    index = GA.extend_seed_index({}, [r.id for r in pset.rows])
    res = C.convert_glm_contract(p, contract, legacy, index)
    assert sorted(res.rows) == ["r0", "r1", "r5"]
    assert res.rejected == {"provider (sail-research/fp8)": 1, "prompt_sha": 1, "invalid turn (budget-cut)": 1}
    r0 = res.rows["r0"]
    assert r0.served == {"slug": "z-ai/glm-5.3", "provider": "Z.AI", "quantization": "fp8", "reasoning": "field"}
    assert r0.seed_index == 0 and r0.finish == "stop" and r0.thinking
    assert res.rows["r1"].finish == "length"


@pytest.mark.skipif(not (LEGACY / "policy_answers/8B/cap1024/manifest.json").exists(), reason="no legacy data")
def test_qwen3_8b_legacy_store_keys_like_the_ladder() -> None:
    out = C.convert("qwen3-8b", LEGACY, write=False)
    assert out["index_rule"] == "prompt_order"
    assert out["answers_key"] == "65c524aa6b9ce9d3"
    assert out["reused"] == 1380 and out["to_generate"] == 0
