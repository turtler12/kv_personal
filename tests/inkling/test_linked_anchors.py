from kvt_vllm.inkling_linked_anchors import choose, occurrences


def test_phrase_crosses_cell_edge_and_keeps_following_value_cell():
    texts = ["opening "] + ["unrelated text "] * 28 + ["ending "]
    texts[7], texts[8], texts[9] = "a good-", "opening has number ", "1234567. "
    texts[17], texts[18] = "good-opening has ", "7654321. "
    chosen, _, proof = choose(texts, "What are all numbers for good-opening?", 12)
    assert {7, 8, 9, 17, 18} <= set(chosen)
    assert proof["anchors"][0]["phrase"] == ["good", "opening"]
    assert len(chosen) == 12


def test_common_phrases_do_not_exhaust_anchor_budget():
    rows = ["special magic number repeated everywhere. "] * 30
    assert occurrences(rows, "What is the special magic number?") == []


def test_distinct_query_entities_each_get_occurrence_before_neighbors():
    texts = ["irrelevant "] * 40
    for i, name in zip(
        (5, 15, 25, 35), ("hot-backdrop", "cuddly-marketing", "aloof-essential", "fabulous-press"), strict=True
    ):
        texts[i] = name + " matches. "
    selected, _, proof = choose(texts, "hot-backdrop cuddly-marketing aloof-essential fabulous-press", 16)
    assert {5, 15, 25, 35} <= set(selected)
    assert len(proof["anchors"]) == 4
    assert 0 in selected and 39 in selected and len(selected) == 16


def test_graph_hops_and_uniform_are_still_allocated():
    texts = ["opening ", "questionkey artemis ", "artemis corvus ", "corvus hydra "] + ["boring "] * 25 + ["ending "]
    selected, _, proof = choose(texts, "questionkey", 12)
    assert proof["reached"] >= 3
    assert proof["graph_cells"]
    assert len(selected) == len(set(selected)) == 12


def test_all_phrase_value_neighbors_precede_distracting_singletons():
    texts = ["opening text numbers "] + ["unrelated "] * 62 + ["ending "]
    for i in (12, 25, 38, 54):
        texts[i] = "one of the special magic numbers for good-opening is 668011"
        texts[i + 1] = "4. unrelated prose "
    texts[3], texts[28] = "mentioned only once ", "numbers here "
    selected, _, _ = choose(
        texts, "What are all the special magic numbers for good-opening mentioned in the provided text?", 24
    )
    assert {12, 13, 25, 26, 38, 39, 54, 55} <= set(selected)


def test_budget_token_order_and_labels_do_not_change_selection():
    import copy

    from test_selective_donor import Tokenizer, original

    from kvt_vllm.inkling_linked_anchors import select
    from kvt_vllm.inkling_selective_donor import validate_job

    class BatchTokenizer(Tokenizer):
        def decode_batch(self, rows, **kwargs):
            return [self.decode(row, **kwargs) for row in rows]

    job = original()
    first = select(job, BatchTokenizer())
    changed = copy.deepcopy(job)
    changed["uid"] = changed["item_id"] = "not-a-task-label"
    changed["gold"] = "a different answer"
    changed["messages"] = [{"answer": "do not read"}]
    changed["boundary"]["eval_id"] = "unrelated"
    second = select(changed, BatchTokenizer())
    assert first["memory"] == second["memory"]
    assert first["selective"] == second["selective"]
    assert first["phrase_anchors"] == second["phrase_anchors"]
    assert first["memory"]["native_evidence_tokens"] <= 3072
    assert len(first["selective"]["donor_input_ids"]) <= 1024
    assert len(first["memory"]["bins"]) == 32
    validate_job(first)


def test_diagnostic_integer_keys_survive_frozen_json_verification(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    from kvt_vllm import inkling_linked_anchor_development as dev
    from kvt_vllm.inkling_pilot import freeze_plan

    jobs = [dict(uid=str(i), boundary=dict(mapped_context_tokens=1024)) for i in range(32)]
    native = freeze_plan(dict(items=jobs))
    path = tmp_path / "native.json"
    path.write_text(json.dumps(native))
    plan = dict(
        plan_sha256="frozen",
        source_plan_sha256=native["plan_sha256"],
        items=[dict(j, phrase_anchors=dict(anchor_counts={"2": 1})) for j in jobs],
    )
    tok = SimpleNamespace(no_padding=lambda: None, no_truncation=lambda: None)
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda p: tok)))
    monkeypatch.setattr(dev.selector, "select", lambda j, t: dict(j, phrase_anchors=dict(anchor_counts={2: 1})))
    monkeypatch.setattr(dev.donor, "validate_job", lambda j: None)
    monkeypatch.setattr(dev, "stage_heads", lambda *a: None)
    dev.verify(plan, tmp_path, path, tmp_path / "tokenizer", tmp_path / "heads", tmp_path / "checkpoint")
    assert json.loads((tmp_path / "preparation-audit.json").read_text())["valid"]
