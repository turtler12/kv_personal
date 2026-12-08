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
