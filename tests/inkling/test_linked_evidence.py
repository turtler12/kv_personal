from kvt_vllm.inkling_linked_evidence import rank_cells


def test_question_anchor_follows_rare_links_and_ignores_boilerplate():
    documents = [
        "boilerplate first 70291 artemis",
        "boilerplate artemis corvus",
        "boilerplate corvus hydra",
        "boilerplate hydra deneb",
        "boilerplate unrelated",
    ]
    direct, hops = rank_cells(documents, "What happened to 70291?")
    assert direct[0] > 0 and direct[1:] == [0] * 4
    assert hops == {0: 0, 1: 1, 2: 2, 3: 3}


def test_repeated_query_term_cannot_link_every_passage():
    direct, hops = rank_cells(["common enough"] * 15, "common")
    assert all(score > 0 for score in direct)
    assert hops == {}
