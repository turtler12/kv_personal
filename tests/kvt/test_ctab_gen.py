"""kvt.ctab_gen: uniqueness (independent brute force), determinism, gold consistency, banned words, vocab filter."""

import itertools

from kvt import ctab_gen as C


def _brute(n, cats, clues):
    perms = list(itertools.permutations(range(n)))
    sols = []
    for combo in itertools.product(perms, repeat=len(cats)):
        a = dict(zip(cats, combo))
        inv = {c: tuple(sorted(range(n), key=lambda q: a[c][q])) for c in cats}
        if all(C.holds(c, a, inv) for c in clues):
            sols.append(combo)
    return sols


def test_unique_and_gold_consistent():
    for n, k in ((3, 3), (3, 4), (4, 3)):
        for idx in range(3):
            p = C.make_puzzle(n, k, idx, C.POOLS)
            cats = C.CATS[k]
            sols = _brute(n, cats, p["clues"])
            assert len(sols) == 1
            # the unique solution is the gold table
            a = dict(zip(cats, sols[0]))
            for person, row in p["gold"].items():
                pi = p["names"].index(person)
                for c in cats:
                    assert p["values"][c][a[c][pi]] == row[c]


def test_deterministic_and_clean_text():
    a, b = C.make_puzzle(4, 4, 7, C.POOLS), C.make_puzzle(4, 4, 7, C.POOLS)
    assert a["text"] == b["text"] and a["gold"] == b["gold"]
    assert not C.BANNED.search(a["text"])
    assert "Work out each participant's day, room, topic and role." in a["text"]


def test_vocab_filter_drops_words():
    pools, dropped = C.vocab_filter({"atrium", "blue", "harbor"})
    assert "Atrium" in dropped["room"] and "Harbor Room" in dropped["room"]
    assert "Atrium" not in pools["room"] and "Library" in pools["room"]
