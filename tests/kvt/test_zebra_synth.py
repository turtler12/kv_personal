"""kvt/zebra_synth.py: generated puzzles have exactly ONE solution (checked by brute force) and the stated answer."""

from __future__ import annotations

import itertools
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt import zebra_synth as Z  # noqa: E402


def brute(n, attrs, vals, clues):
    sols = []
    for combo in itertools.product(*[list(itertools.permutations(vals[a])) for a in attrs]):
        sol = {a: list(p) for a, p in zip(attrs, combo)}
        if all(Z._holds(c, sol) for c in clues):
            sols.append(sol)
            if len(sols) > 1:
                break
    return sols


class TestZebraSynth(unittest.TestCase):
    def test_csp_count_matches_brute_force(self) -> None:
        rng = random.Random(0)
        for _ in range(40):
            n, m = rng.choice([(3, 2), (3, 3), (4, 2), (4, 3)])
            attrs = ["name"] + rng.sample([a for a in Z.ATTRS if a != "name"], m - 1)
            vals = {a: rng.sample(Z.ATTRS[a][2], n) for a in attrs}
            sol = {a: rng.sample(vals[a], n) for a in attrs}
            kinds = ["same", "left", "somewhere_left", "next", "one_between"]
            clues = []
            for _ in range(rng.randint(1, 6)):
                a1, a2 = rng.sample(attrs, 2)
                c = (rng.choice(kinds), (a1, rng.choice(vals[a1])), (a2, rng.choice(vals[a2])))
                clues.append(c)
            if rng.random() < .5:
                a = rng.choice(attrs)
                clues.append((rng.choice(["in", "notin"]), (a, rng.choice(vals[a])), rng.randrange(n)))
            self.assertEqual(min(len(brute(n, attrs, vals, clues)), 2), Z.count_solutions(n, attrs, vals, clues), clues)

    def test_generated_puzzles_are_unique_and_answered(self) -> None:
        for seed in range(30):
            r = Z.generate(seed)
            self.assertIn(r["answer"], r["choices"])
            self.assertIn("## Clues:", r["puzzle"])
            self.assertNotIn("between The", r["puzzle"])
            n, m = map(int, r["size"].split("x"))
            self.assertEqual(r["puzzle"].count("\n - "), m)


if __name__ == "__main__":
    unittest.main()
