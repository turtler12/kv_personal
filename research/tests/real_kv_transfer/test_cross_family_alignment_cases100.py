"""100 named alignment cases: 50 real tokenizations, 30 edge cases, 20 errors.

Real fixtures freeze IDs/offsets from the pinned Llama/Qwen tokenizers. Tests
need neither network access nor model weights. Expected overlap weights use
an independent character-wise oracle, not the production interval sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import random

import pytest
import torch

from router.research.real_kv_transfer.cross_family_alignment import (
    align_token_features,
    token_overlap_weights,
    token_right_edge_weights,
)
from router.research.real_kv_transfer.cross_family_alignment_fast import (
    apply_alignment,
    token_overlap_plan,
)
from router.research.real_kv_transfer.cross_family_preprocessing import PrefixPreprocessor


@dataclass(frozen=True)
class Case:
    name: str
    source: list
    target: list
    length: int
    error: str | None = None
    fixture: dict | None = None
    expected: list | None = None


def _random_spans(length, rng):
    spans = []
    end = 0
    for start in range(length):
        end = rng.randint(max(start + 1, end), length)
        spans.extend([(start, end)] * rng.randint(1, 3))
    return spans


def _cases():
    payload = json.loads(
        (Path(__file__).parent / "fixtures/cross_family_unicode_offsets.json").read_text()
    )
    assert payload["models"] == {
        "source": {
            "repo": "NousResearch/Meta-Llama-3.1-8B-Instruct",
            "revision": "d10aef7999a2b5ba950ab3974312feeedbfe0b77",
        },
        "target": {
            "repo": "Qwen/Qwen2.5-72B-Instruct",
            "revision": "1793d8dc84ca3da170f80213bdb82b082f9a65c0",
        },
    }
    assert payload["add_special_tokens"] is False
    assert len(payload["cases"]) == 50
    cases = [Case("real-" + row["id"], row["source_offsets"], row["target_offsets"],
                  len(row["text"]), fixture=row) for row in payload["cases"]]
    large = 10**12
    cases += [
        Case("source-partial-overlap", [(0, 2), (1, 2)], [(0, 2)], 2),
        Case("target-partial-overlap", [(0, 1), (1, 2)], [(0, 2), (1, 2)], 2),
        Case("chained-overlaps", [(0, 3), (1, 4), (2, 5)], [(0, 5), (1, 5)], 5),
        Case("shared-start", [(0, 1), (0, 3)], [(0, 3)], 3),
        Case("shared-end", [(0, 3), (1, 3), (2, 3)], [(0, 3)], 3),
        Case("duplicate-partial-interleaved-special", [(0, 2), (0, 0), (0, 2), (1, 2)],
             [(0, 0), (0, 2), (1, 2)], 2),
        Case("gaps-outside-targets", [(1, 3), (5, 7)], [(1, 2), (2, 3), (5, 7)], 8),
        Case("empty-text", [], [], 0),
        Case("specials-only", [(0, 0)] * 3, [(0, 0)] * 3, 0),
        # A per-character production allocation/loop cannot handle this case.
        Case("trillion-character-endpoints", [(0, large), (large - 1, large)],
             [(0, large), (large - 1, large)], large,
             expected=[[(large - 0.5) / large, 0.5 / large], [0.5, 0.5]]),
    ]
    for seed in range(20):
        rng = random.Random(22000 + seed)
        length = 3 + seed
        source, target = _random_spans(length, rng), _random_spans(length, rng)
        for _ in range(seed % 4):
            source.insert(rng.randrange(len(source) + 1), (0, 0))
            target.insert(rng.randrange(len(target) + 1), (length, length))
        cases.append(Case(f"seeded-overlaps-{seed:02d}", source, target, length))

    cases += [
        Case("invalid-source-negative", [(-1, 4)], [(0, 4)], 4, "outside"),
        Case("invalid-target-negative", [(0, 4)], [(-1, 4)], 4, "outside"),
        Case("invalid-source-past-end", [(0, 5)], [(0, 4)], 4, "outside"),
        Case("invalid-target-past-end", [(0, 4)], [(0, 5)], 4, "outside"),
        Case("invalid-source-reversed", [(3, 2)], [(0, 4)], 4, "outside"),
        Case("invalid-target-reversed", [(0, 4)], [(3, 2)], 4, "outside"),
        Case("invalid-source-boolean", [(False, 4)], [(0, 4)], 4, "integers"),
        Case("invalid-target-float", [(0, 4)], [(0, 4.0)], 4, "integers"),
        Case("invalid-source-tuple-size", [(0, 1, 4)], [(0, 4)], 4, "pair"),
        Case("invalid-target-string", [(0, 4)], ["04"], 4, "pair"),
        Case("invalid-source-start-order", [(1, 2), (0, 4)], [(0, 4)], 4, "monotonic"),
        Case("invalid-target-start-order", [(0, 4)], [(1, 2), (0, 4)], 4, "monotonic"),
        Case("invalid-source-end-order", [(0, 4), (1, 3)], [(0, 4)], 4, "monotonic"),
        Case("invalid-target-end-order", [(0, 4)], [(0, 4), (1, 3)], 4, "monotonic"),
        Case("invalid-uncovered-start", [(1, 4)], [(0, 4)], 4, "not completely covered"),
        Case("invalid-uncovered-middle", [(0, 1), (2, 4)], [(0, 4)], 4, "not completely covered"),
        Case("invalid-uncovered-end", [(0, 3)], [(0, 4)], 4, "not completely covered"),
        Case("invalid-special-count", [(0, 0), (0, 4)], [(0, 4)], 4, "same number"),
        Case("invalid-empty-source", [], [(0, 4)], 4, "non-empty text"),
        Case("invalid-text-length-type", [(0, 1)], [(0, 1)], True, "integer"),
    ]
    assert len(cases) == len({case.name for case in cases}) == 100
    return cases


def _character_oracle(case):
    if case.expected is not None:
        return torch.tensor(case.expected, dtype=torch.float64)
    rows = []
    specials = iter(i for i, (a, b) in enumerate(case.source) if a == b)
    for start, end in case.target:
        weights = [Fraction(0)] * len(case.source)
        if start == end:
            weights[next(specials)] = Fraction(1)
        else:
            for position in range(start, end):
                covering = [i for i, (a, b) in enumerate(case.source) if a <= position < b]
                assert covering, "valid fixture must cover every queried character"
                for i in covering:
                    weights[i] += Fraction(1, len(covering) * (end - start))
        rows.append([float(value) for value in weights])
    return torch.tensor(rows, dtype=torch.float64).reshape(len(case.target), len(case.source))


def _check_preprocessor(fixture):
    class RecordedTokenizer:
        def __init__(self, role):
            self.role = role

        def __call__(self, text, **options):
            assert text == fixture["text"]
            assert options == {"add_special_tokens": False, "return_offsets_mapping": True}
            return {"input_ids": fixture[self.role + "_ids"],
                    "offset_mapping": fixture[self.role + "_offsets"]}

    plans = []
    for mode in ("dense", "sparse"):
        with PrefixPreprocessor(
            RecordedTokenizer("source"), RecordedTokenizer("target"),
            source_fingerprint="pinned-llama", target_fingerprint="pinned-qwen",
            renderer_version="unicode-fixtures", alignment=mode,
        ) as pre:
            cold, ids = pre.prefill(fixture["text"], lambda ids: ids, overlap=True)
            assert ids == tuple(fixture["source_ids"])
            assert cold.target.ids == tuple(fixture["target_ids"])
            saved = cold.plan.clone() if mode == "dense" else cold.plan.to_dense()
            if mode == "dense":
                cold.plan.zero_()
            else:
                cold.plan.weight.zero_()
            warm = pre.prepare(fixture["text"])
            actual = warm.plan if mode == "dense" else warm.plan.to_dense()
            torch.testing.assert_close(actual, saved, rtol=0, atol=0)
            assert pre.stats["hits"] == pre.stats["misses"] == 1
            plans.append(actual)
    torch.testing.assert_close(plans[0], plans[1], rtol=0, atol=0)


CASES = _cases()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_alignment_case(case):
    builders = (token_overlap_weights, token_overlap_plan, token_right_edge_weights)
    if case.error:
        for builder in builders:
            with pytest.raises(ValueError, match=case.error):
                builder(case.source, case.target, text_length=case.length)
        return

    oracle = _character_oracle(case)
    weights = token_overlap_weights(case.source, case.target, text_length=case.length)
    dense = torch.tensor(weights, dtype=torch.float64).reshape(oracle.shape)
    plan = token_overlap_plan(case.source, case.target, text_length=case.length)
    torch.testing.assert_close(dense, oracle, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(plan.to_dense().double(), oracle, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(plan.to_dense().sum(1), torch.ones(len(case.target)))
    assert torch.isfinite(plan.weight).all() and (plan.weight > 0).all()
    assert torch.equal(torch.nonzero(oracle, as_tuple=False),
                       torch.stack((plan.target_index, plan.source_index), dim=1))

    right = torch.tensor(token_right_edge_weights(
        case.source, case.target, text_length=case.length,
    ), dtype=torch.float64).reshape(oracle.shape)
    for row in range(len(case.target)):
        covered = torch.nonzero(oracle[row], as_tuple=False).flatten()
        assert right[row].sum() == 1 and right[row, covered[-1]] == 1

    generator = torch.Generator().manual_seed(729)
    for dtype in (torch.float32, torch.float64):
        features = torch.randn(2, len(case.source), 5, generator=generator,
                               dtype=dtype, requires_grad=True)
        expected = torch.einsum("ts,bsf->btf", oracle.to(dtype), features)
        actual_dense = align_token_features(features[0], weights)
        torch.testing.assert_close(actual_dense, expected[0], rtol=1e-5, atol=1e-6)
        probe = torch.randn(expected.shape, dtype=dtype, generator=generator)
        expected_grad, = torch.autograd.grad((expected * probe).sum(), features, retain_graph=True)
        dense_grad, = torch.autograd.grad((actual_dense * probe[0]).sum(), features, retain_graph=True)
        torch.testing.assert_close(dense_grad[0], expected_grad[0], rtol=1e-5, atol=1e-6)
        assert torch.count_nonzero(dense_grad[1]) == 0
        for chunk in (1, 7, 1024):
            actual = apply_alignment(features, plan, edge_chunk_size=chunk)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            actual_grad, = torch.autograd.grad((actual * probe).sum(), features)
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6)
    if case.fixture:
        assert len(case.fixture["source_ids"]) == len(case.source)
        assert len(case.fixture["target_ids"]) == len(case.target)
        _check_preprocessor(case.fixture)
