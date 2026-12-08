import torch

from kvt_vllm.inkling_selective_donor import lexical_evidence
from kvt_vllm.inkling_semantic_selector import choose, design, mass_in
from scripts.inkling_semantic_selector import sampled_attention


class Tokenizer:
    def decode(self, ids, **kwargs):
        return " ".join("word" + str(i) for i in ids)


def test_zero_mixture_exactly_preserves_frozen_lexical_and_every_mixture_budget():
    torch.manual_seed(3)
    ids = [i % 64 for i in range(8192)] + [5, 6, 7]
    table = torch.randn(64, 64).bfloat16()
    row = design(ids, 12, 8192, Tokenizer(), table, torch.ones(64))
    baseline = lexical_evidence(ids, 12, 8192, Tokenizer())
    assert row["baseline_spans"] == baseline["ranges"]
    n = sum(b - a for a, b in baseline["ranges"])
    for strength in (0.0, 0.25, 0.5, 1.0):
        result = choose(row, torch.arange(len(row["features"])), strength)
        assert sum(b - a for a, b in result) == n
        for a, b in row["selection"]["ranges"]:
            assert sum(max(0, min(b, d) - max(a, c)) for c, d in result) == b - a
    assert choose(row, torch.zeros(len(row["features"])), 0.0) == baseline["ranges"]


def test_native_relative_bias_changes_proxy_and_query_tokens_are_excluded():
    q = torch.zeros(1, 1, 2)
    keys = torch.zeros(3, 1, 2)
    relative = torch.ones(1, 1, 1)
    bases = torch.zeros(1, 256)
    qp, kp = torch.tensor([128]), torch.tensor([0, 64, 112])
    uniform = sampled_attention(q, keys, relative, bases, torch.zeros(1, 1), qp, kp)
    assert uniform[0, 0] == uniform[0, 1] and uniform[0, 2] == 0
    bases[0, 64] = 4
    changed = sampled_attention(q, keys, relative, bases, torch.zeros(1, 1), qp, kp)
    assert changed[0, 1] > changed[0, 0] * 20 and changed[0, 2] == 0
    assert changed.sum() < 1  # native sink retained before conditional normalization


def test_chunk_mass_uses_exact_overlap_without_double_counting():
    assert mass_in([[0, 128], [256, 512]], [0, 256], [256, 512], [0.6, 0.4]) == 0.7
