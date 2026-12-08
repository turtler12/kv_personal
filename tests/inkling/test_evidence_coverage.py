import torch

from scripts.inkling_attention_coverage import expand
from scripts.inkling_cross_stream import cross_features, fit_one
from scripts.inkling_grounded_replay import select_grounding


def test_coverage_retains_prior_evidence_and_respects_budget():
    masses = [0.05, 0.45, 0.30, 0.15, 0.05]
    probe = dict(head=12, end=62, chunk=10, mass=[masses] * 4)
    ranges, stats = expand(probe, [[12, 22]], 0.79, cap=35, fraction=0.9)
    assert ranges == [[12, 42]]
    assert 0.799 < stats["after"] < 0.801 and stats["before"] == 0.05
    same, _ = expand(probe, ranges, 0.79, cap=35)
    assert same == ranges


def test_donor_terms_only_retrieve_present_verbatim_evidence():
    class Tokenizer:
        def decode(self, seq, **_):
            return " ".join("Rome" if i in (40, 120) else "elsewhere" for i in seq)

    ids = list(range(200))
    groups = select_grounding(ids, 0, 200, "Rome", Tokenizer(), width=12, budget=32)
    assert all(0 <= a < b <= 200 for a, b in groups)
    assert any(a <= 40 < b for a, b in groups) and any(a <= 120 < b for a, b in groups)
    assert sum(b - a for a, b in groups) <= 32
    assert select_grounding(ids, 0, 200, "Answer: A", Tokenizer()) == []


def test_cross_stream_uses_opposite_state_and_accepts_a_zero_gate():
    torch.manual_seed(4)
    other = torch.randn(100, 4)
    x = cross_features(other)
    assert torch.equal(cross_features(other, other)[:, -4:], other)
    tr, tu = torch.arange(100) < 60, (torch.arange(100) >= 60) & (torch.arange(100) < 80)
    y = other @ torch.randn(4, 3)
    w, p = fit_one(x, y, tr, tu)
    assert p["gain"] > 0 and (x[80:] @ w - y[80:]).square().sum() < 0.1 * y[80:].square().sum()
    w, r = fit_one(x, torch.zeros_like(y), tr, tu)
    assert r["gain"] == 0 and not w.count_nonzero()


def test_input_only_router_charges_donor_on_diffuse_long_fallback():
    from scripts.inkling_routing_quality import decide_from_prompt

    rule = dict(minimum_context_tokens=1024, minimum_wide_attention_mass=0.65)
    short = dict(memory=dict(original_context_tokens=200))
    long = dict(memory=dict(original_context_tokens=20000), coverage=dict(before=0.59))
    assert decide_from_prompt(short, rule) == ("native_fallback", "short prompt", False)
    assert decide_from_prompt(long, rule) == ("native_fallback", "diffuse Mini attention", True)
    long["coverage"]["before"] = 0.75
    assert decide_from_prompt(long, rule) == ("transfer", None, False)
