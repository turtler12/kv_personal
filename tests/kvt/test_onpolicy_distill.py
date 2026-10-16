"""1015 round 2: reverse KL, student / held-out rollout config validation; defaults unchanged."""

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from kvt.distill import DistillConfig, full_forward_kl, full_reverse_kl  # noqa: E402


def test_reverse_kl():
    t = torch.randn(6, 11)
    assert float(full_reverse_kl(t, t).abs()) < 1e-6
    s = torch.randn(6, 11)
    sp, tp = torch.log_softmax(s, -1), torch.log_softmax(t, -1)
    ref = (sp.exp() * (sp - tp)).sum(-1).mean()
    assert torch.allclose(full_reverse_kl(t, s), ref)
    assert torch.allclose(full_reverse_kl(t, s), full_forward_kl(s, t))  # KL(s||t) = forward with roles swapped


def test_student_config_validation():
    base = DistillConfig()
    assert base.heldout_source == "same" and base.divergence == "forward"
    chat = dict(data="reasoning:am-qwen3/reasoning", chat_layout="prompt", continuation_mode="natural")
    ok = dataclasses.replace(base, continuation_source="student", heldout_source="student", divergence="reverse",
                             **chat)
    assert ok.continuation_source == "student"
    with pytest.raises(ValueError):
        dataclasses.replace(base, continuation_source="student")  # FineWeb corpus: no student rollouts
    with pytest.raises(ValueError):
        dataclasses.replace(base, divergence="js")
