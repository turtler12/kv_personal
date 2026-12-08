import pytest
import torch

from kvt_vllm.inkling_question_residual import QuestionAffine, attention_readout_loss, question_summary


def test_zero_initialization_is_bitwise_frozen_bf16_ridge():
    torch.manual_seed(4)
    model = QuestionAffine(7, 5, 8, rank=3)
    x, q = torch.randn(2, 32, 7), torch.randn(2, 5)
    baseline = torch.randn(2, 32, 8).bfloat16()
    model.set_normalization(x, q)
    assert torch.equal(model(x, q, baseline).bfloat16(), baseline)


def test_live_affine_and_factorized_projection_agree_with_question_conditioning():
    torch.manual_seed(5)
    model = QuestionAffine(7, 5, 8, rank=3)
    x, q = torch.randn(2, 32, 7), torch.randn(2, 5)
    model.set_normalization(x, q)
    with torch.no_grad():
        model.output.normal_(std=0.1)
    baseline = torch.randn(2, 32, 8)
    weight, bias = model.affine(q)
    fused = baseline + torch.einsum("bsf,bfo->bso", x, weight) + bias[:, None]
    torch.testing.assert_close(model(x, q, baseline), fused, rtol=2e-5, atol=2e-6)
    assert not torch.equal(model(x, q, baseline), model(x, q.flip(0), baseline))


def test_summary_cannot_read_unobserved_positions_or_empty_question():
    rows = torch.arange(24).reshape(6, 4)
    assert torch.equal(question_summary(rows, [2, 4], 4), rows[2:4].float().mean(0))
    for span, observed in [([2, 5], 4), ([4, 4], 6), ([-1, 2], 6), ([0, 2], 7)]:
        with pytest.raises(ValueError):
            question_summary(rows, span, observed)


def test_query_conditioned_mapper_learns_opposite_readouts_from_identical_source():
    torch.set_num_threads(1)
    torch.manual_seed(73)
    model = QuestionAffine(4, 4, 16, rank=4)
    source = torch.ones(2, 32, 4)
    question = torch.tensor([[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]])
    baseline = torch.zeros(2, 32, 16)
    query = torch.zeros(2, 1, 2, 4, requires_grad=True)
    empty = torch.empty(2, 0, 2, 4)
    target = torch.tensor([0.2, -0.2])[:, None, None, None].expand(2, 1, 2, 4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

    def loss():
        state = model(source, question, baseline).reshape(2, 32, 2, 2, 4)
        return attention_readout_loss(
            query, state[:, :, 0], state[:, :, 1], empty, empty, torch.zeros(2, 2, 1, 32), torch.zeros(2, 1, 2), target
        )[0]

    initial = float(loss())
    for _ in range(100):
        optimizer.zero_grad()
        value = loss()
        value.backward()
        optimizer.step()
    final = float(loss())
    assert final < initial * 0.001
    assert query.grad is None


def test_loss_rejects_unaligned_native_targets():
    q = torch.zeros(1, 2, 2, 4)
    kv = torch.zeros(1, 32, 2, 4)
    empty = torch.empty(1, 0, 2, 4)
    with pytest.raises(ValueError, match="aligned"):
        attention_readout_loss(
            q, kv, kv, empty, empty, torch.zeros(1, 2, 2, 32), torch.zeros(1, 2, 2), torch.zeros(1, 1, 2, 4)
        )


def test_preregistration_preserves_original_documents_split_and_bounded_inputs(monkeypatch):
    from test_linked_development import LinkedTokenizer

    from kvt_vllm.inkling_pilot import freeze_plan
    from kvt_vllm.inkling_transfer import digest
    from scripts import inkling_question_residual_plan as plan

    split = dict(
        fit=[str(i) for i in range(18)], tune=[str(i) for i in range(18, 24)], excluded=[str(i) for i in range(24, 30)]
    )
    items = []
    for i in range(30):
        ids = list(range(4160))
        items.append(
            dict(
                uid=str(i),
                replay=dict(original_boundary=dict(eval_id="training")),
                distillation=dict(
                    teacher_ids=ids,
                    original_start=8192,
                    split=next(k for k, v in split.items() if str(i) in v),
                    document_input_ids_sha256=digest(ids),
                ),
            )
        )
    prior = freeze_plan(dict(kind="selection", items=items, declaration=dict(split=split)))
    monkeypatch.setattr(plan, "PRIOR_PLAN", prior["plan_sha256"])
    actual, decl = plan.prepare(prior, LinkedTokenizer())
    assert len(actual["items"]) == 30 and decl["split"] == split
    assert all(len(j["selective"]["donor_input_ids"]) <= 1024 for j in actual["items"])
    assert decl["maximum_new_nonbenchmark_requests"]["new_native_teacher_logits"] == 0
    assert not decl["public_training_labels"] and not decl["sealed_training_or_tuning"]
    prior["items"][0]["distillation"]["original_start"] = 0
    with pytest.raises(ValueError):
        plan.prepare(prior, LinkedTokenizer())
