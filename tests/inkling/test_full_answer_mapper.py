import pytest
import torch

from kvt_vllm.inkling_full_answer_mapper import FullAnswerMapper
from kvt_vllm.inkling_grid_memory import apply_weights
from kvt_vllm.inkling_grid_reference import load_weights


@pytest.fixture
def example():
    generator = torch.Generator().manual_seed(53)
    weights = {
        "projection": torch.randn(6656, 64, generator=generator).bfloat16(),
        "key": (torch.randn(64, 385, 128, generator=generator) * 0.01).bfloat16(),
        "value": (torch.randn(64, 385, 128, generator=generator) * 0.01).bfloat16(),
    }
    tokens = torch.randn(7, 128, generator=generator)
    native = torch.randn(8, 7, 2, 8, 128, generator=generator).bfloat16()
    return weights, tokens, native


def reference(weights, tokens, native, head):
    return torch.stack(
        [
            torch.stack(
                [apply_weights(tokens, native[b, :, :, h], head, weights["key"][8 * b + h], weights["value"][8 * b + h]) for h in range(8)],
                dim=2,
            )
            for b in range(8)
        ]
    )


def test_zero_initialization_matches_parent_bf16_and_preserves_inputs(example):
    weights, tokens, native = example
    original = native.clone()
    mapper = FullAnswerMapper(weights)
    actual = mapper(tokens, native, 2)
    assert torch.equal(actual, reference(weights, tokens, native, 2))
    assert torch.equal(actual[:, :2], native[:, :2]) and torch.equal(native, original)
    assert sum(p.numel() for p in mapper.parameters()) == 131328
    assert set(dict(mapper.named_parameters())) == {"a", "b"}
    assert not any(b.requires_grad for b in mapper.buffers())


def test_answer_kl_reaches_both_factors_for_every_global_key_and_value(example):
    _, tokens, native = example
    mapper = FullAnswerMapper(example[0])
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=0.003)
    generator = torch.Generator().manual_seed(19)
    queries = torch.randn(8, 8, 128, generator=generator) / 8
    readout = torch.randn(128, 31, generator=generator) / 8
    teacher = torch.randn(8, 8, 31, generator=generator).softmax(-1)
    original = {k: v.clone() for k, v in mapper.named_buffers()}
    for step in range(2):
        optimizer.zero_grad()
        mapped = mapper(tokens, native, 2).float()
        key, value = mapped[:, :, 0], mapped[:, :, 1]
        attention = torch.einsum("bhd,bthd->bht", queries, key).softmax(-1)
        logits = torch.einsum("bht,bthd->bhd", attention, value) @ readout
        loss = (teacher * (teacher.log() - logits.log_softmax(-1))).sum(-1).mean()
        loss.backward()
        assert mapper.b.grad.isfinite().all() and (mapper.b.grad.abs().sum((-1, -2)) > 0).all()
        assert mapper.a.grad.isfinite().all()
        if step:
            assert (mapper.a.grad.abs().sum((-1, -2)) > 0).all()
        optimizer.step()
    assert all(torch.equal(b, original[k]) for k, b in mapper.named_buffers())


def test_folded_export_matches_serving_math_after_factor_update(example, tmp_path):
    weights, tokens, native = example
    mapper = FullAnswerMapper(weights, parent_index_sha256="parent")
    with torch.no_grad():
        mapper.b.normal_(std=0.03)
    actual = mapper(tokens, native, 2)
    metadata = mapper.export(tmp_path / "candidate", training={"updates": 1, "objective": "answer_kl"})
    serving, loaded = load_weights(tmp_path / "candidate")
    assert loaded == metadata and metadata["factor_pairs"] == 16
    assert serving["key"].dtype == serving["value"].dtype == torch.float32
    assert torch.equal(serving["projection"], weights["projection"])
    assert torch.equal(actual, reference(serving, tokens, native, 2))
    resumed_base = FullAnswerMapper.from_checkpoint(tmp_path / "candidate")
    assert torch.equal(actual, resumed_base(tokens, native, 2))


def test_one_factor_pair_changes_only_its_layer_and_state(example):
    weights, tokens, native = example
    mapper = FullAnswerMapper(weights)
    before = mapper(tokens, native, 2).detach()
    with torch.no_grad():
        mapper.b[3, 0].fill_(0.5)
    after = mapper(tokens, native, 2).detach()
    assert torch.equal(after[:, :, 1], before[:, :, 1])
    assert torch.equal(after[[0, 1, 2, 4, 5, 6, 7]], before[[0, 1, 2, 4, 5, 6, 7]])
    assert torch.equal(after[:, :2], before[:, :2])
    assert (after[3, 2:, 0] != before[3, 2:, 0]).any(dim=0).any(dim=-1).all()


def test_reject_nonfinite_export_and_invalid_geometry(example, tmp_path):
    weights, tokens, native = example
    mapper = FullAnswerMapper(weights)
    with pytest.raises(ValueError, match="BF16"):
        mapper(tokens, native.float(), 2)
    with pytest.raises(ValueError, match="opening"):
        mapper(tokens, native, 8)
    with pytest.raises(ValueError, match="eight global"):
        mapper(tokens, native[:7], 2)
    with torch.no_grad():
        mapper.b[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        mapper.export(tmp_path / "invalid", training={})
    assert not (tmp_path / "invalid").exists()
