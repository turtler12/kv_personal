from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kvt.distill import full_forward_kl
from kvt.qwen35_map import (
    ATTENTION,
    LINEAR,
    Qwen35Map,
    correction_name,
    load,
    map_state,
    weight_name,
)
from kvt.qwen35_refine import (
    Stage2Config,
    freeze_models,
    frozen_hybrid_cache,
    initialize_corrections,
    optimize_corrections,
    prepare_policy_split,
    receiver_policy_forward_kl,
)


def _artifact() -> Qwen35Map:
    return Qwen35Map(
        source_model_id="source",
        source_revision="source-rev",
        target_model_id="target",
        target_revision="target-rev",
        source_layer_types=(ATTENTION, LINEAR),
        target_layer_types=(ATTENTION, LINEAR),
        source_layers=((0,), (1,)),
        weights={
            weight_name(0, "attn_key"): torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            weight_name(0, "attn_value"): torch.tensor([[0.5, 0.0], [0.0, 0.5]]),
            weight_name(1, "linear_conv_q"): torch.eye(2),
            weight_name(1, "linear_conv_k"): torch.eye(2),
            weight_name(1, "linear_conv_v"): torch.eye(2),
            weight_name(1, "linear_recurrent"): torch.eye(2),
        },
        source_attention_heads=1,
        target_attention_heads=1,
        attention_head_dim=2,
        source_linear_qk_heads=2,
        target_linear_qk_heads=2,
        source_linear_value_heads=2,
        target_linear_value_heads=2,
        linear_head_dim=1,
        conv_kernel_size=2,
    )


def _source() -> SimpleNamespace:
    conv = torch.arange(12, dtype=torch.float32).reshape(1, 6, 2)
    return SimpleNamespace(
        layers=[
            SimpleNamespace(
                keys=torch.arange(8, dtype=torch.float32).reshape(1, 1, 4, 2),
                values=torch.arange(8, dtype=torch.float32).reshape(1, 1, 4, 2) + 20,
            ),
            SimpleNamespace(
                conv_states={0: conv},
                recurrent_states={0: torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)},
            ),
        ],
        sequence_length=4,
    )


def _cfg(**values) -> Stage2Config:
    defaults = dict(
        rank=2,
        steps=4,
        effective_batch=1,
        eval_every=1,
        patience=20,
        continuation_cap=4,
        context_length=32,
        train_documents=2,
        heldout_documents=2,
        source_chunk=4,
        target_chunk=4,
        kl_position_chunk=2,
        teacher_memo_gb=0,
    )
    defaults.update(values)
    return Stage2Config(**defaults)


def _mapped_tensors(mapped):
    return (
        mapped.layers[0].keys,
        mapped.layers[0].values,
        mapped.layers[1].conv_state,
        mapped.layers[1].recurrent_state,
    )


def test_rank_two_zero_initialized_corrections_preserve_runtime_and_round_trip(tmp_path: Path) -> None:
    base = _artifact()
    refined, trainable = initialize_corrections(base, _cfg(), device="cpu")

    assert len(trainable) == 12
    for target_layer, slot in (
        (0, "attn_key"),
        (0, "attn_value"),
        (1, "linear_conv_q"),
        (1, "linear_conv_k"),
        (1, "linear_conv_v"),
        (1, "linear_recurrent"),
    ):
        a, b = refined.correction(target_layer, slot)
        assert a.shape[1] == b.shape[0] == 2
        assert torch.count_nonzero(b) == 0

    before = map_state(base, _source())
    after = map_state(refined, _source())
    for expected, actual in zip(_mapped_tensors(before), _mapped_tensors(after), strict=True):
        torch.testing.assert_close(actual, expected)

    path = tmp_path / "stage2.safetensors"
    refined.save(path)
    restored = load(path)
    assert restored.digest() == refined.digest()
    assert restored.correction(1, "linear_recurrent") is not None


def test_structured_corrections_affect_attention_conv_and_recurrent_and_receive_gradients() -> None:
    refined, trainable = initialize_corrections(_artifact(), _cfg(), device="cpu")
    with torch.no_grad():
        for name, tensor in trainable.items():
            if name.endswith("correction_b"):
                tensor.fill_(0.25)

    mapped = map_state(refined, _source(), compute_dtype=torch.float32)
    loss = sum(tensor.square().mean() for tensor in _mapped_tensors(mapped))
    loss.backward()

    assert all(tensor.grad is not None for tensor in trainable.values())
    base = map_state(_artifact(), _source(), compute_dtype=torch.float32)
    assert any(
        not torch.allclose(actual, expected)
        for actual, expected in zip(_mapped_tensors(mapped), _mapped_tensors(base), strict=True)
    )


def test_receiver_policy_forward_kl_matches_exact_reference_and_uses_teacher_direction() -> None:
    teacher = torch.tensor([[2.0, 0.0, -1.0], [0.5, -0.5, 1.0]])
    student = torch.tensor([[0.0, 1.0, -0.5], [1.5, -1.0, 0.0]], requires_grad=True)

    actual = receiver_policy_forward_kl(teacher, student, position_chunk=1)
    expected = full_forward_kl(teacher, student)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert student.grad is not None
    assert not torch.allclose(actual.detach(), full_forward_kl(student.detach(), teacher))


def test_policy_split_uses_target_tokenizer_ids_and_first_rows_for_heldout(
    monkeypatch, tmp_path: Path
) -> None:
    import kvt.distill as distill
    import kvt.reasoning_corpus as corpus

    rows = [
        {"prefix": f"row {index}", "thinking": index % 2 == 0, "prefix_tokens": 2}
        for index in range(4)
    ]
    monkeypatch.setattr(corpus, "selfstudy_rows", lambda name, n, cap: rows[:n])

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            assert not add_special_tokens
            return [100, int(text.split()[-1])]

    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps({"continuations": [[9], [9], [9], [9]]}))

    def requests(_tokenizer, prompts, thinking, cont_len):
        return [[7] for _ in prompts], [
            {
                "flag": True,
                "idx": list(range(len(prompts))),
                "prefixes": [prompt + [7] for prompt in prompts],
                "cap": cont_len - 1,
                "sampling": {"temperature": 1.0},
                "stop_ids": {99},
                "item_keys": [str(index) for index in range(len(prompts))],
            }
        ]

    monkeypatch.setattr(distill, "mixed_thinking_requests", requests)
    monkeypatch.setattr(
        distill,
        "mixed_thinking_turns",
        lambda model, decode, tokenizer, prompts, thinking, cont_len: (
            [[7] for _ in prompts],
            [[8 + index] for index in range(len(prompts))],
        ),
    )
    monkeypatch.setattr(distill, "policy_store_path", lambda *args, **kwargs: policy_path)

    split = prepare_policy_split(
        Tokenizer(),
        object(),
        target_name="qwen38-27B",
        config=_cfg(),
    )

    assert [document.row_index for document in split.heldout] == [0, 1]
    assert [document.row_index for document in split.train] == [2, 3]
    assert split.heldout[0].token_ids == (100, 0, 7, 8)
    assert split.train[1].token_ids == (100, 3, 7, 11)
    assert split.provenance["heldout_rows"] == [0, 2]
    assert split.provenance["train_rows"] == [2, 4]


def test_frozen_hybrid_cache_returns_extended_states_without_mutating_prefix() -> None:
    full = SimpleNamespace(
        keys=torch.ones(1, 1, 2, 1, requires_grad=True),
        values=2 * torch.ones(1, 1, 2, 1, requires_grad=True),
    )
    linear = SimpleNamespace(
        conv_states={0: torch.arange(3.0).reshape(1, 1, 3).requires_grad_()},
        recurrent_states={0: torch.ones(1, 1, 1, 1, requires_grad=True)},
    )
    frozen_hybrid_cache(SimpleNamespace(layers=[linear, full]))

    conv_before = linear.conv_states[0].clone()
    recurrent_before = linear.recurrent_states[0].clone()
    keys_before = full.keys.clone()
    extended_conv = linear.update_conv_state(torch.tensor([[[4.0, 5.0]]]))
    returned_recurrent = linear.update_recurrent_state(torch.full((1, 1, 1, 1), 9.0))
    extended_keys, extended_values = full.update(
        torch.full((1, 1, 1, 1), 3.0), torch.full((1, 1, 1, 1), 4.0)
    )

    assert extended_conv.tolist() == [[[0.0, 1.0, 2.0, 4.0, 5.0]]]
    assert returned_recurrent.item() == 9.0
    assert extended_keys.shape[-2] == extended_values.shape[-2] == 3
    torch.testing.assert_close(linear.conv_states[0], conv_before)
    torch.testing.assert_close(linear.recurrent_states[0], recurrent_before)
    torch.testing.assert_close(full.keys, keys_before)


def test_models_are_frozen_and_excluded_from_stage2_optimizer() -> None:
    source = torch.nn.Linear(3, 3)
    target = torch.nn.Linear(3, 3)
    freeze_models(source, target)
    assert not source.training and not target.training
    assert all(not parameter.requires_grad for model in (source, target) for parameter in model.parameters())


def test_optimizer_resume_matches_uninterrupted_trajectory(tmp_path: Path) -> None:
    config = _cfg(steps=6, learning_rate=0.1, warmup_fraction=0.0)

    def run(parameter, path, *, crash=False):
        trainable = {"factor": parameter}

        def train_loss(index):
            target = torch.tensor(float(index + 2))
            return (parameter - target).square().sum()

        def heldout():
            return float((parameter.detach() - 3.0).square().sum())

        def on_check(step, value):
            del value
            if crash and step == 3:
                raise RuntimeError("simulated crash")

        return optimize_corrections(
            trainable,
            config,
            train_count=2,
            train_loss=train_loss,
            heldout_kl=heldout,
            checkpoint_path=path,
            resume_key="same-run",
            resume=True,
            on_check=on_check,
        )

    continuous_parameter = torch.zeros(1, requires_grad=True)
    continuous_state, continuous_summary = run(continuous_parameter, tmp_path / "continuous.pt")

    resume_path = tmp_path / "resume.pt"
    with pytest.raises(RuntimeError, match="simulated crash"):
        run(torch.zeros(1, requires_grad=True), resume_path, crash=True)
    resumed_state, resumed_summary = run(torch.zeros(1, requires_grad=True), resume_path)

    torch.testing.assert_close(resumed_state["factor"], continuous_state["factor"], rtol=0, atol=0)
    assert resumed_summary == continuous_summary


def test_cli_exposes_overnight_controls() -> None:
    from tools.refine_qwen35_stage2 import build_parser

    options = {action.dest for action in build_parser()._actions}
    assert {
        "continuation_cap",
        "heldout_documents",
        "train_documents",
        "eval_every",
        "patience",
        "seed",
        "work_dir",
        "no_resume",
        "slots",
    } <= options


def test_artifact_rejects_unpaired_or_misshaped_corrections() -> None:
    artifact = _artifact()
    weights = dict(artifact.weights)
    weights[correction_name(0, "attn_key", "a")] = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="both A and B"):
        Qwen35Map(**{**artifact.__dict__, "weights": weights})
