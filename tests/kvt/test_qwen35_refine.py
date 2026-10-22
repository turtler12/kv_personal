from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kvt.distill import full_forward_kl
from kvt.qwen35 import FullAttentionState, LinearAttentionState, Qwen35Cache
from kvt.qwen35_map import (
    ATTENTION,
    LINEAR,
    Qwen35Map,
    correction_name,
    load,
    map_state,
    recurrent_coordinate_name,
    weight_name,
)
from kvt.qwen35_refine import (
    Stage2Config,
    TeacherMemo,
    freeze_models,
    frozen_hybrid_cache,
    initialize_corrections,
    optimize_corrections,
    prepare_policy_split,
    receiver_policy_forward_kl,
)
from kvt.qwen35_stage2_objective import (
    OBJECTIVE_CHOICE_KL,
    OBJECTIVE_KL_ONLY,
    OBJECTIVE_KL_STATE,
    OBJECTIVE_KL_TRANSITION,
    OBJECTIVE_KL_TRANSITION_STATE,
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
        linear_head_dim=2,
        conv_kernel_size=2,
    )


def _source() -> SimpleNamespace:
    conv = torch.arange(24, dtype=torch.float32).reshape(1, 12, 2)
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
    base_digest = base.digest()
    refined, trainable = initialize_corrections(base, _cfg(), device="cpu")

    assert len(trainable) == 16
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
    coordinate = refined.recurrent_coordinate_correction(1)
    assert coordinate is not None
    for a, b in coordinate:
        assert a.shape == b.shape == (2, 2)
        assert torch.count_nonzero(b) == 0

    before = map_state(base, _source())
    after = map_state(refined, _source())
    for expected, actual in zip(_mapped_tensors(before), _mapped_tensors(after), strict=True):
        assert torch.equal(actual, expected)
    assert base.digest() == base_digest

    path = tmp_path / "stage2.safetensors"
    refined.save(path)
    restored = load(path)
    assert restored.digest() == refined.digest()
    assert restored.correction(1, "linear_recurrent") is not None
    assert restored.recurrent_coordinate_correction(1) is not None


def test_recurrent_coordinate_correction_has_nonzero_effect_and_gradients() -> None:
    refined, trainable = initialize_corrections(
        _artifact(), _cfg(correction_families=("recurrent",)), device="cpu"
    )
    coordinate_names = [
        recurrent_coordinate_name(1, side, factor)
        for side in ("left", "right")
        for factor in ("a", "b")
    ]
    with torch.no_grad():
        for name in coordinate_names:
            trainable[name].fill_(0.125 if name.endswith("_a") else 0.25)

    mapped = map_state(refined, _source(), compute_dtype=torch.float32)
    base = map_state(_artifact(), _source(), compute_dtype=torch.float32)
    assert not torch.allclose(mapped.layers[1].recurrent_state, base.layers[1].recurrent_state)

    mapped.layers[1].recurrent_state.square().mean().backward()
    for name in coordinate_names:
        gradient = trainable[name].grad
        assert gradient is not None
        assert torch.count_nonzero(gradient) > 0


def test_shared_recurrent_coordinate_mode_remains_exact_default() -> None:
    implicit, implicit_trainable = initialize_corrections(
        _artifact(), _cfg(correction_families=("recurrent",)), device="cpu"
    )
    explicit, explicit_trainable = initialize_corrections(
        _artifact(),
        _cfg(correction_families=("recurrent",), recurrent_coordinate_mode="shared"),
        device="cpu",
    )

    assert implicit.digest() == explicit.digest()
    assert "recurrent_coordinate_mode" not in implicit.metadata
    assert implicit_trainable.keys() == explicit_trainable.keys()
    for name in implicit_trainable:
        assert torch.equal(implicit_trainable[name], explicit_trainable[name])


def test_qk_value_grouped_recurrent_coordinates_use_qk_left_and_value_right_groups(
    tmp_path: Path,
) -> None:
    base = _artifact()
    base.target_linear_qk_heads = 1
    base.weights[weight_name(1, "linear_conv_q")] = torch.ones(2, 1)
    base.weights[weight_name(1, "linear_conv_k")] = torch.ones(2, 1)
    refined, trainable = initialize_corrections(
        base,
        _cfg(
            rank=1,
            correction_families=("recurrent",),
            recurrent_coordinate_mode="qk_value_grouped",
        ),
        device="cpu",
    )
    left_a, left_b = refined.recurrent_coordinate_correction(1)[0]
    right_a, right_b = refined.recurrent_coordinate_correction(1)[1]
    assert left_a.shape == (1, 2, 1)
    assert left_b.shape == (1, 1, 2)
    assert right_a.shape == (2, 2, 1)
    assert right_b.shape == (2, 1, 2)
    assert refined.metadata["recurrent_coordinate_mode"] == "qk_value_grouped"

    with torch.no_grad():
        for tensor in trainable.values():
            tensor.zero_()
        left_a[0, 0, 0] = 1.0
        left_b[0, 0, 0] = 1.0
        right_a[1, 1, 0] = 1.0
        right_b[1, 0, 1] = 1.0
    mapped = map_state(refined, _source(), compute_dtype=torch.float32)
    original = map_state(base, _source(), compute_dtype=torch.float32)
    actual = mapped.layers[1].recurrent_state
    expected = original.layers[1].recurrent_state.clone()
    expected[:, :, 0, :] *= 2
    expected[:, 1, :, 1] *= 2
    torch.testing.assert_close(actual, expected)

    actual.square().mean().backward()
    coordinate_names = {
        recurrent_coordinate_name(1, side, factor)
        for side in ("left", "right")
        for factor in ("a", "b")
    }
    assert all(trainable[name].grad is not None for name in coordinate_names)

    path = tmp_path / "grouped-coordinate.safetensors"
    refined.save(path)
    restored = load(path)
    assert restored.digest() == refined.digest()
    assert restored.recurrent_coordinate_mode == "qk_value_grouped"


def test_qk_value_grouped_recurrent_coordinate_shape_validation() -> None:
    base = _artifact()
    base.metadata["recurrent_coordinate_mode"] = "qk_value_grouped"
    for side in ("left", "right"):
        base.weights[recurrent_coordinate_name(1, side, "a")] = torch.zeros(2, 1)
        base.weights[recurrent_coordinate_name(1, side, "b")] = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="rank-3 tensors"):
        base.__post_init__()


def test_stage2_cli_plumbs_grouped_recurrent_coordinates_and_defaults_shared() -> None:
    from tools.refine_qwen35_stage2 import _config, build_parser

    parser = build_parser()
    required = ["--base", "base.safetensors", "--output", "out.safetensors", "--policy-store", "policy"]
    assert _config(parser.parse_args(required)).recurrent_coordinate_mode == "shared"
    grouped = parser.parse_args(
        [*required, "--recurrent-coordinate-mode", "qk_value_grouped"]
    )
    assert _config(grouped).recurrent_coordinate_mode == "qk_value_grouped"


def test_recurrent_coordinate_correction_to_digest_and_round_trip(tmp_path: Path) -> None:
    refined, _ = initialize_corrections(
        _artifact(), _cfg(correction_families=("recurrent",)), device="cpu"
    )
    moved = refined.to(dtype=torch.float64)
    coordinate = moved.recurrent_coordinate_correction(1)
    assert coordinate is not None
    assert all(tensor.dtype == torch.float64 for pair in coordinate for tensor in pair)
    assert moved.digest() != refined.digest()

    path = tmp_path / "coordinate-stage2.safetensors"
    moved.save(path)
    restored = load(path)
    assert restored.digest() == moved.digest()
    restored_coordinate = restored.recurrent_coordinate_correction(1)
    assert restored_coordinate is not None
    for expected_pair, actual_pair in zip(coordinate, restored_coordinate, strict=True):
        for expected, actual in zip(expected_pair, actual_pair, strict=True):
            assert torch.equal(actual, expected)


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
    generation = {}

    def turns(model, decode, tokenizer, prompts, thinking, cont_len, **kwargs):
        generation.update(
            tokenizer=tokenizer,
            thinking=list(thinking),
            options=kwargs,
        )
        return (
            [[7] for _ in prompts],
            [[8 + index] for index in range(len(prompts))],
        )

    monkeypatch.setattr(distill, "mixed_thinking_turns", turns)
    monkeypatch.setattr(distill, "policy_store_path", lambda *args, **kwargs: policy_path)

    tokenizer = Tokenizer()
    split = prepare_policy_split(
        tokenizer,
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
    assert generation["tokenizer"] is tokenizer
    assert generation["thinking"] == [True, False, True, False]
    assert generation["options"] == {
        "qwen35_sequential": True,
        "qwen35_prefill_chunk": 4,
    }
    assert split.provenance["policy_files"] == [
        {
            "path": str(policy_path.resolve()),
            "sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
            "rows": 4,
            "thinking": True,
            "cap": 3,
        }
    ]


def test_qwen_stage2_policy_fallback_uses_native_typed_cache_and_reuses_store(
    monkeypatch, tmp_path: Path
) -> None:
    import kvt.distill as distill
    import kvt.qwen35 as qwen35
    import kvt.reason as reason

    class TypedHybridCache:
        def __init__(self) -> None:
            self.layers = (
                qwen35.LinearAttentionState(None, None, False, False, False),
                qwen35.FullAttentionState(None, None, False),
            )

    class Model:
        config = SimpleNamespace(model_type="qwen3_5_text")

        def __init__(self) -> None:
            self.embedding = SimpleNamespace(weight=torch.empty(1))
            self.calls = []

        def get_input_embeddings(self):
            return self.embedding

        def __call__(self, *, input_ids, past_key_values, position_ids, **kwargs):
            assert isinstance(past_key_values, TypedHybridCache)
            assert kwargs["use_cache"] is True
            assert kwargs["logits_to_keep"] == 1
            self.calls.append((input_ids.tolist()[0], position_ids.tolist()[0]))
            next_token = int(input_ids[0, -1]) + 1
            logits = torch.full((1, input_ids.shape[1], 32), -100.0)
            logits[:, -1, next_token] = 100.0
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    model = Model()
    uniform_seeds = []
    original_uniforms = reason._uniforms

    def uniforms(seed, count):
        uniform_seeds.append((seed, count))
        return original_uniforms(seed, count)

    monkeypatch.setenv("KVT_POLICY_STORE", str(tmp_path))
    monkeypatch.setattr(reason, "_uniforms", uniforms)
    monkeypatch.setattr(qwen35, "to_dynamic", lambda model, cache: TypedHybridCache())
    monkeypatch.setattr(
        reason,
        "generate",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("legacy generator used")),
    )

    prefixes = [[1, 2, 3], [10, 11]]
    item_keys = ["heldout-0", "train-0"]
    sampling = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
    kwargs = {
        "seed": 0,
        "sampling": sampling,
        "stop_ids": {5},
        "item_keys": item_keys,
        "qwen35_sequential": True,
        "qwen35_prefill_chunk": 2,
    }
    expected_path = distill.policy_store_path(
        "qwen38-27B",
        prefixes,
        3,
        seed=0,
        sampling=sampling,
        stop_ids={5},
        item_keys=item_keys,
    )

    first = distill.policy_continuations(model, "qwen38-27B", prefixes, 3, **kwargs)
    calls_after_generation = list(model.calls)
    second = distill.policy_continuations(model, "qwen38-27B", prefixes, 3, **kwargs)

    assert first == second == [[4, 5], [12, 13, 14]]
    assert model.calls == calls_after_generation
    assert model.calls == [
        ([1, 2], [0, 1]),
        ([3], [2]),
        ([4], [3]),
        ([10, 11], [0, 1]),
        ([12], [2]),
        ([13], [3]),
    ]
    assert uniform_seeds == [
        (reason.item_seed(0, "heldout-0"), 3),
        (reason.item_seed(0, "train-0"), 3),
    ]
    assert expected_path.exists()
    record = json.loads(expected_path.read_text())
    assert record["continuations"] == first
    assert record["stop"] == [5]
    assert record["sampling"] == sampling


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


def test_teacher_memo_stores_logits_and_typed_state_on_cpu() -> None:
    cache = Qwen35Cache(
        (
            FullAttentionState(
                torch.ones(1, 1, 2, 2),
                torch.full((1, 1, 2, 2), 2.0),
                True,
            ),
            LinearAttentionState(
                torch.full((1, 6, 2), 3.0),
                torch.full((1, 2, 2, 2), 4.0),
                True,
                True,
                True,
            ),
        ),
        sequence_length=2,
    )
    logits = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    memo = TeacherMemo(1.0)

    stored = memo.get(("heldout", 0), lambda: (logits, cache))

    stored_logits, stored_cache = stored
    assert stored_logits.device.type == "cpu"
    assert stored_cache.length == 2
    assert all(
        tensor is None or tensor.device.type == "cpu"
        for layer in stored_cache.layers
        for tensor in (
            (layer.keys, layer.values)
            if isinstance(layer, FullAttentionState)
            else (layer.conv_state, layer.recurrent_state)
        )
    )
    expected_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in (
            logits,
            cache.layers[0].keys,
            cache.layers[0].values,
            cache.layers[1].conv_state,
            cache.layers[1].recurrent_state,
        )
    )
    assert memo.used == expected_bytes
    assert memo.get(("heldout", 0), lambda: (_ for _ in ()).throw(AssertionError())) is stored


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


def test_cli_exposes_stage2_objective_ablation_controls() -> None:
    from tools.refine_qwen35_stage2 import build_parser

    parser = build_parser()
    options = {action.dest for action in parser._actions}
    assert {
        "objective",
        "state_loss_weight",
        "transition_loss_weight",
        "transition_horizon",
    } <= options

    defaults = parser.parse_args(
        ["--base", "b", "--output", "o", "--policy-store", "p"]
    )
    assert defaults.objective == "kl_only"
    assert defaults.state_loss_weight == 0.0
    assert defaults.transition_loss_weight == 0.0
    assert defaults.transition_horizon == 1


def test_cli_config_rejects_an_invalid_objective_before_any_model_loading() -> None:
    from tools.refine_qwen35_stage2 import _config, build_parser

    args = build_parser().parse_args(
        [
            "--base",
            "b",
            "--output",
            "o",
            "--policy-store",
            "p",
            "--objective",
            "kl_state",
        ]
    )
    with pytest.raises(ValueError, match="must be a finite positive number"):
        _config(args)


def test_stage2_config_default_objective_is_pure_kl_only_bit_for_bit() -> None:
    config = _cfg()
    assert config.objective == OBJECTIVE_KL_ONLY
    assert config.objective_spec.kl_weight == 1.0
    assert config.objective_spec.state_weight == 0.0
    assert config.objective_spec.transition_weight == 0.0
    assert config.transition_horizon == 1
    assert config.data_mode == "policy"
    assert config.task_pools == ("quality", "contractnli")

    from kvt.qwen35_refine import _config_record

    assert "transition_horizon" not in _config_record(config)
    assert "data_mode" not in _config_record(config)
    assert "task_pools" not in _config_record(config)
    assert Stage2Config(
        data_mode="task_choice",
        task_pools=("longbench2",),
        objective=OBJECTIVE_CHOICE_KL,
    ).task_pools == ("longbench2",)


def test_task_choice_mode_requires_a_choice_objective() -> None:
    from kvt.qwen35_refine import OBJECTIVE_CHOICE_KL

    with pytest.raises(ValueError, match="choice_kl objectives require"):
        _cfg(data_mode="task_choice")
    with pytest.raises(ValueError, match="choice_kl objectives require"):
        _cfg(objective=OBJECTIVE_CHOICE_KL)
    config = _cfg(data_mode="task_choice", objective=OBJECTIVE_CHOICE_KL)
    assert config.objective_spec.label == OBJECTIVE_CHOICE_KL


def test_choice_restricted_forward_kl_ignores_non_choice_vocabulary() -> None:
    from kvt.qwen35_refine import choice_restricted_forward_kl

    teacher = torch.tensor([[2.0, 0.0, -1.0, 100.0], [0.0, 1.0, 3.0, -100.0]])
    student = torch.tensor([[1.0, 0.0, -2.0, -100.0], [0.0, 2.0, 1.0, 100.0]], requires_grad=True)
    value = choice_restricted_forward_kl(
        teacher,
        student,
        answer_rows=(1,),
        choice_token_ids=(0, 1, 2),
    )
    expected_teacher = torch.log_softmax(teacher[1, :3], dim=-1)
    expected_student = torch.log_softmax(student[1, :3], dim=-1)
    expected = (expected_teacher.exp() * (expected_teacher - expected_student)).sum()
    assert torch.allclose(value, expected)
    value.backward()
    assert student.grad is not None
    assert student.grad[0].abs().sum() == 0
    assert student.grad[:, 3].abs().sum() == 0


def test_task_choice_document_maps_only_document_and_scores_answer_cue(monkeypatch) -> None:
    from kvt.qwen35_refine import _task_choice_document

    class Tok:
        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            return [ord(ch) for ch in text]

    item = SimpleNamespace(id="q1", context="DOC", question="QUESTION", answer="A")
    monkeypatch.setattr("kvt.reason.build_ids", lambda tok, it, thinking: ([10, 11, 20, 21, 22], 2))
    document = _task_choice_document(Tok(), item, pool="quality", choice_token_ids=(30, 31, 32, 33))
    assert document.prefix_tokens == 2
    assert document.token_ids[document.prefix_tokens:] == (20, 21, 22)
    assert document.answer_rows == (2,)
    assert document.choice_token_ids == (30, 31, 32, 33)
    assert document.task_pool == "quality"


def test_prepare_task_choice_split_interleaves_initial_pools(monkeypatch) -> None:
    from kvt.qwen35_refine import OBJECTIVE_CHOICE_KL, prepare_task_choice_split

    class Tok:
        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            if text in (" A", " B", " C", " D"):
                return [{" A": 30, " B": 31, " C": 32, " D": 33}[text]]
            return [1]

    def items(pool, split):
        return [
            SimpleNamespace(id=f"{pool}-{split}-{i}", context="doc", question="question", answer="A")
            for i in range(3)
        ]

    monkeypatch.setattr("kvt.taskdata.task_items", items)
    monkeypatch.setattr("kvt.taskdata.task_digest", lambda pool: f"digest-{pool}")
    monkeypatch.setattr("kvt.reason.build_ids", lambda tok, item, thinking: ([10, 11, 20, 21], 2))
    config = _cfg(
        data_mode="task_choice",
        objective=OBJECTIVE_CHOICE_KL,
        heldout_documents=4,
        train_documents=4,
    )
    split = prepare_task_choice_split(Tok(), config=config)
    assert [document.task_pool for document in split.heldout] == [
        "quality", "contractnli", "quality", "contractnli"
    ]
    assert [document.task_pool for document in split.train] == [
        "quality", "contractnli", "quality", "contractnli"
    ]
    assert split.provenance["task_sha256"] == {
        "quality": "digest-quality",
        "contractnli": "digest-contractnli",
    }
    assert split.provenance["handoff"].startswith("source maps only the document")


def test_prepare_task_choice_split_skips_oversize_items_without_truncation(monkeypatch) -> None:
    from kvt.qwen35_refine import OBJECTIVE_CHOICE_KL, prepare_task_choice_split

    class Tok:
        def encode(self, text, add_special_tokens=False):
            del add_special_tokens
            if text in (" A", " B", " C", " D"):
                return [{" A": 30, " B": 31, " C": 32, " D": 33}[text]]
            return [1]

    def items(pool, split):
        return [
            SimpleNamespace(id=f"{pool}-{split}-{i}", context="doc", question="question", answer="A")
            for i in range(3)
        ]

    def build_ids(tok, item, thinking):
        del tok, thinking
        if item.id.startswith("quality-") and item.id.endswith("-0"):
            return ([10] * 9 + [20, 21], 9)
        return ([10, 11, 20, 21], 2)

    monkeypatch.setattr("kvt.taskdata.task_items", items)
    monkeypatch.setattr("kvt.taskdata.task_digest", lambda pool: f"digest-{pool}")
    monkeypatch.setattr("kvt.reason.build_ids", build_ids)
    config = _cfg(
        data_mode="task_choice",
        objective=OBJECTIVE_CHOICE_KL,
        heldout_documents=4,
        train_documents=4,
        context_length=8,
    )
    split = prepare_task_choice_split(Tok(), config=config)
    assert all(len(document.token_ids) <= 8 for document in (*split.heldout, *split.train))
    assert split.provenance["oversize_skipped"] == {
        "quality": {
            "heldout": ["quality-val-0"],
            "train": ["quality-train-0"],
        },
        "contractnli": {"heldout": [], "train": []},
    }


def test_stage2_config_rejects_mismatched_objective_and_weight_combinations() -> None:
    with pytest.raises(ValueError, match="must be exactly 0.0"):
        _cfg(objective=OBJECTIVE_KL_ONLY, state_loss_weight=0.1)
    with pytest.raises(ValueError, match="must be a finite positive number"):
        _cfg(objective=OBJECTIVE_KL_STATE, state_loss_weight=0.0)
    with pytest.raises(ValueError, match="must be a finite positive number"):
        _cfg(objective=OBJECTIVE_KL_TRANSITION, transition_loss_weight=0.0)
    config = _cfg(objective=OBJECTIVE_KL_TRANSITION_STATE, state_loss_weight=0.3, transition_loss_weight=0.4)
    assert config.objective_spec.wants_state and config.objective_spec.wants_transition


@pytest.mark.parametrize("horizon", [16, 64, 256])
def test_stage2_config_accepts_intended_multi_step_transition_horizons(horizon: int) -> None:
    config = _cfg(
        continuation_cap=horizon,
        context_length=horizon + 32,
        objective=OBJECTIVE_KL_TRANSITION,
        transition_loss_weight=0.1,
        transition_horizon=horizon,
    )
    assert config.transition_horizon == horizon

    from kvt.qwen35_refine import _config_record

    assert _config_record(config)["transition_horizon"] == horizon


def test_stage2_config_rejects_ignored_or_out_of_range_transition_horizons() -> None:
    with pytest.raises(ValueError, match="only configurable"):
        _cfg(transition_horizon=2)
    with pytest.raises(ValueError, match="positive integer"):
        _cfg(
            objective=OBJECTIVE_KL_TRANSITION,
            transition_loss_weight=0.1,
            transition_horizon=0,
        )
    with pytest.raises(ValueError, match="must not exceed continuation_cap"):
        _cfg(
            objective=OBJECTIVE_KL_TRANSITION,
            transition_loss_weight=0.1,
            transition_horizon=5,
        )


def test_transition_tokens_cap_the_horizon_to_the_available_policy_turn() -> None:
    from kvt.qwen35_refine import PolicyDocument, _transition_tokens

    document = PolicyDocument(
        row_index=0,
        token_ids=(2, 3, 5, 7, 11),
        continuation_tokens=3,
        thinking=False,
    )
    assert _transition_tokens(document, 2) == (5, 7)
    assert _transition_tokens(document, 256) == (5, 7, 11)


def test_refine_stage2_wires_typed_one_step_transition_replay(
    monkeypatch, tmp_path: Path
) -> None:
    import kvt.qwen35_refine as refine
    from kvt.qwen35 import LinearAttentionState, Qwen35Cache

    base = _artifact()
    config = _cfg(
        objective=OBJECTIVE_KL_TRANSITION,
        transition_loss_weight=1.0,
        recurrent_coordinate_mode="qk_value_grouped",
    )
    source = torch.nn.Linear(1, 1)
    target = torch.nn.Linear(1, 1)
    target.get_input_embeddings = lambda: SimpleNamespace(weight=torch.empty(1))
    document = refine.PolicyDocument(
        row_index=0,
        token_ids=(11, 13),
        continuation_tokens=1,
        thinking=False,
    )
    split = refine.PolicySplit(heldout=(document,), train=(document,), provenance={})

    def cache(value: float, *, requires_grad: bool = False) -> Qwen35Cache:
        recurrent = torch.full((1, 2, 1, 1), value, requires_grad=requires_grad)
        return Qwen35Cache(
            [LinearAttentionState(None, recurrent, False, True, True)],
            sequence_length=1,
        )

    native_previous = cache(1.0)
    native_next = cache(2.0)
    mapped_previous = cache(1.5, requires_grad=True)
    teacher_calls = []
    replay_calls = []

    def fake_teacher(_model, _document, **kwargs):
        teacher_calls.append(kwargs)
        return torch.tensor([[1.0, -1.0]]), native_previous, native_next

    def fake_student(*_args, **kwargs):
        assert kwargs["return_state"] is True
        return torch.tensor([[0.5, -0.5]], requires_grad=True), mapped_previous

    def fake_replay(model, token, previous):
        replay_calls.append((model, token, previous))
        return native_next

    def fake_optimize(trainable, _config, *, train_loss, heldout_kl, **_kwargs):
        value = train_loss(0)
        assert value.requires_grad
        assert heldout_kl() >= 0.0
        return refine.correction_state(trainable), {"steps_run": 0}

    monkeypatch.setattr(refine, "native_teacher_logits", fake_teacher)
    monkeypatch.setattr(refine, "mapped_student_logits", fake_student)
    monkeypatch.setattr(refine, "one_step_transition", fake_replay)
    monkeypatch.setattr(refine, "optimize_corrections", fake_optimize)
    monkeypatch.setattr(Qwen35Map, "save", lambda self, path: Path(path).write_bytes(b"test"))

    result, _ = refine.refine_stage2(
        source,
        target,
        base,
        split,
        config,
        output=tmp_path / "stage2.safetensors",
        work_dir=tmp_path / "work",
        provenance={},
    )

    assert result.recurrent_coordinate_mode == "qk_value_grouped"
    assert teacher_calls == [
        {"target_chunk": 4, "return_state": True, "return_transition": True},
        {"target_chunk": 4, "return_state": True, "return_transition": True},
    ]
    assert [(token, previous) for _, token, previous in replay_calls] == [
        (13, mapped_previous),
        (13, mapped_previous),
    ]


def test_refine_stage2_wires_multi_step_receiver_replay(
    monkeypatch, tmp_path: Path
) -> None:
    import kvt.qwen35_refine as refine
    from kvt.qwen35 import LinearAttentionState, Qwen35Cache

    base = _artifact()
    config = _cfg(
        objective=OBJECTIVE_KL_TRANSITION,
        transition_loss_weight=1.0,
        transition_horizon=3,
    )
    source = torch.nn.Linear(1, 1)
    target = torch.nn.Linear(1, 1)
    target.get_input_embeddings = lambda: SimpleNamespace(weight=torch.empty(1))
    document = refine.PolicyDocument(
        row_index=0,
        token_ids=(11, 13, 17, 19),
        continuation_tokens=3,
        thinking=False,
    )
    split = refine.PolicySplit(heldout=(document,), train=(document,), provenance={})

    def cache(value: float, *, length: int, requires_grad: bool = False) -> Qwen35Cache:
        recurrent = torch.full((1, 2, 1, 1), value, requires_grad=requires_grad)
        return Qwen35Cache(
            [LinearAttentionState(None, recurrent, False, True, True)],
            sequence_length=length,
        )

    native_previous = cache(1.0, length=1)
    native_next = cache(2.0, length=4)
    mapped_previous = cache(1.5, length=1, requires_grad=True)
    teacher_calls = []
    replay_calls = []

    def fake_teacher(_model, _document, **kwargs):
        teacher_calls.append(kwargs)
        return torch.tensor([[1.0, -1.0]]), native_previous, native_next

    def fake_student(*_args, **kwargs):
        assert kwargs["return_state"] is True
        return torch.tensor([[0.5, -0.5]], requires_grad=True), mapped_previous

    def fake_replay(model, tokens, previous):
        replay_calls.append((model, tuple(tokens), previous))
        return native_next

    def fake_optimize(trainable, _config, *, train_loss, heldout_kl, **_kwargs):
        value = train_loss(0)
        assert value.requires_grad
        assert heldout_kl() >= 0.0
        return refine.correction_state(trainable), {"steps_run": 0}

    monkeypatch.setattr(refine, "native_teacher_logits", fake_teacher)
    monkeypatch.setattr(refine, "mapped_student_logits", fake_student)
    monkeypatch.setattr(refine, "multi_step_transition", fake_replay)
    monkeypatch.setattr(refine, "optimize_corrections", fake_optimize)
    monkeypatch.setattr(Qwen35Map, "save", lambda self, path: Path(path).write_bytes(b"test"))

    refine.refine_stage2(
        source,
        target,
        base,
        split,
        config,
        output=tmp_path / "stage2.safetensors",
        work_dir=tmp_path / "work",
        provenance={},
    )

    assert teacher_calls == [
        {
            "target_chunk": 4,
            "return_state": True,
            "return_transition": True,
            "transition_horizon": 3,
        },
        {
            "target_chunk": 4,
            "return_state": True,
            "return_transition": True,
            "transition_horizon": 3,
        },
    ]
    assert [(tokens, previous) for _, tokens, previous in replay_calls] == [
        ((13, 17, 19), mapped_previous),
        ((13, 17, 19), mapped_previous),
    ]


def test_artifact_rejects_unpaired_or_misshaped_corrections() -> None:
    artifact = _artifact()
    weights = dict(artifact.weights)
    weights[correction_name(0, "attn_key", "a")] = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="both A and B"):
        Qwen35Map(**{**artifact.__dict__, "weights": weights})


def test_artifact_rejects_incomplete_or_misshaped_recurrent_coordinate_corrections() -> None:
    artifact = _artifact()

    incomplete = dict(artifact.weights)
    incomplete[recurrent_coordinate_name(1, "left", "a")] = torch.zeros(2, 1)
    with pytest.raises(ValueError, match="needs left/right A and B factors"):
        Qwen35Map(**{**artifact.__dict__, "weights": incomplete})

    misshaped = dict(artifact.weights)
    for side in ("left", "right"):
        misshaped[recurrent_coordinate_name(1, side, "a")] = torch.zeros(2, 1)
        misshaped[recurrent_coordinate_name(1, side, "b")] = torch.zeros(1, 2)
    misshaped[recurrent_coordinate_name(1, "left", "a")] = torch.zeros(3, 1)
    with pytest.raises(ValueError, match="do not match 2x2 recurrent axes"):
        Qwen35Map(**{**artifact.__dict__, "weights": misshaped})
