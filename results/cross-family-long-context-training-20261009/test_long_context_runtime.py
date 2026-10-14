from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "research"))

from router.research.real_kv_transfer.cross_family_alignment_fast import (  # noqa: E402
    apply_alignment,
    token_overlap_plan,
)
from router.research.real_kv_transfer.cross_family_multigpu import (  # noqa: E402
    _capture_content_to_device,
    build_cache_from_content,
)
from router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402
    CacheTranslator,
    dynamic,
    pairs,
    rotate_half,
)
from router.research.real_kv_transfer.cross_family_training import (  # noqa: E402
    pack_teacher_forcing,
)

from long_context_runtime import (  # noqa: E402
    QuestionBatch,
    _dynamic_from_fresh_layers,
    _labels_on_logits_device,
    _rotary_positions,
    build_mapped_cache_chunked,
    capture_cache_content_cpu,
    contiguous_balanced_qwen_device_map,
    hardest_color_hinge,
    prefill_content_cpu,
    qwen_yarn_config,
    streamed_four_context_update,
)
from streamed_mapper import configure_residual_only, detached_cpu_bf16_capture  # noqa: E402


class ToyRotary(nn.Module):
    def __init__(self, amplitude: float = 1.25) -> None:
        super().__init__()
        self.amplitude = amplitude

    def forward(self, _dummy: torch.Tensor, positions: torch.Tensor):
        frequencies = positions.float()[..., None] * positions.new_tensor(
            [0.2, 0.7], dtype=torch.float32
        )
        angles = torch.cat((frequencies, frequencies), dim=-1)
        return self.amplitude * angles.cos(), self.amplitude * angles.sin()


class ToyAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_parameter("anchor", nn.Parameter(torch.ones(()), requires_grad=False))


class ToyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = ToyAttention()


class ToyBackbone(nn.Module):
    def __init__(self, layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 4)
        self.embed_tokens.requires_grad_(False)
        self.layers = nn.ModuleList(ToyLayer() for _ in range(layers))
        self.rotary_emb = ToyRotary()


class ToyReceiver(nn.Module):
    def __init__(self, layers: int = 2, vocab: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=layers,
            num_key_value_heads=1,
            num_attention_heads=1,
            hidden_size=4,
            head_dim=4,
        )
        self.model = ToyBackbone(layers)
        self.generation_config = SimpleNamespace(eos_token_id=1)
        self.register_buffer("coefficients", torch.linspace(-0.8, 0.9, vocab))
        self.last_logits_requests: list[int] = []
        self.requires_grad_(False)

    @property
    def dtype(self) -> torch.dtype:
        return torch.float32

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def native_content(self, input_ids: torch.Tensor) -> torch.Tensor:
        tokens = input_ids[0].float()
        layers = []
        for layer in range(self.config.num_hidden_layers):
            base = tokens[:, None] * 0.03 + torch.arange(8).float()[None] * 0.01
            layers.append(base + layer * 0.07)
        return torch.stack(layers)

    def native_cache(self, input_ids: torch.Tensor):
        content = self.native_content(input_ids)
        length = input_ids.shape[1]
        positions = torch.arange(length)[None]
        cos, sin = self.model.rotary_emb(torch.zeros(1, length, 1), positions)
        cos, sin = cos[:, None], sin[:, None]
        cache = []
        for layer in content:
            key, value = layer.chunk(2, dim=-1)
            key = key.reshape(length, 1, 4).transpose(0, 1)[None]
            value = value.reshape(length, 1, 4).transpose(0, 1)[None]
            key = key * cos + rotate_half(key) * sin
            cache.append((key, value))
        return dynamic(cache)

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool,
        logits_to_keep: int,
        **_kwargs,
    ):
        self.last_logits_requests.append(int(logits_to_keep))
        cache = self.native_cache(input_ids) if past_key_values is None else past_key_values
        cache_scalar = sum(key.float().mean() + value.float().mean() for key, value in pairs(cache))
        kept = input_ids[:, -logits_to_keep:]
        token_term = kept.float()[..., None] * torch.linspace(-0.02, 0.03, self.coefficients.numel())
        logits = cache_scalar * self.coefficients.view(1, 1, -1) + token_term
        return SimpleNamespace(logits=logits, past_key_values=cache)


def _mapper() -> CacheTranslator:
    torch.manual_seed(901)
    mapper = CacheTranslator(2, 8, 2, 8, rank=3)
    with torch.no_grad():
        mapper.x_mean.normal_(std=0.1)
        mapper.x_scale.uniform_(0.7, 1.4)
        mapper.y_mean.normal_(std=0.1)
        mapper.y_scale.copy_(
            torch.linspace(0.6, 1.5, mapper.y_scale.numel()).reshape_as(mapper.y_scale)
        )
        mapper.weight.normal_(std=0.2)
        mapper.bias.normal_(std=0.1)
        mapper.down.normal_(std=0.15)
        mapper.up.normal_(std=0.15)
    return mapper


def _capture(tokens: int, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return detached_cpu_bf16_capture(
        torch.randn(2, tokens, 8, generator=generator),
        torch.randn(2, tokens, 8, generator=generator),
    )


def _questions(context: int) -> list[QuestionBatch]:
    tokenizer = ToyTokenizer()
    result = []
    for index in range(8):
        gold = 2 + (index + context) % 8
        negatives = tuple(token for token in range(2, 10) if token != gold)
        packed = pack_teacher_forcing(
            tokenizer,
            [{"suffix": f"q{index}", "answer": f"c{gold}"}],
            "cpu",
            1,
        )
        result.append(
            QuestionBatch(
                input_ids=packed["input_ids"],
                attention_mask=packed["attention_mask"],
                labels=packed["labels"],
                gold_token=gold,
                negative_tokens=negatives,
            )
        )
    return result


class ToyTokenizer:
    pad_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        if text.startswith("c"):
            return [int(text[1:])]
        if "c" in text:
            suffix, answer = text.split("c", maxsplit=1)
            result = self.encode(suffix)
            return result + [int(answer)]
        if text.startswith("q"):
            return [10 + int(text[1:])]
        raise ValueError(f"unexpected toy text: {text}")


def _reference_objective(
    mapper: CacheTranslator,
    target: ToyReceiver,
    captures: list[dict[str, torch.Tensor]],
    groups: list[list[QuestionBatch]],
) -> tuple[torch.Tensor, tuple[float, float, float]]:
    contexts = []
    ce_report = mse_report = hinge_report = 0.0
    for capture, questions in zip(captures, groups, strict=True):
        prediction = mapper(capture["source"])
        mse = ((prediction - capture["target"].float()) / mapper.y_scale).square().mean()
        ce_terms = []
        hinge_terms = []
        for question in questions:
            cache = build_cache_from_content(prediction, target)
            output = target(
                input_ids=question.input_ids,
                attention_mask=torch.ones(1, prediction.shape[1] + 2, dtype=torch.long),
                past_key_values=cache,
                use_cache=False,
                logits_to_keep=2,
            )
            ce_terms.append(
                F.cross_entropy(
                    output.logits.float().reshape(-1, output.logits.shape[-1]),
                    question.labels.reshape(-1),
                    reduction="sum",
                )
                / 16
            )
            hinge_terms.append(
                hardest_color_hinge(
                    output.logits.float()[0, 0],
                    question.gold_token,
                    question.negative_tokens,
                    1.0,
                )
            )
        ce = torch.stack(ce_terms).sum()
        hinge = torch.stack(hinge_terms).mean()
        contexts.append(ce + 0.05 * mse + 0.1 * hinge)
        ce_report += 0.25 * float(ce.detach())
        mse_report += 0.25 * float(mse.detach())
        hinge_report += 0.25 * float(hinge.detach())
    return torch.stack(contexts).mean(), (ce_report, mse_report, hinge_report)


def test_capture_unrotates_yarn_amplitude_sparse_aligns_and_keeps_last_logit() -> None:
    model = ToyReceiver()
    source_ids = torch.tensor([[2, 4, 6, 8]])
    plan = token_overlap_plan(
        [(0, 1), (1, 2), (2, 4), (4, 5)],
        [(0, 2), (2, 5)],
        text_length=5,
    )
    cache = model.native_cache(source_ids)
    captured = capture_cache_content_cpu(
        cache, model, token_chunk_size=3, alignment=plan, alignment_edge_chunk_size=2
    )
    full_unrotated = _capture_content_to_device(cache, model, torch.device("cpu"))
    expected = torch.stack(
        [apply_alignment(layer, plan).to(torch.bfloat16) for layer in full_unrotated]
    )
    assert captured.device.type == "cpu" and captured.dtype == torch.bfloat16
    torch.testing.assert_close(captured, expected, rtol=0, atol=0)

    direct = prefill_content_cpu(model, source_ids, token_chunk_size=3)
    assert direct.shape == (2, 4, 8)
    assert model.last_logits_requests[-1] == 1


def test_rotary_outputs_are_explicitly_routed_and_cast_to_requested_device() -> None:
    model = ToyReceiver()

    class Float64Rotary(nn.Module):
        def forward(self, dummy: torch.Tensor, positions: torch.Tensor):
            shape = (positions.shape[0], positions.shape[1], 4)
            return (
                torch.ones(shape, dtype=torch.float64, device=dummy.device),
                torch.zeros(shape, dtype=torch.float64, device=dummy.device),
            )

    model.model.rotary_emb = Float64Rotary()
    cos, sin = _rotary_positions(model, 2, 5, torch.device("cpu"))
    assert cos.device == sin.device == torch.device("cpu")
    assert cos.dtype == sin.dtype == torch.float32
    assert cos.shape == sin.shape == (1, 1, 3, 4)


def test_answer_labels_route_to_lm_head_logits_device() -> None:
    labels = torch.tensor([[2, 1]], device="cpu")
    logits = torch.empty((1, 2, 16), device="meta")
    routed = _labels_on_logits_device(labels, logits)
    assert routed.device.type == "meta"
    assert routed.shape == labels.shape and routed.dtype == labels.dtype


def test_fresh_dynamic_cache_matches_clone_then_exposes_declared_adoption_semantics() -> None:
    direct_key = torch.randn(1, 1, 3, 4, requires_grad=True)
    direct_value = torch.randn(1, 1, 3, 4, requires_grad=True)
    clone_key = direct_key.detach().clone().requires_grad_()
    clone_value = direct_value.detach().clone().requires_grad_()
    adopted = _dynamic_from_fresh_layers([(direct_key, direct_value)])
    frozen = dynamic([(clone_key, clone_value)])
    adopted_key, adopted_value = pairs(adopted)[0]
    frozen_key, frozen_value = pairs(frozen)[0]
    torch.testing.assert_close(adopted_key, frozen_key)
    torch.testing.assert_close(adopted_value, frozen_value)

    adopted_loss = adopted_key.square().mean() + adopted_value.square().mean()
    frozen_loss = frozen_key.square().mean() + frozen_value.square().mean()
    adopted_loss.backward()
    frozen_loss.backward()
    torch.testing.assert_close(direct_key.grad, clone_key.grad)
    torch.testing.assert_close(direct_value.grad, clone_value.grad)

    before_frozen = frozen_key.detach().clone()
    with torch.no_grad():
        direct_key.add_(1)
    torch.testing.assert_close(pairs(adopted)[0][0], direct_key)
    torch.testing.assert_close(pairs(frozen)[0][0], before_frozen)


def test_chunked_cache_suffix_logits_and_gradients_match_full_mapper() -> None:
    target = ToyReceiver()
    source = _capture(7, 71)["source"]
    reference = _mapper()
    streamed = copy.deepcopy(reference)
    configure_residual_only(reference)
    configure_residual_only(streamed)

    full_cache = build_cache_from_content(reference(source), target)
    chunk_cache = build_mapped_cache_chunked(
        streamed, source, target, token_chunk_size=3, use_checkpoint=True
    )
    for (full_key, full_value), (chunk_key, chunk_value) in zip(
        pairs(full_cache), pairs(chunk_cache), strict=True
    ):
        torch.testing.assert_close(chunk_key, full_key, rtol=2e-6, atol=4e-7)
        torch.testing.assert_close(chunk_value, full_value, rtol=2e-6, atol=4e-7)

    inputs = torch.tensor([[3, 5]])
    full_logits = target(
        input_ids=inputs, past_key_values=full_cache, use_cache=False, logits_to_keep=2
    ).logits
    chunk_logits = target(
        input_ids=inputs, past_key_values=chunk_cache, use_cache=False, logits_to_keep=2
    ).logits
    torch.testing.assert_close(chunk_logits, full_logits, rtol=2e-6, atol=4e-7)
    full_logits.square().mean().backward()
    chunk_logits.square().mean().backward()
    for name in ("down", "up"):
        torch.testing.assert_close(
            getattr(streamed, name).grad,
            getattr(reference, name).grad,
            rtol=5e-5,
            atol=2e-7,
        )


def test_streamed_four_context_objective_and_update_match_original_formula() -> None:
    captures = [_capture(tokens, 80 + index) for index, tokens in enumerate((5, 7, 4, 6))]
    groups = [_questions(index) for index in range(4)]
    reference = _mapper()
    streamed = copy.deepcopy(reference)
    configure_residual_only(reference)
    configure_residual_only(streamed)
    reference_target = ToyReceiver()
    streamed_target = copy.deepcopy(reference_target)
    reference_optimizer = torch.optim.AdamW(
        [reference.down, reference.up], lr=0.005, weight_decay=0.001, foreach=False
    )
    streamed_optimizer = torch.optim.AdamW(
        [streamed.down, streamed.up], lr=0.005, weight_decay=0.001, foreach=False
    )

    reference_optimizer.zero_grad(set_to_none=True)
    reference_loss, reports = _reference_objective(
        reference, reference_target, captures, groups
    )
    reference_loss.backward()
    reference_norm = torch.nn.utils.clip_grad_norm_([reference.down, reference.up], 1.0)
    reference_optimizer.step()

    result = streamed_four_context_update(
        streamed,
        streamed_target,
        captures,
        groups,
        streamed_optimizer,
        token_chunk_size=3,
        use_checkpoint=True,
    )
    assert result.contexts == 4 and result.questions == 32 and result.supervised_tokens == 64
    assert result.ce == pytest.approx(reports[0], rel=2e-6, abs=2e-6)
    assert result.mse == pytest.approx(reports[1], rel=2e-6, abs=2e-6)
    assert result.hinge == pytest.approx(reports[2], rel=2e-6, abs=2e-6)
    assert result.loss == pytest.approx(float(reference_loss.detach()), rel=2e-6, abs=2e-6)
    assert result.gradient_norm == pytest.approx(float(reference_norm), rel=3e-5, abs=3e-6)
    for name in ("down", "up"):
        torch.testing.assert_close(
            getattr(streamed, name), getattr(reference, name), rtol=5e-5, atol=3e-7
        )
    assert all(parameter.grad is None for parameter in streamed_target.parameters())


@pytest.mark.parametrize("malformation", ["eos", "gold_label", "gold_input"])
def test_malformed_answer_eos_supervision_rejected_before_backward(
    malformation: str,
) -> None:
    captures = [_capture(4, 120 + index) for index in range(4)]
    groups = [_questions(index) for index in range(4)]
    original = groups[3][7]
    input_ids = original.input_ids.clone()
    labels = original.labels.clone()
    if malformation == "eos":
        labels[0, -1] = 3
    elif malformation == "gold_label":
        labels[0, -2] = original.gold_token + 1
    else:
        input_ids[0, -1] = original.gold_token + 1
    groups[3][7] = QuestionBatch(
        input_ids=input_ids,
        attention_mask=original.attention_mask,
        labels=labels,
        gold_token=original.gold_token,
        negative_tokens=original.negative_tokens,
    )
    mapper = _mapper()
    configure_residual_only(mapper)
    mapper.down.grad = torch.randn_like(mapper.down)
    mapper.up.grad = torch.randn_like(mapper.up)
    before = {name: getattr(mapper, name).grad.clone() for name in ("down", "up")}
    optimizer = torch.optim.AdamW([mapper.down, mapper.up], lr=0.005, foreach=False)

    with pytest.raises(ValueError, match="gold token and EOS|gold answer token"):
        streamed_four_context_update(
            mapper,
            ToyReceiver(),
            captures,
            groups,
            optimizer,
            token_chunk_size=2,
        )

    for name, gradient in before.items():
        torch.testing.assert_close(getattr(mapper, name).grad, gradient, rtol=0, atol=0)


def test_yarn_config_and_fixed_contiguous_eight_gpu_map() -> None:
    base = SimpleNamespace(
        model_type="qwen2",
        max_position_embeddings=32_768,
        rope_scaling=None,
    )
    derived = qwen_yarn_config(base)
    assert base.max_position_embeddings == 32_768 and base.rope_scaling is None
    assert derived.max_position_embeddings == 65_536
    assert derived.rope_scaling == {
        "rope_type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 32_768,
    }

    device_map = contiguous_balanced_qwen_device_map(80)
    assigned = [device_map[f"model.layers.{layer}"] for layer in range(80)]
    assert [assigned.count(device) for device in range(1, 8)] == [12, 12, 12, 11, 11, 11, 11]
    assert assigned == sorted(assigned)
    assert device_map["model.embed_tokens"] == 1
    assert device_map["model.norm"] == device_map["lm_head"] == 7
