"""Train-only native attention-response supervision for the 72B KV mapper."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from neighbor_margin_objective_v1 import margin_hinge, neighbor_pairs


LAYERS = 80
QUESTIONS = 8
COSINE_EPS = 1e-8


def _eos_id(runtime: Any) -> int:
    eos = runtime.target.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    if isinstance(eos, bool) or not isinstance(eos, int) or eos < 0:
        raise ValueError("target EOS token differs")
    return eos


def _layers(model: Any) -> list[Any]:
    layers = list(model.model.layers)
    if len(layers) != LAYERS or model.config.num_hidden_layers != LAYERS:
        raise ValueError("attention response requires all 80 receiver layers")
    width = model.config.hidden_size
    if type(width) is not int or width <= 0:
        raise ValueError("receiver hidden width differs")
    if any(layer.self_attn.o_proj.in_features != width for layer in layers):
        raise ValueError("attention projection width differs")
    return layers


def _positions(batch: dict[str, torch.Tensor], eos: int) -> tuple[int, int]:
    labels = batch["labels"]
    if (labels.ndim != 2 or labels.shape[0] != 1
            or labels.shape != batch["input_ids"].shape
            or labels.shape != batch["attention_mask"].shape):
        raise ValueError("attention supervision batch geometry differs")
    positions = tuple(torch.nonzero(labels[0] != -100).flatten().tolist())
    if (len(positions) != 2 or positions != (labels.shape[1] - 2, labels.shape[1] - 1)
            or int(labels[0, positions[-1]]) != eos
            or not bool((batch["attention_mask"][0, list(positions)] == 1).all())):
        raise ValueError("attention supervision requires exactly answer/EOS positions")
    return positions


def _frozen_models(runtime: Any) -> None:
    if (runtime.source.training or runtime.target.training
            or any(parameter.requires_grad for model in (runtime.source, runtime.target)
                   for parameter in model.parameters())):
        raise ValueError("attention teachers require frozen evaluation models")
    if runtime.target.dtype != torch.bfloat16:
        raise ValueError("native attention teacher must use BF16")


class _AttentionCapture:
    """Read only the supervised o_proj inputs; remove every hook on failure."""

    def __init__(self, model: Any, positions: tuple[int, int], length: int,
                 *, teacher: bool) -> None:
        self.layers = _layers(model)
        self.width = int(model.config.hidden_size)
        self.positions = positions
        self.length = length
        self.teacher = teacher
        self.values: list[torch.Tensor | None] = [None] * LAYERS
        self.counts = [0] * LAYERS
        self.handles: list[Any] = []

    def __enter__(self) -> _AttentionCapture:
        try:
            for index, layer in enumerate(self.layers):
                def hook(_module: Any, args: tuple[Any, ...], *, index: int = index) -> None:
                    self.counts[index] += 1
                    if self.counts[index] != 1:
                        raise ValueError("attention hook fired more than once for a layer")
                    value = args[0] if args else None
                    if (not isinstance(value, torch.Tensor)
                            or value.shape != (1, self.length, self.width)):
                        raise ValueError("attention hook input shape differs")
                    if value.dtype != torch.bfloat16:
                        raise ValueError("attention hook input must be BF16")
                    selected = value[0, list(self.positions), :]
                    if self.teacher:
                        selected = selected.detach().float().cpu()
                    else:
                        selected = selected.float()
                        if not selected.requires_grad:
                            raise ValueError("student attention response is detached")
                    self.values[index] = selected

                self.handles.append(layer.self_attn.o_proj.register_forward_pre_hook(hook))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_exc: Any) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def finish(self) -> list[torch.Tensor]:
        if self.counts != [1] * LAYERS or any(value is None for value in self.values):
            raise ValueError("attention hook layer coverage differs")
        values = [value for value in self.values if value is not None]
        if any(not bool(torch.isfinite(value).all()) for value in values):
            raise FloatingPointError("nonfinite attention response")
        return values


@torch.no_grad()
def capture_training_case(runtime: Any, case: dict[str, Any]) -> dict[str, Any]:
    from router.research.real_kv_transfer.cross_family_multigpu import (  # pyright: ignore[reportMissingImports]
        _capture_content_to_device,
    )
    from router.research.real_kv_transfer.cross_family_prefill import (  # pyright: ignore[reportMissingImports]
        dynamic, pairs,
    )
    from router.research.real_kv_transfer.cross_family_scale_data import (  # pyright: ignore[reportMissingImports]
        expand_questions,
    )
    from router.research.real_kv_transfer.cross_family_training import (  # pyright: ignore[reportMissingImports]
        pack_teacher_forcing,
    )

    _frozen_models(runtime)
    _layers(runtime.target)
    eos = _eos_id(runtime)
    questions = expand_questions([case])
    if len(questions) != QUESTIONS:
        raise ValueError("attention capture requires eight training questions")
    source = runtime.capture_source(case["prefix"])
    native_output = runtime.target(
        input_ids=runtime.target_ids(case["prefix"]), use_cache=True, logits_to_keep=1,
    )
    native_cache = native_output.past_key_values
    del native_output
    native_layers = pairs(native_cache)
    prefix_tokens = int(source.target_tokens)
    if len(native_layers) != LAYERS or any(
        key.ndim != 4 or value.shape != key.shape or key.shape[0] != 1
        or key.shape[-2] != prefix_tokens or key.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
        for key, value in native_layers
    ):
        raise ValueError("native teacher prefix cache geometry differs")
    target = _capture_content_to_device(
        native_cache, runtime.target, runtime.mapper_device,
    ).cpu().to(torch.bfloat16)
    item = {
        "source": source.features.cpu().to(torch.bfloat16), "target": target,
        "case_id": case["id"], "source_tokens": source.source_tokens,
        "target_tokens": source.target_tokens,
    }
    if item["source"].shape[1] != target.shape[1] or target.shape[1] != prefix_tokens:
        raise AssertionError("capture source/target lengths differ")
    del source, target
    teacher_attention = []
    positions_audit = []
    for question in questions:
        batch = pack_teacher_forcing(
            runtime.target_tokenizer, [question], runtime.target_input_device, eos,
        )
        positions = _positions(batch, eos)
        prefix_mask = batch["attention_mask"].new_ones((1, prefix_tokens))
        mask = torch.cat((prefix_mask, batch["attention_mask"]), dim=-1)
        # Production dynamic() clones every tensor, leaving the native template intact.
        cache = dynamic(native_layers)
        with _AttentionCapture(runtime.target, positions, batch["input_ids"].shape[1],
                               teacher=True) as observer:
            output = runtime.target(
                input_ids=batch["input_ids"], attention_mask=mask,
                past_key_values=cache, use_cache=True, logits_to_keep=2,
            )
        teacher_attention.append(observer.finish())
        positions_audit.append(list(positions))
        del output, cache, observer, batch, mask, prefix_mask
    del native_cache, native_layers
    item["teacher_attention"] = teacher_attention
    item["teacher_attention_audit"] = {
        "questions": QUESTIONS, "layers": LAYERS, "supervised_positions": QUESTIONS * 2,
        "layer_position_vectors": QUESTIONS * 2 * LAYERS,
        "prefix_forwards": 1, "suffix_forwards": QUESTIONS,
        "finite": True, "detached": True, "stored_device": "cpu",
        "stored_dtype": "torch.float32", "native_cache_retained": False,
        "positions": positions_audit,
    }
    return item


def _teacher_for_context(runtime: Any, case: dict[str, Any], capture: dict[str, Any],
                         batches: list[dict[str, torch.Tensor]], eos: int
                         ) -> list[list[torch.Tensor]]:
    teacher = capture.get("teacher_attention")
    audit = capture.get("teacher_attention_audit")
    expected_audit = {
        "questions": QUESTIONS, "layers": LAYERS, "supervised_positions": QUESTIONS * 2,
        "layer_position_vectors": QUESTIONS * 2 * LAYERS,
        "prefix_forwards": 1, "suffix_forwards": QUESTIONS,
        "finite": True, "detached": True, "stored_device": "cpu",
        "stored_dtype": "torch.float32", "native_cache_retained": False,
        "positions": [list(_positions(batch, eos)) for batch in batches],
    }
    if (capture.get("case_id") != case["id"] or audit != expected_audit
            or not isinstance(teacher, list) or len(teacher) != QUESTIONS):
        raise ValueError("teacher attention capture binding differs")
    for values in teacher:
        if not isinstance(values, list) or len(values) != LAYERS:
            raise ValueError("teacher attention layer coverage differs")
        for value in values:
            if (not isinstance(value, torch.Tensor)
                    or value.shape != (2, runtime.target.config.hidden_size)
                    or value.dtype != torch.float32 or value.device.type != "cpu"
                    or value.requires_grad or value.grad_fn is not None):
                raise ValueError("teacher attention tensor geometry or detachment differs")
            if not bool(torch.isfinite(value).all()):
                raise FloatingPointError("nonfinite teacher attention capture")
    return teacher


def attention_response_loss(student: list[torch.Tensor], teacher: list[torch.Tensor],
                            device: Any) -> torch.Tensor:
    if len(student) != LAYERS or len(teacher) != LAYERS:
        raise ValueError("attention response loss requires all 80 layers")
    losses = []
    for actual, expected in zip(student, teacher, strict=True):
        if actual.ndim != 2 or actual.shape[0] != 2 or actual.shape != expected.shape:
            raise ValueError("attention response loss requires two matching supervised vectors")
        expected = expected.detach().to(device=actual.device, dtype=torch.float32)
        cosine = F.cosine_similarity(actual.float(), expected, dim=-1, eps=COSINE_EPS)
        losses.append((1.0 - cosine).mean().to(device))
    loss = torch.stack(losses).mean()
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("nonfinite attention response loss")
    return loss


def train_update(
    runtime: Any,
    case: dict[str, Any],
    capture: dict[str, Any],
    optimizer: Any,
    mse_weight: float = 0.05,
    *,
    counterfactual: tuple[dict[str, Any], dict[str, Any]],
    margin_weight: float = 0.1,
    margin: float = 1.0,
    attention_weight: float = 0.05,
) -> dict[str, float | int]:
    """Preserve the neighbor objective and add mean native attention cosine loss."""
    from router.research.real_kv_transfer.cross_family_multigpu import (  # pyright: ignore[reportMissingImports]
        build_cache_from_content,
    )
    from router.research.real_kv_transfer.cross_family_scale_data import (  # pyright: ignore[reportMissingImports]
        expand_questions,
    )
    from router.research.real_kv_transfer.cross_family_training import (  # pyright: ignore[reportMissingImports]
        pack_teacher_forcing,
    )

    if counterfactual is None:
        raise ValueError("neighbor-margin objective requires a counterfactual context")
    if any(not math.isfinite(value) or value < 0
           for value in (mse_weight, margin_weight, attention_weight)):
        raise ValueError("neighbor-margin weights must be finite and nonnegative")
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("neighbor margin must be finite and positive")
    mapper = runtime.mapper
    _frozen_models(runtime)
    _layers(runtime.target)
    if {name for name, parameter in mapper.named_parameters() if parameter.requires_grad} != {
        "down", "up",
    }:
        raise ValueError("attention objective requires residual-only mapper training")
    eos = _eos_id(runtime)
    contexts = [(case, capture), counterfactual]
    optimizer.zero_grad(set_to_none=True)
    ce_mean = mse_mean = hinge_mean = 0.0
    attention_mean = 0.0
    question_count = supervised_count = eligible_count = active_count = 0
    margins: list[float] = []
    equal_context_margin_mean = 0.0
    for context_case, context_capture in contexts:
        x = context_capture["source"].to(
            device=runtime.mapper_device, dtype=torch.float32,
        )
        y = context_capture["target"].to(
            device=runtime.mapper_device, dtype=torch.float32,
        )
        prediction = mapper(x)
        mse = ((prediction - y) / mapper.y_scale).square().mean()
        questions = expand_questions([context_case])
        if len(questions) != QUESTIONS:
            raise ValueError("attention objective requires eight questions per context")
        pairs, _ = neighbor_pairs(context_case, questions, runtime.target_tokenizer, eos)
        batches = [
            pack_teacher_forcing(
                runtime.target_tokenizer, [question], runtime.target_input_device, eos,
            )
            for question in questions
        ]
        teacher = _teacher_for_context(runtime, context_case, context_capture, batches, eos)
        supervised = sum(int((batch["labels"] != -100).sum()) for batch in batches)
        context_ce = 0.0
        context_hinge = 0.0
        context_attention = 0.0
        context_margins: list[float] = []
        for index, batch in enumerate(batches):
            cache = build_cache_from_content(
                prediction, runtime.target, normalize_keys=False,
            )
            prefix_mask = batch["attention_mask"].new_ones((1, prediction.shape[1]))
            mask = torch.cat((prefix_mask, batch["attention_mask"]), dim=-1)
            first = int(torch.nonzero((batch["labels"] != -100).any(dim=0))[0])
            keep = batch["input_ids"].shape[1] - first
            positions = _positions(batch, eos)
            with _AttentionCapture(runtime.target, positions, batch["input_ids"].shape[1],
                                   teacher=False) as observer:
                output = runtime.target(
                    input_ids=batch["input_ids"], attention_mask=mask,
                    past_key_values=cache, use_cache=True, logits_to_keep=keep,
                )
            responses = observer.finish()
            attention = attention_response_loss(responses, teacher[index], runtime.mapper_device)
            labels = batch["labels"][:, first:].to(output.logits.device)
            ce = F.cross_entropy(
                output.logits.float().reshape(-1, output.logits.shape[-1]),
                labels.reshape(-1), reduction="sum",
            ) / supervised
            objective = ce.to(runtime.mapper_device)
            objective = objective + attention_weight * attention / len(batches)
            context_attention += float(attention.detach()) / len(batches)
            if index == 0:
                objective = objective + mse_weight * mse
            if index in pairs:
                gold, negative = pairs[index]
                if int(labels[0, 0].item()) != gold:
                    raise ValueError("neighbor gold token differs from supervised first label")
                hinge, signed = margin_hinge(
                    output.logits.float()[0, 0], gold, negative, margin,
                )
                objective = objective + margin_weight * hinge.to(
                    runtime.mapper_device,
                ) / len(pairs)
                hinge_value, signed_value = float(hinge.detach()), float(signed.detach())
                context_hinge += hinge_value / len(pairs)
                margins.append(signed_value)
                context_margins.append(signed_value)
                eligible_count += 1
                active_count += int(hinge_value > 0.0)
                del hinge, signed
            loss = 0.5 * objective
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite neighbor-margin objective")
            context_ce += float(ce.detach())
            loss.backward(retain_graph=index + 1 < len(batches))
            del output, cache, objective, loss, ce, labels, mask, prefix_mask
            del attention, responses, observer
        ce_mean += 0.5 * context_ce
        mse_mean += 0.5 * float(mse.detach())
        hinge_mean += 0.5 * context_hinge
        attention_mean += 0.5 * context_attention
        equal_context_margin_mean += 0.5 * (
            sum(context_margins) / len(context_margins)
        )
        question_count += len(questions)
        supervised_count += supervised
        del prediction, x, y, mse, questions, batches, teacher
    if any(parameter.grad is not None for name, parameter in mapper.named_parameters()
           if name not in {"down", "up"}):
        raise AssertionError("frozen mapper parameters accumulated gradients")
    if any(parameter.grad is not None for model in (runtime.source, runtime.target)
           for parameter in model.parameters()):
        raise AssertionError("frozen model accumulated gradients")
    norm = torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0, error_if_nonfinite=True)
    if not math.isfinite(float(norm)) or float(norm) <= 0:
        raise FloatingPointError("missing or nonfinite mapper gradient")
    optimizer.step()
    if any(parameter.grad is not None for parameter in runtime.source.parameters()):
        raise AssertionError("frozen source model accumulated gradients")
    if any(parameter.grad is not None for parameter in runtime.target.parameters()):
        raise AssertionError("frozen target model accumulated gradients")
    total = (ce_mean + mse_weight * mse_mean + margin_weight * hinge_mean
             + attention_weight * attention_mean)
    return {
        "ce": ce_mean,
        "mse": mse_mean,
        "hinge": hinge_mean,
        "attention_response": attention_mean,
        "loss": total,
        "gradient_norm": float(norm),
        "questions": question_count,
        "supervised_tokens": supervised_count,
        "eligible_pairs": eligible_count,
        "active_pairs": active_count,
        "mean_margin": equal_context_margin_mean,
        "minimum_margin": min(margins),
        "neighbor_margin": margin,
        "neighbor_margin_weight": margin_weight,
        "mse_weight": mse_weight,
        "equal_context_weight": 0.5,
        "attention_weight": attention_weight, "attention_cosine_eps": COSINE_EPS,
        "attention_layers": LAYERS, "attention_supervised_positions": supervised_count,
        "teacher_prefix_forwards": len(contexts),
        "teacher_suffix_forwards": question_count,
        "teacher_layer_position_vectors": supervised_count * LAYERS,
        "teacher_attention_finite": True, "teacher_attention_detached": True,
        "native_cache_retained": False,
    }


__all__ = ["capture_training_case", "margin_hinge", "neighbor_pairs", "train_update"]
