"""Train-only adjacent-record margin objective for the 72B KV mapper."""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F


FACT = re.compile(r"The (\w+) box is (\w+)\.")
QUESTION = re.compile(r"What color is the (\w+) box\?")


def _single_answer_token(tokenizer: Any, suffix: str, answer: str, eos_id: int) -> int:
    """Return the sole answer token through the production boundary-aware packer."""
    from router.research.real_kv_transfer.cross_family_training import (  # pyright: ignore[reportMissingImports]
        pack_teacher_forcing,
    )

    batch = pack_teacher_forcing(
        tokenizer, [{"suffix": suffix, "answer": answer}], "cpu", eos_id,
    )
    labels = batch["labels"][batch["labels"] != -100].tolist()
    if len(labels) != 2 or labels[-1] != eos_id:
        raise ValueError("neighbor-margin answers must be one token followed by EOS")
    return int(labels[0])


def neighbor_pairs(
    case: Mapping[str, Any], questions: list[dict[str, Any]], tokenizer: Any, eos_id: int,
) -> tuple[dict[int, tuple[int, int]], dict[str, Any]]:
    """Build valid question-index -> (gold, preceding-record) token pairs."""
    prefix = case.get("prefix")
    if not isinstance(prefix, str):
        raise ValueError("neighbor-margin context requires a string active prefix")
    facts = FACT.findall(prefix)
    if len(facts) != len(questions) or not facts:
        raise ValueError("neighbor-margin facts/questions differ")
    pairs: dict[int, tuple[int, int]] = {}
    pair_records: list[list[Any]] = []
    skipped_same = 0
    token_by_color: dict[str, int] = {}
    color_by_token: dict[int, str] = {}

    def register(color: str, token: int) -> None:
        prior_token = token_by_color.get(color)
        if prior_token is not None and prior_token != token:
            raise ValueError("one color string produced inconsistent answer tokens")
        prior_color = color_by_token.get(token)
        if prior_color is not None and prior_color != color:
            raise ValueError("distinct color strings share an answer token")
        token_by_color[color] = token
        color_by_token[token] = color

    for index, ((name, gold), question) in enumerate(zip(facts, questions, strict=True)):
        match = QUESTION.search(str(question.get("suffix", "")))
        if match is None or match.group(1) != name or question.get("answer") != gold:
            raise ValueError("neighbor-margin active record order differs from questions")
        gold_token = _single_answer_token(tokenizer, question["suffix"], gold, eos_id)
        register(gold, gold_token)
        if index == 0:
            continue
        negative = facts[index - 1][1]
        if negative == gold:
            skipped_same += 1
            continue
        negative_token = _single_answer_token(
            tokenizer, question["suffix"], negative, eos_id,
        )
        register(negative, negative_token)
        pairs[index] = (gold_token, negative_token)
        pair_records.append([index, name, gold, negative, gold_token, negative_token])
    if not pairs:
        raise ValueError("neighbor-margin context has no valid adjacent-color pair")
    return pairs, {
        "eligible_count": len(pairs),
        "skipped_first_count": 1,
        "skipped_same_color_count": skipped_same,
        "pair_records": pair_records,
    }


def margin_hinge(
    logits: torch.Tensor, gold_token: int, negative_token: int, margin: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return hinge and signed gold-minus-negative logit margin."""
    signed = logits[..., gold_token] - logits[..., negative_token]
    return torch.relu(logits.new_tensor(margin) - signed), signed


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
) -> dict[str, float | int]:
    """Apply equal-context CE + cache MSE + preceding-record hinge in one update."""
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
    if any(not math.isfinite(value) or value < 0 for value in (mse_weight, margin_weight)):
        raise ValueError("neighbor-margin weights must be finite and nonnegative")
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("neighbor margin must be finite and positive")
    mapper = runtime.mapper
    eos = runtime.target.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    if isinstance(eos, bool) or not isinstance(eos, int) or eos < 0:
        raise ValueError("target EOS token differs")
    contexts = [(case, capture), counterfactual]
    optimizer.zero_grad(set_to_none=True)
    ce_mean = mse_mean = hinge_mean = 0.0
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
        pairs, _ = neighbor_pairs(context_case, questions, runtime.target_tokenizer, eos)
        batches = [
            pack_teacher_forcing(
                runtime.target_tokenizer, [question], runtime.target_input_device, eos,
            )
            for question in questions
        ]
        supervised = sum(int((batch["labels"] != -100).sum()) for batch in batches)
        context_ce = 0.0
        context_hinge = 0.0
        context_margins: list[float] = []
        for index, batch in enumerate(batches):
            cache = build_cache_from_content(
                prediction, runtime.target, normalize_keys=False,
            )
            prefix_mask = batch["attention_mask"].new_ones((1, prediction.shape[1]))
            mask = torch.cat((prefix_mask, batch["attention_mask"]), dim=-1)
            first = int(torch.nonzero((batch["labels"] != -100).any(dim=0))[0])
            keep = batch["input_ids"].shape[1] - first
            output = runtime.target(
                input_ids=batch["input_ids"], attention_mask=mask,
                past_key_values=cache, use_cache=True, logits_to_keep=keep,
            )
            labels = batch["labels"][:, first:].to(output.logits.device)
            ce = F.cross_entropy(
                output.logits.float().reshape(-1, output.logits.shape[-1]),
                labels.reshape(-1), reduction="sum",
            ) / supervised
            objective = ce.to(runtime.mapper_device)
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
        ce_mean += 0.5 * context_ce
        mse_mean += 0.5 * float(mse.detach())
        hinge_mean += 0.5 * context_hinge
        equal_context_margin_mean += 0.5 * (
            sum(context_margins) / len(context_margins)
        )
        question_count += len(questions)
        supervised_count += supervised
        del prediction, x, y, mse, questions, batches
    norm = torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0, error_if_nonfinite=True)
    if not math.isfinite(float(norm)) or float(norm) <= 0:
        raise FloatingPointError("missing or nonfinite mapper gradient")
    optimizer.step()
    if any(parameter.grad is not None for parameter in runtime.source.parameters()):
        raise AssertionError("frozen source model accumulated gradients")
    if any(parameter.grad is not None for parameter in runtime.target.parameters()):
        raise AssertionError("frozen target model accumulated gradients")
    total = ce_mean + mse_weight * mse_mean + margin_weight * hinge_mean
    return {
        "ce": ce_mean,
        "mse": mse_mean,
        "hinge": hinge_mean,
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
    }


__all__ = ["margin_hinge", "neighbor_pairs", "train_update"]
