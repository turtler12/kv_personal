"""One deterministic record-order augmentation and four-context neighbor objective.

Only FACT spans move. The local PRNG is seeded from the original factual identity,
never context length, development data, token counts, or model outcomes.
"""
from __future__ import annotations

import copy
import hashlib
import math
import random
import re
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from neighbor_margin_objective_v1 import FACT, margin_hinge, neighbor_pairs

AUGMENTATION_SEED = 202610052
MAXIMUM_DRAWS = 100000
RECORDS = 8


def valid_permutation(permutation: Sequence[int]) -> bool:
    return (len(permutation) == RECORDS
            and all(type(index) is int for index in permutation)
            and sorted(permutation) == list(range(RECORDS))
            and all(index != value for index, value in enumerate(permutation))
            and all(right != left + 1 for left, right in zip(permutation, permutation[1:])))


def deterministic_permutation_record(
    original_identity: str, seed: int = AUGMENTATION_SEED,
) -> tuple[tuple[int, ...], int]:
    if (not isinstance(original_identity, str)
            or re.fullmatch(r"[0-9a-f]{64}", original_identity) is None
            or type(seed) is not int or seed != AUGMENTATION_SEED):
        raise ValueError("record permutation requires the frozen seed and original identity SHA256")
    seed_value = int.from_bytes(hashlib.sha256(
        f"record-order-v1:{seed}:{original_identity}".encode("ascii")).digest(), "big")
    rng = random.Random(seed_value)
    for draw in range(1, MAXIMUM_DRAWS + 1):
        permutation = list(range(RECORDS))
        rng.shuffle(permutation)
        if valid_permutation(permutation):
            return tuple(permutation), draw
    raise RuntimeError("no valid record permutation within the fixed draw bound")


def deterministic_permutation(original_identity: str, seed: int = AUGMENTATION_SEED) -> tuple[int, ...]:
    return deterministic_permutation_record(original_identity, seed)[0]


def non_fact_segments(prefix: str) -> list[str]:
    matches = list(FACT.finditer(prefix))
    return [prefix[left:right] for left, right in zip(
        [0] + [match.end() for match in matches],
        [match.start() for match in matches] + [len(prefix)], strict=True)]


def permute_case(case: dict[str, Any], permutation: Sequence[int]) -> dict[str, Any]:
    """Move each complete fact sentence into its new slot without changing separators."""
    if not valid_permutation(permutation):
        raise ValueError("record permutation must move all eight records and break directed adjacency")
    original = list(FACT.finditer(case["prefix"]))
    wrong = list(FACT.finditer(case["wrong_prefix"]))
    names = [match.group(1) for match in original]
    if (len(original) != RECORDS or len(wrong) != RECORDS or len(set(names)) != RECORDS
            or names != [match.group(1) for match in wrong]
            or non_fact_segments(case["prefix"]) != non_fact_segments(case["wrong_prefix"])):
        raise ValueError("original/counterfactual fact slots differ")
    result = copy.deepcopy(case)
    for key, matches in (("prefix", original), ("wrong_prefix", wrong)):
        gaps = non_fact_segments(case[key])
        parts = [gaps[0]]
        for slot, source_index in enumerate(permutation):
            parts.extend((matches[source_index].group(0), gaps[slot + 1]))
        result[key] = "".join(parts)
        if (non_fact_segments(result[key]) != gaps
                or sorted(FACT.findall(result[key])) != sorted(FACT.findall(case[key]))):
            raise AssertionError("permutation changed factual identity or non-fact bytes")
    result["id"] = f"{case['id']}-record-order"
    return result


def train_update(
    runtime: Any,
    contexts: list[dict[str, Any]],
    optimizer: Any,
    mse_weight: float = 0.05,
    *,
    capture_training_case: Any,
    margin_weight: float = 0.1,
    margin: float = 1.0,
) -> dict[str, float | int]:
    """Apply the unchanged neighbor loss over four sequentially captured contexts."""
    from router.research.real_kv_transfer.cross_family_multigpu import (  # pyright: ignore[reportMissingImports]
        build_cache_from_content,
    )
    from router.research.real_kv_transfer.cross_family_scale_data import (  # pyright: ignore[reportMissingImports]
        expand_questions,
    )
    from router.research.real_kv_transfer.cross_family_training import (  # pyright: ignore[reportMissingImports]
        pack_teacher_forcing,
    )

    if len(contexts) != 4:
        raise ValueError("record-order objective requires exactly four contexts")
    for model in (runtime.source, runtime.target):
        if any(parameter.requires_grad or parameter.grad is not None for parameter in model.parameters()):
            raise AssertionError("source and target models must be frozen and gradient-free")
    if any(not math.isfinite(value) or value < 0 for value in (mse_weight, margin_weight)):
        raise ValueError("neighbor-margin weights must be finite and nonnegative")
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("neighbor margin must be finite and positive")
    mapper = runtime.mapper
    eos = runtime.target.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    if isinstance(eos, bool) or not isinstance(eos, int) or eos < 0:
        raise ValueError("target EOS token differs")
    optimizer.zero_grad(set_to_none=True)
    ce_mean = mse_mean = hinge_mean = 0.0
    question_count = supervised_count = eligible_count = active_count = 0
    margins: list[float] = []
    equal_context_margin_mean = 0.0
    for context_case in contexts:
        context_capture = capture_training_case(runtime, context_case)
        if (context_capture["source"].requires_grad or context_capture["target"].requires_grad
                or not torch.isfinite(context_capture["source"]).all()
                or not torch.isfinite(context_capture["target"]).all()):
            raise ValueError("captured frozen training features must be detached and finite")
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
        if len(questions) != 8 or supervised != 16:
            raise ValueError("record-order context supervision must be eight answer/EOS pairs")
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
            loss = 0.25 * objective
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite neighbor-margin objective")
            context_ce += float(ce.detach())
            loss.backward(retain_graph=index + 1 < len(batches))
            del output, cache, objective, loss, ce, labels, mask, prefix_mask
        ce_mean += 0.25 * context_ce
        mse_mean += 0.25 * float(mse.detach())
        hinge_mean += 0.25 * context_hinge
        equal_context_margin_mean += 0.25 * (
            sum(context_margins) / len(context_margins)
        )
        question_count += len(questions)
        supervised_count += supervised
        del prediction, x, y, mse, questions, batches, context_capture
    trainable = [parameter for parameter in mapper.parameters() if parameter.requires_grad]
    if (not trainable or any(parameter.grad is not None for parameter in mapper.parameters()
                             if not parameter.requires_grad)
            or any(parameter.grad is None or not torch.isfinite(parameter.grad).all()
                   for parameter in trainable)):
        raise AssertionError("only trainable mapper parameters may accumulate finite gradients")
    for model in (runtime.source, runtime.target):
        if any(parameter.grad is not None for parameter in model.parameters()):
            raise AssertionError("frozen model accumulated gradients")
    norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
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
        "contexts": len(contexts),
        "questions": question_count,
        "supervised_tokens": supervised_count,
        "eligible_pairs": eligible_count,
        "active_pairs": active_count,
        "mean_margin": equal_context_margin_mean,
        "minimum_margin": min(margins),
        "neighbor_margin": margin,
        "neighbor_margin_weight": margin_weight,
        "mse_weight": mse_weight,
        "equal_context_weight": 0.25,
    }

