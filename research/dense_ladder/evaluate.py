"""Downstream evaluation for staged Dense Latent cache translations.

The source model is deliberately absent from this module.  A caller supplies
unrotated source content caches through ``cache_loader``; only the receiver and
one adapter are resident while an arm is scored.  Multiple-choice accuracy is
computed with summed teacher-forced log probabilities over complete
continuations, never by assuming that an answer label is one token.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import copy
import json
from pathlib import Path
import re
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from dense_latent_replication.data import extract_final_answer, score_answer
from dense_latent_replication.modeling import LegacyCache
from dense_latent_replication.runtime import (
    content_to_cache,
    greedy_generate,
    prefill_content,
    receiver_ids as original_receiver_ids,
    source_ids as original_source_ids,
    suffix_hidden,
)
from .data import PROMPT_PROTOCOL


SCHEMA_VERSION = "dense-ladder-eval.v1"
FORCED_CHOICE_PROTOCOL = "teacher-forced-summed-logprob-v2"
GENERATION_PROTOCOL = "generation-final-answer-v1"
_MC_TASKS = {"arc_challenge", "mmlu_redux", "medqa", "openbookqa"}
_GENERATION_TASKS = {"gsm8k", "math_algebra", "math500"}
_CHOICE_LINE = re.compile(r"^\s*([A-J])\s*[.)]\s+", re.MULTILINE)
_TASK_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


@dataclass(frozen=True)
class AdapterEvaluation:
    """An adapter and the immutable facts needed to interpret its scores."""

    name: str
    adapter: Any
    provenance: Mapping[str, Any]
    cache_loader: Callable[[Mapping[str, Any]], LegacyCache] | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("adapter name must be non-empty")
        regime = str(self.provenance.get("regime", "")).strip()
        if not regime:
            raise ValueError(f"adapter {self.name!r} provenance requires regime")


def _wire_ids(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        ids = tokenizer.encode(text, add_special_tokens=False)
    else:
        encoded = tokenizer(text, add_special_tokens=False)
        ids = encoded["input_ids"]
    if isinstance(ids, Tensor):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        if len(ids) != 1:
            raise ValueError("tokenizer returned more than one sequence")
        ids = ids[0]
    result = [int(token) for token in ids]
    if not result:
        raise ValueError("canonical chat wire tokenized to an empty sequence")
    return result


def canonical_source_text(question: str) -> str:
    """A complete Qwen user turn, with no assistant-generation prefix."""
    question = question.strip()
    if not question:
        raise ValueError("question must be non-empty")
    return f"<|im_start|>user\n{question}<|im_end|>\n"


def canonical_receiver_text(task: str, question_or_none: str | None = None) -> str:
    """Qwen receiver turn matching the original aware/unaware boundaries.

    This fixed wire is tokenized by the caller's canonical tokenizer, so Base
    checkpoints do not need to expose a chat template.  The unaware user turn
    contains task instructions only and never contains a question or answer.
    """
    if not _TASK_NAME.fullmatch(task):
        raise ValueError("task must be a short identifier, not prompt content")
    label = task.replace("_", " ")
    system = (
        f"Prompt protocol dense-latent-qwen-v1. Solve the {label} task. "
        "Give concise step-by-step reasoning and end with exactly `Answer: <answer>`."
    )
    if question_or_none is None:
        user = "Use only the problem information provided through the transferred memory."
    else:
        user = question_or_none.strip()
        if not user:
            raise ValueError("aware receiver question must be non-empty")
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def canonical_source_ids(tokenizer: Any, question: str) -> list[int]:
    try:
        return original_source_ids(tokenizer, question)
    except AttributeError:
        # Minimal tokenizers used by unit tests need only implement ``encode``.
        return _wire_ids(tokenizer, canonical_source_text(question))


def canonical_receiver_ids(
    tokenizer: Any, task: str, question_or_none: str | None = None
) -> list[int]:
    try:
        return original_receiver_ids(tokenizer, question_or_none, task)
    except AttributeError:
        return _wire_ids(tokenizer, canonical_receiver_text(task, question_or_none))


def _choice_labels(row: Mapping[str, Any]) -> tuple[str, ...]:
    explicit = row.get("choice_labels")
    if explicit is not None:
        if not isinstance(explicit, Sequence) or isinstance(explicit, str):
            raise ValueError("choice_labels must be a sequence")
        labels = tuple(str(label).strip().upper() for label in explicit)
    else:
        matches = list(_CHOICE_LINE.finditer(str(row.get("question", ""))))
        starts = [index for index, match in enumerate(matches) if match.group(1) == "A"]
        labels = (
            tuple(match.group(1) for match in matches[starts[-1] :])
            if starts
            else ()
        )
    if len(labels) < 2 or len(labels) > 10:
        raise ValueError(f"row {row.get('id')!r} must expose 2-10 answer labels")
    expected = tuple(chr(ord("A") + index) for index in range(len(labels)))
    if labels != expected:
        raise ValueError(f"choice labels must be consecutive from A; got {labels!r}")
    gold = str(row.get("gold_answer", "")).strip().upper()
    if gold not in labels:
        raise ValueError(f"gold answer {gold!r} is absent from choices {labels!r}")
    return labels


def _contextual_completion_ids(
    tokenizer: Any, prompt_text: str, completion: str
) -> tuple[list[int], list[int]]:
    """Tokenize prompt+completion jointly and prove the prompt boundary is exact."""
    prompt = _wire_ids(tokenizer, prompt_text)
    combined = _wire_ids(tokenizer, prompt_text + completion)
    if combined[: len(prompt)] != prompt:
        raise ValueError(
            "tokenizer merges across the receiver/completion boundary; "
            "the canonical prompt must end at an exact token boundary"
        )
    continuation = combined[len(prompt) :]
    if not continuation:
        raise ValueError("answer continuation tokenized to an empty sequence")
    return prompt, continuation


@torch.no_grad()
def score_forced_choices(
    model: Any,
    tokenizer: Any,
    cache: Any | None,
    *,
    prompt_text: str,
    labels: Sequence[str],
    device: str | torch.device,
) -> dict[str, Any]:
    """Score complete ``Answer: X`` continuations with summed log probability."""
    target_device = torch.device(device)
    scores: dict[str, float] = {}
    token_counts: dict[str, int] = {}
    candidate_ids: dict[str, list[int]] = {}
    prompt_ids: list[int] | None = None
    for raw_label in labels:
        label = str(raw_label).strip().upper()
        candidate_prompt, continuation = _contextual_completion_ids(
            tokenizer, prompt_text, f"Answer: {label}"
        )
        if prompt_ids is None:
            prompt_ids = candidate_prompt
        elif candidate_prompt != prompt_ids:
            raise ValueError("candidate tokenization changed the receiver prompt boundary")
        token_counts[label] = len(continuation)
        candidate_ids[label] = continuation

    assert prompt_ids is not None
    continuations = list(candidate_ids.values())
    fast_path = (
        len({len(tokens) for tokens in continuations}) == 1
        and len(continuations[0]) >= 1
        and all(tokens[:-1] == continuations[0][:-1] for tokens in continuations[1:])
    )
    if fast_path:
        common = continuations[0][:-1]
        teacher = prompt_ids + common
        hidden = suffix_hidden(
            model,
            torch.tensor([teacher], device=target_device, dtype=torch.long),
            cache,
        )
        selected = hidden[:, len(prompt_ids) - 1 :]
        if selected.shape[1] != len(common) + 1:
            raise RuntimeError("teacher-forcing position mismatch")
        log_probs = F.log_softmax(model.lm_head(selected).float()[0], dim=-1)
        shared = 0.0
        if common:
            common_targets = torch.tensor(common, device=log_probs.device, dtype=torch.long)
            shared = float(
                log_probs[:-1].gather(1, common_targets[:, None]).sum().item()
            )
        for label, continuation in candidate_ids.items():
            scores[label] = shared + float(log_probs[-1, continuation[-1]].item())
    else:
        for label, continuation in candidate_ids.items():
            # General path for labels whose contextual form spans multiple or
            # differently segmented tokens.
            teacher = prompt_ids + continuation[:-1]
            hidden = suffix_hidden(
                model,
                torch.tensor([teacher], device=target_device, dtype=torch.long),
                cache,
            )
            selected = hidden[:, len(prompt_ids) - 1 :]
            if selected.shape[1] != len(continuation):
                raise RuntimeError("teacher-forcing position mismatch")
            logits = model.lm_head(selected).float()
            targets = torch.tensor(continuation, device=logits.device, dtype=torch.long)
            log_probs = F.log_softmax(logits[0], dim=-1)
            score = log_probs.gather(1, targets[:, None]).sum()
            scores[label] = float(score.item())
    prediction = max(labels, key=lambda label: scores[str(label).strip().upper()])
    prediction = str(prediction).strip().upper()
    return {
        "prediction": prediction,
        "candidate_logprobs": scores,
        "candidate_token_counts": token_counts,
        "candidate_token_ids": candidate_ids,
    }


def _to_device(content: LegacyCache, device: torch.device) -> LegacyCache:
    if isinstance(content, Mapping):
        for key in ("content", "layers", "cache"):
            if key in content:
                content = content[key]
                break
    if not content:
        raise ValueError("staged source content cache is empty")
    return tuple(
        (
            key.to(device=device, non_blocking=True),
            value.to(device=device, non_blocking=True),
        )
        for key, value in content
    )


def _adapter_specs(
    adapters: Mapping[str, Any] | Sequence[AdapterEvaluation],
) -> list[AdapterEvaluation]:
    if isinstance(adapters, Mapping):
        specs = []
        for name, value in adapters.items():
            if isinstance(value, AdapterEvaluation):
                if value.name != name:
                    raise ValueError("adapter mapping key must equal AdapterEvaluation.name")
                specs.append(value)
            elif isinstance(value, Mapping) and "adapter" in value:
                specs.append(
                    AdapterEvaluation(
                        str(name),
                        value["adapter"],
                        copy.deepcopy(value.get("provenance", {})),
                        value.get("cache_loader"),
                    )
                )
            else:
                raise TypeError(
                    "adapter mappings require AdapterEvaluation or "
                    "{'adapter': ..., 'provenance': ...} values"
                )
        return specs
    return list(adapters)


def _validate_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    validated: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        required = ("id", "task", "question", "gold_answer")
        if any(not str(row.get(key, "")).strip() for key in required):
            raise ValueError(f"evaluation row requires non-empty fields {required}")
        identifier = str(row["id"])
        if identifier in seen:
            raise ValueError(f"duplicate evaluation row id: {identifier}")
        seen.add(identifier)
        task = str(row["task"])
        if task not in _MC_TASKS | _GENERATION_TASKS:
            raise ValueError(f"unsupported evaluation task: {task}")
        if not row.get("benchmark_labels", {}).get("single_choice_scorable", True):
            continue
        if task in _MC_TASKS:
            _choice_labels(row)
        validated.append(row)
    if not validated:
        raise ValueError("no valid evaluation rows remain")
    return validated


def _derangement(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[str(row["task"])].append(row)
    result: dict[str, Mapping[str, Any]] = {}
    for task, selected in by_task.items():
        if len(selected) < 2:
            raise ValueError(f"wrong-cache control requires at least two rows for {task}")
        for index, row in enumerate(selected):
            result[str(row["id"])] = selected[(index + 1) % len(selected)]
    return result


def _observation(
    *,
    row: Mapping[str, Any],
    target_node: str,
    adapter_name: str | None,
    regime: str,
    mode: str,
    result: Mapping[str, Any],
    provenance: Mapping[str, Any],
    source_id: str | None,
    wrong_source_id: str | None = None,
    metric_protocol: str = FORCED_CHOICE_PROTOCOL,
) -> dict[str, Any]:
    gold = str(row["gold_answer"]).strip().upper()
    prediction = str(result["prediction"]).strip().upper()
    nested_provenance = copy.deepcopy(dict(provenance))
    adapter_regime = nested_provenance.pop("regime", None)
    if adapter_regime is not None and str(adapter_regime) != regime:
        nested_provenance["adapter_regime"] = adapter_regime
    value = {
        "schema_version": SCHEMA_VERSION,
        "id": str(row["id"]),
        "task": str(row["task"]),
        "target_node": target_node,
        "adapter_name": adapter_name,
        "regime": regime,
        "mode": mode,
        "gold": gold,
        "prediction": prediction,
        "correct": prediction == gold,
        "valid": bool(result.get("valid", prediction)),
        "source_id": source_id,
        "wrong_source_id": wrong_source_id,
        "prompt_protocol": PROMPT_PROTOCOL,
        "metric_protocol": metric_protocol,
        "provenance": {
            **nested_provenance,
            "prompt_protocol": PROMPT_PROTOCOL,
            "metric_protocol": metric_protocol,
        },
    }
    value.update(result)
    value["prediction"] = prediction
    return value


def _score_arm(
    model: Any,
    tokenizer: Any,
    row: Mapping[str, Any],
    cache: Any | None,
    *,
    aware: bool,
    device: torch.device,
    max_new_tokens: int,
) -> tuple[dict[str, Any], str]:
    task = str(row["task"])
    question = str(row["question"]) if aware else None
    prompt_ids = canonical_receiver_ids(tokenizer, task, question)
    try:
        prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=False)
    except (AttributeError, TypeError):
        prompt_text = canonical_receiver_text(task, question)
    if _wire_ids(tokenizer, prompt_text) != prompt_ids:
        raise ValueError("canonical receiver token IDs do not round-trip through tokenizer.decode")
    if task in _MC_TASKS:
        return (
            score_forced_choices(
                model,
                tokenizer,
                cache,
                prompt_text=prompt_text,
                labels=_choice_labels(row),
                device=device,
            ),
            FORCED_CHOICE_PROTOCOL,
        )
    if max_new_tokens <= 0:
        raise ValueError(
            f"generation row {row['id']!r} requires provenance.generation_max_new_tokens"
        )
    generated = greedy_generate(
        model,
        tokenizer,
        cache,
        _wire_ids(tokenizer, prompt_text),
        max_new_tokens=max_new_tokens,
    )
    generated["prediction"] = generated["text"]
    generated["correct"] = bool(score_answer(generated["text"], row))
    generated["valid"] = extract_final_answer(generated["text"]) is not None
    return generated, GENERATION_PROTOCOL


@torch.no_grad()
def evaluate_target(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    cache_loader: Callable[[Mapping[str, Any]], LegacyCache],
    adapters: Mapping[str, Any] | Sequence[AdapterEvaluation],
    target_node: str,
    output_path: str | Path,
    provenance: Mapping[str, Any],
    device: str | torch.device,
    *,
    emit_baselines: bool = True,
    append: bool = False,
) -> dict[str, Any]:
    """Evaluate one resident receiver against staged source content caches.

    Native and no-source controls are emitted once per row when
    ``emit_baselines`` is true.  Every adapter gets mapped-unaware and
    wrong-cache arms; mapped-aware is enabled by
    ``provenance['include_mapped_aware']``.  ``append`` supports sequential
    one-adapter GPU runs while retaining an atomic final file replacement.
    """
    if not target_node.strip():
        raise ValueError("target_node must be non-empty")
    selected = _validate_rows(rows)
    specs = _adapter_specs(adapters)
    if not specs and not emit_baselines:
        raise ValueError("nothing to evaluate: baselines disabled and no adapters supplied")
    target_device = torch.device(device)
    include_aware = bool(provenance.get("include_mapped_aware", False))
    max_new_tokens = int(provenance.get("generation_max_new_tokens", 0))
    wrong = _derangement(selected) if specs else {}
    output: list[dict[str, Any]] = []
    baseline_provenance = dict(provenance)
    if len(specs) == 1:
        baseline_provenance.update(specs[0].provenance)

    for row in selected:
        question = str(row["question"])
        if emit_baselines:
            native_ids = torch.tensor(
                [canonical_source_ids(tokenizer, question)],
                device=target_device,
                dtype=torch.long,
            )
            native_content = prefill_content(model, native_ids)
            native_cache = content_to_cache(model, native_content)
            native_result, native_metric = _score_arm(
                model,
                tokenizer,
                row,
                native_cache,
                aware=False,
                device=target_device,
                max_new_tokens=max_new_tokens,
            )
            output.append(
                _observation(
                    row=row,
                    target_node=target_node,
                    adapter_name=None,
                    regime="native",
                    mode="native",
                    result=native_result,
                    provenance={**baseline_provenance, "source_node": target_node},
                    source_id=str(row["id"]),
                    metric_protocol=native_metric,
                )
            )
            no_source_result, no_source_metric = _score_arm(
                model,
                tokenizer,
                row,
                None,
                aware=False,
                device=target_device,
                max_new_tokens=max_new_tokens,
            )
            output.append(
                _observation(
                    row=row,
                    target_node=target_node,
                    adapter_name=None,
                    regime="no_source",
                    mode="no_source",
                    result=no_source_result,
                    provenance={**baseline_provenance, "source_node": target_node},
                    source_id=None,
                    metric_protocol=no_source_metric,
                )
            )

        if not specs:
            continue
        wrong_row = wrong[str(row["id"])]
        for spec in specs:
            load_staged = spec.cache_loader or cache_loader
            staged = _to_device(load_staged(row), target_device)
            wrong_staged = _to_device(load_staged(wrong_row), target_device)
            spec.adapter.eval()
            with (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if target_device.type == "cuda"
                else torch.no_grad()
            ):
                mapped = spec.adapter(staged)
            mapped_cache = content_to_cache(model, mapped)
            result, metric = _score_arm(
                model,
                tokenizer,
                row,
                mapped_cache,
                aware=False,
                device=target_device,
                max_new_tokens=max_new_tokens,
            )
            output.append(
                _observation(
                    row=row,
                    target_node=target_node,
                    adapter_name=spec.name,
                    regime=str(spec.provenance["regime"]),
                    mode="mapped_unaware",
                    result=result,
                    provenance={**dict(provenance), **dict(spec.provenance)},
                    source_id=str(row["id"]),
                    metric_protocol=metric,
                )
            )
            if include_aware:
                aware_result, aware_metric = _score_arm(
                    model,
                    tokenizer,
                    row,
                    mapped_cache,
                    aware=True,
                    device=target_device,
                    max_new_tokens=max_new_tokens,
                )
                output.append(
                    _observation(
                        row=row,
                        target_node=target_node,
                        adapter_name=spec.name,
                        regime=str(spec.provenance["regime"]),
                        mode="mapped_aware",
                        result=aware_result,
                        provenance={**dict(provenance), **dict(spec.provenance)},
                        source_id=str(row["id"]),
                        metric_protocol=aware_metric,
                    )
                )
            with (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if target_device.type == "cuda"
                else torch.no_grad()
            ):
                wrong_mapped = spec.adapter(wrong_staged)
            wrong_cache = content_to_cache(model, wrong_mapped)
            wrong_result, wrong_metric = _score_arm(
                model,
                tokenizer,
                row,
                wrong_cache,
                aware=False,
                device=target_device,
                max_new_tokens=max_new_tokens,
            )
            output.append(
                _observation(
                    row=row,
                    target_node=target_node,
                    adapter_name=spec.name,
                    regime="wrong_cache",
                    mode="wrong_cache",
                    result=wrong_result,
                    provenance={**dict(provenance), **dict(spec.provenance)},
                    source_id=str(wrong_row["id"]),
                    wrong_source_id=str(wrong_row["id"]),
                    metric_protocol=wrong_metric,
                )
            )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if append and destination.exists():
        previous = [
            json.loads(line)
            for line in destination.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        output = previous + output
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for observation in output:
            handle.write(json.dumps(observation, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(destination)
    summary: dict[str, dict[str, int]] = {}
    for mode in sorted({str(row["mode"]) for row in output}):
        matched = [row for row in output if row["mode"] == mode]
        summary[mode] = {
            "correct": sum(bool(row.get("correct")) for row in matched),
            "total": len(matched),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "target_node": target_node,
        "observations": len(output),
        "summary": summary,
        "output_path": str(destination),
    }
