"""Lily-style stage-2 refinement for Qwen3.5 hybrid-state maps.

The stage keeps both language models frozen and trains per-target-layer, per-slot
low-rank corrections ``A @ B`` plus near-identity left/right transforms over the
recurrent coordinates of linear layers. The receiver teaches its own natural policy
turns with exact full-vocabulary forward KL. Corrections remain structured in the
artifact and are consumed natively by :func:`kvt.qwen35_map.map_state`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .early_stop import PatienceTracker
from .qwen35 import multi_step_transition, one_step_transition
from .qwen35_map import (
    ATTENTION,
    LINEAR,
    RECURRENT_COORDINATE_MODES,
    RECURRENT_COORDINATE_QK_VALUE_GROUPED,
    RECURRENT_COORDINATE_SHARED,
    Qwen35Map,
    correction_name,
    map_state,
    recurrent_coordinate_name,
)
from .qwen35_stage2_objective import (
    OBJECTIVE_CHOICE_KL,
    OBJECTIVE_CHOICE_KL_TRANSITION,
    OBJECTIVE_KL_ONLY,
    OBJECTIVES,
    ObjectiveError,
    ObjectiveSpec,
    combine,
    normalized_state_loss,
    specification,
    transition_loss,
)

STAGE2_FORMAT = "qwen35-stage2-lily-v1"
SLOT_FAMILIES: dict[str, tuple[str, ...]] = {
    "attention": ("attn_key", "attn_value"),
    "conv": ("linear_conv_q", "linear_conv_k", "linear_conv_v"),
    "recurrent": ("linear_recurrent",),
}
ALL_FAMILIES = tuple(SLOT_FAMILIES)
DATA_POLICY = "policy"
DATA_TASK_CHOICE = "task_choice"
DATA_MODES = (DATA_POLICY, DATA_TASK_CHOICE)
DEFAULT_TASK_POOLS = ("quality", "contractnli")
TASK_CHOICE_COUNTS = {"quality": 4, "contractnli": 3, "longbench2": 4}


@dataclass(frozen=True, slots=True)
class Stage2Config:
    """Runnable defaults from the Qwen3.5 to Qwen3.8 campaign plan."""

    rank: int = 16
    init_std: float = 0.02
    steps: int = 640
    learning_rate: float = 3e-4
    weight_decay: float = 0.0
    warmup_fraction: float = 0.05
    effective_batch: int = 8
    grad_clip: float = 1.0
    eval_every: int = 5
    patience: int = 4
    min_delta: float = 0.0
    seed: int = 0
    continuation_cap: int = 1024
    context_length: int = 32768
    train_documents: int = 1280
    heldout_documents: int = 100
    source_chunk: int = 256
    target_chunk: int = 256
    kl_position_chunk: int = 8
    teacher_memo_gb: float = 24.0
    correction_families: tuple[str, ...] = ALL_FAMILIES
    recompute_layers: bool = True
    objective: str = OBJECTIVE_KL_ONLY
    state_loss_weight: float = 0.0
    transition_loss_weight: float = 0.0
    transition_horizon: int = 1
    recurrent_coordinate_mode: str = RECURRENT_COORDINATE_SHARED
    data_mode: str = DATA_POLICY
    task_pools: tuple[str, ...] = DEFAULT_TASK_POOLS
    objective_spec: ObjectiveSpec = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        positive = {
            "rank": self.rank,
            "steps": self.steps,
            "effective_batch": self.effective_batch,
            "eval_every": self.eval_every,
            "patience": self.patience,
            "continuation_cap": self.continuation_cap,
            "context_length": self.context_length,
            "train_documents": self.train_documents,
            "heldout_documents": self.heldout_documents,
            "source_chunk": self.source_chunk,
            "target_chunk": self.target_chunk,
            "kl_position_chunk": self.kl_position_chunk,
            "transition_horizon": self.transition_horizon,
        }
        bad = {name: value for name, value in positive.items() if int(value) < 1}
        if bad:
            raise ValueError(f"stage-2 positive integer fields are invalid: {bad}")
        if self.seed != 0:
            raise ValueError("Qwen3.5 stage 2 is pre-registered at seed 0")
        if self.init_std < 0 or self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer or initialization value")
        if not 0.0 <= self.warmup_fraction < 1.0:
            raise ValueError("warmup_fraction must be in [0, 1)")
        if not 0.0 <= self.min_delta < 1.0:
            raise ValueError("min_delta must be in [0, 1)")
        if self.grad_clip <= 0 or self.teacher_memo_gb < 0:
            raise ValueError("grad_clip must be positive and teacher_memo_gb non-negative")
        families = tuple(dict.fromkeys(self.correction_families))
        unknown = sorted(set(families) - set(SLOT_FAMILIES))
        if unknown or not families:
            raise ValueError(f"unknown or empty correction families: {unknown}")
        object.__setattr__(self, "correction_families", families)
        if self.recurrent_coordinate_mode not in RECURRENT_COORDINATE_MODES:
            raise ValueError(
                f"unsupported recurrent coordinate mode: {self.recurrent_coordinate_mode!r}"
            )
        if self.data_mode not in DATA_MODES:
            raise ValueError(f"unsupported stage-2 data mode: {self.data_mode!r}; choose from {DATA_MODES}")
        task_pools = tuple(dict.fromkeys(self.task_pools))
        unknown_pools = sorted(set(task_pools) - set(TASK_CHOICE_COUNTS))
        if unknown_pools or not task_pools:
            raise ValueError(f"unknown or empty task-choice pools: {unknown_pools}")
        object.__setattr__(self, "task_pools", task_pools)
        if self.context_length <= self.continuation_cap:
            raise ValueError("context_length must exceed continuation_cap")
        try:
            spec = specification(
                self.objective,
                state_weight=self.state_loss_weight,
                transition_weight=self.transition_loss_weight,
            )
        except ObjectiveError as exc:
            raise ValueError(str(exc)) from exc
        object.__setattr__(self, "objective_spec", spec)
        choice_objective = self.objective in (OBJECTIVE_CHOICE_KL, OBJECTIVE_CHOICE_KL_TRANSITION)
        if choice_objective != (self.data_mode == DATA_TASK_CHOICE):
            raise ValueError(
                "choice_kl objectives require data_mode='task_choice', and task_choice data requires "
                "objective='choice_kl' or 'choice_kl_transition'"
            )
        if self.transition_horizon > self.continuation_cap:
            raise ValueError("transition_horizon must not exceed continuation_cap")
        if not spec.wants_transition and self.transition_horizon != 1:
            raise ValueError(
                "transition_horizon is only configurable for kl_transition/kl_transition_state"
            )


@dataclass(frozen=True, slots=True)
class PolicyDocument:
    """One receiver-tokenized prompt plus its natural receiver policy turn."""

    row_index: int
    token_ids: tuple[int, ...]
    continuation_tokens: int
    thinking: bool
    answer_rows: tuple[int, ...] = ()
    choice_token_ids: tuple[int, ...] = ()
    item_id: str | None = None
    task_pool: str | None = None

    @property
    def prefix_tokens(self) -> int:
        return len(self.token_ids) - self.continuation_tokens


@dataclass(frozen=True, slots=True)
class PolicySplit:
    heldout: tuple[PolicyDocument, ...]
    train: tuple[PolicyDocument, ...]
    provenance: dict[str, Any]


def _config_record(config: Stage2Config) -> dict[str, Any]:
    """Serialize config while keeping legacy one-step resume manifests stable."""

    record = asdict(config)
    if config.transition_horizon == 1:
        record.pop("transition_horizon")
    if config.recurrent_coordinate_mode == RECURRENT_COORDINATE_SHARED:
        record.pop("recurrent_coordinate_mode")
    if config.data_mode == DATA_POLICY:
        record.pop("data_mode")
        record.pop("task_pools")
    return record


def _transition_tokens(document: PolicyDocument, horizon: int) -> tuple[int, ...]:
    """Return the available teacher-forced prefix of a replay horizon."""

    count = min(int(horizon), document.continuation_tokens)
    if count < 1:
        raise ValueError("transition replay needs at least one continuation token")
    start = document.prefix_tokens
    return document.token_ids[start : start + count]


def _artifact_copy(
    artifact: Qwen35Map,
    *,
    weights: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Qwen35Map:
    return replace(
        artifact,
        weights=dict(artifact.weights if weights is None else weights),
        metadata=dict(artifact.metadata if metadata is None else metadata),
    )


def _slot_names(artifact: Qwen35Map, families: Iterable[str]) -> list[tuple[int, str]]:
    wanted = {slot for family in families for slot in SLOT_FAMILIES[family]}
    result: list[tuple[int, str]] = []
    for target_layer, kind in enumerate(artifact.target_layer_types):
        slots = SLOT_FAMILIES["attention"] if kind == ATTENTION else (
            *SLOT_FAMILIES["conv"],
            *SLOT_FAMILIES["recurrent"],
        )
        result.extend((target_layer, slot) for slot in slots if slot in wanted)
    return result


def initialize_corrections(
    base: Qwen35Map,
    config: Stage2Config,
    *,
    device: Any,
) -> tuple[Qwen35Map, dict[str, Any]]:
    """Create trainable factors with every additive update exactly zero at initialization."""

    import torch

    artifact = base.to(device=device, dtype=torch.float32)
    weights = dict(artifact.weights)
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    trainable: dict[str, Any] = {}
    for target_layer, slot in _slot_names(artifact, config.correction_families):
        base_weight = artifact.tensor(target_layer, slot)
        if base_weight.ndim != 2:
            raise ValueError(
                f"stage 2 supports structured rank-2 slots, got {target_layer} {slot} {tuple(base_weight.shape)}"
            )
        a_name = correction_name(target_layer, slot, "a")
        b_name = correction_name(target_layer, slot, "b")
        if a_name in weights or b_name in weights:
            if a_name not in weights or b_name not in weights:
                raise ValueError(f"incomplete existing correction for target layer {target_layer} {slot}")
            a = weights[a_name].detach().to(device=device, dtype=torch.float32).clone()
            b = weights[b_name].detach().to(device=device, dtype=torch.float32).clone()
            if tuple(a.shape) != (base_weight.shape[0], config.rank) or tuple(b.shape) != (
                config.rank,
                base_weight.shape[1],
            ):
                raise ValueError(
                    f"existing correction for target layer {target_layer} {slot} is not rank {config.rank}"
                )
        else:
            a = torch.randn(
                base_weight.shape[0], config.rank, generator=generator, dtype=torch.float32
            ).mul_(config.init_std).to(device)
            b = torch.zeros(config.rank, base_weight.shape[1], device=device, dtype=torch.float32)
        a.requires_grad_(True)
        b.requires_grad_(True)
        weights[a_name], weights[b_name] = a, b
        trainable[a_name], trainable[b_name] = a, b
    if "recurrent" in config.correction_families:
        for target_layer, kind in enumerate(artifact.target_layer_types):
            if kind != LINEAR:
                continue
            for side in ("left", "right"):
                groups = (
                    1
                    if config.recurrent_coordinate_mode == RECURRENT_COORDINATE_SHARED
                    else (
                        artifact.target_linear_qk_heads
                        if side == "left"
                        else artifact.target_linear_value_heads
                    )
                )
                prefix = (
                    ()
                    if config.recurrent_coordinate_mode == RECURRENT_COORDINATE_SHARED
                    else (groups,)
                )
                a_shape = (*prefix, artifact.linear_head_dim, config.rank)
                b_shape = (*prefix, config.rank, artifact.linear_head_dim)
                a_name = recurrent_coordinate_name(target_layer, side, "a")
                b_name = recurrent_coordinate_name(target_layer, side, "b")
                if a_name in weights or b_name in weights:
                    if a_name not in weights or b_name not in weights:
                        raise ValueError(
                            f"incomplete existing recurrent coordinate {side} correction "
                            f"for target layer {target_layer}"
                        )
                    a = weights[a_name].detach().to(device=device, dtype=torch.float32).clone()
                    b = weights[b_name].detach().to(device=device, dtype=torch.float32).clone()
                    if tuple(a.shape) != a_shape or tuple(b.shape) != b_shape:
                        raise ValueError(
                            f"existing recurrent coordinate {side} correction for target layer "
                            f"{target_layer} is not rank {config.rank}"
                        )
                else:
                    a = torch.randn(*a_shape, generator=generator, dtype=torch.float32).mul_(
                        config.init_std
                    ).to(device)
                    b = torch.zeros(*b_shape, device=device, dtype=torch.float32)
                a.requires_grad_(True)
                b.requires_grad_(True)
                weights[a_name], weights[b_name] = a, b
                trainable[a_name], trainable[b_name] = a, b
    metadata = dict(artifact.metadata)
    if (
        "recurrent" in config.correction_families
        and config.recurrent_coordinate_mode == RECURRENT_COORDINATE_QK_VALUE_GROUPED
    ):
        metadata["recurrent_coordinate_mode"] = config.recurrent_coordinate_mode
    refined = _artifact_copy(artifact, weights=weights, metadata=metadata)
    return refined, trainable


def correction_state(trainable: Mapping[str, Any]) -> dict[str, Any]:
    """Detached CPU snapshot of correction factors."""

    return {name: tensor.detach().to("cpu").clone() for name, tensor in trainable.items()}


def apply_correction_state(trainable: Mapping[str, Any], state: Mapping[str, Any]) -> None:
    """Restore a correction snapshot into existing leaf tensors."""

    import torch

    if set(trainable) != set(state):
        raise ValueError("stage-2 correction checkpoint names do not match the configured slots")
    with torch.no_grad():
        for name, tensor in trainable.items():
            tensor.copy_(state[name].to(device=tensor.device, dtype=tensor.dtype))


def freeze_models(*models: Any) -> None:
    """Put source and receiver in eval mode and freeze every model parameter."""

    for model in models:
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)


def receiver_policy_forward_kl(
    teacher_logits: Any,
    student_logits: Any,
    *,
    position_chunk: int = 8,
) -> Any:
    """Exact forward ``KL(receiver native || receiver on mapped prefix)``.

    Positions are chunked only to limit temporary fp32 softmax storage. The
    teacher can reside in host RAM while the differentiable student remains on
    the receiver device.
    """

    import torch

    if teacher_logits.ndim != 2 or student_logits.ndim != 2:
        raise ValueError("stage-2 logits must be [positions, vocabulary]")
    if tuple(teacher_logits.shape) != tuple(student_logits.shape):
        raise ValueError(
            f"teacher/student logit shape mismatch: {tuple(teacher_logits.shape)} vs {tuple(student_logits.shape)}"
        )
    positions = int(student_logits.shape[0])
    if positions < 1:
        raise ValueError("receiver-policy KL needs at least one continuation position")
    chunk = max(1, int(position_chunk))
    total = student_logits.new_zeros((), dtype=torch.float32)
    for start in range(0, positions, chunk):
        stop = min(start + chunk, positions)
        teacher = teacher_logits[start:stop].to(student_logits.device, dtype=torch.float32)
        student = student_logits[start:stop].float()
        teacher_logp = torch.log_softmax(teacher, dim=-1)
        student_logp = torch.log_softmax(student, dim=-1)
        total = total + (teacher_logp.exp() * (teacher_logp - student_logp)).sum()
    return total / positions


def choice_restricted_forward_kl(
    teacher_logits: Any,
    student_logits: Any,
    *,
    answer_rows: Sequence[int],
    choice_token_ids: Sequence[int],
) -> Any:
    """Forward KL after restricting answer-row distributions to valid task choices."""

    import torch

    if teacher_logits.ndim != 2 or tuple(teacher_logits.shape) != tuple(student_logits.shape):
        raise ValueError("choice KL needs matching [positions, vocabulary] teacher/student logits")
    rows = tuple(int(row) for row in answer_rows)
    choices = tuple(int(token) for token in choice_token_ids)
    if not rows or len(choices) < 2:
        raise ValueError("choice KL needs at least one answer row and two choice token IDs")
    if min(rows) < 0 or max(rows) >= teacher_logits.shape[0]:
        raise ValueError(f"answer rows {rows!r} exceed {teacher_logits.shape[0]} continuation rows")
    if min(choices) < 0 or max(choices) >= teacher_logits.shape[1]:
        raise ValueError("choice token ID exceeds the model vocabulary")
    row_index = torch.tensor(rows, device=student_logits.device, dtype=torch.long)
    choice_index = torch.tensor(choices, device=student_logits.device, dtype=torch.long)
    teacher = teacher_logits.to(student_logits.device, dtype=torch.float32).index_select(0, row_index)
    student = student_logits.float().index_select(0, row_index)
    teacher = teacher.index_select(1, choice_index)
    student = student.index_select(1, choice_index)
    teacher_logp = torch.log_softmax(teacher, dim=-1)
    student_logp = torch.log_softmax(student, dim=-1)
    return (teacher_logp.exp() * (teacher_logp - student_logp)).sum(dim=-1).mean()


def tokenizer_digest(tokenizer: Any) -> str:
    """Stable digest of the receiver tokenizer implementation and special IDs."""

    h = hashlib.sha256()
    h.update(str(getattr(tokenizer, "name_or_path", "")).encode())
    h.update(json.dumps(getattr(tokenizer, "special_tokens_map", {}), sort_keys=True, default=str).encode())
    h.update(json.dumps(getattr(tokenizer, "all_special_ids", []), sort_keys=True).encode())
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        h.update(backend.to_str().encode())
    elif hasattr(tokenizer, "get_vocab"):
        for token, index in sorted(tokenizer.get_vocab().items()):
            h.update(token.encode())
            h.update(str(int(index)).encode())
    else:
        h.update(repr(tokenizer).encode())
    return h.hexdigest()


def policy_documents_digest(documents: Sequence[PolicyDocument]) -> str:
    h = hashlib.sha256()
    for document in documents:
        h.update(str(document.row_index).encode())
        h.update(str(document.continuation_tokens).encode())
        h.update(b"1" if document.thinking else b"0")
        if document.answer_rows or document.choice_token_ids or document.item_id or document.task_pool:
            h.update(json.dumps(document.answer_rows).encode())
            h.update(json.dumps(document.choice_token_ids).encode())
            h.update(str(document.item_id or "").encode())
            h.update(str(document.task_pool or "").encode())
        for token in document.token_ids:
            h.update(int(token).to_bytes(8, "little", signed=True))
    return h.hexdigest()


def _choice_token_ids(tokenizer: Any, count: int) -> tuple[int, ...]:
    values = []
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:count]:
        ids = tokenizer.encode(f" {letter}", add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"task-choice label {letter!r} is not one receiver token: {ids!r}")
        values.append(int(ids[0]))
    return tuple(values)


def prepare_task_choice_split(tokenizer: Any, *, config: Stage2Config) -> PolicySplit:
    """Build decontaminated task items with an explicit document-to-query handoff."""

    from .taskdata import task_digest, task_items

    pool_documents: dict[str, dict[str, list[PolicyDocument]]] = {}
    counts: dict[str, dict[str, int]] = {}
    oversize_skipped: dict[str, dict[str, list[str]]] = {}
    for pool in config.task_pools:
        choices = _choice_token_ids(tokenizer, TASK_CHOICE_COUNTS[pool])
        counts[pool] = {}
        oversize_skipped[pool] = {}
        pool_documents[pool] = {}
        for source_split, output_split, limit in (
            ("val", "heldout", config.heldout_documents),
            ("train", "train", config.train_documents),
        ):
            items = task_items(pool, source_split)
            counts[pool][output_split] = len(items)
            documents = [
                _task_choice_document(tokenizer, item, pool=pool, choice_token_ids=choices)
                for item in items
            ]
            oversize_skipped[pool][output_split] = [
                str(document.item_id)
                for document in documents
                if len(document.token_ids) > config.context_length
            ]
            pool_documents[pool][output_split] = [
                document for document in documents if len(document.token_ids) <= config.context_length
            ]

    by_split: dict[str, list[PolicyDocument]] = {}
    for name, limit in (("heldout", config.heldout_documents), ("train", config.train_documents)):
        by_split[name] = []
        offset = 0
        while len(by_split[name]) < limit:
            added = False
            for pool in config.task_pools:
                documents = pool_documents[pool][name]
                if offset < len(documents):
                    by_split[name].append(documents[offset])
                    added = True
                    if len(by_split[name]) == limit:
                        break
            if not added:
                break
            offset += 1
        if len(by_split[name]) < limit:
            raise ValueError(
                f"task-choice pools {config.task_pools!r} provide {len(by_split[name])} {name} items, need {limit}"
            )
        by_split[name] = [replace(document, row_index=index) for index, document in enumerate(by_split[name])]
    documents = (*by_split["heldout"], *by_split["train"])
    over_tail = [doc.item_id for doc in documents if doc.continuation_tokens > config.continuation_cap]
    if over_tail:
        raise ValueError(
            f"task-choice query/options exceed continuation_cap={config.continuation_cap}: {over_tail[:10]}"
        )
    provenance = {
        "mode": DATA_TASK_CHOICE,
        "task_pools": list(config.task_pools),
        "task_sha256": {pool: task_digest(pool) for pool in config.task_pools},
        "pool_counts": counts,
        "oversize_skipped": oversize_skipped,
        "row_order": "pool order, seeded taskdata order; heldout from val then training from train",
        "handoff": "source maps only the document span; receiver replays native query/options",
        "kl_rows": "answer-cue rows, restricted and renormalized over valid letter tokens",
        "token_ids_sha256": policy_documents_digest(documents),
        "document_lengths": [len(document.token_ids) for document in documents],
        "continuation_lengths": [document.continuation_tokens for document in documents],
    }
    return PolicySplit(
        heldout=tuple(by_split["heldout"]),
        train=tuple(by_split["train"]),
        provenance=provenance,
    )


def _task_choice_document(
    tokenizer: Any,
    item: Any,
    *,
    pool: str,
    choice_token_ids: tuple[int, ...],
) -> PolicyDocument:
    from .reason import build_ids

    ids, split = build_ids(tokenizer, item, thinking=False)
    continuation_tokens = len(ids) - split
    if continuation_tokens < 1:
        raise ValueError(f"task-choice item {item.id!r} has no receiver query/options tokens")
    return PolicyDocument(
        row_index=0,
        token_ids=tuple(ids),
        continuation_tokens=continuation_tokens,
        thinking=False,
        answer_rows=(continuation_tokens - 1,),
        choice_token_ids=choice_token_ids,
        item_id=str(item.id),
        task_pool=pool,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def prepare_policy_split(
    tokenizer: Any,
    target_model: Any,
    *,
    target_name: str,
    config: Stage2Config,
    corpus: str = "generic-selfstudy",
) -> PolicySplit:
    """Build receiver-policy documents with heldout rows first, training rows next."""

    from .distill import mixed_thinking_requests, mixed_thinking_turns, policy_store_path
    from .reasoning_corpus import CORPORA, selfstudy_rows

    total = config.heldout_documents + config.train_documents
    rows = selfstudy_rows(corpus, total, None)
    prompts = [tokenizer.encode(row["prefix"], add_special_tokens=False) for row in rows]
    max_prefix = config.context_length - config.continuation_cap
    over = [index for index, prompt in enumerate(prompts) if len(prompt) > max_prefix]
    if over:
        raise ValueError(
            f"{corpus}: {len(over)} receiver-tokenized prompts exceed the {max_prefix}-token prefix cap; "
            f"first rows {over[:10]}"
        )
    thinking = [bool(row.get("thinking", True)) for row in rows]
    tails, turns = mixed_thinking_turns(
        target_model,
        target_name,
        tokenizer,
        prompts,
        thinking,
        config.continuation_cap,
        qwen35_sequential=True,
        qwen35_prefill_chunk=config.target_chunk,
    )
    documents = tuple(
        PolicyDocument(
            row_index=index,
            token_ids=tuple([*prompt, *tail, *turn]),
            continuation_tokens=len(tail) + len(turn),
            thinking=flag,
        )
        for index, (prompt, tail, turn, flag) in enumerate(
            zip(prompts, tails, turns, thinking, strict=True)
        )
    )
    if any(document.continuation_tokens > config.continuation_cap for document in documents):
        raise RuntimeError("receiver policy generation exceeded the configured continuation cap")

    _tails, requests = mixed_thinking_requests(
        tokenizer, prompts, thinking, config.continuation_cap
    )
    policy_files = []
    for request in requests:
        path = Path(
            policy_store_path(
                target_name,
                request["prefixes"],
                request["cap"],
                seed=config.seed,
                sampling=request["sampling"],
                stop_ids=request["stop_ids"],
                item_keys=request["item_keys"],
            )
        )
        if not path.exists():
            raise RuntimeError(f"receiver policy store was not written: {path}")
        policy_files.append(
            {
                "path": str(path.resolve()),
                "sha256": _sha256_file(path),
                "rows": len(request["idx"]),
                "thinking": bool(request["flag"]),
                "cap": int(request["cap"]),
            }
        )

    provenance = {
        "corpus": corpus,
        "corpus_sha256": CORPORA[corpus]["rev"],
        "row_order": "heldout rows [0,N), training rows [N,N+M)",
        "heldout_rows": [0, config.heldout_documents],
        "train_rows": [config.heldout_documents, total],
        "token_ids_sha256": policy_documents_digest(documents),
        "document_lengths": [len(document.token_ids) for document in documents],
        "continuation_lengths": [document.continuation_tokens for document in documents],
        "policy_files": policy_files,
    }
    return PolicySplit(
        heldout=documents[: config.heldout_documents],
        train=documents[config.heldout_documents :],
        provenance=provenance,
    )


def frozen_hybrid_cache(cache: Any) -> Any:
    """Make mapped Qwen3.5 cache updates functional for backward recomputation.

    Full-attention updates concatenate without storing. DeltaNet convolution
    updates expose the mapped history plus the new sequence without copying into
    the cache, while recurrent updates return the new state without storing it.
    Thus every checkpointed decoder-layer replay sees the identical mapped
    prefix and gradients still reach all mapped slot tensors.
    """

    import torch

    for layer in cache.layers:
        if hasattr(layer, "conv_states") and hasattr(layer, "recurrent_states"):
            conv = dict(layer.conv_states)

            def update_conv_state(
                new: Any,
                state_idx: int = 0,
                conv_kernel_size: int | None = None,
                *,
                _conv: Mapping[int, Any] = conv,
                **_kwargs: Any,
            ) -> Any:
                del conv_kernel_size
                prefix = _conv[state_idx]
                return new if prefix is None else torch.cat((prefix, new), dim=-1)

            def update_recurrent_state(
                new: Any,
                state_idx: int = 0,
                **_kwargs: Any,
            ) -> Any:
                del state_idx
                return new

            layer.update_conv_state = update_conv_state
            layer.update_recurrent_state = update_recurrent_state
        else:
            keys, values = layer.keys, layer.values

            def update(
                new_keys: Any,
                new_values: Any,
                *_args: Any,
                _keys: Any = keys,
                _values: Any = values,
                **_kwargs: Any,
            ) -> tuple[Any, Any]:
                return (
                    torch.cat((_keys, new_keys), dim=-2),
                    torch.cat((_values, new_values), dim=-2),
                )

            layer.update = update
    return cache


def _continuation_logits(model: Any, ids: Sequence[int], cache: Any, *, start: int) -> Any:
    import torch

    from .qwen35 import input_device

    device = input_device(model)
    row = torch.tensor([list(ids)], device=device, dtype=torch.long)
    positions = torch.arange(start, start + row.shape[1], device=device, dtype=torch.long)
    output = model(
        input_ids=row,
        past_key_values=cache,
        cache_position=positions,
        position_ids=positions.unsqueeze(0),
        use_cache=True,
    )
    return output.logits[0]


def native_teacher_logits(
    target_model: Any,
    document: PolicyDocument,
    *,
    target_chunk: int,
    return_state: bool = False,
    return_transition: bool = False,
    transition_horizon: int = 1,
) -> Any:
    """Receiver-native logits over exactly the stored receiver policy turn.

    ``return_state`` also returns the detached typed cache at the
    prefix/continuation boundary. ``return_transition`` implies
    ``return_state`` and additionally returns the detached native cache after
    the available prefix of ``transition_horizon`` continuation tokens, which
    is the receiver-native reference for replay distillation. The default
    horizon of one preserves the original transition objective.
    """

    import torch

    from .qwen35 import prefill, to_dynamic

    split = document.prefix_tokens
    _, cache = prefill(target_model, document.token_ids[:split], chunk=target_chunk)
    with torch.inference_mode():
        logits = _continuation_logits(
            target_model,
            document.token_ids[split:],
            to_dynamic(target_model, cache),
            start=split,
        )
        transition_tokens = (
            _transition_tokens(document, transition_horizon) if return_transition else ()
        )
        if not return_transition:
            next_cache = None
        elif len(transition_tokens) == 1:
            next_cache = one_step_transition(target_model, transition_tokens[0], cache)
        else:
            _, next_cache = prefill(
                target_model,
                transition_tokens,
                cache,
                chunk=target_chunk,
            )
    if return_transition:
        return logits.detach(), cache.detach(), next_cache.detach()
    if not return_state:
        return logits.detach()
    return logits.detach(), cache.detach()


def mapped_student_logits(
    source_model: Any,
    target_model: Any,
    artifact: Qwen35Map,
    document: PolicyDocument,
    *,
    source_chunk: int,
    recompute: bool,
    return_state: bool = False,
) -> Any:
    """Receiver logits on the target IDs after a differentiably mapped source prefix.

    When ``return_state`` is set, also returns the typed mapped-receiver
    cache at the prefix/continuation boundary (the same boundary the KL
    objective and ``return_state`` of :func:`native_teacher_logits` use),
    still attached to the autograd graph, for use by the ``kl_state``/
    ``kl_transition_state`` ablations.
    """

    import torch

    from .distill import recompute_layers_in_backward
    from .qwen35 import from_dynamic, prefill, to_dynamic

    split = document.prefix_tokens
    _, source_cache = prefill(source_model, document.token_ids[:split], chunk=source_chunk)
    dynamic = to_dynamic(target_model, None)
    embedding = target_model.get_input_embeddings().weight
    map_state(
        artifact,
        source_cache,
        dynamic,
        device=embedding.device,
        dtype=embedding.dtype,
        compute_dtype=torch.float32,
    )
    del source_cache
    mapped_boundary_state = from_dynamic(dynamic) if return_state else None
    dynamic = frozen_hybrid_cache(dynamic)
    with recompute_layers_in_backward(
        target_model, enabled=bool(recompute and torch.is_grad_enabled())
    ):
        logits = _continuation_logits(
            target_model,
            document.token_ids[split:],
            dynamic,
            start=split,
        )
    if not return_state:
        return logits
    return logits, mapped_boundary_state


def _cpu_tree(value: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu")
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _save_checkpoint(
    path: Path,
    *,
    resume_key: str,
    step: int,
    trainable: Mapping[str, Any],
    best_state: Mapping[str, Any],
    optimizer: Any,
    tracker: PatienceTracker,
    history: Sequence[tuple[int, float]],
) -> None:
    import torch

    payload = {
        "format": STAGE2_FORMAT,
        "resume_key": resume_key,
        "step": int(step),
        "current": correction_state(trainable),
        "best": dict(best_state),
        "optimizer": _cpu_tree(optimizer.state_dict()),
        "tracker": {
            "best": tracker.best,
            "best_step": tracker.best_step,
            "bad": tracker.bad,
            "curve": dict(tracker.curve),
        },
        "history": [(int(s), float(v)) for s, v in history],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load_checkpoint(
    path: Path,
    *,
    resume_key: str,
    trainable: Mapping[str, Any],
    optimizer: Any,
    tracker: PatienceTracker,
) -> tuple[int, dict[str, Any], list[tuple[int, float]]] | None:
    import torch

    if not path.exists():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # pragma: no cover - older torch
        payload = torch.load(path, map_location="cpu")
    if payload.get("format") != STAGE2_FORMAT or payload.get("resume_key") != resume_key:
        raise ValueError(f"stage-2 resume provenance mismatch: {path}")
    apply_correction_state(trainable, payload["current"])
    optimizer.load_state_dict(payload["optimizer"])
    state = payload["tracker"]
    tracker.best = float(state["best"])
    tracker.best_step = None if state["best_step"] is None else int(state["best_step"])
    tracker.bad = int(state["bad"])
    tracker.curve = {int(key): float(value) for key, value in state["curve"].items()}
    history = [(int(step), float(value)) for step, value in payload["history"]]
    return int(payload["step"]), dict(payload["best"]), history


def _step_learning_rate(step: int, config: Stage2Config) -> float:
    warmup = max(1, int(math.ceil(config.steps * config.warmup_fraction)))
    return config.learning_rate * min(1.0, step / warmup)


def optimize_corrections(
    trainable: Mapping[str, Any],
    config: Stage2Config,
    *,
    train_count: int,
    train_loss: Callable[[int], Any],
    heldout_kl: Callable[[], float],
    checkpoint_path: Path | None,
    resume_key: str,
    resume: bool = True,
    stop_file: Path | None = None,
    log: Callable[[dict[str, Any]], None] | None = None,
    on_check: Callable[[int, float], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministic AdamW loop with step-0 selection, patience, and resume."""

    import torch

    if train_count < 1:
        raise ValueError("stage 2 needs at least one training document")
    parameters = [trainable[name] for name in sorted(trainable)]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    tracker = PatienceTracker(config.patience, config.min_delta)
    loaded = None
    if resume and checkpoint_path is not None:
        loaded = _load_checkpoint(
            checkpoint_path,
            resume_key=resume_key,
            trainable=trainable,
            optimizer=optimizer,
            tracker=tracker,
        )
    if loaded is None:
        value = float(heldout_kl())
        tracker.update(0, value)
        best_state = correction_state(trainable)
        history = [(0, value)]
        start = 0
        if checkpoint_path is not None:
            _save_checkpoint(
                checkpoint_path,
                resume_key=resume_key,
                step=0,
                trainable=trainable,
                best_state=best_state,
                optimizer=optimizer,
                tracker=tracker,
                history=history,
            )
        if log is not None:
            log({"event": "stage2_eval", "step": 0, "heldout_kl": value, "best_step": 0})
    else:
        start, best_state, history = loaded
        if log is not None:
            log(
                {
                    "event": "stage2_resumed",
                    "step": start,
                    "best_step": tracker.best_step,
                    "best_kl": tracker.best,
                    "bad_checks": tracker.bad,
                }
            )

    stopped_by_file = False
    final_step = start
    started = time.time()
    for step in range(start + 1, config.steps + 1):
        if tracker.exhausted:
            break
        final_step = step
        for group in optimizer.param_groups:
            group["lr"] = _step_learning_rate(step, config)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        indices = [
            ((step - 1) * config.effective_batch + offset) % train_count
            for offset in range(config.effective_batch)
        ]
        for index in indices:
            loss = train_loss(index) / config.effective_batch
            if not bool(torch.isfinite(loss.detach())):
                raise FloatingPointError(f"non-finite stage-2 loss at step {step}, document {index}")
            loss.backward()
            total += float(loss.detach())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip))
        optimizer.step()

        if step % config.eval_every == 0 or step == config.steps:
            value = float(heldout_kl())
            history.append((step, value))
            if tracker.update(step, value):
                best_state = correction_state(trainable)
            if checkpoint_path is not None:
                _save_checkpoint(
                    checkpoint_path,
                    resume_key=resume_key,
                    step=step,
                    trainable=trainable,
                    best_state=best_state,
                    optimizer=optimizer,
                    tracker=tracker,
                    history=history,
                )
            if log is not None:
                log(
                    {
                        "event": "stage2_eval",
                        "step": step,
                        "train_kl": total,
                        "heldout_kl": value,
                        "best_kl": tracker.best,
                        "best_step": tracker.best_step,
                        "bad_checks": tracker.bad,
                        "grad_norm": grad_norm,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "elapsed_seconds": round(time.time() - started, 3),
                    }
                )
            if on_check is not None:
                on_check(step, value)
            if tracker.exhausted:
                break
            if stop_file is not None and stop_file.exists():
                stopped_by_file = True
                break

    summary = {
        "history": history,
        "best_step": int(tracker.best_step or 0),
        "best_kl": float(tracker.best),
        "step0_kl": float(history[0][1]),
        "steps_run": int(final_step),
        "stopped_early": bool(tracker.exhausted),
        "stopped_by_file": stopped_by_file,
        "curve": {str(step): value for step, value in sorted(tracker.curve.items())},
    }
    return best_state, summary


class TeacherMemo:
    """Bounded host-RAM memo of exact receiver-native logits and typed states."""

    def __init__(self, budget_gb: float) -> None:
        self.budget = int(float(budget_gb) * (1 << 30))
        self.used = 0
        self.values: dict[tuple[str, int], Any] = {}

    @staticmethod
    def _cpu(value: Any) -> Any:
        import torch

        from .qwen35 import FullAttentionState, LinearAttentionState, Qwen35Cache

        if isinstance(value, torch.Tensor):
            return value.detach().to("cpu")
        if isinstance(value, Qwen35Cache):
            return Qwen35Cache((TeacherMemo._cpu(layer) for layer in value.layers), value.length)
        if isinstance(value, FullAttentionState):
            return FullAttentionState(
                TeacherMemo._cpu(value.keys),
                TeacherMemo._cpu(value.values),
                value.is_initialized,
            )
        if isinstance(value, LinearAttentionState):
            return LinearAttentionState(
                TeacherMemo._cpu(value.conv_state),
                TeacherMemo._cpu(value.recurrent_state),
                value.is_conv_state_initialized,
                value.is_recurrent_state_initialized,
                value.has_previous_state,
            )
        if isinstance(value, tuple):
            return tuple(TeacherMemo._cpu(item) for item in value)
        if value is None:
            return None
        raise TypeError(f"teacher memo cannot store {type(value).__name__}")

    @staticmethod
    def _nbytes(value: Any) -> int:
        import torch

        from .qwen35 import FullAttentionState, LinearAttentionState, Qwen35Cache

        if isinstance(value, torch.Tensor):
            return int(value.numel() * value.element_size())
        if isinstance(value, Qwen35Cache):
            return sum(TeacherMemo._nbytes(layer) for layer in value.layers)
        if isinstance(value, FullAttentionState):
            return TeacherMemo._nbytes(value.keys) + TeacherMemo._nbytes(value.values)
        if isinstance(value, LinearAttentionState):
            return TeacherMemo._nbytes(value.conv_state) + TeacherMemo._nbytes(value.recurrent_state)
        if isinstance(value, tuple):
            return sum(TeacherMemo._nbytes(item) for item in value)
        if value is None:
            return 0
        raise TypeError(f"teacher memo cannot size {type(value).__name__}")

    def get(self, key: tuple[str, int], build: Callable[[], Any]) -> Any:
        if key in self.values:
            return self.values[key]
        value = self._cpu(build())
        size = self._nbytes(value)
        if self.used + size <= self.budget:
            self.values[key] = value
            self.used += size
        return value


def _json_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment_provenance() -> dict[str, Any]:
    import torch

    try:
        import transformers

        transformers_version = transformers.__version__
    except ImportError:
        transformers_version = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers_version,
        "cuda": torch.version.cuda,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, default=str) + "\n")
    temporary.replace(path)


def refine_stage2(
    source_model: Any,
    target_model: Any,
    base: Qwen35Map,
    split: PolicySplit,
    config: Stage2Config,
    *,
    output: Path,
    work_dir: Path,
    provenance: Mapping[str, Any],
    resume: bool = True,
    stop_file: Path | None = None,
    log: Callable[[dict[str, Any]], None] | None = None,
    teacher_model: Any | None = None,
) -> tuple[Qwen35Map, dict[str, Any]]:
    """Run stage 2 over prepared receiver-policy documents and save the best map.

    ``teacher_model`` selects whose logits the forward KL targets. The default
    (``None``) keeps the production receiver-policy objective: the receiver's own
    native logits. Passing the *source/verifier* model instead trains
    verifier-agreement (speculative-decoding acceptance) and requires the
    ``kl_only`` objective because teacher cache states from a different geometry
    cannot feed the state/transition terms.
    """

    import torch

    if teacher_model is not None and config.objective != OBJECTIVE_KL_ONLY:
        raise ValueError("a cross-model teacher requires the kl_only objective")

    freeze_models(source_model, target_model)
    target_device = target_model.get_input_embeddings().weight.device
    artifact, trainable = initialize_corrections(base, config, device=target_device)
    if any(parameter.requires_grad for model in (source_model, target_model) for parameter in model.parameters()):
        raise RuntimeError("source and receiver parameters must remain frozen in stage 2")

    memo = TeacherMemo(config.teacher_memo_gb)
    spec = config.objective_spec
    needs_boundary_state = spec.wants_state or spec.wants_transition

    def teacher(kind: str, index: int, document: PolicyDocument) -> Any:
        teacher_options = {
            "target_chunk": config.target_chunk,
            "return_state": needs_boundary_state,
            "return_transition": spec.wants_transition,
        }
        if config.transition_horizon != 1:
            teacher_options["transition_horizon"] = config.transition_horizon
        return memo.get(
            (kind, index),
            lambda: native_teacher_logits(
                teacher_model if teacher_model is not None else target_model,
                document,
                **teacher_options,
            ),
        )

    def document_loss(kind: str, index: int, document: PolicyDocument) -> Any:
        teacher_value = teacher(kind, index, document)
        if spec.wants_transition:
            teacher_logits, teacher_state, teacher_next_state = teacher_value
        elif spec.wants_state:
            teacher_logits, teacher_state = teacher_value
            teacher_next_state = None
        else:
            teacher_logits = teacher_value
            teacher_state = teacher_next_state = None
        student_value = mapped_student_logits(
            source_model,
            target_model,
            artifact,
            document,
            source_chunk=config.source_chunk,
            recompute=config.recompute_layers,
            return_state=needs_boundary_state,
        )
        if needs_boundary_state:
            student_logits, student_state = student_value
        else:
            student_logits = student_value
            student_state = None
        if config.objective in (OBJECTIVE_CHOICE_KL, OBJECTIVE_CHOICE_KL_TRANSITION):
            kl = choice_restricted_forward_kl(
                teacher_logits,
                student_logits,
                answer_rows=document.answer_rows,
                choice_token_ids=document.choice_token_ids,
            )
        else:
            kl = receiver_policy_forward_kl(
                teacher_logits,
                student_logits,
                position_chunk=config.kl_position_chunk,
            )
        state = None
        if spec.wants_state:
            state = normalized_state_loss(
                student_state,
                teacher_state,
                target_qk_heads=artifact.target_linear_qk_heads,
                target_head_dim=artifact.linear_head_dim,
            )
        transition = None
        if spec.wants_transition:
            replay_tokens = _transition_tokens(document, config.transition_horizon)

            def replay(previous: Any) -> Any:
                if len(replay_tokens) == 1:
                    return one_step_transition(target_model, replay_tokens[0], previous)
                return multi_step_transition(target_model, replay_tokens, previous)

            transition = transition_loss(
                student_state,
                teacher_state,
                teacher_next_state,
                transition_replay=replay,
                target_qk_heads=artifact.target_linear_qk_heads,
                target_head_dim=artifact.linear_head_dim,
            )
        return combine(spec, kl=kl, state=state, transition=transition)

    def train_loss(index: int) -> Any:
        return document_loss("train", index, split.train[index])

    def heldout_kl() -> float:
        values = []
        with torch.no_grad():
            for index, document in enumerate(split.heldout):
                values.append(float(document_loss("heldout", index, document)))
        return sum(values) / len(values)

    run_record = {
        "format": STAGE2_FORMAT,
        "stage1_digest": base.digest(),
        "config": _config_record(config),
        "policy": split.provenance,
        "provenance": dict(provenance),
    }
    resume_key = _json_digest(run_record)
    manifest_path = work_dir / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing != {**run_record, "resume_key": resume_key}:
            raise ValueError(f"stage-2 work directory provenance mismatch: {manifest_path}")
    else:
        write_json_atomic(manifest_path, {**run_record, "resume_key": resume_key})

    best_state, summary = optimize_corrections(
        trainable,
        config,
        train_count=len(split.train),
        train_loss=train_loss,
        heldout_kl=heldout_kl,
        checkpoint_path=work_dir / "stage2-checkpoint.pt",
        resume_key=resume_key,
        resume=resume,
        stop_file=stop_file,
        log=log,
    )

    weights = {name: tensor.detach().to("cpu") for name, tensor in artifact.weights.items()}
    weights.update({name: tensor.detach().to("cpu") for name, tensor in best_state.items()})
    metadata = {
        **artifact.metadata,
        "stage2": {
            "format": STAGE2_FORMAT,
            "base_digest": base.digest(),
            "rank": config.rank,
            "zero_initialized": True,
            "correction_families": list(config.correction_families),
            "objective": spec.label,
            "objective_terms": {
                "kl_weight": spec.kl_weight,
                "state_loss_weight": spec.state_weight,
                "transition_loss_weight": spec.transition_weight,
                "calibration_scale_version": spec.calibration_scale_version,
                **(
                    {"transition_horizon": config.transition_horizon}
                    if spec.wants_transition and config.transition_horizon != 1
                    else {}
                ),
            },
            "objective_description": (
                "receiver-policy full-vocabulary forward KL"
                if config.objective not in (OBJECTIVE_CHOICE_KL, OBJECTIVE_CHOICE_KL_TRANSITION)
                else "receiver-native choice-restricted forward KL at answer rows"
            )
            + (" + normalized typed-cache state MSE" if spec.wants_state else "")
            + (
                (
                    " + normalized one-step transition MSE"
                    if config.transition_horizon == 1
                    else " + normalized receiver replay transition MSE "
                    f"(up to {config.transition_horizon} teacher-forced tokens)"
                )
                if spec.wants_transition
                else ""
            ),
            "source_frozen": True,
            "receiver_frozen": True,
            "seed": config.seed,
            "heldout_first": config.heldout_documents,
            "train_next": config.train_documents,
            "continuation_cap": config.continuation_cap,
            "data_mode": config.data_mode,
            "task_pools": list(config.task_pools) if config.data_mode == DATA_TASK_CHOICE else None,
            "resume_key": resume_key,
            "policy": split.provenance,
            "run_provenance": dict(provenance),
            "selection": summary,
        },
    }
    result = _artifact_copy(artifact, weights=weights, metadata=metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)
    final_manifest = {
        **run_record,
        "resume_key": resume_key,
        "artifact": str(output.resolve()),
        "artifact_digest": result.digest(),
        "summary": summary,
        "teacher_memo_bytes": memo.used,
        "corrections": {
            name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            for name, tensor in sorted(best_state.items())
        },
    }
    write_json_atomic(output.with_name(f"{output.name}.json"), final_manifest)
    return result, final_manifest


__all__ = [
    "ALL_FAMILIES",
    "DATA_MODES",
    "DATA_POLICY",
    "DATA_TASK_CHOICE",
    "DEFAULT_TASK_POOLS",
    "OBJECTIVE_CHOICE_KL",
    "OBJECTIVE_CHOICE_KL_TRANSITION",
    "OBJECTIVE_KL_ONLY",
    "OBJECTIVES",
    "PolicyDocument",
    "PolicySplit",
    "SLOT_FAMILIES",
    "STAGE2_FORMAT",
    "Stage2Config",
    "TeacherMemo",
    "apply_correction_state",
    "choice_restricted_forward_kl",
    "correction_state",
    "environment_provenance",
    "freeze_models",
    "frozen_hybrid_cache",
    "git_commit",
    "initialize_corrections",
    "mapped_student_logits",
    "native_teacher_logits",
    "optimize_corrections",
    "policy_documents_digest",
    "prepare_policy_split",
    "prepare_task_choice_split",
    "receiver_policy_forward_kl",
    "refine_stage2",
    "tokenizer_digest",
    "write_json_atomic",
]
