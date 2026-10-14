"""Prepare deterministic public-data manifests for KV-Lingo and HeteroFold replications.

The builders deliberately separate data preparation from GPU execution.  They emit a
JSONL training/evaluation file plus a manifest that pins source revisions, row
identities, content hashes, sampling decisions, and deviations from the paper where
the public source does not expose a stable identifier.
"""

from __future__ import annotations

import argparse
import bisect
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import heapq
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Iterator, Sequence


NEMOTRON_REPO = "nvidia/Nemotron-SFT-Instruction-Following-Chat-v2"
NEMOTRON_REVISION = "df5d0311e86d1471d413f3aec4fdee338e6de51c"
NEMOTRON_SOURCE_PINS = {
    "reasoning_off": {
        "bytes": 5_950_367_329,
        "sha256": "1be27a012f6064bbefc47fc111e33ad87d8f98f0f5a055f496b81dd15dba1e81",
    },
    "reasoning_on": {
        "bytes": 10_059_294_013,
        "sha256": "b0c09df222dafe1fdcec988e374993d03034e6ef0bcc9b08f44f153951f3943c",
    },
}
QWEN_TOKENIZER = "Qwen/Qwen3-8B"
QWEN_TOKENIZER_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
HOTPOT_REPO = "hotpotqa/hotpot_qa"
OPENR1_REPO = "open-r1/OpenR1-Math-220k"
SCHEMA_VERSION = "paper-replication-public-data.v1"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def stable_hash(*parts: Any) -> str:
    return sha256_bytes("\0".join(str(part) for part in parts).encode())


def normalized_text(value: str) -> str:
    return " ".join(value.split())


def file_metadata(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            size += len(chunk)
            digest.update(chunk)
    return {"path": str(path), "bytes": size, "sha256": digest.hexdigest()}


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: JSONL row is not an object")
            yield row


def token_ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def token_count(tokenizer: Any, text: str) -> int:
    return len(token_ids(tokenizer, text))


def _packed_boundary_is_additive(tokenizer: Any) -> bool:
    """Prove the fixed packed-wire boundary is token-additive or use exact fallback."""
    eos = str(tokenizer.eos_token)
    marker = "<|im_start|>"
    special_tokens = {str(token) for token in getattr(tokenizer, "all_special_tokens", ())}
    if eos not in special_tokens or marker not in special_tokens:
        return False
    left = eos + "\n"
    return token_ids(tokenizer, left + marker) == (
        token_ids(tokenizer, left) + token_ids(tokenizer, marker)
    )


def _packed_candidate_token_count(
    tokenizer: Any,
    candidate: str,
    *,
    prefix_tokens: int,
    chunk_tokens: int,
    additive_boundary: bool,
) -> int:
    if additive_boundary:
        return prefix_tokens + chunk_tokens
    return token_count(tokenizer, candidate)


def _message_wire(role: str, content: str, eos: str) -> str:
    if role == "assistant":
        # Earlier private reasoning is intentionally absent from transferable context.
        return f"<|im_start|>assistant\n{content}{eos}\n"
    return f"<|im_start|>{role}\n{content}{eos}\n"


def _valid_messages(
    row: dict[str, Any], census: Counter[str] | None = None
) -> list[dict[str, str]] | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        if census is not None:
            census["messages_not_list"] += 1
        return None
    result: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            if census is not None:
                census["message_not_object"] += 1
            return None
        role, content = message.get("role"), message.get("content")
        if role not in {"system", "user", "assistant"}:
            if census is not None:
                census["invalid_role"] += 1
            return None
        if not isinstance(content, str):
            if census is not None:
                census["content_not_string"] += 1
            return None
        if not content.strip():
            if role != "system":
                if census is not None:
                    census[f"empty_{role}_content"] += 1
                return None
            # Nemotron uses an explicit empty system turn in nearly every row.
            # It is a valid chat-template input and must not collapse the corpus.
            if census is not None:
                census["empty_system_content_accepted"] += 1
        clean = {"role": role, "content": content}
        reasoning = message.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            clean["reasoning_content"] = reasoning
        result.append(clean)
    return result


@dataclass(frozen=True)
class NemotronRecord:
    source_id: str
    source_identity: str
    mode: str
    messages: tuple[dict[str, str], ...]
    source_text_sha256: str


def load_nemotron_records(
    paths: dict[str, Path],
    *,
    seed: int = 0,
    pool_caps: dict[str, int] | None = None,
    progress: bool = False,
) -> tuple[list[NemotronRecord], dict[str, Any]]:
    records: list[NemotronRecord] = []
    pools: dict[tuple[str, str], list[tuple[int, str, NemotronRecord]]] = {}
    deviations = Counter()
    seen_ids: set[tuple[str, str]] = set()
    seen_text: set[tuple[str, str]] = set()
    for mode in ("reasoning_off", "reasoning_on"):
        streamed = 0
        message_census: Counter[str] = Counter()
        if progress:
            print(
                f"[kvlingo] ingest {mode}: start {paths[mode]}",
                file=sys.stderr,
                flush=True,
            )
        for row in iter_jsonl(paths[mode]):
            streamed += 1
            messages = _valid_messages(row, message_census)
            if messages is None:
                deviations[f"{mode}.invalid_messages"] += 1
                continue
            deviations[f"{mode}.valid_messages"] += 1
            public_messages = [
                {
                    "role": message["role"],
                    "content": normalized_text(message["content"]),
                }
                for message in messages
            ]
            public_text = canonical_json(public_messages)
            public_digest = sha256_bytes(public_text.encode())
            source_text = canonical_json(messages)
            text_digest = sha256_bytes(source_text.encode())
            raw_id = row.get("uuid") or row.get("id")
            if not isinstance(raw_id, str) or not raw_id:
                raw_id = f"sha256:{text_digest}"
                deviations[f"{mode}.missing_id_used_text_hash"] += 1
            key = (mode, raw_id)
            text_key = (mode, public_digest)
            if key in seen_ids:
                deviations[f"{mode}.duplicate_id"] += 1
                continue
            if text_key in seen_text:
                deviations[f"{mode}.duplicate_text"] += 1
                continue
            expected_mode = mode.removeprefix("reasoning_")
            if row.get("reasoning") not in (None, expected_mode):
                deviations[f"{mode}.reasoning_label_mismatch"] += 1
                continue
            assistant_indices = [
                index
                for index, message in enumerate(messages)
                if index
                and message["role"] == "assistant"
                and messages[index - 1]["role"] == "user"
            ]
            if not assistant_indices:
                deviations[f"{mode}.no_assistant_target"] += 1
                continue
            if mode == "reasoning_on" and not any(
                messages[index].get("reasoning_content", "").strip()
                for index in assistant_indices
            ):
                deviations[f"{mode}.no_reasoning_target"] += 1
                continue
            seen_ids.add(key)
            seen_text.add(text_key)
            deviations[f"{mode}.eligible_unique_records"] += 1
            record = NemotronRecord(
                raw_id, public_digest, mode, tuple(messages), text_digest
            )
            split = identity_split(public_digest, seed)
            if pool_caps is None:
                records.append(record)
                continue
            cap = pool_caps[split]
            if cap <= 0:
                continue
            pool = pools.setdefault((split, mode), [])
            rank = int(stable_hash("stream-pool", seed, split, mode, public_digest), 16)
            entry = (-rank, raw_id, record)
            if len(pool) < cap:
                heapq.heappush(pool, entry)
            elif entry > pool[0]:
                heapq.heapreplace(pool, entry)
                deviations[f"{mode}.{split}.bounded_pool_evicted"] += 1
            else:
                deviations[f"{mode}.{split}.bounded_pool_evicted"] += 1
        deviations[f"{mode}.streamed"] = streamed
        for key, value in message_census.items():
            deviations[f"{mode}.message_census.{key}"] = value
        if progress:
            retained = (
                sum(
                    len(pool)
                    for (pool_split, pool_mode), pool in pools.items()
                    if pool_mode == mode
                )
                if pool_caps is not None
                else sum(record.mode == mode for record in records)
            )
            print(
                f"[kvlingo] ingest {mode}: streamed={streamed} retained={retained}",
                file=sys.stderr,
                flush=True,
            )
    if pool_caps is not None:
        for mode in ("reasoning_off", "reasoning_on"):
            for split, cap in pool_caps.items():
                retained = len(pools.get((split, mode), ()))
                deviations[f"{mode}.{split}.bounded_pool_capacity"] = cap
                deviations[f"{mode}.{split}.bounded_pool_retained"] = retained
                deviations[f"{mode}.{split}.bounded_pool_shortfall"] = cap - retained
        for key in sorted(pools):
            records.extend(
                item[2]
                for item in sorted(pools[key], key=lambda item: (-item[0], item[1]))
            )
    return records, {"sampling_deviations": dict(sorted(deviations.items()))}


def identity_split(source_id: str, seed: int) -> str:
    """Assign a conversation identity before selection or packing."""
    bucket = int(stable_hash("identity-split", seed, source_id)[:8], 16) % 10_000
    if bucket < 8_000:
        return "train"
    if bucket < 9_000:
        return "dev"
    return "eval"


def choose_assistant_index(record: NemotronRecord, seed: int) -> int:
    candidates = [
        index
        for index, message in enumerate(record.messages)
        if index
        and message["role"] == "assistant"
        and record.messages[index - 1]["role"] == "user"
        and (
            record.mode == "reasoning_off"
            or bool(message.get("reasoning_content", "").strip())
        )
    ]
    if not candidates:
        raise ValueError(f"{record.source_id} has no eligible assistant target")
    rank = int(stable_hash("assistant-turn", seed, record.mode, record.source_id), 16)
    return candidates[rank % len(candidates)]


def render_natural(
    record: NemotronRecord, tokenizer: Any, seed: int
) -> tuple[str, str, dict[str, Any]]:
    eos = str(tokenizer.eos_token)
    target_index = choose_assistant_index(record, seed)
    target = record.messages[target_index]
    prefix = "".join(
        _message_wire(message["role"], message["content"], eos)
        for message in record.messages[:target_index]
    )
    prefix += "<|im_start|>assistant\n"
    if record.mode == "reasoning_off":
        prefix += "<think>\n\n</think>\n\n"
        continuation = target["content"] + eos
    else:
        reasoning = target.get("reasoning_content", "").strip()
        if not reasoning:
            raise ValueError("reasoning-on target lacks reasoning_content")
        continuation = (
            "<think>\n" + reasoning + "\n</think>\n\n" + target["content"] + eos
        )
    return (
        prefix,
        continuation,
        {
            "target_assistant_index": target_index,
            "query_sha256": sha256_bytes(
                record.messages[target_index - 1]["content"].encode()
            ),
        },
    )


def _record_conversation_wire(record: NemotronRecord, tokenizer: Any) -> str:
    eos = str(tokenizer.eos_token)
    return "".join(
        _message_wire(message["role"], message["content"], eos)
        for message in record.messages
    )


def _heldout_wire(
    record: NemotronRecord, tokenizer: Any, seed: int
) -> tuple[str, str, dict[str, Any]]:
    """Remove one QA pair and append its question as the final packed query."""
    eos = str(tokenizer.eos_token)
    target_index = choose_assistant_index(record, seed)
    heldout_user = target_index - 1
    target = record.messages[target_index]
    remaining = [
        message
        for index, message in enumerate(record.messages)
        if index not in {heldout_user, target_index}
    ]
    prefix = "".join(
        _message_wire(message["role"], message["content"], eos) for message in remaining
    )
    prefix += _message_wire("user", record.messages[heldout_user]["content"], eos)
    prefix += "<|im_start|>assistant\n"
    if record.mode == "reasoning_off":
        prefix += "<think>\n\n</think>\n\n"
        continuation = target["content"] + eos
    else:
        reasoning = target.get("reasoning_content", "").strip()
        if not reasoning:
            raise ValueError("reasoning-on target lacks reasoning_content")
        continuation = (
            "<think>\n" + reasoning + "\n</think>\n\n" + target["content"] + eos
        )
    return (
        prefix,
        continuation,
        {
            "target_assistant_index": target_index,
            "heldout_pair_moved_to_end": True,
            "query_sha256": sha256_bytes(
                record.messages[heldout_user]["content"].encode()
            ),
        },
    )


def _row(
    *,
    prefix: str,
    continuation: str,
    split: str,
    mode: str,
    layout: str,
    stage: str,
    source_records: Sequence[NemotronRecord],
    tokenizer: Any,
    seed: int,
    ordinal: int,
    construction: dict[str, Any],
) -> dict[str, Any]:
    source_ids = [record.source_id for record in source_records]
    row_id = stable_hash(
        "kvlingo-row", seed, split, stage, layout, mode, ordinal, *source_ids
    )
    return {
        "id": row_id,
        "prefix": prefix,
        "continuation": continuation,
        "split": split,
        "source_dataset": NEMOTRON_REPO,
        "source_revision": NEMOTRON_REVISION,
        "source_ids": source_ids,
        "source_identity_sha256s": [
            record.source_identity for record in source_records
        ],
        "source_text_sha256s": [record.source_text_sha256 for record in source_records],
        "identity_sha256": stable_hash(
            *(record.source_identity for record in source_records)
        ),
        "reasoning": mode.removeprefix("reasoning_"),
        "layout": layout,
        "stage": stage,
        "prefix_tokens": token_count(tokenizer, prefix),
        "continuation_tokens": token_count(tokenizer, continuation),
        "construction_seed": seed,
        "construction": construction,
    }


@dataclass(frozen=True)
class KVLingoConfig:
    seed: int = 17
    stage1_count: int = 400
    stage2_count: int = 10_000
    dev_count: int = 64
    eval_count: int = 64
    natural_min_tokens: int = 10
    natural_max_tokens: int = 10_000
    packed_min_tokens: int = 12_000
    packed_max_tokens: int = 16_000


def _balanced_count(count: int, name: str) -> int:
    if count < 0 or count % 4:
        raise ValueError(f"{name} must be non-negative and divisible by 4")
    return count // 4


def _select_stratified_natural(
    rendered: Sequence[tuple[NemotronRecord, str, str, dict[str, Any], int]],
    count: int,
    *,
    minimum: int,
    maximum: int,
    seed: int,
    label: str,
) -> tuple[list[tuple[NemotronRecord, str, str, dict[str, Any], int]], dict[str, Any]]:
    """Choose one nearest example per uniform length bin, then fill empty bins."""
    if count == 0:
        return [], {"empty_target_bins": 0, "selected_bin_count_variance": 0.0}
    if len(rendered) < count:
        raise ValueError(
            f"insufficient natural {label}: need {count}, have {len(rendered)}"
        )
    bins: list[list[tuple[NemotronRecord, str, str, dict[str, Any], int]]] = [
        [] for _ in range(count)
    ]
    span = maximum - minimum + 1
    for item in rendered:
        bin_index = min((item[4] - minimum) * count // span, count - 1)
        bins[bin_index].append(item)
    selected = []
    selected_ids: set[str] = set()
    empty_targets: list[int] = []
    for bin_index, candidates in enumerate(bins):
        target = minimum + ((2 * bin_index + 1) * span) // (2 * count)
        if not candidates:
            empty_targets.append(target)
            continue
        choice = min(
            candidates,
            key=lambda item: (
                abs(item[4] - target),
                stable_hash("natural-bin", seed, label, bin_index, item[0].source_id),
            ),
        )
        selected.append(choice)
        selected_ids.add(choice[0].source_id)
    remaining = sorted(
        (item for item in rendered if item[0].source_id not in selected_ids),
        key=lambda item: (item[4], item[0].source_id),
    )
    remaining_lengths = [item[4] for item in remaining]
    for target in empty_targets:
        index = bisect.bisect_left(remaining_lengths, target)
        candidates = [
            candidate
            for candidate in (index - 1, index)
            if 0 <= candidate < len(remaining)
        ]
        if not candidates:
            raise ValueError(f"insufficient natural fallback candidates for {label}")
        chosen_index = min(
            candidates,
            key=lambda candidate: (
                abs(remaining[candidate][4] - target),
                stable_hash(
                    "natural-fallback",
                    seed,
                    label,
                    target,
                    remaining[candidate][0].source_id,
                ),
            ),
        )
        selected.append(remaining.pop(chosen_index))
        remaining_lengths.pop(chosen_index)
    selected.sort(
        key=lambda item: stable_hash("natural-output", seed, label, item[0].source_id)
    )
    selected_bin_counts = [0] * count
    for item in selected:
        selected_bin_counts[min((item[4] - minimum) * count // span, count - 1)] += 1
    mean = len(selected) / count
    variance = sum((value - mean) ** 2 for value in selected_bin_counts) / count
    return selected, {
        "empty_target_bins": len(empty_targets),
        "selected_bin_count_variance": variance,
        "selected_nonempty_bins": sum(value > 0 for value in selected_bin_counts),
        "selected_max_bin_count": max(selected_bin_counts),
    }


def build_kvlingo_rows(
    records: Sequence[NemotronRecord],
    tokenizer: Any,
    config: KVLingoConfig,
    *,
    progress: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    per_group = {
        ("train", "stage1"): _balanced_count(config.stage1_count, "stage1_count"),
        ("train", "stage2"): _balanced_count(config.stage2_count, "stage2_count"),
        ("dev", "validation"): _balanced_count(config.dev_count, "dev_count"),
        ("eval", "evaluation"): _balanced_count(config.eval_count, "eval_count"),
    }
    by_split_mode: dict[tuple[str, str], list[NemotronRecord]] = {}
    for split in ("train", "dev", "eval"):
        for mode in ("reasoning_off", "reasoning_on"):
            values = [
                record
                for record in records
                if record.mode == mode
                and identity_split(record.source_identity, config.seed) == split
            ]
            values.sort(
                key=lambda item: stable_hash(
                    "source-order", config.seed, split, mode, item.source_id
                )
            )
            by_split_mode[(split, mode)] = values

    rows: list[dict[str, Any]] = []
    packed_offsets = Counter()
    packed_anchor_fallbacks: list[dict[str, Any]] = []
    natural_bin_audit: dict[str, dict[str, Any]] = {}
    conversation_wire_cache: dict[tuple[str, str], str] = {}
    conversation_token_cache: dict[tuple[str, str], int] = {}
    heldout_wire_cache: dict[
        tuple[str, str], tuple[str, str, dict[str, Any], int]
    ] = {}
    additive_packed_boundary = _packed_boundary_is_additive(tokenizer)
    for (split, stage), count in per_group.items():
        for mode in ("reasoning_off", "reasoning_on"):
            pool = by_split_mode[(split, mode)]
            if progress:
                print(
                    f"[kvlingo] cohort {split}.{stage}.{mode}: start requested_per_layout={count} pool={len(pool)}",
                    file=sys.stderr,
                    flush=True,
                )
            rendered: list[tuple[NemotronRecord, str, str, dict[str, Any], int]] = []
            for record in pool:
                prefix, continuation, construction = render_natural(
                    record, tokenizer, config.seed
                )
                length = token_count(tokenizer, prefix)
                if config.natural_min_tokens <= length <= config.natural_max_tokens:
                    rendered.append(
                        (record, prefix, continuation, construction, length)
                    )
            label = f"{split}.{stage}.{mode}"
            selected, bin_audit = _select_stratified_natural(
                rendered,
                count,
                minimum=config.natural_min_tokens,
                maximum=config.natural_max_tokens,
                seed=config.seed,
                label=label,
            )
            natural_bin_audit[label] = bin_audit
            for ordinal, (record, prefix, continuation, construction, _) in enumerate(
                selected
            ):
                rows.append(
                    _row(
                        prefix=prefix,
                        continuation=continuation,
                        split=split,
                        mode=mode,
                        layout="natural",
                        stage=stage,
                        source_records=[record],
                        tokenizer=tokenizer,
                        seed=config.seed,
                        ordinal=ordinal,
                        construction=construction,
                    )
                )

            pack_eligible = []
            heldout_cache: dict[str, tuple[str, str, dict[str, Any]]] = {}
            heldout_token_cache: dict[str, int] = {}
            for record in pool:
                cache_key = (mode, record.source_id)
                cached_heldout = heldout_wire_cache.get(cache_key)
                if cached_heldout is None:
                    heldout = _heldout_wire(record, tokenizer, config.seed)
                    heldout_tokens = token_count(tokenizer, heldout[0])
                    heldout_wire_cache[cache_key] = (*heldout, heldout_tokens)
                else:
                    heldout = cached_heldout[:3]
                    heldout_tokens = cached_heldout[3]
                if heldout_tokens <= config.packed_max_tokens:
                    pack_eligible.append(record)
                    heldout_cache[record.source_id] = heldout
                    heldout_token_cache[record.source_id] = heldout_tokens
            if len(pack_eligible) < 2 and count:
                raise ValueError(
                    f"insufficient packed {split}/{mode} source identities"
                )
            for record in pack_eligible:
                cache_key = (mode, record.source_id)
                chunk = conversation_wire_cache.get(cache_key)
                if chunk is None:
                    chunk = _record_conversation_wire(record, tokenizer)
                    conversation_wire_cache[cache_key] = chunk
                if cache_key not in conversation_token_cache:
                    conversation_token_cache[cache_key] = token_count(tokenizer, chunk)
            smallest_fillers = sorted(
                (
                    conversation_token_cache[(mode, record.source_id)],
                    record.source_id,
                )
                for record in pack_eligible
            )[:2]

            def anchor_has_fitting_filler(candidate_anchor: NemotronRecord) -> bool:
                anchor_tokens = heldout_token_cache[candidate_anchor.source_id]
                if additive_packed_boundary:
                    smallest_other = next(
                        (
                            filler_tokens
                            for filler_tokens, filler_id in smallest_fillers
                            if filler_id != candidate_anchor.source_id
                        ),
                        None,
                    )
                    return (
                        smallest_other is not None
                        and anchor_tokens + smallest_other <= config.packed_max_tokens
                    )
                anchor_prefix = heldout_cache[candidate_anchor.source_id][0]
                return any(
                    record.source_id != candidate_anchor.source_id
                    and token_count(
                        tokenizer,
                        conversation_wire_cache[(mode, record.source_id)]
                        + anchor_prefix,
                    )
                    <= config.packed_max_tokens
                    for record in pack_eligible
                )

            for local_ordinal in range(count):
                ordinal = packed_offsets[(split, mode)] + local_ordinal
                original_anchor_index = int(
                    stable_hash("packed-anchor", config.seed, stage, mode, ordinal), 16
                ) % len(pack_eligible)
                anchor_index = original_anchor_index
                fallback_steps = 0
                if not anchor_has_fitting_filler(pack_eligible[anchor_index]):
                    for cyclic_steps in range(1, len(pack_eligible)):
                        candidate_index = (
                            original_anchor_index + cyclic_steps
                        ) % len(pack_eligible)
                        if anchor_has_fitting_filler(pack_eligible[candidate_index]):
                            anchor_index = candidate_index
                            fallback_steps = cyclic_steps
                            break
                    else:
                        raise ValueError(
                            f"no packed anchor for {split}/{mode} can fit a distinct full filler"
                        )
                anchor = pack_eligible[anchor_index]
                prefix, continuation, construction = heldout_cache[anchor.source_id]
                prefix_length = heldout_token_cache[anchor.source_id]
                used = [anchor]
                pool_size = len(pack_eligible)
                start_index = (
                    int(
                        stable_hash("packed-start", config.seed, stage, mode, ordinal),
                        16,
                    )
                    % pool_size
                )
                step = 1 + int(
                    stable_hash("packed-step", config.seed, stage, mode, ordinal), 16
                ) % (pool_size - 1)
                while math.gcd(step, pool_size) != 1:
                    step = step % (pool_size - 1) + 1
                visited: set[str] = {anchor.source_id}
                for offset in range(pool_size):
                    filler = pack_eligible[(start_index + offset * step) % pool_size]
                    if filler.source_id in visited:
                        continue
                    visited.add(filler.source_id)
                    cache_key = (mode, filler.source_id)
                    chunk = conversation_wire_cache.get(cache_key)
                    if chunk is None:
                        chunk = _record_conversation_wire(filler, tokenizer)
                        conversation_wire_cache[cache_key] = chunk
                    chunk_tokens = conversation_token_cache.get(cache_key)
                    if chunk_tokens is None:
                        chunk_tokens = token_count(tokenizer, chunk)
                        conversation_token_cache[cache_key] = chunk_tokens
                    if additive_packed_boundary:
                        candidate_tokens = prefix_length + chunk_tokens
                        candidate = ""
                    else:
                        candidate = chunk + prefix
                        candidate_tokens = _packed_candidate_token_count(
                            tokenizer,
                            candidate,
                            prefix_tokens=prefix_length,
                            chunk_tokens=chunk_tokens,
                            additive_boundary=False,
                        )
                    if candidate_tokens > config.packed_max_tokens:
                        continue
                    if additive_packed_boundary:
                        candidate = chunk + prefix
                    prefix = candidate
                    prefix_length = candidate_tokens
                    used.append(filler)
                    if candidate_tokens >= config.packed_min_tokens and len(used) >= 2:
                        break
                exact_prefix_length = token_count(tokenizer, prefix)
                if additive_packed_boundary and exact_prefix_length != prefix_length:
                    raise AssertionError(
                        "packed additive token-count guard disagrees with final full tokenization"
                    )
                prefix_length = exact_prefix_length
                if (
                    len(used) < 2
                    or not config.packed_min_tokens
                    <= prefix_length
                    <= config.packed_max_tokens
                ):
                    raise ValueError(
                        f"insufficient packed token mass for {split}/{mode}; got {prefix_length}, "
                        f"need {config.packed_min_tokens}-{config.packed_max_tokens}"
                    )
                construction = {
                    **construction,
                    "distinct_conversations": len(used),
                    "packing": "full filler conversations followed by a seeded held-out QA",
                    "permutation_start": start_index,
                    "permutation_step": step,
                }
                if fallback_steps:
                    fallback = {
                        "original_source_id": pack_eligible[
                            original_anchor_index
                        ].source_id,
                        "selected_source_id": anchor.source_id,
                        "cyclic_steps": fallback_steps,
                        "reason": "no distinct full filler fits original anchor",
                    }
                    construction["anchor_fallback"] = fallback
                    packed_anchor_fallbacks.append(
                        {
                            "split": split,
                            "stage": stage,
                            "mode": mode,
                            "ordinal": ordinal,
                            **fallback,
                        }
                    )
                rows.append(
                    _row(
                        prefix=prefix,
                        continuation=continuation,
                        split=split,
                        mode=mode,
                        layout="packed",
                        stage=stage,
                        source_records=used,
                        tokenizer=tokenizer,
                        seed=config.seed,
                        ordinal=ordinal,
                        construction=construction,
                    )
                )
            packed_offsets[(split, mode)] += count
            if progress:
                print(
                    f"[kvlingo] cohort {label}: done natural={count} packed={count} "
                    f"empty_bins={bin_audit['empty_target_bins']} "
                    f"bin_variance={bin_audit['selected_bin_count_variance']:.6f}",
                    file=sys.stderr,
                    flush=True,
                )

    _validate_kvlingo_rows(rows, config)
    identity_sets = {
        split: sorted(
            {
                source_id
                for row in rows
                if row["split"] == split
                for source_id in row["source_identity_sha256s"]
            }
        )
        for split in ("train", "dev", "eval")
    }
    return rows, {
        "identity_splits": {
            split: {
                "count": len(values),
                "sha256": sha256_bytes(canonical_json(values).encode()),
            }
            for split, values in identity_sets.items()
        },
        "distributions": _distributions(
            rows, ("split", "stage", "layout", "reasoning")
        ),
        "sampling_deviations": {
            "paper_missing_public_example_ids": True,
            "resolution": "content-derived identities drive deduplication and split assignment; raw source UUIDs are retained as provenance",
            "natural_length_approximation": "equal-width token bins with nearest eligible prefix per bin and recorded empty-bin fallback",
            "natural_bin_audit": natural_bin_audit,
            "packed_anchor_fallback": {
                "count": len(packed_anchor_fallbacks),
                "rows": packed_anchor_fallbacks,
            },
            "stage2_below_10000": config.stage2_count < 10_000,
            "stage_stream_policy": "stage1 and stage2 sample the same train identity stream; conversation reuse across stages is allowed",
        },
    }


def _validate_kvlingo_rows(
    rows: Sequence[dict[str, Any]], config: KVLingoConfig
) -> None:
    expected = (
        config.stage1_count + config.stage2_count + config.dev_count + config.eval_count
    )
    if len(rows) != expected:
        raise AssertionError(f"KV-Lingo row count changed: {len(rows)} != {expected}")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise AssertionError("KV-Lingo row IDs are not unique")
    split_sources: dict[str, set[str]] = {
        name: set() for name in ("train", "dev", "eval")
    }
    for row in rows:
        split_sources[row["split"]].update(row["source_identity_sha256s"])
        if row["layout"] == "natural" and not (
            config.natural_min_tokens
            <= row["prefix_tokens"]
            <= config.natural_max_tokens
        ):
            raise AssertionError("natural prefix length violates configured range")
        if row["layout"] == "packed" and not (
            config.packed_min_tokens <= row["prefix_tokens"] <= config.packed_max_tokens
        ):
            raise AssertionError("packed prefix length violates configured range")
        if row["reasoning"] == "off" and not row["prefix"].endswith(
            "<think>\n\n</think>\n\n"
        ):
            raise AssertionError("reasoning-off prefix lacks the empty think block")
        if row["reasoning"] == "on":
            if not row["prefix"].endswith("<|im_start|>assistant\n"):
                raise AssertionError(
                    "reasoning-on prefix does not end at assistant header"
                )
            if not row["continuation"].startswith("<think>\n"):
                raise AssertionError(
                    "reasoning-on continuation does not open the think block"
                )
    for left, right in (("train", "dev"), ("train", "eval"), ("dev", "eval")):
        if split_sources[left] & split_sources[right]:
            raise AssertionError(f"source identities overlap {left}/{right}")
    cohorts = Counter(
        (row["split"], row["stage"], row["layout"], row["reasoning"]) for row in rows
    )
    for split, stage in {(row["split"], row["stage"]) for row in rows}:
        values = {
            cohorts[(split, stage, layout, reasoning)]
            for layout in ("natural", "packed")
            for reasoning in ("off", "on")
        }
        if len(values) != 1:
            raise AssertionError(
                f"KV-Lingo layout/reasoning balance changed for {split}/{stage}"
            )


def _distributions(
    rows: Sequence[dict[str, Any]], fields: Sequence[str]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field in fields:
        result[field] = dict(sorted(Counter(str(row[field]) for row in rows).items()))
    if rows and "prefix_tokens" in rows[0]:
        lengths = [int(row["prefix_tokens"]) for row in rows]
        result["prefix_tokens"] = {
            "min": min(lengths),
            "max": max(lengths),
            "mean": sum(lengths) / len(lengths),
        }
    return result


def _source_identity(row: dict[str, Any], dataset: str) -> tuple[str, bool]:
    for key in ("id", "_id", "uuid"):
        value = row.get(key)
        if isinstance(value, (str, int)) and str(value):
            return str(value), False
    return "sha256:" + stable_hash(dataset, canonical_json(row)), True


def _hotpot_row(row: dict[str, Any]) -> tuple[str, str, str]:
    question = row.get("question")
    answer = row.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("HotpotQA row lacks question")
    context = row.get("context")
    passages: list[str] = []
    if isinstance(context, dict):
        titles, sentences = context.get("title", []), context.get("sentences", [])
        for title, sentence_group in zip(titles, sentences, strict=False):
            if isinstance(sentence_group, list):
                passages.append(f"[{title}] " + " ".join(map(str, sentence_group)))
    elif isinstance(context, list):
        for item in context:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                title, sentence_group = item
                if isinstance(sentence_group, list):
                    passages.append(f"[{title}] " + " ".join(map(str, sentence_group)))
    if not passages:
        raise ValueError("HotpotQA row lacks passages")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("HotpotQA row lacks an evaluation answer")
    return "\n\n".join(passages), question, answer


def _openr1_row(row: dict[str, Any]) -> tuple[str, str, str]:
    problem = row.get("problem") or row.get("prompt") or row.get("question")
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError("OpenR1 row lacks problem text")
    answer = row.get("answer") or row.get("solution") or ""
    if not isinstance(answer, str):
        answer = canonical_json(answer)
    if not answer.strip():
        raise ValueError("OpenR1 row lacks an evaluation answer")
    return problem, "Solve the problem above.", answer


def _top_ranked_records(
    records: Iterable[dict[str, Any]], dataset: str, count: int, seed: int
) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, int]]:
    heap: list[tuple[int, str, dict[str, Any]]] = []
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    census = Counter()
    for row in records:
        census["streamed"] += 1
        try:
            text, question, _ = (
                _hotpot_row(row) if dataset == "hotpotqa" else _openr1_row(row)
            )
        except ValueError:
            census["invalid_record"] += 1
            continue
        public_digest = sha256_bytes(
            canonical_json(
                {
                    "text": normalized_text(text),
                    "question": normalized_text(question),
                }
            ).encode()
        )
        source_id, synthesized = _source_identity(row, dataset)
        if synthesized:
            source_id = f"sha256:{stable_hash(dataset, public_digest)}"
            census["missing_id_used_text_hash"] += 1
        if source_id in seen_ids:
            census["duplicate_id"] += 1
            continue
        if public_digest in seen_text:
            census["duplicate_text"] += 1
            continue
        seen_ids.add(source_id)
        seen_text.add(public_digest)
        rank = int(stable_hash("heterofold-source", seed, dataset, source_id), 16)
        entry = (-rank, source_id, row)
        if len(heap) < count:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    selected = [
        (source_id, row)
        for _, source_id, row in sorted(heap, key=lambda item: (-item[0], item[1]))
    ]
    census["selected"] = len(selected)
    if len(selected) != count:
        raise ValueError(
            f"insufficient unique {dataset} records: need {count}, got {len(selected)}"
        )
    return selected, dict(census)


@dataclass(frozen=True)
class HeteroFoldConfig:
    seed: int = 29
    train_per_dataset: int = 800
    dev_per_dataset: int = 200
    eval_total: int = 64


def build_heterofold_rows(
    hotpot_records: Iterable[dict[str, Any]],
    openr1_records: Iterable[dict[str, Any]],
    config: HeteroFoldConfig,
    revisions: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if config.eval_total < 0 or config.eval_total % 2:
        raise ValueError("eval_total must be non-negative and even")
    per_dataset = (
        config.train_per_dataset + config.dev_per_dataset + config.eval_total // 2
    )
    selected, census = {}, {}
    for dataset, stream in (("hotpotqa", hotpot_records), ("openr1", openr1_records)):
        selected[dataset], census[dataset] = _top_ranked_records(
            stream, dataset, per_dataset, config.seed
        )
    rows: list[dict[str, Any]] = []
    split_sizes = (
        ("train", config.train_per_dataset),
        ("dev", config.dev_per_dataset),
        ("eval", config.eval_total // 2),
    )
    for dataset in ("hotpotqa", "openr1"):
        cursor = 0
        for split, count in split_sizes:
            for source_id, raw in selected[dataset][cursor : cursor + count]:
                text, question, answer = (
                    _hotpot_row(raw) if dataset == "hotpotqa" else _openr1_row(raw)
                )
                row_id = stable_hash("heterofold-row", config.seed, dataset, source_id)
                output = {
                    "id": row_id,
                    "text": text,
                    "question": question,
                    "split": split,
                    "dataset": dataset,
                    "source_id": source_id,
                    "source_revision": revisions[dataset],
                    "source_split": "train",
                    "source_text_sha256": sha256_bytes(normalized_text(text).encode()),
                    "identity_sha256": stable_hash(dataset, source_id),
                    "template": (
                        "HotpotQA passages are shared context; original question is the suffix."
                        if dataset == "hotpotqa"
                        else "OpenR1 problem is shared context; suffix is 'Solve the problem above.'"
                    ),
                }
                if split == "eval":
                    output["eval_answer"] = answer
                rows.append(output)
            cursor += count
    _validate_heterofold_rows(rows, config)
    identity_splits = {
        split: sorted(row["identity_sha256"] for row in rows if row["split"] == split)
        for split in ("train", "dev", "eval")
    }
    return rows, {
        "stream_census": census,
        "distributions": _distributions(rows, ("split", "dataset")),
        "identity_splits": {
            split: {
                "count": len(values),
                "sha256": sha256_bytes(canonical_json(values).encode()),
            }
            for split, values in identity_splits.items()
        },
        "sampling_deviations": {
            "paper_missing_public_example_ids": True,
            "resolution": "rank public source identities by a seeded SHA-256 and record the exact row identities",
            "source_census": {
                dataset: {
                    key: value
                    for key, value in values.items()
                    if key
                    in {
                        "missing_id_used_text_hash",
                        "duplicate_id",
                        "duplicate_text",
                        "invalid_record",
                    }
                    and value
                }
                for dataset, values in census.items()
            },
        },
    }


def _validate_heterofold_rows(
    rows: Sequence[dict[str, Any]], config: HeteroFoldConfig
) -> None:
    expected = (
        2 * (config.train_per_dataset + config.dev_per_dataset) + config.eval_total
    )
    if len(rows) != expected:
        raise AssertionError("HeteroFold row count changed")
    ids = [row["id"] for row in rows]
    identities = [row["identity_sha256"] for row in rows]
    if len(ids) != len(set(ids)) or len(identities) != len(set(identities)):
        raise AssertionError("HeteroFold source/row identities overlap")
    for row in rows:
        if row["split"] == "eval":
            if "eval_answer" not in row:
                raise AssertionError("evaluation answer missing")
        elif "eval_answer" in row:
            raise AssertionError("gold answer leaked into calibration data")


def _write_artifacts(
    rows: Sequence[dict[str, Any]],
    output: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
) -> None:
    if output.exists() or manifest_path.exists():
        raise ValueError("refusing to overwrite data or manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(canonical_json(row) + "\n" for row in rows).encode()
    output.write_bytes(payload)
    split_sha256: dict[str, str] = {}
    if rows and {"id", "prefix", "continuation", "split"}.issubset(rows[0]):
        for split in ("train", "dev", "eval"):
            required_payload = "".join(
                canonical_json(
                    {
                        "id": row["id"],
                        "prefix": row["prefix"],
                        "continuation": row["continuation"],
                        "split": row["split"],
                    }
                )
                + "\n"
                for row in rows
                if row["split"] == split
            ).encode()
            split_sha256[split] = sha256_bytes(required_payload)
    manifest = {
        **manifest,
        "artifact": {
            "path": str(output),
            "bytes": len(payload),
            "sha256": sha256_bytes(payload),
            "rows": len(rows),
            "row_ids_sha256": sha256_bytes(
                canonical_json([row["id"] for row in rows]).encode()
            ),
            "split_sha256": split_sha256,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _download_nemotron(cache_dir: str | None) -> tuple[dict[str, Path], dict[str, Any]]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = api.list_repo_files(
        NEMOTRON_REPO, repo_type="dataset", revision=NEMOTRON_REVISION
    )
    paths: dict[str, Path] = {}
    selected_files: dict[str, str] = {}
    for mode in ("reasoning_off", "reasoning_on"):
        needles = (
            ("reasoning-off", "reasoning_off")
            if mode.endswith("off")
            else ("reasoning-on", "reasoning_on")
        )
        matches = [
            name
            for name in files
            if name.lower().endswith((".jsonl", ".jsonl.gz"))
            and any(needle in name.lower() for needle in needles)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"expected one pinned Nemotron {mode} JSONL, found {matches}"
            )
        selected_files[mode] = matches[0]
        paths[mode] = Path(
            hf_hub_download(
                NEMOTRON_REPO,
                matches[0],
                repo_type="dataset",
                revision=NEMOTRON_REVISION,
                cache_dir=cache_dir,
            )
        )
    return paths, {"selected_files": selected_files}


def _resolve_dataset(api: Any, repo: str, revision: str) -> tuple[str, dict[str, Any]]:
    info = api.dataset_info(repo, revision=revision, files_metadata=True)
    resolved = str(info.sha)
    siblings = []
    for sibling in info.siblings or []:
        lfs = getattr(sibling, "lfs", None)
        lfs_sha256 = (
            lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        )
        siblings.append(
            {
                "path": sibling.rfilename,
                "blob_id": getattr(sibling, "blob_id", None),
                "size": getattr(sibling, "size", None),
                "lfs_sha256": lfs_sha256,
            }
        )
    return resolved, {
        "repo": repo,
        "requested_revision": revision,
        "resolved_revision": resolved,
        "files": siblings,
    }


def _run_kvlingo(args: argparse.Namespace) -> None:
    if args.download_nemotron:
        if args.nemotron_on or args.nemotron_off:
            raise ValueError(
                "use local Nemotron paths or --download-nemotron, not both"
            )
        paths, download_provenance = _download_nemotron(args.cache_dir)
    else:
        if not args.nemotron_on or not args.nemotron_off:
            raise ValueError(
                "provide --nemotron-on and --nemotron-off, or --download-nemotron"
            )
        paths = {
            "reasoning_on": Path(args.nemotron_on),
            "reasoning_off": Path(args.nemotron_off),
        }
        download_provenance = {"selected_files": None}
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        revision=args.tokenizer_revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    required_train_natural_per_mode = (args.stage1_count + args.stage2_count) // 4
    derived_train_pool = 2 * required_train_natural_per_mode + 2_048
    pool_caps = {
        "train": (
            args.candidate_pool_train_per_mode
            if args.candidate_pool_train_per_mode is not None
            else derived_train_pool
        ),
        "dev": args.candidate_pool_dev_per_mode,
        "eval": args.candidate_pool_eval_per_mode,
    }
    config = KVLingoConfig(
        seed=args.seed,
        stage1_count=args.stage1_count,
        stage2_count=args.stage2_count,
        dev_count=args.dev_count,
        eval_count=args.eval_count,
        natural_min_tokens=args.natural_min_tokens,
        natural_max_tokens=args.natural_max_tokens,
        packed_min_tokens=args.packed_min_tokens,
        packed_max_tokens=args.packed_max_tokens,
    )
    records, source_audit = load_nemotron_records(
        paths, seed=args.seed, pool_caps=pool_caps, progress=True
    )
    rows, audit = build_kvlingo_rows(records, tokenizer, config, progress=True)
    source_files = {mode: file_metadata(path) for mode, path in paths.items()}
    for mode, expected in NEMOTRON_SOURCE_PINS.items():
        observed = source_files[mode]
        if any(observed[key] != expected[key] for key in ("bytes", "sha256")):
            raise ValueError(f"pinned Nemotron {mode} file changed")
    manifest = {
        "schema": SCHEMA_VERSION,
        "runner": "kvlingo",
        "seed": args.seed,
        "preparer": file_metadata(Path(__file__)),
        "source": {
            "repo": NEMOTRON_REPO,
            "revision": NEMOTRON_REVISION,
            "files": source_files,
            **download_provenance,
        },
        "tokenizer": {
            "repo_or_path": args.tokenizer,
            "revision": args.tokenizer_revision,
            "eos_token": tokenizer.eos_token,
        },
        "config": config.__dict__,
        "stream_candidate_pool_per_mode": pool_caps,
        **audit,
        "sampling_deviations": {
            "source_census": source_audit["sampling_deviations"],
            "paper_fidelity": audit["sampling_deviations"],
        },
    }
    _write_artifacts(rows, Path(args.output), Path(args.manifest), manifest)


def _run_heterofold(args: argparse.Namespace) -> None:
    from datasets import load_dataset  # type: ignore[import-not-found]
    from huggingface_hub import HfApi

    api = HfApi()
    hotpot_revision, hotpot_provenance = _resolve_dataset(
        api, args.hotpot_repo, args.hotpot_revision
    )
    openr1_revision, openr1_provenance = _resolve_dataset(
        api, args.openr1_repo, args.openr1_revision
    )
    hotpot = load_dataset(
        args.hotpot_repo,
        args.hotpot_config,
        revision=hotpot_revision,
        streaming=True,
        cache_dir=args.cache_dir,
    )
    openr1 = load_dataset(
        args.openr1_repo,
        args.openr1_config,
        revision=openr1_revision,
        streaming=True,
        cache_dir=args.cache_dir,
    )
    config = HeteroFoldConfig(
        seed=args.seed,
        train_per_dataset=args.train_per_dataset,
        dev_per_dataset=args.dev_per_dataset,
        eval_total=args.eval_count,
    )
    rows, audit = build_heterofold_rows(
        hotpot["train"],
        openr1["train"],
        config,
        {"hotpotqa": hotpot_revision, "openr1": openr1_revision},
    )
    manifest = {
        "schema": SCHEMA_VERSION,
        "runner": "heterofold",
        "seed": args.seed,
        "preparer": file_metadata(Path(__file__)),
        "sources": {
            "hotpotqa": hotpot_provenance,
            "openr1": openr1_provenance,
        },
        "config": config.__dict__,
        "calibration_gold_fields_omitted": True,
        "eval_answers_present_only_on_eval": True,
        "template_decisions": {
            "hotpotqa": "passages in text; original question in question",
            "openr1": "problem in text; literal 'Solve the problem above.' in question",
        },
        "source_split_policy": {
            "hotpotqa": "official train only; official validation reserved for downstream benchmarking",
            "openr1": "official train only",
        },
        **audit,
    }
    _write_artifacts(rows, Path(args.output), Path(args.manifest), manifest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    kvlingo = subparsers.add_parser(
        "kvlingo", help="build the KV-Lingo Nemotron corpus"
    )
    kvlingo.add_argument("--output", required=True)
    kvlingo.add_argument("--manifest", required=True)
    kvlingo.add_argument("--seed", type=int, default=17)
    kvlingo.add_argument("--nemotron-on")
    kvlingo.add_argument("--nemotron-off")
    kvlingo.add_argument("--download-nemotron", action="store_true")
    kvlingo.add_argument("--cache-dir")
    kvlingo.add_argument("--tokenizer", default=QWEN_TOKENIZER)
    kvlingo.add_argument("--tokenizer-revision", default=QWEN_TOKENIZER_REVISION)
    kvlingo.add_argument("--local-files-only", action="store_true")
    kvlingo.add_argument("--stage1-count", type=int, default=400)
    kvlingo.add_argument("--stage2-count", type=int, default=10_000)
    kvlingo.add_argument("--dev-count", type=int, default=64)
    kvlingo.add_argument("--eval-count", type=int, default=64)
    kvlingo.add_argument("--natural-min-tokens", type=int, default=10)
    kvlingo.add_argument("--natural-max-tokens", type=int, default=10_000)
    kvlingo.add_argument("--packed-min-tokens", type=int, default=12_000)
    kvlingo.add_argument("--packed-max-tokens", type=int, default=16_000)
    kvlingo.add_argument("--candidate-pool-train-per-mode", type=int)
    kvlingo.add_argument("--candidate-pool-dev-per-mode", type=int, default=256)
    kvlingo.add_argument("--candidate-pool-eval-per-mode", type=int, default=256)
    kvlingo.set_defaults(func=_run_kvlingo)

    heterofold = subparsers.add_parser(
        "heterofold", help="build HotpotQA/OpenR1 corpora"
    )
    heterofold.add_argument("--output", required=True)
    heterofold.add_argument("--manifest", required=True)
    heterofold.add_argument("--seed", type=int, default=29)
    heterofold.add_argument("--cache-dir")
    heterofold.add_argument("--train-per-dataset", type=int, default=800)
    heterofold.add_argument("--dev-per-dataset", type=int, default=200)
    heterofold.add_argument("--eval-count", type=int, default=64)
    heterofold.add_argument("--hotpot-repo", default=HOTPOT_REPO)
    heterofold.add_argument("--hotpot-config", default="fullwiki")
    heterofold.add_argument("--hotpot-revision", default="main")
    heterofold.add_argument("--openr1-repo", default=OPENR1_REPO)
    heterofold.add_argument("--openr1-config", default="default")
    heterofold.add_argument("--openr1-revision", default="main")
    heterofold.set_defaults(func=_run_heterofold)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
