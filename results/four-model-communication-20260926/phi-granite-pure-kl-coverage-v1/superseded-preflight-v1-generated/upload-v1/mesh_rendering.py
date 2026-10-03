"""Native chat rendering and semantic token alignment for mesh experiments."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


_SCHEMA = "mesh-render-geometry/v1"
POSITION_FEATURE_SCHEMA = "mesh-alignment-geometry/v1"
POSITION_FEATURE_WIDTH = 8
_ACKNOWLEDGEMENT = "Ready."
_RENDER_KEYS = ("instruction", "document", "question")


@dataclass(frozen=True, slots=True)
class AlignmentPlan:
    """Sparse row-stochastic alignment plus geometry-only edge features."""

    target_index: Tensor
    source_index: Tensor
    weight: Tensor
    edge_geometry: Tensor
    target_tokens: int
    source_tokens: int

    def __post_init__(self) -> None:
        edges = int(self.weight.numel())
        if self.target_index.dtype != torch.long or self.source_index.dtype != torch.long:
            raise TypeError("alignment indices must use torch.long")
        if self.weight.dtype != torch.float32 or self.edge_geometry.dtype != torch.float32:
            raise TypeError("alignment weights and geometry must use torch.float32")
        if (
            self.target_index.shape != (edges,)
            or self.source_index.shape != (edges,)
            or self.edge_geometry.shape != (edges, POSITION_FEATURE_WIDTH)
        ):
            raise ValueError("alignment plan tensor shapes are inconsistent")
        devices = {
            self.target_index.device,
            self.source_index.device,
            self.weight.device,
            self.edge_geometry.device,
        }
        if len(devices) != 1:
            raise ValueError("alignment plan tensors must share one device")
        if self.target_tokens <= 0 or self.source_tokens <= 0:
            raise ValueError("alignment plan token counts must be positive")

    def to(self, device: torch.device | str) -> AlignmentPlan:
        """Move all sparse tensors to ``device`` without changing their dtypes."""

        return AlignmentPlan(
            self.target_index.to(device),
            self.source_index.to(device),
            self.weight.to(device),
            self.edge_geometry.to(device),
            self.target_tokens,
            self.source_tokens,
        )

    def to_dense(self) -> Tensor:
        """Reconstruct the reference ``[target, source]`` alignment matrix."""

        result = torch.zeros(
            (self.target_tokens, self.source_tokens),
            dtype=torch.float32,
            device=self.weight.device,
        )
        result.index_put_(
            (self.target_index, self.source_index), self.weight, accumulate=True
        )
        return result


@dataclass(frozen=True, slots=True)
class _TokenOccurrence:
    region: str
    region_index: int
    start: float
    end: float
    group_position: float | None

    @property
    def center(self) -> float:
        return (self.start + self.end) / 2

    @property
    def width(self) -> float:
        return self.end - self.start


def _chat(tokenizer: Any, messages: Sequence[Mapping[str, str]], *, generation: bool) -> str:
    try:
        rendered = tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=generation,
            enable_thinking=False,
            thinking=False,
        )
    except TypeError as exc:
        raise TypeError("tokenizer chat template does not support native string rendering") from exc
    if not isinstance(rendered, str):
        raise TypeError("chat template must return a string when tokenize=False")
    return rendered


def _validate_case(case: Mapping[str, Any], *, counterfactual: bool) -> None:
    required = (*_RENDER_KEYS, "counterfactual_document") if counterfactual else _RENDER_KEYS
    missing = [key for key in required if key not in case]
    if missing:
        raise ValueError(f"case is missing required keys: {missing}")
    for key in required:
        value = case[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f"case {key} must be a non-empty string")


def _encoding(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    try:
        ids = [int(value) for value in encoded["input_ids"]]
        offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("tokenizer must provide flat fast-tokenizer offset mappings") from exc
    if len(ids) != len(offsets):
        raise ValueError("token IDs and offset mappings differ in length")
    for index, (start, end) in enumerate(offsets):
        if not 0 <= start <= end <= len(text):
            raise ValueError(f"token offset {index} lies outside rendered prefix")
    return ids, offsets


def _common_prefix(left: str, right: str) -> str:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return left[:index]


def _stable_prefix_split(
    tokenizer: Any, standalone_prefix: str, whole: str
) -> tuple[str, str, list[int], list[tuple[int, int]], list[int]]:
    """Find the longest acknowledgement-complete concatenative prefix.

    Some native templates append a conversation-terminal token only when the
    acknowledgement is the last message (Phi3), while some BPE vocabularies
    merge the final wrapper newline with the next role marker (TinyLlama).
    Starting from the templates' textual common prefix and moving only trailing
    wrapper characters into the suffix preserves the semantic prefix and makes
    the cached/suffix token boundary exact.
    """

    common = _common_prefix(standalone_prefix, whole)
    acknowledgement = common.rfind(_ACKNOWLEDGEMENT)
    if acknowledgement < 0:
        raise ValueError("native chat template does not preserve the acknowledgement")
    minimum = acknowledgement + len(_ACKNOWLEDGEMENT)
    full_ids = [int(value) for value in tokenizer.encode(whole, add_special_tokens=False)]
    for boundary in range(len(common), minimum - 1, -1):
        prefix = whole[:boundary]
        suffix = whole[boundary:]
        if not suffix:
            continue
        prefix_ids, offsets = _encoding(tokenizer, prefix)
        suffix_ids = [int(value) for value in tokenizer.encode(suffix, add_special_tokens=False)]
        if prefix_ids + suffix_ids == full_ids:
            return prefix, suffix, prefix_ids, offsets, suffix_ids
    raise ValueError("tokenization crosses the frozen prefix/suffix boundary")


def _regions(prefix: str, instruction: str, document: str) -> list[dict[str, Any]]:
    semantic = (
        ("instruction", instruction),
        ("document", document),
        ("acknowledgement", _ACKNOWLEDGEMENT),
    )
    located: list[tuple[str, int, int]] = []
    cursor = 0
    for name, value in semantic:
        start = prefix.find(value, cursor)
        if start < 0:
            raise ValueError(f"native chat template did not preserve {name} verbatim")
        end = start + len(value)
        located.append((name, start, end))
        cursor = end

    result: list[dict[str, Any]] = []
    wrapper_names = (
        "wrapper_before_instruction",
        "wrapper_instruction_document",
        "wrapper_document_acknowledgement",
        "wrapper_after_acknowledgement",
    )
    cursor = 0
    for wrapper_name, (semantic_name, start, end) in zip(
        wrapper_names, located, strict=False
    ):
        result.append(
            {"name": wrapper_name, "kind": "wrapper", "char_start": cursor, "char_end": start}
        )
        result.append(
            {"name": semantic_name, "kind": "semantic", "char_start": start, "char_end": end}
        )
        cursor = end
    result.append(
        {
            "name": wrapper_names[-1],
            "kind": "wrapper",
            "char_start": cursor,
            "char_end": len(prefix),
        }
    )
    return result


def _anchor_region(regions: Sequence[Mapping[str, Any]], anchor: int) -> Mapping[str, Any]:
    # At a boundary, prefer the region beginning at the anchor.  This gives BOS,
    # inter-message, and trailing added tokens stable named anchors.
    for region in regions:
        if int(region["char_start"]) == anchor:
            return region
    for region in regions:
        if int(region["char_start"]) < anchor < int(region["char_end"]):
            return region
    return min(
        regions,
        key=lambda region: min(
            abs(anchor - int(region["char_start"])),
            abs(anchor - int(region["char_end"])),
        ),
    )


def _render_geometry(
    prefix: str,
    instruction: str,
    document: str,
    offsets: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    regions = _regions(prefix, instruction, document)
    for region in regions:
        region["token_pieces"] = []
        region["added_points"] = []

    regular = [(index, span) for index, span in enumerate(offsets) if span[0] != span[1]]
    for token, (start, end) in regular:
        for region in regions:
            region_start = int(region["char_start"])
            region_end = int(region["char_end"])
            overlap_start = max(start, region_start)
            overlap_end = min(end, region_end)
            if overlap_end > overlap_start:
                region["token_pieces"].append(
                    {
                        "token": token,
                        "start": overlap_start - region_start,
                        "end": overlap_end - region_start,
                    }
                )

    zero_groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for token, (start, end) in enumerate(offsets):
        if start != end:
            continue
        previous_end = max((span[1] for index, span in regular if index < token), default=None)
        next_start = min((span[0] for index, span in regular if index > token), default=None)
        if previous_end is None:
            anchor = next_start if next_start is not None else 0
        elif next_start is None:
            anchor = previous_end
        else:
            anchor = (previous_end + next_start) // 2
        region = _anchor_region(regions, anchor)
        zero_groups[(str(region["name"]), anchor)].append(token)

    by_name = {str(region["name"]): region for region in regions}
    for (name, anchor), tokens in zero_groups.items():
        region = by_name[name]
        count = len(tokens)
        region_start = int(region["char_start"])
        region_length = int(region["char_end"]) - region_start
        normalized_anchor = 0.0 if region_length == 0 else (anchor - region_start) / region_length
        for rank, token in enumerate(tokens):
            region["added_points"].append(
                {
                    "token": token,
                    "anchor": normalized_anchor,
                    "group_position": (rank + 0.5) / count,
                    "group_count": count,
                }
            )

    return {
        "schema_version": _SCHEMA,
        "character_count": len(prefix),
        "token_count": len(offsets),
        "region_count": len(regions),
        "regions": regions,
    }


def render_case(
    tokenizer: Any, case: Mapping[str, Any], counterfactual: bool = False
) -> dict[str, Any]:
    """Render one canonical case with a model's frozen native chat template."""

    _validate_case(case, counterfactual=counterfactual)
    document = case["counterfactual_document"] if counterfactual else case["document"]
    instruction = case["instruction"]
    base_messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": document},
        {"role": "assistant", "content": _ACKNOWLEDGEMENT},
    ]
    question = {"role": "user", "content": case["question"]}
    standalone_prefix = _chat(tokenizer, base_messages, generation=False)
    whole = _chat(tokenizer, [*base_messages, question], generation=True)
    empty = _chat(tokenizer, [base_messages[0], question], generation=True)
    prefix, suffix, prefix_ids, offsets, suffix_ids = _stable_prefix_split(
        tokenizer, standalone_prefix, whole
    )
    empty_ids = list(tokenizer.encode(empty, add_special_tokens=False))
    if not prefix_ids or not suffix_ids or not empty_ids:
        raise ValueError("native rendering must produce non-empty token sequences")

    return {
        "prefix": prefix,
        "suffix": suffix,
        "empty": empty,
        "prefix_ids": prefix_ids,
        "suffix_ids": [int(value) for value in suffix_ids],
        "empty_ids": [int(value) for value in empty_ids],
        "geometry": _render_geometry(prefix, instruction, document, offsets),
    }


def _natural_geometry(
    document_length: int, token_count: int, offsets: Sequence[tuple[int, int]]
) -> dict[str, Any]:
    region: dict[str, Any] = {
        "name": "document",
        "kind": "semantic",
        "char_start": 0,
        "char_end": document_length,
        "token_pieces": [],
        "added_points": [],
    }
    regular = [(index, span) for index, span in enumerate(offsets) if span[0] != span[1]]
    for token, (start, end) in regular:
        overlap_end = min(end, document_length)
        if overlap_end > start:
            region["token_pieces"].append(
                {"token": token, "start": start, "end": overlap_end}
            )
    zero_tokens = [index for index, (start, end) in enumerate(offsets) if start == end]
    for rank, token in enumerate(zero_tokens):
        previous_end = max((span[1] for index, span in regular if index < token), default=0)
        next_start = min(
            (span[0] for index, span in regular if index > token),
            default=document_length,
        )
        anchor = min(document_length, (previous_end + next_start) // 2)
        region["added_points"].append(
            {
                "token": token,
                "anchor": 0.0 if document_length == 0 else anchor / document_length,
                "group_position": (rank + 0.5) / len(zero_tokens),
                "group_count": len(zero_tokens),
            }
        )
    return {
        "schema_version": _SCHEMA,
        "character_count": document_length,
        "token_count": token_count,
        "region_count": 1,
        "regions": [region],
    }


def render_natural(
    tokenizer: Any, case: Mapping[str, Any], scored_tokens: int = 64
) -> dict[str, Any]:
    """Render a raw article prefix followed by an exact token continuation.

    No chat template or task text is introduced.  Existing boundary whitespace
    is preserved, and a single separator is restored only when neither field
    supplies one.  If a tokenizer has a token spanning that nominal boundary,
    the split moves left by the minimum number of characters needed for the
    independently encoded prefix to remain an exact prefix of the native
    full-text IDs.  Continuation IDs are sliced from that native full encoding.

    The first continuation token is an unscored decoder seed; the following
    ``scored_tokens`` IDs are the teacher-forced targets.  Text and fingerprint
    fields in the return value are provenance metadata for the producer.  Token
    IDs remain local to the producer and receiver; only ``geometry`` belongs in
    a mesh message.
    """

    if (
        isinstance(scored_tokens, bool)
        or not isinstance(scored_tokens, int)
        or scored_tokens <= 0
    ):
        raise ValueError("scored_tokens must be a positive integer")
    document = case.get("document")
    continuation = case.get("continuation")
    if not isinstance(document, str) or not document:
        raise ValueError("natural case document must be a non-empty string")
    if not isinstance(continuation, str) or not continuation:
        raise ValueError("natural case continuation must be a non-empty string")
    separator = "" if document[-1].isspace() or continuation[0].isspace() else " "
    full_text = document + separator + continuation
    full_ids, full_offsets = _encoding(tokenizer, full_text)

    selected: tuple[str, str, list[int], list[tuple[int, int]], list[int], int] | None = None
    for boundary in range(len(document), 0, -1):
        prefix_text = full_text[:boundary]
        continuation_text = full_text[boundary:]
        prefix_ids, offsets = _encoding(tokenizer, prefix_text)
        prefix_tokens = len(prefix_ids)
        prefix_ends_before_boundary = all(
            start == end or end <= boundary
            for start, end in full_offsets[:prefix_tokens]
        )
        continuation_starts_after_boundary = all(
            start == end or start >= boundary
            for start, end in full_offsets[prefix_tokens:]
        )
        if (
            prefix_ids == full_ids[:prefix_tokens]
            and prefix_ends_before_boundary
            and continuation_starts_after_boundary
        ):
            continuation_ids = full_ids[prefix_tokens:]
            selected = (
                prefix_text,
                continuation_text,
                prefix_ids,
                offsets,
                continuation_ids,
                boundary,
            )
            break
    if selected is None:
        raise ValueError("natural text has no non-empty concatenative prefix split")
    prefix_text, continuation_text, prefix_ids, offsets, continuation_ids, boundary = selected
    required = scored_tokens + 1
    if len(continuation_ids) < required:
        raise ValueError(
            f"natural continuation has {len(continuation_ids)} tokens; "
            f"at least {required} are required"
        )
    selected_continuation = continuation_ids[:required]
    if full_ids[: len(prefix_ids) + required] != prefix_ids + selected_continuation:
        raise AssertionError("natural prefix and scored continuation are not a full-text token prefix")
    return {
        "prefix_ids": prefix_ids,
        "continuation_ids": selected_continuation,
        "decoder_seed_id": selected_continuation[0],
        "decoder_seed_ids": selected_continuation[:1],
        "target_ids": selected_continuation[1:],
        "scored_tokens": scored_tokens,
        "geometry": _natural_geometry(len(document), len(prefix_ids), offsets),
        "prefix_tokens": len(prefix_ids),
        "prefix_text": prefix_text,
        "continuation_text": continuation_text,
        "requested_continuation": continuation,
        "full_text": full_text,
        "split_character": boundary,
        "separator": separator,
        "prefix_sha256": hashlib.sha256(prefix_text.encode("utf-8")).hexdigest(),
        "continuation_sha256": hashlib.sha256(continuation_text.encode("utf-8")).hexdigest(),
    }


def _validate_geometry(value: Mapping[str, Any], name: str) -> tuple[int, list[Mapping[str, Any]]]:
    if value.get("schema_version") != _SCHEMA:
        raise ValueError(f"{name} has unsupported rendering geometry schema")
    token_count = value.get("token_count")
    regions = value.get("regions")
    if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count <= 0:
        raise ValueError(f"{name} token_count must be positive")
    if not isinstance(regions, list) or not regions:
        raise ValueError(f"{name} regions must be non-empty")
    names = [region.get("name") for region in regions if isinstance(region, Mapping)]
    if len(names) != len(regions) or len(set(names)) != len(names):
        raise ValueError(f"{name} region names must be unique")
    return token_count, regions


def _coordinates(region: Mapping[str, Any], piece: Mapping[str, Any]) -> tuple[float, float]:
    start, end = float(piece["start"]), float(piece["end"])
    length = int(region["char_end"]) - int(region["char_start"])
    if not 0 <= start < end <= length:
        raise ValueError("token piece lies outside its named region")
    if region["kind"] == "semantic":
        return start, end
    if length == 0:
        raise ValueError("empty wrapper cannot contain a regular token piece")
    return start / length, end / length


def _nearest_piece(
    source_region: Mapping[str, Any], target_interval: tuple[float, float]
) -> int | None:
    candidates = source_region.get("token_pieces", [])
    if not candidates:
        return None
    midpoint = sum(target_interval) / 2
    return int(
        min(
            candidates,
            key=lambda piece: abs(sum(_coordinates(source_region, piece)) / 2 - midpoint),
        )["token"]
    )


def _nearest_global_token(
    source_regions: Sequence[Mapping[str, Any]], target_region_index: int
) -> int | None:
    candidates: list[tuple[int, int]] = []
    for region_index, region in enumerate(source_regions):
        for piece in region.get("token_pieces", []):
            candidates.append((abs(region_index - target_region_index), int(piece["token"])))
        for point in region.get("added_points", []):
            candidates.append((abs(region_index - target_region_index), int(point["token"])))
    return min(candidates)[1] if candidates else None


def alignment_matrix(
    source_geometry: Mapping[str, Any],
    target_geometry: Mapping[str, Any],
    device: torch.device | str = "cpu",
) -> Tensor:
    """Return a row-normalized semantic alignment ``[target_tokens, source_tokens]``.

    Semantic content uses within-segment character coordinates.  Native wrapper
    regions use normalized coordinates.  Tokens crossing a boundary contribute
    through every named region they overlap.  Zero-width added tokens align by
    named region, normalized anchor, and relative group position; a differing
    added-token count therefore never falls back to global ordinal matching.
    """

    source_count, source_regions = _validate_geometry(source_geometry, "source_geometry")
    target_count, target_regions = _validate_geometry(target_geometry, "target_geometry")
    source_by_name = {str(region["name"]): region for region in source_regions}
    target_names = [str(region["name"]) for region in target_regions]
    if set(source_by_name) != set(target_names):
        raise ValueError("source and target must expose the same named rendering regions")
    for target_region in target_regions:
        source_region = source_by_name[str(target_region["name"])]
        if source_region.get("kind") != target_region.get("kind"):
            raise ValueError("matching rendering regions must have the same kind")
        if target_region.get("kind") == "semantic":
            source_length = int(source_region["char_end"]) - int(source_region["char_start"])
            target_length = int(target_region["char_end"]) - int(target_region["char_start"])
            if source_length != target_length:
                raise ValueError("semantic region character lengths differ")

    weights = torch.zeros((target_count, source_count), dtype=torch.float32, device=device)
    target_mass = torch.zeros(target_count, dtype=torch.float32, device=device)
    for target_region_index, target_region in enumerate(target_regions):
        source_region = source_by_name[str(target_region["name"])]
        for target_piece in target_region.get("token_pieces", []):
            target_token = int(target_piece["token"])
            if not 0 <= target_token < target_count:
                raise ValueError("target token piece index is out of range")
            target_interval = _coordinates(target_region, target_piece)
            piece_mass = target_interval[1] - target_interval[0]
            overlaps: list[tuple[int, float]] = []
            for source_piece in source_region.get("token_pieces", []):
                source_token = int(source_piece["token"])
                if not 0 <= source_token < source_count:
                    raise ValueError("source token piece index is out of range")
                source_interval = _coordinates(source_region, source_piece)
                overlap = max(
                    0.0,
                    min(target_interval[1], source_interval[1])
                    - max(target_interval[0], source_interval[0]),
                )
                if overlap:
                    overlaps.append((source_token, overlap))
            if overlaps:
                total = sum(overlap for _, overlap in overlaps)
                for source_token, overlap in overlaps:
                    weights[target_token, source_token] += piece_mass * overlap / total
            else:
                nearest = _nearest_piece(source_region, target_interval)
                if nearest is None:
                    nearest = _nearest_global_token(source_regions, target_region_index)
                if nearest is None:
                    raise ValueError("source geometry has no alignable tokens")
                weights[target_token, nearest] += piece_mass
            target_mass[target_token] += piece_mass

        source_points = list(source_region.get("added_points", []))
        for target_point in target_region.get("added_points", []):
            target_token = int(target_point["token"])
            if not 0 <= target_token < target_count:
                raise ValueError("target added-token index is out of range")
            if source_points:
                anchor = float(target_point["anchor"])
                position = float(target_point["group_position"])
                nearest_point = min(
                    source_points,
                    key=lambda point: (
                        abs(float(point["anchor"]) - anchor),
                        abs(float(point["group_position"]) - position),
                    ),
                )
                source_token = int(nearest_point["token"])
            else:
                anchor = float(target_point["anchor"])
                source_token = _nearest_piece(source_region, (anchor, anchor + 1e-12))
                if source_token is None:
                    source_token = _nearest_global_token(source_regions, target_region_index)
            if source_token is None or not 0 <= source_token < source_count:
                raise ValueError("target added token has no named source anchor")
            weights[target_token, source_token] += 1.0
            target_mass[target_token] += 1.0

    missing = torch.nonzero(target_mass <= 0).flatten().tolist()
    if missing:
        raise ValueError(f"target tokens lack semantic geometry: {missing}")
    weights /= weights.sum(dim=1, keepdim=True)
    if not bool(torch.isfinite(weights).all()) or not bool((weights.sum(1) > 0).all()):
        raise ValueError("alignment matrix is not finite and row-normalized")
    return weights


def _unit_interval(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"alignment {name} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"alignment {name} must be finite")
    return min(1.0, max(0.0, result))


def _token_occurrences(
    regions: Sequence[Mapping[str, Any]], token_count: int
) -> dict[int, list[_TokenOccurrence]]:
    occurrences: dict[int, list[_TokenOccurrence]] = defaultdict(list)
    for region_index, region in enumerate(regions):
        name = str(region["name"])
        length = int(region["char_end"]) - int(region["char_start"])
        for piece in region.get("token_pieces", []):
            token = int(piece["token"])
            if not 0 <= token < token_count:
                raise ValueError("alignment token piece index is out of range")
            start, end = _coordinates(region, piece)
            if region.get("kind") == "semantic":
                if length <= 0:
                    raise ValueError("semantic alignment region must be non-empty")
                start, end = start / length, end / length
            occurrences[token].append(
                _TokenOccurrence(
                    name,
                    region_index,
                    _unit_interval(start, "piece start"),
                    _unit_interval(end, "piece end"),
                    None,
                )
            )
        for point in region.get("added_points", []):
            token = int(point["token"])
            if not 0 <= token < token_count:
                raise ValueError("alignment added-token index is out of range")
            anchor = _unit_interval(point["anchor"], "added-token anchor")
            occurrences[token].append(
                _TokenOccurrence(
                    name,
                    region_index,
                    anchor,
                    anchor,
                    _unit_interval(point["group_position"], "added-token group position"),
                )
            )
    return occurrences


def _edge_occurrences(
    target: Sequence[_TokenOccurrence], source: Sequence[_TokenOccurrence]
) -> tuple[_TokenOccurrence, _TokenOccurrence]:
    candidates = [(left, right) for left in target for right in source]
    if not candidates:
        raise ValueError("alignment edge has no geometry occurrences")

    def rank(pair: tuple[_TokenOccurrence, _TokenOccurrence]) -> tuple[float, ...]:
        left, right = pair
        same_region = left.region == right.region
        overlap = (
            max(0.0, min(left.end, right.end) - max(left.start, right.start))
            if same_region
            else 0.0
        )
        return (
            0.0 if same_region else 1.0,
            -overlap,
            abs(left.region_index - right.region_index),
            abs(left.center - right.center),
            left.region_index,
            right.region_index,
        )

    return min(candidates, key=rank)


def _rank_positions(primary: Tensor, secondary: Tensor) -> dict[tuple[int, int], float]:
    grouped: dict[int, list[int]] = defaultdict(list)
    for group, member in zip(primary.tolist(), secondary.tolist(), strict=True):
        grouped[int(group)].append(int(member))
    positions: dict[tuple[int, int], float] = {}
    for group, members in grouped.items():
        ordered = sorted(set(members))
        for rank, member in enumerate(ordered):
            positions[(group, member)] = (rank + 0.5) / len(ordered)
    return positions


def alignment_plan(
    source_geometry: Mapping[str, Any],
    target_geometry: Mapping[str, Any],
    device: torch.device | str = "cpu",
) -> AlignmentPlan:
    """Return the reference alignment as sparse edges with eight position features.

    Each token piece center and width is normalized within its named semantic or
    wrapper region.  Feature columns are: target center/width, source
    center/width, target-center position inside the source span, target/source
    width ratio, target collision/group position, and source group position.
    All values are clipped to ``[0, 1]``.  Width ratios saturate at four before
    division by four; coincident zero-width anchors represent a ratio of one.
    For ordinary tokens, the last two columns encode sorted positions among
    targets sharing a source and sources contributing to a target.  Explicit
    added-token ``group_position`` values take precedence.

    The initial backend intentionally derives sparse edges from the existing
    dense reference matrix.  It allocates no edge-by-target-by-source feature
    tensor, and :meth:`AlignmentPlan.to_dense` reconstructs that reference.
    """

    # Build small geometry operations on the CPU, then transfer the compact
    # sparse plan once instead of submitting a GPU kernel per token overlap.
    dense = alignment_matrix(source_geometry, target_geometry, device="cpu")
    target_count, target_regions = _validate_geometry(target_geometry, "target_geometry")
    source_count, source_regions = _validate_geometry(source_geometry, "source_geometry")
    indices = torch.nonzero(dense > 0, as_tuple=False)
    target_index = indices[:, 0].to(dtype=torch.long)
    source_index = indices[:, 1].to(dtype=torch.long)
    weights = dense[target_index, source_index].to(dtype=torch.float32)
    target_occurrences = _token_occurrences(target_regions, target_count)
    source_occurrences = _token_occurrences(source_regions, source_count)
    target_collision = _rank_positions(source_index, target_index)
    source_group = _rank_positions(target_index, source_index)

    rows: list[list[float]] = []
    for target_token, source_token in zip(
        target_index.tolist(), source_index.tolist(), strict=True
    ):
        try:
            target_options = target_occurrences[target_token]
            source_options = source_occurrences[source_token]
        except KeyError as exc:
            raise ValueError("alignment edge token lacks geometry occurrences") from exc
        target_occurrence, source_occurrence = _edge_occurrences(
            target_options, source_options
        )
        source_width = source_occurrence.width
        target_width = target_occurrence.width
        if source_width > 0:
            target_in_source = _unit_interval(
                (target_occurrence.center - source_occurrence.start) / source_width,
                "target center in source span",
            )
            width_ratio = min(target_width / source_width, 4.0) / 4.0
        else:
            target_in_source = 0.5
            width_ratio = 0.25 if target_width == 0 else 1.0
        target_position = (
            target_occurrence.group_position
            if target_occurrence.group_position is not None
            else target_collision[(source_token, target_token)]
        )
        source_position = (
            source_occurrence.group_position
            if source_occurrence.group_position is not None
            else source_group[(target_token, source_token)]
        )
        rows.append(
            [
                target_occurrence.center,
                target_width,
                source_occurrence.center,
                source_width,
                target_in_source,
                width_ratio,
                target_position,
                source_position,
            ]
        )
    edge_geometry = torch.tensor(rows, dtype=torch.float32, device=dense.device)
    if edge_geometry.shape != (len(rows), POSITION_FEATURE_WIDTH):
        raise AssertionError("position feature width differs from its schema")
    if not bool(torch.isfinite(edge_geometry).all()):
        raise ValueError("alignment edge geometry must be finite")
    return AlignmentPlan(
        target_index,
        source_index,
        weights,
        edge_geometry,
        target_count,
        source_count,
    ).to(device)


__all__ = [
    "AlignmentPlan",
    "POSITION_FEATURE_SCHEMA",
    "POSITION_FEATURE_WIDTH",
    "alignment_matrix",
    "alignment_plan",
    "render_case",
    "render_natural",
]
