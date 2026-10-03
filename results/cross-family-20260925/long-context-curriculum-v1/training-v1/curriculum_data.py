"""CPU-only data helpers for sharded long-context curriculum training."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

import torch


CAPTURE_SCHEMA = "cross-family-sharded-captures/v1"
CAPTURE_KEYS = {"source", "target", "source_tokens", "target_tokens"}
ENTRY_KEYS = {
    "index", "case_id", "path", "sha256", "bytes", "source", "target",
    "source_tokens", "target_tokens",
}
TENSOR_KEYS = {"shape", "dtype"}
QUESTION_RE = re.compile(r"What color is the (\w+) box\?")


@dataclass(frozen=True)
class CaptureGeometry:
    source_layers: int
    source_width: int
    target_layers: int
    target_width: int
    source_dtype: str = "torch.bfloat16"
    target_dtype: str = "torch.bfloat16"

    def __post_init__(self) -> None:
        dimensions = (
            self.source_layers, self.source_width, self.target_layers, self.target_width
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
               for value in dimensions):
            raise ValueError("capture geometry dimensions must be positive integers")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _relative_shard(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("capture shard path must be a non-empty string")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("capture shard path must remain inside the manifest directory")
    path = root / relative
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise ValueError("capture shard path resolves outside the manifest directory")
    return resolved


def _load_capture(path: Path) -> dict[str, Any]:
    value = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(value, dict) or set(value) != CAPTURE_KEYS:
        raise ValueError(f"{path.name} must contain exactly {sorted(CAPTURE_KEYS)}")
    return value


def _verify_shard_bytes(path: Path, entry: Mapping[str, Any], label: str) -> None:
    declared_bytes = _positive_int(entry["bytes"], f"{label} bytes")
    declared_sha = entry["sha256"]
    if not isinstance(declared_sha, str) or len(declared_sha) != 64:
        raise ValueError(f"{label} has an invalid SHA-256")
    if path.stat().st_size != declared_bytes or _sha256(path) != declared_sha:
        raise ValueError(f"{label} bytes or SHA-256 differ from manifest")


def _validate_tensor(
    tensor: Any, declared: Any, expected_shape: tuple[int, int, int],
    expected_dtype: str, label: str,
) -> None:
    if not isinstance(declared, dict) or set(declared) != TENSOR_KEYS:
        raise ValueError(f"{label} metadata must contain exactly shape and dtype")
    if declared["shape"] != list(expected_shape):
        raise ValueError(f"{label} declared shape differs from frozen geometry")
    if declared["dtype"] != expected_dtype:
        raise ValueError(f"{label} declared dtype differs from frozen geometry")
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{label} must be a tensor")
    if tuple(tensor.shape) != expected_shape or str(tensor.dtype) != expected_dtype:
        raise ValueError(f"{label} tensor differs from declared frozen geometry")
    if tensor.device.type != "cpu":
        raise ValueError(f"{label} tensor must be stored on CPU")


def _validate_capture(
    capture: dict[str, Any], entry: Mapping[str, Any], geometry: CaptureGeometry,
    *, label: str,
) -> None:
    source_tokens = _positive_int(capture["source_tokens"], f"{label} source_tokens")
    target_tokens = _positive_int(capture["target_tokens"], f"{label} target_tokens")
    if source_tokens != entry["source_tokens"] or target_tokens != entry["target_tokens"]:
        raise ValueError(f"{label} stored token counts differ from manifest")
    _validate_tensor(
        capture["source"], entry["source"],
        (geometry.source_layers, target_tokens, geometry.source_width),
        geometry.source_dtype, f"{label} source",
    )
    _validate_tensor(
        capture["target"], entry["target"],
        (geometry.target_layers, target_tokens, geometry.target_width),
        geometry.target_dtype, f"{label} target",
    )


def capture_manifest_entry(
    shard_path: Path, *, root: Path, index: int, case_id: str,
    capture: Mapping[str, Any], geometry: CaptureGeometry,
) -> dict[str, Any]:
    """Build verified metadata for one already-written capture shard."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("capture index must be a non-negative integer")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("capture case_id must be a non-empty string")
    try:
        relative = shard_path.relative_to(root)
    except ValueError as error:
        raise ValueError("capture shard must be inside the manifest directory") from error
    if not shard_path.is_file():
        raise FileNotFoundError(shard_path)
    value = dict(capture)
    if set(value) != CAPTURE_KEYS:
        raise ValueError(f"capture must contain exactly {sorted(CAPTURE_KEYS)}")
    if not isinstance(value["source"], torch.Tensor) or not isinstance(
        value["target"], torch.Tensor
    ):
        raise ValueError("capture source and target must be tensors")
    source_tokens = _positive_int(value["source_tokens"], "source_tokens")
    target_tokens = _positive_int(value["target_tokens"], "target_tokens")
    entry = {
        "index": index,
        "case_id": case_id,
        "path": str(relative),
        "sha256": _sha256(shard_path),
        "bytes": shard_path.stat().st_size,
        "source": {"shape": list(value["source"].shape), "dtype": str(value["source"].dtype)},
        "target": {"shape": list(value["target"].shape), "dtype": str(value["target"].dtype)},
        "source_tokens": source_tokens,
        "target_tokens": target_tokens,
    }
    _validate_capture(value, entry, geometry, label=case_id)
    return entry


def verify_capture_manifest(
    manifest_path: Path, *, expected_case_ids: Sequence[str],
    geometry: CaptureGeometry,
) -> tuple[dict[str, Any], ...]:
    """Fail closed unless every ordered shard exactly matches its manifest entry."""
    manifest = json.loads(manifest_path.read_bytes())
    if not isinstance(manifest, dict) or set(manifest) != {"schema", "identity", "captures"}:
        raise ValueError("capture manifest must contain exactly schema, identity and captures")
    if manifest["schema"] != CAPTURE_SCHEMA or not isinstance(manifest["identity"], dict):
        raise ValueError("capture manifest schema or identity is invalid")
    entries = manifest["captures"]
    if not isinstance(entries, list) or len(entries) != len(expected_case_ids):
        raise ValueError("capture manifest count differs from expected cases")
    seen_paths: set[str] = set()
    root = manifest_path.parent
    verified: list[dict[str, Any]] = []
    for index, (entry, expected_case_id) in enumerate(
        zip(entries, expected_case_ids, strict=True)
    ):
        if not isinstance(entry, dict) or set(entry) != ENTRY_KEYS:
            raise ValueError(f"capture entry {index} has unexpected fields")
        if entry["index"] != index or entry["case_id"] != expected_case_id:
            raise ValueError(f"capture entry {index} differs from expected order")
        if entry["path"] in seen_paths:
            raise ValueError("capture manifest contains a duplicate shard path")
        seen_paths.add(entry["path"])
        path = _relative_shard(root, entry["path"])
        _verify_shard_bytes(path, entry, f"capture shard {index}")
        _positive_int(entry["source_tokens"], f"capture {index} source_tokens")
        _positive_int(entry["target_tokens"], f"capture {index} target_tokens")
        capture = _load_capture(path)
        _validate_capture(capture, entry, geometry, label=expected_case_id)
        verified.append(dict(entry))
    return tuple(verified)


class DiskCaptureSequence(Sequence[dict[str, Any]]):
    """Index capture shards without retaining any loaded capture in the sequence."""

    def __init__(
        self, manifest_path: Path, *, expected_case_ids: Sequence[str],
        geometry: CaptureGeometry,
    ) -> None:
        self._root = manifest_path.parent
        self._geometry = geometry
        self._entries = verify_capture_manifest(
            manifest_path, expected_case_ids=expected_case_ids, geometry=geometry
        )

    def __len__(self) -> int:
        return len(self._entries)

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[dict[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> dict[str, Any] | Sequence[dict[str, Any]]:
        if isinstance(index, slice):
            raise TypeError("capture slices are disabled to avoid materializing multiple shards")
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("capture index must be an integer")
        normalized = index + len(self) if index < 0 else index
        if normalized < 0 or normalized >= len(self):
            raise IndexError("capture index out of range")
        entry = self._entries[normalized]
        path = _relative_shard(self._root, entry["path"])
        _verify_shard_bytes(path, entry, f"capture shard {normalized}")
        capture = _load_capture(path)
        _validate_capture(capture, entry, self._geometry, label=entry["case_id"])
        return capture


def _fact_map(case: Mapping[str, Any], field: str) -> tuple[list[str], dict[str, str]]:
    raw = case.get(field)
    if not isinstance(raw, list) or len(raw) != 8:
        raise ValueError(f"evaluation case requires exactly eight {field}")
    names: list[str] = []
    facts: dict[str, str] = {}
    for item in raw:
        if not isinstance(item, dict) or set(item) != {"name", "color"}:
            raise ValueError(f"each {field} entry must contain exactly name and color")
        name, color = item["name"], item["color"]
        if not isinstance(name, str) or not isinstance(color, str) or not name or not color:
            raise ValueError(f"each {field} name and color must be non-empty strings")
        if name in facts:
            raise ValueError(f"{field} contains a duplicate name")
        names.append(name)
        facts[name] = color
    return names, facts


def _replace_question(text: Any, name: str, label: str) -> str:
    if not isinstance(text, str):
        raise ValueError(f"evaluation case requires string {label}")
    replaced, count = QUESTION_RE.subn(f"What color is the {name} box?", text)
    if count != 1:
        raise ValueError(f"{label} must contain exactly one box question")
    return replaced


def _swap_queried_fact(
    prefix: Any, facts: Sequence[tuple[str, str]], query_index: int,
) -> tuple[str, list[tuple[str, str]], int]:
    if not isinstance(prefix, str):
        raise ValueError("evaluation case requires string prefix")
    query_name, query_color = facts[query_index]
    other_index = next(
        (index for index, (_, color) in enumerate(facts) if color != query_color), None
    )
    if other_index is None:
        raise ValueError("counterfactual requires another existing color")
    other_name, other_color = facts[other_index]
    query_line = f"The {query_name} box is {query_color}."
    other_line = f"The {other_name} box is {other_color}."
    if prefix.count(query_line) != 1 or prefix.count(other_line) != 1:
        raise ValueError("counterfactual fact lines must each occur exactly once")
    replacements = {
        query_line: f"The {query_name} box is {other_color}.",
        other_line: f"The {other_name} box is {query_color}.",
    }
    pattern = re.compile("|".join(re.escape(line) for line in replacements))
    wrong_prefix, count = pattern.subn(lambda match: replacements[match.group(0)], prefix)
    if count != 2:
        raise AssertionError("counterfactual did not replace exactly two fact lines")
    wrong_facts = list(facts)
    wrong_facts[query_index] = (query_name, other_color)
    wrong_facts[other_index] = (other_name, query_color)
    return wrong_prefix, wrong_facts, other_index


def _encode(tokenizer: Any, text: str) -> list[int]:
    if not callable(getattr(tokenizer, "encode", None)):
        raise ValueError("tokenizer requires an encode method")
    return list(tokenizer.encode(text, add_special_tokens=False))


def expand_dev_questions(
    cases: Sequence[Mapping[str, Any]],
    enumerate_questions: Callable[[Mapping[str, Any]], list[dict[str, Any]]],
    *, source_tokenizer: Any, target_tokenizer: Any,
) -> list[dict[str, Any]]:
    """Expand each document to all eight questions with correct counterfactual labels."""
    expanded: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError("evaluation case requires a non-empty id")
        names, fact_map = _fact_map(case, "facts")
        facts = [(name, fact_map[name]) for name in names]
        questions = enumerate_questions(case)
        if not isinstance(questions, list) or len(questions) != 8:
            raise ValueError("frozen enumerator must return exactly eight questions")
        queried: set[str] = set()
        by_name: dict[str, dict[str, Any]] = {}
        for question in questions:
            suffix = question.get("suffix")
            matches = QUESTION_RE.findall(suffix) if isinstance(suffix, str) else []
            if len(matches) != 1 or matches[0] not in fact_map:
                raise ValueError("frozen enumerator returned an unknown or malformed question")
            name = matches[0]
            if name in queried or question.get("answer") != fact_map[name]:
                raise ValueError("frozen enumerator returned duplicate or incorrect questions")
            queried.add(name)
            by_name[name] = question
        if queried != set(names):
            raise ValueError("frozen enumerator did not cover every factual record")
        for query_index, name in enumerate(names):
            evaluation_id = f"{case_id}-q{query_index}"
            if evaluation_id in seen_ids:
                raise ValueError("expanded evaluation IDs are not unique")
            seen_ids.add(evaluation_id)
            question = by_name[name]
            suffix = _replace_question(case.get("suffix"), name, "suffix")
            empty = _replace_question(case.get("empty"), name, "empty")
            wrong_prefix, wrong_facts, other_index = _swap_queried_fact(
                case.get("prefix"), facts, query_index
            )
            answer = fact_map[name]
            wrong_answer = wrong_facts[query_index][1]
            if wrong_answer == answer:
                raise AssertionError("counterfactual did not change the queried answer")
            for label, tokenizer in (
                ("source", source_tokenizer), ("target", target_tokenizer)
            ):
                if len(_encode(tokenizer, case["prefix"])) != len(
                    _encode(tokenizer, wrong_prefix)
                ):
                    raise ValueError(f"counterfactual changed {label} prefix length")
            target_prefix = _encode(target_tokenizer, case["prefix"])
            target_wrong = _encode(target_tokenizer, wrong_prefix)
            target_suffix = _encode(target_tokenizer, suffix)
            if target_prefix + target_suffix != _encode(
                target_tokenizer, case["prefix"] + suffix
            ):
                raise ValueError("target tokenization crosses original prefix/suffix boundary")
            if target_wrong + target_suffix != _encode(
                target_tokenizer, wrong_prefix + suffix
            ):
                raise ValueError("target tokenization crosses counterfactual prefix/suffix boundary")
            expanded.append({
                **question,
                "id": evaluation_id,
                "evaluation_base_id": case_id,
                "evaluation_query_index": query_index,
                "suffix": suffix,
                "empty": empty,
                "answer": answer,
                "target_suffix_tokens": len(target_suffix),
                "wrong_prefix": wrong_prefix,
                "wrong_answer": wrong_answer,
                "wrong_facts": [
                    {"name": fact_name, "color": color}
                    for fact_name, color in wrong_facts
                ],
                "query_record_index": query_index,
                "counterfactual_swap_record_index": other_index,
            })
    return expanded


expand_evaluation_questions = expand_dev_questions


@contextmanager
def source_zero_before_mapper(experiment: Any) -> Iterator[None]:
    """Temporarily zero physical source features before the mapper sees them."""
    if not callable(getattr(experiment, "source_features", None)):
        raise ValueError("experiment requires a callable source_features")
    had_instance_attribute = "source_features" in vars(experiment)
    previous_instance_attribute = vars(experiment).get("source_features")
    original = experiment.source_features

    def zeroed(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, int, int]:
        features, source_tokens, target_tokens = original(*args, **kwargs)
        if not isinstance(features, torch.Tensor):
            raise ValueError("source_features must return a tensor first")
        return torch.zeros_like(features), source_tokens, target_tokens

    experiment.source_features = zeroed
    try:
        yield
    finally:
        if had_instance_attribute:
            experiment.source_features = previous_instance_attribute
        else:
            delattr(experiment, "source_features")


__all__ = [
    "CAPTURE_SCHEMA",
    "CaptureGeometry",
    "DiskCaptureSequence",
    "capture_manifest_entry",
    "expand_dev_questions",
    "expand_evaluation_questions",
    "source_zero_before_mapper",
    "verify_capture_manifest",
]
