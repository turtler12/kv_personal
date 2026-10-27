"""User-data and durable project primitives for the task-adapter SDK.

This module deliberately has no model or CLI dependencies.  It owns the stable
JSON representation used by the orchestration layers: validated task rows,
group-disjoint splits, immutable manifests, typed run configuration, and a
small resumable state machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "kvt.task-data.v1"
PROJECT_VERSION = "kvt.task-project.v1"
SPLIT_VERSION = "kvt.task-split.v1"
STATE_VERSION = "kvt.task-state.v1"
SPLITS = ("train", "val", "test")
STAGES = ("created", "prepared", "traces", "trained", "evaluated", "packaged")


class TaskDataError(ValueError):
    """Raised when task data or a persisted project record is invalid."""


def _plain_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise TaskDataError(f"{name} must be a JSON object with string keys")
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TaskDataError(f"{name} must contain only finite JSON values") from exc
    return json.loads(encoded)


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TaskDataError(f"{name} must be a non-empty string")
    if "\x00" in value:
        raise TaskDataError(f"{name} must not contain NUL")
    return value


def canonical_json(value: Any) -> bytes:
    """Return the canonical UTF-8 representation used for every digest."""
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode()


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


@dataclass(frozen=True)
class TaskRow:
    id: str
    group_id: str
    context: str
    query: str
    reference: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("id", "group_id", "context", "query"):
            object.__setattr__(self, name, _nonempty_string(getattr(self, name), name))
        if self.schema != SCHEMA_VERSION:
            raise TaskDataError(f"unsupported row schema {self.schema!r}; expected {SCHEMA_VERSION!r}")
        if self.reference is not None and not isinstance(self.reference, str):
            raise TaskDataError("reference must be a string or null")
        object.__setattr__(self, "metadata", _plain_object(self.metadata, "metadata"))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TaskRow":
        if not isinstance(value, Mapping):
            raise TaskDataError("row must be a JSON object")
        allowed = {"schema", "id", "group_id", "context", "query", "reference", "metadata"}
        unknown = set(value) - allowed
        if unknown:
            raise TaskDataError(f"unknown row fields: {', '.join(sorted(unknown))}")
        missing = {"id", "group_id", "context", "query"} - set(value)
        if missing:
            raise TaskDataError(f"missing required row fields: {', '.join(sorted(missing))}")
        return cls(schema=value.get("schema", SCHEMA_VERSION), id=value["id"], group_id=value["group_id"],
                   context=value["context"], query=value["query"], reference=value.get("reference"),
                   metadata=value.get("metadata", {}))

    def to_dict(self) -> dict[str, Any]:
        out = {"schema": self.schema, "id": self.id, "group_id": self.group_id, "context": self.context,
               "query": self.query}
        if self.reference is not None:
            out["reference"] = self.reference
        if self.metadata:
            out["metadata"] = self.metadata
        return out

    def digest(self) -> str:
        return digest_json(self.to_dict())


def load_jsonl(path: str | Path) -> list[TaskRow]:
    path = Path(path)
    rows: list[TaskRow] = []
    seen: set[str] = set()
    try:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    raise TaskDataError(f"{path}:{number}: blank lines are not allowed")
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise TaskDataError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
                try:
                    row = TaskRow.from_dict(value)
                except TaskDataError as exc:
                    raise TaskDataError(f"{path}:{number}: {exc}") from exc
                if row.id in seen:
                    raise TaskDataError(f"{path}:{number}: duplicate id {row.id!r}")
                seen.add(row.id)
                rows.append(row)
    except UnicodeDecodeError as exc:
        raise TaskDataError(f"{path}: input must be UTF-8") from exc
    if not rows:
        raise TaskDataError("dataset must contain at least one row")
    return rows


def write_json_atomic(path: str | Path, value: Any) -> None:
    """Durably replace *path* with canonical JSON, without exposing partial data."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical_json(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_jsonl_atomic(path: str | Path, rows: Iterable[TaskRow]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            for row in rows:
                stream.write(canonical_json(row.to_dict()))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_groups(groups: dict[str, list[TaskRow]], target_items: int, seed: int, label: str,
                   *, exact: bool) -> set[str]:
    if target_items == 0:
        return set()
    ordered = sorted(groups, key=lambda group: hashlib.sha256(f"{seed}:{label}:{group}".encode()).digest())
    rng = random.Random(f"{seed}:{label}")
    rng.shuffle(ordered)  # stable across input ordering and Python hash seeds
    counts = [len(groups[group]) for group in ordered]
    reachable: dict[int, tuple[str, ...]] = {0: ()}
    for group, count in zip(ordered, counts):
        for total, chosen in sorted(tuple(reachable.items()), reverse=True):
            candidate = total + count
            if candidate <= target_items and candidate not in reachable:
                reachable[candidate] = chosen + (group,)
    if exact and target_items not in reachable:
        raise TaskDataError(f"cannot reserve exactly {target_items} items using whole groups")
    total = target_items if target_items in reachable else max(reachable)
    if total == 0:
        raise TaskDataError(f"not enough held-out groups to reserve {target_items} items")
    return set(reachable[total])


@dataclass(frozen=True)
class SplitManifest:
    counts: dict[str, int]
    group_counts: dict[str, int]
    row_hashes: dict[str, dict[str, str]]
    split_hashes: dict[str, str]
    dataset_hash: str
    test_size: int
    seed: int
    schema: str = SPLIT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_rows(rows: Sequence[TaskRow], test_size: int = 100, seed: int = 0) -> tuple[dict[str, list[TaskRow]], SplitManifest]:
    """Make deterministic group-disjoint splits, reserving exactly ``test_size`` rows."""
    if isinstance(test_size, bool) or not isinstance(test_size, int) or test_size <= 0:
        raise TaskDataError("test_size must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TaskDataError("seed must be an integer")
    if len({row.id for row in rows}) != len(rows):
        raise TaskDataError("duplicate row ids")
    groups: dict[str, list[TaskRow]] = {}
    for row in rows:
        groups.setdefault(row.group_id, []).append(row)
    test_groups = _select_groups(groups, test_size, seed, "test", exact=True)
    remaining = {group: items for group, items in groups.items() if group not in test_groups}
    if not remaining:
        raise TaskDataError("dataset has no groups left for train and validation")
    remaining_items = sum(map(len, remaining.values()))
    val_target = min(100, max(4, round(remaining_items * 0.10)))
    val_groups = _select_groups(remaining, val_target, seed, "val", exact=False)
    train_groups = set(remaining) - val_groups
    if not train_groups:
        raise TaskDataError("dataset has no training group after held-out splits")
    membership = {group: "test" if group in test_groups else "val" if group in val_groups else "train"
                 for group in groups}
    splits = {name: [] for name in SPLITS}
    for row in rows:
        splits[membership[row.group_id]].append(row)
    for name in SPLITS:
        splits[name].sort(key=lambda row: row.id)
    row_hashes = {name: {row.id: row.digest() for row in items} for name, items in splits.items()}
    split_hashes = {name: digest_json([row.to_dict() for row in items]) for name, items in splits.items()}
    dataset_hash = digest_json({name: split_hashes[name] for name in SPLITS})
    manifest = SplitManifest(counts={name: len(splits[name]) for name in SPLITS},
                             group_counts={name: len({row.group_id for row in splits[name]}) for name in SPLITS},
                             row_hashes=row_hashes, split_hashes=split_hashes, dataset_hash=dataset_hash,
                             test_size=test_size, seed=seed)
    return splits, manifest


@dataclass(frozen=True)
class ModelPairConfig:
    source_model: str = "Qwen/Qwen3-1.7B"
    target_model: str = "Qwen/Qwen3-8B"
    source_revision: str | None = None
    target_revision: str | None = None

    def __post_init__(self) -> None:
        _nonempty_string(self.source_model, "source_model")
        _nonempty_string(self.target_model, "target_model")
        for name in ("source_revision", "target_revision"):
            value = getattr(self, name)
            if value is not None:
                _nonempty_string(value, name)


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 0
    ridge_nu: int = 2
    ridge_lambda: float = 0.01
    capture_stride: int = 1
    rank: int = 16
    trace_tokens: int = 1024
    max_item_views: int = 1280
    effective_batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 0.0
    warmup_fraction: float = 0.05
    gradient_clip: float = 1.0
    task_ce_weight: float = 0.0

    def __post_init__(self) -> None:
        for name in ("seed", "ridge_nu", "capture_stride", "rank", "trace_tokens", "max_item_views",
                     "effective_batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < (0 if name == "seed" else 1):
                raise TaskDataError(f"{name} must be {'non-negative' if name == 'seed' else 'positive'} integer")
        for name in ("ridge_lambda", "learning_rate", "gradient_clip"):
            if not isinstance(getattr(self, name), (int, float)) or getattr(self, name) <= 0:
                raise TaskDataError(f"{name} must be positive")
        if not 0 <= self.warmup_fraction < 1:
            raise TaskDataError("warmup_fraction must be in [0, 1)")
        if self.weight_decay < 0 or self.task_ce_weight < 0:
            raise TaskDataError("weight_decay and task_ce_weight must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingVariant:
    id: str
    change: str
    config: TrainingConfig

    def __post_init__(self) -> None:
        _nonempty_string(self.id, "variant id")
        _nonempty_string(self.change, "variant change")


def baseline_variants() -> tuple[TrainingVariant, ...]:
    base = TrainingConfig()
    return (
        TrainingVariant("B0", "baseline", base),
        TrainingVariant("B1", "rank=32", replace(base, rank=32)),
        TrainingVariant("B2", "trace_tokens=2048", replace(base, trace_tokens=2048)),
        TrainingVariant("B3", "max_item_views=2560", replace(base, max_item_views=2560)),
        TrainingVariant("B4", "ridge_nu=4", replace(base, ridge_nu=4)),
        TrainingVariant("B5", "task_ce_weight=1", replace(base, task_ce_weight=1.0)),
    )


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    models: ModelPairConfig = field(default_factory=ModelPairConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    schema: str = PROJECT_VERSION

    def __post_init__(self) -> None:
        _nonempty_string(self.name, "project name")
        if self.schema != PROJECT_VERSION:
            raise TaskDataError(f"unsupported project schema {self.schema!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ProjectConfig":
        try:
            return cls(name=value["name"], models=ModelPairConfig(**value.get("models", {})),
                       training=TrainingConfig(**value.get("training", {})), schema=value.get("schema", PROJECT_VERSION))
        except (KeyError, TypeError) as exc:
            raise TaskDataError(f"invalid project config: {exc}") from exc


@dataclass(frozen=True)
class ProjectState:
    stage: str = "created"
    completed: tuple[str, ...] = ()
    artifacts: dict[str, str] = field(default_factory=dict)
    schema: str = STATE_VERSION

    def __post_init__(self) -> None:
        if self.schema != STATE_VERSION or self.stage not in STAGES:
            raise TaskDataError("invalid project state schema or stage")
        expected = STAGES[:STAGES.index(self.stage)]
        if self.completed != expected:
            raise TaskDataError(f"completed stages must be {expected!r} before {self.stage!r}")
        object.__setattr__(self, "artifacts", {str(key): _nonempty_string(value, f"artifact {key}")
                                               for key, value in self.artifacts.items()})

    def advance(self, stage: str, artifacts: Mapping[str, str] | None = None) -> "ProjectState":
        if stage not in STAGES:
            raise TaskDataError(f"unknown stage {stage!r}")
        current, requested = STAGES.index(self.stage), STAGES.index(stage)
        if requested == current:
            merged = {**self.artifacts, **(artifacts or {})}
            return replace(self, artifacts=merged)
        if requested != current + 1:
            raise TaskDataError(f"cannot transition from {self.stage!r} to {stage!r}")
        return ProjectState(stage=stage, completed=STAGES[:requested],
                            artifacts={**self.artifacts, **(artifacts or {})})

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["completed"] = list(self.completed)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ProjectState":
        try:
            return cls(stage=value.get("stage", "created"), completed=tuple(value.get("completed", ())),
                       artifacts=value.get("artifacts", {}), schema=value.get("schema", STATE_VERSION))
        except TypeError as exc:
            raise TaskDataError(f"invalid project state: {exc}") from exc


class TaskProject:
    """Filesystem owner for configuration, prepared data, manifests, and state."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    @property
    def config_path(self) -> Path:
        return self.root / "project.json"

    @property
    def state_path(self) -> Path:
        return self.root / "state.json"

    @classmethod
    def create(cls, root: str | Path, config: ProjectConfig) -> "TaskProject":
        project = cls(root)
        project.root.mkdir(parents=True, exist_ok=True)
        if project.config_path.exists():
            existing = project.load_config()
            if existing != config:
                raise TaskDataError("project already exists with a different configuration")
        else:
            write_json_atomic(project.config_path, config.to_dict())
        if not project.state_path.exists():
            write_json_atomic(project.state_path, ProjectState().to_dict())
        return project

    def load_config(self) -> ProjectConfig:
        return ProjectConfig.from_dict(json.loads(self.config_path.read_text(encoding="utf-8")))

    def load_state(self) -> ProjectState:
        return ProjectState.from_dict(json.loads(self.state_path.read_text(encoding="utf-8")))

    def save_state(self, state: ProjectState) -> None:
        write_json_atomic(self.state_path, state.to_dict())

    def advance(self, stage: str, artifacts: Mapping[str, str] | None = None) -> ProjectState:
        state = self.load_state().advance(stage, artifacts)
        self.save_state(state)
        return state

    def prepare(self, source: str | Path, test_size: int = 100, seed: int = 0) -> SplitManifest:
        state = self.load_state()
        if state.stage != "created":
            manifest_path = self.root / "data" / "manifest.json"
            if not manifest_path.exists():
                raise TaskDataError("prepared state is missing its manifest")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["test_size"] != test_size or manifest["seed"] != seed:
                raise TaskDataError("project was already prepared with different split parameters")
            return SplitManifest(**manifest)
        splits, manifest = split_rows(load_jsonl(source), test_size=test_size, seed=seed)
        data_dir = self.root / "data"
        for name, items in splits.items():
            write_jsonl_atomic(data_dir / f"{name}.jsonl", items)
        write_json_atomic(data_dir / "manifest.json", manifest.to_dict())
        self.advance("prepared", {"dataset_hash": manifest.dataset_hash})
        return manifest
