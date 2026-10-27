"""Small public SDK for building and training task-adapter projects.

``task_project`` and ``task_eval`` are intentionally optional integration modules. They
are resolved only when their lifecycle stages run, allowing this SDK to land and be
used while those modules are developed in parallel.
"""

from __future__ import annotations

import importlib
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Mapping

from .task_train import Runner, TaskTrainingPlan, subprocess_runner


@dataclass(frozen=True)
class TaskAdapterSpec:
    name: str
    bench: str
    variant: str = "B4"
    prefill: str = "1.7B"
    decode: str = "8B"

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TaskAdapterSpec":
        return cls(**{key: value[key] for key in ("name", "bench", "variant", "prefill", "decode") if key in value})


class TaskAdapterProject:
    """Filesystem-backed lifecycle for a task adapter.

    Lifecycle methods are idempotent at the project level and leave JSON state that
    can be inspected without importing ML dependencies. Optional ``kvt.task_project``
    and ``kvt.task_eval`` modules may provide hooks named ``prepare_project`` /
    ``prepare``, ``evaluate_project`` / ``evaluate``, and ``package_project`` /
    ``package``. A hook receives this project as its first argument.
    """

    schema_version = 1

    def __init__(self, root: str | Path, spec: TaskAdapterSpec | Mapping[str, Any], *,
                 config_factory: Any = None, trace_counts: Mapping[str, int] | None = None) -> None:
        self.root = Path(root)
        self.spec = spec if isinstance(spec, TaskAdapterSpec) else TaskAdapterSpec.from_dict(spec)
        self.state_path = self.root / "project-state.json"
        self.source_path = self.root / "data" / "task.jsonl"
        self.training = TaskTrainingPlan(
            self.root / "training", self.spec.bench, variant=self.spec.variant,
            prefill=self.spec.prefill, decode=self.spec.decode, config_factory=config_factory,
            trace_counts=trace_counts,
        )

    @classmethod
    def create(cls, root: str | Path, *, name: str, bench: str, variant: str = "B4",
               prefill: str = "1.7B", decode: str = "8B", config_factory: Any = None,
               trace_counts: Mapping[str, int] | None = None) -> "TaskAdapterProject":
        project = cls(root, TaskAdapterSpec(name, bench, variant, prefill, decode), config_factory=config_factory,
                      trace_counts=trace_counts)
        project.root.mkdir(parents=True, exist_ok=True)
        project._write_state("created")
        return project

    @classmethod
    def open(cls, root: str | Path, *, config_factory: Any = None,
             trace_counts: Mapping[str, int] | None = None) -> "TaskAdapterProject":
        root = Path(root)
        state = json.loads((root / "project-state.json").read_text())
        return cls(root, TaskAdapterSpec.from_dict(state["spec"]), config_factory=config_factory,
                   trace_counts=trace_counts)

    @classmethod
    def from_jsonl(cls, root: str | Path, source: str | Path, *, name: str, bench: str,
                   variant: str = "B4", prefill: str = "1.7B", decode: str = "8B",
                   config_factory: Any = None, trace_counts: Mapping[str, int] | None = None) -> "TaskAdapterProject":
        project = cls.create(root, name=name, bench=bench, variant=variant, prefill=prefill,
                             decode=decode, config_factory=config_factory, trace_counts=trace_counts)
        project.ingest_jsonl(source)
        return project

    def _state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"schema_version": self.schema_version, "spec": asdict(self.spec), "stage": "created", "history": []}
        return json.loads(self.state_path.read_text())

    def _write_state(self, stage: str, **details: Any) -> dict[str, Any]:
        state = self._state()
        state.update({"schema_version": self.schema_version, "spec": asdict(self.spec), "stage": stage,
                      "updated_at": time.time()})
        state.setdefault("history", []).append({"stage": stage, "at": state["updated_at"], **details})
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
        temporary.replace(self.state_path)
        return state

    def ingest_jsonl(self, source: str | Path | Iterable[Mapping[str, Any]]) -> Path:
        """Validate and store task rows. Each row must be a JSON object."""

        self.source_path.parent.mkdir(parents=True, exist_ok=True)
        rows: list[Mapping[str, Any]] = []
        if isinstance(source, (str, Path)):
            for number, line in enumerate(Path(source).read_text().splitlines(), 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"JSONL row {number} is not an object")
                rows.append(value)
        else:
            rows = list(source)
            if any(not isinstance(row, Mapping) for row in rows):
                raise ValueError("every JSONL row must be a mapping")
        with self.source_path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(dict(row), sort_keys=True) + "\n")
        self._write_state("ingested", rows=len(rows), source=str(self.source_path))
        return self.source_path

    @staticmethod
    def _optional_module(name: str) -> ModuleType | None:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name == name:
                return None
            raise

    def _hook(self, module_name: str, names: tuple[str, ...], **kwargs: Any) -> Any:
        module = self._optional_module(module_name)
        if module is None:
            return None
        for name in names:
            hook = getattr(module, name, None)
            if callable(hook):
                return hook(self, **kwargs)
        return None

    def prepare(self, **kwargs: Any) -> dict[str, Any]:
        """Compose with ``kvt.task_project`` when available, otherwise prepare the local layout."""

        self.root.mkdir(parents=True, exist_ok=True)
        result = self._hook("kvt.task_project", ("prepare_project", "prepare"), **kwargs)
        return self._write_state("prepared", composed=result is not None)

    def train(self, runner: Runner = subprocess_runner, *, dry_run: bool = False,
              resume: bool = True) -> list[Any]:
        results = self.training.run(runner, dry_run=dry_run, resume=resume)
        failed = any(result.state == "failed" for result in results)
        self._write_state("training-failed" if failed else ("planned" if dry_run else "trained"),
                          commands=len(results))
        return results

    def evaluate(self, **kwargs: Any) -> Any:
        """Run an optional ``kvt.task_eval`` project hook without making it an SDK dependency."""

        result = self._hook("kvt.task_eval", ("evaluate_project", "evaluate"), **kwargs)
        self._write_state("evaluated", composed=result is not None)
        return result

    def package(self, destination: str | Path | None = None, **kwargs: Any) -> Path:
        """Create a portable package directory and manifest, with an optional project hook."""

        self._hook("kvt.task_project", ("package_project", "package"), **kwargs)
        destination = Path(destination) if destination is not None else self.root / "package"
        destination.mkdir(parents=True, exist_ok=True)
        if self.source_path.exists():
            shutil.copy2(self.source_path, destination / self.source_path.name)
        manifest = self.training.write_manifest([self.state_path, self.source_path])
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        self._write_state("packaged", destination=str(destination))
        return destination

    def status(self) -> dict[str, Any]:
        state = self._state()
        return {"name": self.spec.name, "bench": self.spec.bench, "variant": self.spec.variant,
                "stage": state.get("stage", "created"), "source": str(self.source_path),
                "source_exists": self.source_path.exists(), "training": self.training.status(),
                "state": str(self.state_path)}


__all__ = ["TaskAdapterProject", "TaskAdapterSpec"]
