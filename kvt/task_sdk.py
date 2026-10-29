"""Small public SDK for building and training task-adapter projects.

``task_project`` and ``task_eval`` are intentionally optional integration modules. They
are resolved only when their lifecycle stages run, allowing this SDK to land and be
used while those modules are developed in parallel.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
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
    variant: str = "B0"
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
    def create(cls, root: str | Path, *, name: str, bench: str | None = None, variant: str = "B0",
               prefill: str = "1.7B", decode: str = "8B", config_factory: Any = None,
               trace_counts: Mapping[str, int] | None = None) -> "TaskAdapterProject":
        bench = bench or "user_" + re.sub(r"[^a-z0-9_]+", "_", name.casefold()).strip("_")
        if not bench.startswith("user_") and config_factory is None:
            # Built-in benchmark names are allowed, but arbitrary product data
            # must use the explicit user namespace to avoid shadowing a corpus.
            from .taskdata import TASK_BENCHES
            if bench not in TASK_BENCHES:
                raise ValueError("custom task bench names must start with 'user_'")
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
                   variant: str = "B0", prefill: str = "1.7B", decode: str = "8B",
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

        from .task_project import TaskRow

        self.source_path.parent.mkdir(parents=True, exist_ok=True)
        rows: list[Mapping[str, Any]] = []
        if isinstance(source, (str, Path)):
            for number, line in enumerate(Path(source).read_text().splitlines(), 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"JSONL row {number} is not an object")
                rows.append(TaskRow.from_dict(value).to_dict())
        else:
            rows = [TaskRow.from_dict(row).to_dict() for row in source]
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

    @staticmethod
    def _count_tokens() -> Any:
        """The shared Qwen3 token counter; a 4-chars-per-token estimate when ML deps are absent (CPU tests)."""
        try:
            from .taskdata import _tokenizer_count

            return _tokenizer_count()
        except ModuleNotFoundError:
            return lambda text: max(1, len(text) // 4)

    def _materialize_taskdata(self, *, thinking: bool, max_new: int) -> Path:
        """Write the immutable split manifest consumed by existing kvt fit/generation paths."""
        from .task_project import load_jsonl, write_json_atomic
        from .taskdata import prefill_text, task_file

        count = self._count_tokens()
        docs: list[dict[str, Any]] = []
        rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        seen_docs: dict[str, tuple[str, str]] = {}
        for split in rows:
            for row in load_jsonl(self.root / "data" / f"{split}.jsonl"):
                prior = seen_docs.get(row.group_id)
                if prior is not None and prior[0] != row.context:
                    raise ValueError(f"group {row.group_id!r} has multiple contexts; group_id must identify one document")
                if prior is None:
                    seen_docs[row.group_id] = (row.context, split)
                    docs.append({"doc_id": row.group_id, "context": row.context, "split": split,
                                 "tokens": count(prefill_text(row.context))})
                rows[split].append({"id": row.id, "doc_id": row.group_id, "question": row.query,
                                    "answer": row.reference or "", **({"metadata": row.metadata} if row.metadata else {})})
        record = {"bench": self.spec.bench, "version": "v1", "seed": 0, "thinking": thinking,
                  "max_new": max_new, "eval_bench": f"{self.spec.bench}_eval", "docs": docs, **rows,
                  "dropped_eval_overlap_docs": [], "dropped_too_long_docs": []}
        path = task_file(self.spec.bench)
        write_json_atomic(path, record)
        return path

    def prepare(self, *, test_size: int = 100, seed: int = 0, thinking: bool = True,
                max_new: int = 4096) -> dict[str, Any]:
        """Validate, split, and materialise user data for the native KVT pipeline."""

        from .task_project import ProjectConfig, TaskProject

        if not self.source_path.exists():
            raise FileNotFoundError(f"ingest data before prepare: {self.source_path}")
        core = TaskProject.create(self.root, ProjectConfig(name=self.spec.name))
        manifest = core.prepare(self.source_path, test_size=test_size, seed=seed)
        taskdata = self._materialize_taskdata(thinking=thinking, max_new=max_new)
        self._write_state("prepared", dataset_hash=manifest.dataset_hash, taskdata=str(taskdata),
                          test_size=test_size, thinking=thinking, max_new=max_new)
        return {"manifest": manifest.to_dict(), "taskdata": str(taskdata)}

    def train(self, runner: Runner = subprocess_runner, *, dry_run: bool = False,
              resume: bool = True) -> list[Any]:
        results = self.training.run(runner, dry_run=dry_run, resume=resume)
        failed = any(result.state == "failed" for result in results)
        self._write_state("training-failed" if failed else ("planned" if dry_run else "trained"),
                          commands=len(results))
        return results

    def evaluate(self, **kwargs: Any) -> Any:
        """Run the native four-arm evaluator and write grouped-bootstrap reports.

        ``generic_cfg`` is an existing generic mapper id such as ``rc-...``.
        The task mapper is resolved from this project's materialized run config.
        """

        generic_cfg = kwargs.pop("generic_cfg", None)
        if generic_cfg is None:
            # Preserve the lightweight hook seam used by framework-independent tests.
            result = self._hook("kvt.task_eval", ("evaluate_project", "evaluate"), **kwargs)
            self._write_state("evaluated", composed=result is not None)
            return result
        n = int(kwargs.pop("n", 100))
        device = str(kwargs.pop("device", "cuda:0"))
        batch = kwargs.pop("batch", "auto")
        seed = int(kwargs.pop("seed", 0))
        max_new = kwargs.pop("max_new", None)
        n_resamples = int(kwargs.pop("n_resamples", 10_000))
        if kwargs:
            raise TypeError(f"unknown evaluate options: {sorted(kwargs)}")

        from . import reason
        from .task_eval import evaluate as evaluate_rows

        importlib.import_module("kvt.user_task_benches")
        task_cfg = self.mapper_config_id()
        arm_names = {
            "small_native": "A",
            "generic_map": f"A->B@{generic_cfg}",
            "task_map": f"A->B@{task_cfg}",
            "big_native": "B",
        }
        bench = self.eval_bench()
        reason.run(bench, self.spec.prefill, self.spec.decode, list(arm_names.values()), examples=n,
                   batch=batch, max_new=max_new, seed=seed, device=device, show=0)
        selected = self._selected_rows(bench, n)
        wanted = {str(row["id"]) for row in selected}
        cached = {name: self._cached_reason_rows(bench, arm, wanted) for name, arm in arm_names.items()}

        def predict(row: Mapping[str, Any], arm: str) -> str:
            record = cached[arm][str(row["id"])]
            if not record.get("finished"):
                raise RuntimeError(record.get("outcome", "generation did not finish"))
            return str(record.get("pred") or reason.final_part(str(record["text"])).strip())

        report = evaluate_rows(selected, predict, n=n, n_resamples=n_resamples, seed=seed,
                               metadata={"bench": bench, "task_cfg": task_cfg, "generic_cfg": generic_cfg})
        report_dir = self.root / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        report.write(report_dir / "evaluation.json", report_dir / "evaluation.md")
        self._write_state("evaluated", report=str(report_dir / "evaluation.json"), task_cfg=task_cfg,
                          generic_cfg=generic_cfg)
        return report

    def eval_bench(self) -> str:
        """The held-out ReasonBench name: SDK ``user_*`` data or a built-in task's eval bench."""
        if self.spec.bench.startswith("user_"):
            return f"{self.spec.bench}_eval"
        from .taskdata import EVAL_BENCH

        try:
            return EVAL_BENCH[self.spec.bench]
        except KeyError:
            raise ValueError(f"no held-out eval bench is registered for task {self.spec.bench!r}") from None

    def _selected_rows(self, bench: str, n: int) -> list[dict[str, Any]]:
        """Held-out scoring rows: the project's test split, or the eval bench's fixed first-n items."""
        test_path = self.root / "data" / "test.jsonl"
        if test_path.exists():
            from .task_project import load_jsonl

            return [row.to_dict() for row in load_jsonl(test_path)][:n]
        from . import reason

        rows = []
        for item in reason.REASON_BENCHES[bench].load()[:n]:
            meta = item.meta or {}
            group = next((str(meta[key]) for key in ("patient", "paper", "document", "doc", "doc_id", "puzzle")
                          if meta.get(key)), "")
            rows.append({"id": str(item.id),
                         "group_id": group or "doc:" + hashlib.sha256(str(item.context).encode()).hexdigest()[:12],
                         "reference": item.answer})
        return rows

    @staticmethod
    def _cached_reason_rows(bench: str, arm: str, wanted: set[str]) -> dict[str, dict[str, Any]]:
        """Find the newest complete cached result set for one exact reason arm."""
        from .reason import _reason_root

        candidates: list[tuple[float, dict[str, dict[str, Any]]]] = []
        for path in (_reason_root() / bench).rglob("*.jsonl"):
            rows: dict[str, dict[str, Any]] = {}
            for line in path.read_text().splitlines():
                value = json.loads(line)
                if value.get("arm") == arm and value.get("id") in wanted:
                    rows[str(value["id"])] = value
            if wanted.issubset(rows):
                candidates.append((path.stat().st_mtime, rows))
        if not candidates:
            raise FileNotFoundError(f"no complete cached results for {bench} arm {arm!r}")
        return max(candidates, key=lambda item: item[0])[1]

    def mapper_config_id(self) -> str:
        """Materialize and register this project's single task mapper config."""
        from .runconfig import RunConfig, register

        configs = self.training.materialize_configs()
        if len(configs) != 1:
            raise RuntimeError(f"expected one task mapper config, got {sorted(configs)}")
        config_path = next(iter(configs.values()))
        return register(RunConfig.from_dict(json.loads(config_path.read_text())))

    def mapper_artifact(self) -> Path:
        """Return the selected trained mapper, failing clearly if training is incomplete."""
        from . import store
        from .runconfig import RunConfig

        configs = self.training.materialize_configs()
        config_path = next(iter(configs.values()))
        rc = RunConfig.from_dict(json.loads(config_path.read_text()))
        spec = rc.calibration_spec()
        record = store.find(self.spec.prefill, self.spec.decode, lam=rc.ridge_lambda,
                            stride=spec.capture_stride, standardize=False,
                            calib_key=spec.key(), method=rc.method)
        if record is None:
            raise FileNotFoundError(f"no trained mapper for {self.mapper_config_id()}; run train first")
        return Path(record.path)

    @staticmethod
    def _single_generation(context: str, query: str, *, prefill: str, decode: str, cfg: str,
                           device: str, max_new: int, thinking: bool) -> str:
        from . import reason

        name = "task_adapter_generate_" + hashlib.sha256(
            json.dumps([context, query, prefill, decode, cfg, max_new, thinking]).encode()
        ).hexdigest()[:16]
        item_id = name + "_item"
        reason.REASON_BENCHES[name] = reason.ReasonBench(
            name=name,
            load=lambda: [reason.ReasonItem(item_id, context, query, "")],
            extract=lambda text: reason.final_part(text).strip(),
            check=lambda _pred, _item: False,
            max_new=max_new,
            thinking=thinking,
            note="task-adapter SDK single generation",
        )
        arm = f"A->B@{cfg}"
        reason.run(name, prefill, decode, [arm], examples=1, batch=1, max_new=max_new,
                   seed=0, device=device, show=0)
        row = TaskAdapterProject._cached_reason_rows(name, arm, {item_id})[item_id]
        if not row.get("finished"):
            raise RuntimeError(row.get("outcome", "generation did not finish"))
        return reason.final_part(str(row["text"])).strip()

    def generate(self, *, context: str, query: str, device: str = "cuda:0", max_new: int = 1024,
                 thinking: bool = True) -> str:
        """Generate one answer with the trained task mapper."""
        return self._single_generation(context, query, prefill=self.spec.prefill, decode=self.spec.decode,
                                       cfg=self.mapper_config_id(), device=device, max_new=max_new, thinking=thinking)

    @classmethod
    def generate_from_package(cls, package: str | Path, *, context: str, query: str,
                              device: str = "cuda:0", max_new: int = 1024,
                              thinking: bool = True) -> str:
        """Load a portable package and generate without the original project directory."""
        package = Path(package).resolve()
        manifest = json.loads((package / "manifest.json").read_text())
        spec = TaskAdapterSpec.from_dict(manifest["spec"])
        mapper_record = manifest.get("mapper")
        if not mapper_record:
            raise FileNotFoundError(f"package has no trained mapper: {package}")
        mapper = package / mapper_record["path"]
        return cls._single_generation(context, query, prefill=spec.prefill, decode=spec.decode,
                                      cfg=f"path:{mapper}", device=device, max_new=max_new, thinking=thinking)

    def package(self, destination: str | Path | None = None, **kwargs: Any) -> Path:
        """Create a portable package directory and manifest, with an optional project hook."""

        self._hook("kvt.task_project", ("package_project", "package"), **kwargs)
        destination = Path(destination) if destination is not None else self.root / "package"
        destination.mkdir(parents=True, exist_ok=True)
        if self.source_path.exists():
            shutil.copy2(self.source_path, destination / self.source_path.name)
        if self.state_path.exists():
            shutil.copy2(self.state_path, destination / self.state_path.name)
        for source_dir, name in ((self.root / "data", "data"),
                                 (self.training.config_dir, "configs"),
                                 (self.root / "reports", "reports")):
            if source_dir.exists():
                shutil.copytree(source_dir, destination / name, dirs_exist_ok=True)
        manifest = self.training.write_manifest([self.state_path, self.source_path])
        manifest["spec"] = asdict(self.spec)
        if self._state().get("stage") not in {"trained", "evaluated", "packaged"}:
            manifest["mapper"] = None
        else:
            try:
                artifact = self.mapper_artifact()
            except (FileNotFoundError, KeyError, TypeError, ValueError, ModuleNotFoundError):
                manifest["mapper"] = None
            else:
                target = destination / "mapper.safetensors"
                shutil.copy2(artifact, target)
                manifest["mapper"] = {"path": target.name,
                                      "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                                      "config_id": self.mapper_config_id()}
        package_files = []
        for path in sorted(destination.rglob("*")):
            if path.is_file() and path.name != "manifest.json":
                payload = path.read_bytes()
                package_files.append({"path": str(path.relative_to(destination)), "bytes": len(payload),
                                      "sha256": hashlib.sha256(payload).hexdigest()})
        manifest["package_files"] = package_files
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
