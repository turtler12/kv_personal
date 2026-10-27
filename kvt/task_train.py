"""Training orchestration for task adapters.

This module deliberately emits commands for the existing task-data, trace-generation,
and ``kvt learn`` paths.  It does not import model or accelerator libraries and can be
used by lightweight SDK clients and tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

VARIANT_METHODS: dict[str, tuple[str, ...]] = {
    # Every product variant is a complete KVLingo task adapter. The variants
    # are one-knob training contrasts, not progressively larger method menus.
    "B0": ("kvlingo",),
    "B1": ("kvlingo",),
    "B2": ("kvlingo",),
    "B3": ("kvlingo",),
    "B4": ("kvlingo",),
}


@dataclass(frozen=True)
class CommandSpec:
    """One explicit, serialisable orchestration command."""

    id: str
    phase: str
    argv: tuple[str, ...]
    outputs: tuple[str, ...] = ()
    config: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)

    @property
    def shell(self) -> str:
        return shlex.join(self.argv)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["argv"] = list(self.argv)
        data["outputs"] = list(self.outputs)
        data["env"] = dict(self.env)
        data["shell"] = self.shell
        return data


@dataclass(frozen=True)
class CommandResult:
    id: str
    state: str
    returncode: int | None
    started_at: float | None = None
    finished_at: float | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


Runner = Callable[..., Any]
ConfigFactory = Callable[[str], Mapping[str, Any]]


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _default_configs(bench: str) -> Mapping[str, Any]:
    # Lazy by design. Importing kvt.task_train must not load tokenizer/model code.
    from .task_configs import task_configs, task_counts

    return task_configs(bench, task_counts(bench))


def _normalise_config(value: Any) -> dict[str, Any]:
    return value.to_dict() if hasattr(value, "to_dict") else dict(value)


def _returncode(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        return 0 if value else 1
    if isinstance(value, int):
        return value
    if isinstance(value, Mapping):
        return int(value.get("returncode", 0))
    return int(getattr(value, "returncode", 0))


def subprocess_runner(command: CommandSpec, *, cwd: Path, env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    """Default local runner. Callers may inject a scheduler or test callback instead."""

    merged = os.environ.copy()
    merged.update(env)
    merged.update(command.env)
    return subprocess.run(command.argv, cwd=cwd, env=merged, text=True, check=False)


class TaskTrainingPlan:
    """Materialised B0-B4 task-adapter training workflow.

    Every variant trains the same KVLingo mapper and changes exactly one knob:
    B0 is the baseline, B1 uses rank 32, B2 doubles trace length to 2048,
    B3 doubles training views to 2560, and B4 uses ``kv_nu=4``. Every fit
    consumes a fully materialised existing ``RunConfig``.
    """

    schema_version = 1

    def __init__(
        self,
        root: str | Path,
        bench: str,
        *,
        variant: str = "B4",
        prefill: str = "1.7B",
        decode: str = "8B",
        python: str = sys.executable,
        config_factory: ConfigFactory | None = None,
        trace_counts: Mapping[str, int] | None = None,
    ) -> None:
        variant = variant.upper()
        if variant not in VARIANT_METHODS:
            raise ValueError(f"unknown variant {variant!r}; choose one of {tuple(VARIANT_METHODS)}")
        self.root = Path(root)
        self.bench = bench
        self.variant = variant
        self.prefill = prefill
        self.decode = decode
        self.python = python
        self.config_factory = config_factory or _default_configs
        self.trace_counts = dict(trace_counts) if trace_counts is not None else None
        self.config_dir = self.root / "configs"
        self.log_path = self.root / "commands.jsonl"
        self.manifest_path = self.root / "package-manifest.json"

    def materialize_configs(self) -> dict[str, Path]:
        """Write canonical, explicit run-config JSON files needed by the variant."""

        methods = VARIANT_METHODS[self.variant]
        if not methods:
            return {}
        available = self.config_factory(self.bench)
        paths: dict[str, Path] = {}
        for method in methods:
            if method not in available:
                raise KeyError(f"config factory did not provide {method!r}")
            value = available[method]
            if method == "kvlingo" and hasattr(value, "learned"):
                learned = value.learned
                if learned is None:
                    raise ValueError("kvlingo task config has no learned stage")
                views = 1280 if self.variant != "B3" else 2560
                rank = 32 if self.variant == "B1" else learned.rank
                trace_tokens = 2048 if self.variant == "B2" else learned.trace_tokens
                learned = replace(learned, rank=rank, trace_tokens=trace_tokens, continuation=trace_tokens,
                                  steps=views // learned.eff_batch)
                value = replace(value, learned=learned, kv_nu=4 if self.variant == "B4" else value.kv_nu)
            path = self.config_dir / f"{self.bench}-{self.variant.lower()}-{method}.json"
            _json_dump(path, _normalise_config(value))
            paths[method] = path
        return paths

    def _trace_count(self, split: str) -> int:
        if self.trace_counts is not None:
            return int(self.trace_counts[split])
        from .taskdata import task_items

        try:
            return len(task_items(self.bench, split))
        except (FileNotFoundError, KeyError):
            if self.bench.startswith("user_"):
                # A newly initialized product project has no materialized rows yet.
                # Status still needs to be inspectable before ``prepare``.
                return 0
            raise

    def commands(self, *, materialize: bool = True) -> list[CommandSpec]:
        configs = self.materialize_configs() if materialize else {
            method: self.config_dir / f"{self.bench}-{self.variant.lower()}-{method}.json"
            for method in VARIANT_METHODS[self.variant]
        }
        commands = [CommandSpec(
            id=f"taskdata:{self.bench}", phase="corpus",
            argv=(self.python, "-m", "kvt.taskdata", "build", self.bench),
        )]
        # Existing taskdata stats emits the authoritative trace commands and validates the corpus.
        commands.append(CommandSpec(
            id=f"taskstats:{self.bench}", phase="corpus",
            argv=(self.python, "-m", "kvt.taskdata", "stats", self.bench),
        ))
        for split in ("train", "val"):
            trace_tokens = 2048 if self.variant == "B2" else 1024
            commands.append(CommandSpec(
                id=f"trace:{self.bench}:{split}", phase="traces",
                argv=(self.python, "-m", "kvt.reason", "--bench", f"{self.bench}_task_{split}",
                      "--prefill", self.prefill, "--decode", self.decode, "--arms", "B", "--examples",
                      str(self._trace_count(split)), "--seed", "0", "--max-new", str(trace_tokens + 64),
                      "--alloc-new", str(max(4096, trace_tokens + 64)),
                      "--batch", "auto"),
            ))
        for method, config_path in configs.items():
            commands.append(CommandSpec(
                id=f"fit:{self.bench}:{method}", phase="train",
                argv=(self.python, "-m", "kvt", "--device", "cuda:0", "learn", "--prefill", self.prefill,
                      "--decode", self.decode, "--run-config", str(config_path), "--fit-device", "cuda:0"),
                outputs=(f"mapper:{self.prefill}->{self.decode}:{method}",), config=str(config_path),
            ))
        return commands

    def _records(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        records = []
        for line_number, line in enumerate(self.log_path.read_text().splitlines(), 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid command log {self.log_path}:{line_number}: {error}") from error
        return records

    def _append(self, record: Mapping[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as stream:
            stream.write(json.dumps(dict(record), sort_keys=True) + "\n")

    def run(self, runner: Runner = subprocess_runner, *, dry_run: bool = False, resume: bool = True) -> list[CommandResult]:
        """Execute locally through ``runner`` or record a dry run.

        Successful command ids in ``commands.jsonl`` are skipped on resume. The log
        is append-only, so an interrupted or failed command can safely be retried.
        """

        done = {record["id"] for record in self._records() if record.get("state") == "succeeded"} if resume else set()
        results: list[CommandResult] = []
        for command in self.commands(materialize=True):
            if command.id in done:
                results.append(CommandResult(command.id, "skipped", 0, detail="already succeeded"))
                continue
            if dry_run:
                result = CommandResult(command.id, "dry-run", None, detail=command.shell)
                self._append({**result.to_dict(), "command": command.to_dict()})
                results.append(result)
                continue
            started = time.time()
            try:
                value = runner(command, cwd=self.root, env=command.env)
                code = _returncode(value)
                state = "succeeded" if code == 0 else "failed"
                detail = "" if code == 0 else f"return code {code}"
            except Exception as error:
                code, state, detail = None, "failed", f"{type(error).__name__}: {error}"
            result = CommandResult(command.id, state, code, started, time.time(), detail)
            self._append({**result.to_dict(), "command": command.to_dict()})
            results.append(result)
            if state == "failed":
                break
        self.write_manifest()
        return results

    def status(self) -> dict[str, Any]:
        commands = self.commands(materialize=False)
        latest = {record["id"]: record for record in self._records()}
        states = {command.id: latest.get(command.id, {}).get("state", "pending") for command in commands}
        complete = all(state == "succeeded" for state in states.values())
        return {"bench": self.bench, "variant": self.variant, "complete": complete, "states": states,
                "log": str(self.log_path), "manifest": str(self.manifest_path)}

    def write_manifest(self, extra_files: Iterable[str | Path] = ()) -> dict[str, Any]:
        files = set(Path(p) for p in extra_files)
        files.update(self.config_dir.glob("*.json"))
        if self.log_path.exists():
            files.add(self.log_path)
        entries = []
        for path in sorted(files, key=lambda p: str(p)):
            if not path.exists() or not path.is_file():
                continue
            data = path.read_bytes()
            try:
                rel = str(path.relative_to(self.root))
            except ValueError:
                rel = str(path)
            entries.append({"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        manifest = {"schema_version": self.schema_version, "bench": self.bench, "variant": self.variant,
                    "prefill": self.prefill, "decode": self.decode, "files": entries, "status": self.status()}
        _json_dump(self.manifest_path, manifest)
        return manifest


__all__ = ["CommandResult", "CommandSpec", "TaskTrainingPlan", "VARIANT_METHODS", "subprocess_runner"]
