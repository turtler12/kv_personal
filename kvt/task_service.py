"""Customer-facing task-adapter service: API keys, usage metering, and job lifecycle.

The service wraps :class:`kvt.task_sdk.TaskAdapterProject` behind API-key
authentication and durable JSON usage records, so a product frontend (HTTP
server, CLI, or notebook) can expose train-your-own-adapter without touching
kvt internals.  Everything is filesystem-backed and framework-free: a service
root holds ``keys.json``, per-customer workspaces, and append-only usage logs.

Security model: API keys are random 256-bit URL-safe secrets.  Only salted
SHA-256 digests are stored; a lost key cannot be recovered, only reissued.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = ["ApiKeyError", "QuotaError", "TaskService", "ServiceKey"]

KEY_PREFIX = "kvt_sk_"
_SALT_BYTES = 16
_DIGEST = "sha256"


class ApiKeyError(Exception):
    """The presented API key is unknown, malformed, or revoked."""


class QuotaError(Exception):
    """The customer exceeded a configured quota."""


def _digest(key: str, salt: str) -> str:
    return hashlib.sha256((salt + key).encode()).hexdigest()


def _slug(name: str) -> str:
    out = re.sub(r"[^a-z0-9_]+", "_", name.casefold()).strip("_")
    if not out:
        raise ValueError(f"customer name {name!r} has no usable characters")
    return out


@dataclass(frozen=True)
class ServiceKey:
    """One customer's key record (the secret itself is never stored)."""

    key_id: str
    customer: str
    salt: str
    digest: str
    created_at: float
    revoked: bool = False
    max_projects: int = 8
    max_train_runs_per_day: int = 24

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TaskService:
    """Filesystem-backed multi-customer task-adapter service.

    ``root/keys.json`` holds key records, ``root/customers/<slug>/`` holds that
    customer's projects and ``usage.jsonl`` the append-only usage log.
    """

    schema_version = 1

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.keys_path = self.root / "keys.json"

    # ---------------------------------------------------------------- keys

    def _read_keys(self) -> dict[str, dict[str, Any]]:
        if not self.keys_path.exists():
            return {}
        return json.loads(self.keys_path.read_text())

    def _write_keys(self, keys: Mapping[str, Mapping[str, Any]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.keys_path.with_suffix(f".{os.getpid()}.part")
        tmp.write_text(json.dumps(dict(keys), indent=2, sort_keys=True) + "\n")
        os.replace(tmp, self.keys_path)

    def issue_key(self, customer: str, *, max_projects: int = 8,
                  max_train_runs_per_day: int = 24) -> tuple[str, ServiceKey]:
        """Create a customer API key. Returns (secret, record); the secret is shown once."""

        slug = _slug(customer)
        secret = KEY_PREFIX + secrets.token_urlsafe(32)
        salt = secrets.token_hex(_SALT_BYTES)
        key_id = f"key_{secrets.token_hex(8)}"
        record = ServiceKey(key_id=key_id, customer=slug, salt=salt, digest=_digest(secret, salt),
                            created_at=time.time(), max_projects=max_projects,
                            max_train_runs_per_day=max_train_runs_per_day)
        keys = self._read_keys()
        keys[key_id] = record.to_dict()
        self._write_keys(keys)
        (self.root / "customers" / slug).mkdir(parents=True, exist_ok=True)
        return secret, record

    def revoke_key(self, key_id: str) -> None:
        keys = self._read_keys()
        if key_id not in keys:
            raise ApiKeyError(f"unknown key id {key_id}")
        keys[key_id]["revoked"] = True
        self._write_keys(keys)

    def authenticate(self, api_key: str) -> ServiceKey:
        """Resolve an API key to its record, constant-time per candidate."""

        if not api_key.startswith(KEY_PREFIX):
            raise ApiKeyError("malformed API key")
        for record in self._read_keys().values():
            if secrets.compare_digest(_digest(api_key, record["salt"]), record["digest"]):
                if record.get("revoked"):
                    raise ApiKeyError("API key has been revoked")
                return ServiceKey(**record)
        raise ApiKeyError("unknown API key")

    # ---------------------------------------------------------------- usage

    def _usage_path(self, customer: str) -> Path:
        return self.root / "customers" / customer / "usage.jsonl"

    def _record_usage(self, key: ServiceKey, event: str, **fields: Any) -> None:
        path = self._usage_path(key.customer)
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {"at": time.time(), "key_id": key.key_id, "event": event, **fields}
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    def usage(self, api_key: str) -> list[dict[str, Any]]:
        key = self.authenticate(api_key)
        path = self._usage_path(key.customer)
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line]

    def _train_runs_today(self, key: ServiceKey) -> int:
        cutoff = time.time() - 86_400
        path = self._usage_path(key.customer)
        if not path.exists():
            return 0
        rows = (json.loads(line) for line in path.read_text().splitlines() if line)
        return sum(1 for r in rows if r["event"] == "train" and r["at"] >= cutoff)

    # ---------------------------------------------------------------- projects

    def _customer_projects(self, key: ServiceKey) -> Path:
        return self.root / "customers" / key.customer / "projects"

    def project_root(self, api_key: str, project: str) -> Path:
        key = self.authenticate(api_key)
        return self._customer_projects(key) / _slug(project)

    def _open(self, key: ServiceKey, project: str):
        from .task_sdk import TaskAdapterProject

        root = self._customer_projects(key) / _slug(project)
        if not (root / "project-state.json").exists():
            raise FileNotFoundError(f"no project {project!r} for customer {key.customer}")
        return TaskAdapterProject.open(root)

    def create_project(self, api_key: str, *, project: str, data: str | Path,
                       bench: str | None = None, variant: str = "B0",
                       prefill: str = "1.7B", decode: str = "8B") -> dict[str, Any]:
        """Create a project from customer JSONL. Counts against max_projects."""

        from .task_sdk import TaskAdapterProject

        key = self.authenticate(api_key)
        projects_dir = self._customer_projects(key)
        existing = [p for p in projects_dir.glob("*/project-state.json")] if projects_dir.exists() else []
        if len(existing) >= key.max_projects:
            raise QuotaError(f"customer {key.customer} already has {len(existing)} projects "
                             f"(max {key.max_projects})")
        slug = _slug(project)
        root = projects_dir / slug
        if (root / "project-state.json").exists():
            raise FileExistsError(f"project {project!r} already exists")
        instance = TaskAdapterProject.create(root, name=slug, bench=bench, variant=variant,
                                             prefill=prefill, decode=decode)
        instance.ingest_jsonl(data)
        self._record_usage(key, "create_project", project=slug, bench=instance.spec.bench,
                           variant=variant, prefill=prefill, decode=decode)
        return instance.status()

    def prepare(self, api_key: str, project: str, **kwargs: Any) -> dict[str, Any]:
        key = self.authenticate(api_key)
        result = self._open(key, project).prepare(**kwargs)
        self._record_usage(key, "prepare", project=_slug(project),
                           dataset_hash=result["manifest"].get("dataset_hash"))
        return result

    def train(self, api_key: str, project: str, **kwargs: Any) -> list[Any]:
        key = self.authenticate(api_key)
        if self._train_runs_today(key) >= key.max_train_runs_per_day:
            raise QuotaError(f"customer {key.customer} exhausted {key.max_train_runs_per_day} "
                             "training runs in 24h")
        results = self._open(key, project).train(**kwargs)
        self._record_usage(key, "train", project=_slug(project),
                           commands=len(results),
                           failed=sum(1 for r in results if getattr(r, "state", "") == "failed"))
        return results

    def evaluate(self, api_key: str, project: str, **kwargs: Any) -> Any:
        key = self.authenticate(api_key)
        report = self._open(key, project).evaluate(**kwargs)
        self._record_usage(key, "evaluate", project=_slug(project))
        return report

    def package(self, api_key: str, project: str, destination: str | Path | None = None) -> Path:
        key = self.authenticate(api_key)
        path = self._open(key, project).package(destination)
        self._record_usage(key, "package", project=_slug(project), destination=str(path))
        return path

    def generate(self, api_key: str, project: str, *, context: str, query: str, **kwargs: Any) -> str:
        key = self.authenticate(api_key)
        answer = self._open(key, project).generate(context=context, query=query, **kwargs)
        self._record_usage(key, "generate", project=_slug(project),
                           context_chars=len(context), answer_chars=len(answer))
        return answer

    def status(self, api_key: str, project: str) -> dict[str, Any]:
        key = self.authenticate(api_key)
        return self._open(key, project).status()

    def run(self, api_key: str, *, project: str, data: str | Path, test_size: int = 100,
            seed: int = 0, generic_cfg: str | None = None, evaluate: bool = True,
            destination: str | Path | None = None, resume: bool = True,
            on_stage: Any = None, **create_kwargs: Any) -> dict[str, Any]:
        """One-call autopilot: data in, trained + benchmarked + packaged mapper out.

        Chains create -> prepare -> train -> evaluate -> package, resuming from
        whatever stage an existing project already reached (idempotent: re-running
        after a failure continues instead of restarting). ``on_stage(name)`` is an
        optional progress callback. ``evaluate=False`` or ``generic_cfg=None`` skips
        the four-arm benchmark (the mapper is still validated by early stopping).
        """

        key = self.authenticate(api_key)
        slug = _slug(project)
        notify = on_stage if callable(on_stage) else (lambda stage: None)
        root = self._customer_projects(key) / slug
        out: dict[str, Any] = {"project": slug}

        if not (root / "project-state.json").exists():
            notify("create")
            self.create_project(api_key, project=project, data=data, **create_kwargs)
        stage = self._open(key, project)._state().get("stage", "created")

        if stage in ("created", "ingested"):
            notify("prepare")
            out["prepare"] = self.prepare(api_key, project, test_size=test_size, seed=seed)
            stage = "prepared"

        if stage in ("prepared", "planned", "training-failed"):
            notify("train")
            results = self.train(api_key, project, resume=resume)
            failed = [r.id for r in results if getattr(r, "state", "") == "failed"]
            out["train"] = {"commands": len(results), "failed": failed}
            if failed:
                raise RuntimeError(f"training failed at {failed}; re-run to resume")
            stage = "trained"

        if evaluate and generic_cfg is not None and stage in ("trained",):
            notify("evaluate")
            report = self.evaluate(api_key, project, generic_cfg=generic_cfg)
            out["evaluation"] = report.to_dict(include_predictions=False)
            stage = "evaluated"

        notify("package")
        out["package"] = str(self.package(api_key, project, destination))
        self._record_usage(key, "run", project=slug, final_stage=stage)
        return out
