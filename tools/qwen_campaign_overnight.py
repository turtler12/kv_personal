#!/usr/bin/env python3
"""Run a frozen Qwen overnight manifest and write one JSON envelope per job."""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "qwen-overnight-run/v1"
MANIFEST_SCHEMA = "qwen-overnight-manifest/v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        tmp = Path(handle.name)
    tmp.replace(path)


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != MANIFEST_SCHEMA:
        raise ValueError(f"{path}: expected {MANIFEST_SCHEMA}")
    jobs = payload.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError(f"{path}: jobs must be a non-empty list")
    ids = [job.get("id") for job in jobs]
    if any(not isinstance(job_id, str) or not job_id for job_id in ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{path}: job ids must be unique non-empty strings")
    known = set(ids)
    for job in jobs:
        unknown = set(job.get("depends_on", [])) - known
        if unknown:
            raise ValueError(f"{job['id']}: unknown dependencies {sorted(unknown)}")
        if not isinstance(job.get("command"), list) or not job["command"]:
            raise ValueError(f"{job['id']}: command must be a non-empty argv list")
    return payload


def expand(value: str, variables: dict[str, str]) -> str:
    try:
        return value.format_map(variables)
    except KeyError as exc:
        raise ValueError(f"unknown manifest variable {exc.args[0]!r} in {value!r}") from exc


def expand_job(job: dict[str, Any], variables: dict[str, str], *, allow_missing_globs: bool = False) -> dict[str, Any]:
    command = [expand(str(part), variables) for part in job["command"]]
    excluded_suffixes = tuple(str(value) for value in job.get("append_exclude_suffixes", []))
    for pattern in job.get("append_globs", []):
        matches = sorted(
            match
            for match in glob.glob(expand(str(pattern), variables), recursive=True)
            if not excluded_suffixes or not match.endswith(excluded_suffixes)
        )
        if not matches and not (allow_missing_globs or job.get("allow_empty_globs", False)):
            raise ValueError(f"{job['id']}: no files matched {pattern!r}")
        command.extend(matches)
    return {
        **job,
        "command": command,
        "env": {key: expand(str(value), variables) for key, value in job.get("env", {}).items()},
        "artifact_globs": [expand(str(value), variables) for value in job.get("artifact_globs", [])],
    }


def parse_last_json(stdout: str) -> Any | None:
    for line in reversed(stdout.splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def artifact_records(patterns: list[str]) -> list[dict[str, Any]]:
    paths = sorted({Path(match).resolve() for pattern in patterns for match in glob.glob(pattern, recursive=True)})
    return [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in paths
        if path.is_file()
    ]


def selected_jobs(manifest: dict[str, Any], only: set[str]) -> list[dict[str, Any]]:
    jobs = manifest["jobs"]
    if not only:
        return jobs
    by_id = {job["id"]: job for job in jobs}
    unknown = only - set(by_id)
    if unknown:
        raise ValueError(f"unknown --only jobs: {sorted(unknown)}")
    wanted = set(only)
    pending = list(only)
    while pending:
        job_id = pending.pop()
        for dependency in by_id[job_id].get("depends_on", []):
            if dependency not in wanted:
                wanted.add(dependency)
                pending.append(dependency)
    return [job for job in jobs if job["id"] in wanted]


def run_manifest(args: argparse.Namespace) -> int:
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    repo = args.repo.resolve()
    mapper = args.mapper.expanduser().resolve()
    run_root = args.run_root.expanduser().resolve()
    if not mapper.is_file():
        raise ValueError(f"mapper does not exist: {mapper}")
    variables = {
        "python": str(args.python),
        "repo": str(repo),
        "mapper": str(mapper),
        "run_root": str(run_root),
        "reason_root": str(run_root / "reason"),
        "cache_root": str(run_root / "cache"),
    }
    jobs = selected_jobs(manifest, set(args.only))
    statuses: dict[str, str] = {}
    plan: list[dict[str, Any]] = []
    exit_code = 0

    for raw in jobs:
        job = expand_job(raw, variables, allow_missing_globs=args.dry_run)
        blocked = [dep for dep in job.get("depends_on", []) if statuses.get(dep) != "completed"]
        if blocked and not job.get("always_run", False):
            statuses[job["id"]] = "blocked"
            if not args.dry_run:
                atomic_json(run_root / "runs" / f"{job['id']}.json", {
                    "schema_version": SCHEMA,
                    "job": job["id"],
                    "status": "blocked",
                    "blocked_by": blocked,
                    "manifest": str(manifest_path),
                })
            continue
        plan.append({"id": job["id"], "command": job["command"], "env": job["env"]})
        if args.dry_run:
            statuses[job["id"]] = "completed"
            continue

        started = dt.datetime.now(dt.timezone.utc)
        env = os.environ.copy()
        env.update(job["env"])
        process = subprocess.run(job["command"], cwd=repo, env=env, text=True, capture_output=True, check=False)
        finished = dt.datetime.now(dt.timezone.utc)
        status = "completed" if process.returncode == 0 else "failed"
        record = {
            "schema_version": SCHEMA,
            "job": job["id"],
            "group": job.get("group"),
            "arm": job.get("arm"),
            "benchmark": job.get("benchmark"),
            "status": status,
            "exit_code": process.returncode,
            "command": job["command"],
            "env": job["env"],
            "manifest": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "mapper": {"path": str(mapper), "sha256": sha256_file(mapper)},
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "duration_seconds": (finished - started).total_seconds(),
            "stdout": process.stdout,
            "stderr": process.stderr,
            "payload": parse_last_json(process.stdout),
            "artifacts": artifact_records(job["artifact_globs"]),
        }
        atomic_json(run_root / "runs" / f"{job['id']}.json", record)
        statuses[job["id"]] = status
        if process.returncode != 0:
            exit_code = process.returncode or 1
            if not args.keep_going:
                break

    if args.dry_run:
        print(json.dumps({"schema_version": MANIFEST_SCHEMA, "manifest": str(manifest_path), "jobs": plan}, indent=2))
    return exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_manifest(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
