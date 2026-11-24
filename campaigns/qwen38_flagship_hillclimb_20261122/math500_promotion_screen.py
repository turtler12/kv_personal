"""Fail-closed validator and local dry-run runner for the fixed MATH-500 promotion screen."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

EXPECTED_FORMAT = "qwen38-math500-promotion-screen-v1"
EXPECTED_COUNTS = {"format_failure": 16, "boxed_control": 8, "content_failure": 8}


class ScreenError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ScreenError(f"expected JSON object: {path}")
    return value


def _read_rowlog(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lines = path.read_text().splitlines()
    if not lines:
        raise ScreenError(f"empty RowLog: {path}")
    first = json.loads(lines[0])
    if not isinstance(first, dict) or not isinstance(first.get("header"), dict):
        raise ScreenError(f"missing RowLog header: {path}")
    rows = [json.loads(line) for line in lines[1:] if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ScreenError(f"non-object RowLog row: {path}")
    return first["header"], rows


def _require_hash(repo: Path, relative: str, expected: str) -> Path:
    path = (repo / relative).resolve()
    if not path.is_relative_to(repo.resolve()) or not path.is_file():
        raise ScreenError(f"missing or escaping provenance file: {relative}")
    if sha256_file(path) != expected:
        raise ScreenError(f"provenance SHA256 mismatch: {relative}")
    return path


def validate_plan(plan: Mapping[str, Any], *, repo: Path) -> list[str]:
    if plan.get("format") != EXPECTED_FORMAT or plan.get("schema_version") != 1:
        raise ScreenError("unsupported plan format/schema")
    if plan.get("eval_id") != "parity_math500@off" or plan.get("physical_eval_id") != "parity_math500@off":
        raise ScreenError("unexpected evaluation identity")
    population = plan.get("population")
    prompt = plan.get("prompt_provenance")
    scorer = plan.get("scorer_provenance")
    baseline = plan.get("baseline_provenance")
    policy = plan.get("execution_policy")
    if not all(isinstance(value, Mapping) for value in (population, prompt, scorer, baseline, policy)):
        raise ScreenError("missing provenance or execution policy")
    lock_path = _require_hash(repo, str(population["lock_path"]), str(population["lock_sha256"]))
    _require_hash(repo, str(prompt["config_path"]), str(prompt["config_sha256"]))
    _require_hash(repo, str(scorer["implementation_path"]), str(scorer["implementation_sha256"]))
    _require_hash(repo, str(scorer["worker_path"]), str(scorer["worker_sha256"]))
    if hashlib.sha256(str(prompt["format_question"]).encode()).hexdigest() != prompt.get("format_question_sha256"):
        raise ScreenError("format prompt digest mismatch")
    if scorer.get("promotion_scorer") != "math500@v1" or scorer.get("harness_lock") != "9899c2d7a885":
        raise ScreenError("promotion scorer contract changed")
    if baseline.get("thinking") is not False or baseline.get("sampling") != "nothink" or baseline.get("seed") != 0:
        raise ScreenError("baseline protocol changed")
    if policy.get("default") != "dry-run" or not all(policy.get(key) is True for key in (
        "network_forbidden", "paid_api_forbidden", "openrouter_forbidden", "r2_forbidden",
        "gpu_execution_requires_independent_idle_authorization",
    )):
        raise ScreenError("execution policy is not fail-closed")

    lock = _load_json(lock_path)
    locked = lock.get("evals", {}).get("parity_math500@off", {})
    lock_items = locked.get("items")
    if not isinstance(lock_items, list) or locked.get("n") != 500 or locked.get("items_sha256") != population.get("locked_items_sha256"):
        raise ScreenError("locked population identity changed")
    prefix = {item.get("id"): item.get("prompt_sha256") for item in lock_items[:200] if isinstance(item, dict)}
    items = plan.get("items")
    if not isinstance(items, list) or len(items) != 32 or population.get("panel_n") != 32:
        raise ScreenError("plan must contain exactly 32 items")
    ids = [item.get("id") for item in items if isinstance(item, Mapping)]
    if len(ids) != 32 or len(set(ids)) != 32:
        raise ScreenError("panel IDs must be 32 unique strings")
    for item in items:
        if prefix.get(item.get("id")) != item.get("prompt_sha256"):
            raise ScreenError(f"panel item is outside prefix or prompt changed: {item.get('id')}")
        if item.get("subject") != str(item.get("id")).split("/")[1]:
            raise ScreenError(f"subject mismatch: {item.get('id')}")
    if Counter(item.get("stratum") for item in items) != Counter(EXPECTED_COUNTS):
        raise ScreenError("panel stratum counts changed")
    stages = plan.get("stages")
    if not isinstance(stages, list) or [stage.get("name") for stage in stages] != ["formatting", "thinking", "math_map"]:
        raise ScreenError("stage order changed")
    return ids


def verify_source_commit(commit: str, *, repo: Path) -> None:
    for argv in (["git", "cat-file", "-e", f"{commit}^{{commit}}"], ["git", "merge-base", "--is-ancestor", commit, "HEAD"]):
        proc = subprocess.run(argv, cwd=repo, text=True, capture_output=True)
        if proc.returncode:
            raise ScreenError(f"source commit unavailable or not an ancestor: {commit}")


def validate_baseline(plan: Mapping[str, Any], *, baseline_root: Path) -> None:
    provenance = plan["baseline_provenance"]
    paths = {}
    for name in ("result", "strict", "lenient"):
        path = (baseline_root / provenance[f"{name}_relative"]).resolve()
        if not path.is_relative_to(baseline_root.resolve()) or not path.is_file():
            raise ScreenError(f"missing baseline {name} RowLog")
        if sha256_file(path) != provenance[f"{name}_sha256"]:
            raise ScreenError(f"baseline {name} SHA256 mismatch")
        paths[name] = path
    result_header, _ = _read_rowlog(paths["result"])
    strict_header, strict_rows = _read_rowlog(paths["strict"])
    lenient_header, lenient_rows = _read_rowlog(paths["lenient"])
    if result_header.get("result_key") != provenance["result_key"] or result_header.get("eval_id") != plan["eval_id"]:
        raise ScreenError("baseline result header identity mismatch")
    protocol = result_header.get("protocol", {})
    expected_protocol = {key: provenance[key] for key in ("sampling", "seed", "budget_first", "budget_retry", "thinking", "score_after_think")}
    if any(protocol.get(key) != value for key, value in expected_protocol.items()):
        raise ScreenError("baseline result protocol mismatch")
    if strict_header.get("scorer") != "math500@v1" or lenient_header.get("scorer") != "math500_lenient@v1":
        raise ScreenError("baseline scorer header mismatch")
    strict = {row.get("id"): row for row in strict_rows}
    lenient = {row.get("id"): row for row in lenient_rows}
    for item in plan["items"]:
        item_id, stratum = item["id"], item["stratum"]
        s, l = strict.get(item_id), lenient.get(item_id)
        if s is None or l is None:
            raise ScreenError(f"baseline sidecar missing panel item: {item_id}")
        observed = (
            "format_failure" if not s.get("correct") and s.get("detail", {}).get("kind") == "no_boxed" and l.get("correct")
            else "boxed_control" if s.get("correct") and s.get("detail", {}).get("kind") == "ok"
            else "content_failure" if not l.get("correct")
            else "other"
        )
        if observed != stratum:
            raise ScreenError(f"baseline classification changed for {item_id}: {observed} != {stratum}")


def check_credentials_absent(plan: Mapping[str, Any], env: Mapping[str, str] = os.environ) -> None:
    exposed = [name for name in plan["execution_policy"]["credentials_must_be_absent"] if env.get(name)]
    if exposed:
        raise ScreenError(f"forbidden credentials are present: {', '.join(exposed)}")


def dry_run(plan: Mapping[str, Any], ids: Sequence[str]) -> dict[str, Any]:
    return {
        "format": "qwen38-math500-promotion-dry-run-v1",
        "mode": "dry-run",
        "eval_id": plan["eval_id"],
        "item_count": len(ids),
        "ids": list(ids),
        "stage_order": [stage["name"] for stage in plan["stages"]],
        "promotion_scorer": plan["scorer_provenance"]["promotion_scorer"],
        "harness_lock": plan["scorer_provenance"]["harness_lock"],
        "network_actions": [],
        "gpu_actions": [],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.execute:
        raise ScreenError("execution is disabled in this local-only runner; use reviewed campaign tooling after independent authorization")
    if sha256_file(args.plan) != args.expected_plan_sha256:
        raise ScreenError("plan SHA256 does not match --expected-plan-sha256")
    plan = _load_json(args.plan)
    ids = validate_plan(plan, repo=args.repo.resolve())
    verify_source_commit(str(plan["source_commit"]), repo=args.repo.resolve())
    check_credentials_absent(plan)
    if args.baseline_root is not None:
        validate_baseline(plan, baseline_root=args.baseline_root.resolve())
    payload = dry_run(plan, ids)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        if args.output.exists() or args.output.is_symlink():
            raise ScreenError(f"refusing to replace output: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
