#!/usr/bin/env python3
"""Promote exactly one checksum-pinned MATH screen arm to the full locked 500.

This runner is deliberately local-only and fail-closed. A selection manifest pins
one successful 32-item stage evidence file and names one whole-arm candidate. The
runner materializes the corresponding 500-item lock, resumes a bounded number of
exact-recovery chunks, scores only after all 500 results are complete, and writes
content-addressed immutable result and score provenance records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from campaigns.qwen38_flagship_hillclimb_20261122 import math500_stage_harness as screen

FORMAT = "qwen38-math500-full-promotion-v1"
SELECTION_FORMAT = "qwen38-math500-full-promotion-selection-v1"
RESULT_PROVENANCE_FORMAT = "qwen38-math500-full-result-provenance-v1"
SCORE_PROVENANCE_FORMAT = "qwen38-math500-full-score-provenance-v1"
FORBIDDEN_CREDENTIALS = (
    "OPENROUTER_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
    "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY",
)


class PromotionError(RuntimeError):
    """Promotion input, state, or output is unsafe or inconsistent."""


@dataclass(frozen=True)
class Candidate:
    name: str
    stage: str
    evidence_arm: str
    arm: screen.Arm


CANDIDATES = {
    "formatting": Candidate("formatting", "formatting", "final_box_off", screen.STAGES["formatting"][1]),
    "thinking": Candidate("thinking", "thinking", "final_box_on_closed", screen.STAGES["thinking"][1]),
    "generic-map": Candidate("generic-map", "math_map", "generic_selected", screen.STAGES["math_map"][0]),
    "math-map": Candidate("math-map", "math_map", "math_selected", screen.STAGES["math_map"][1]),
    "native": Candidate("native", "math_map", "native_selected", screen.STAGES["math_map"][2]),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise PromotionError(f"{label} must be a regular file: {path}")
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise PromotionError(f"cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise PromotionError(f"{label} must be a JSON object")
    return value


def resolve_local(repo: Path, relative: object, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise PromotionError(f"{label} path is missing")
    path = (repo / relative).resolve()
    if not path.is_relative_to(repo.resolve()):
        raise PromotionError(f"{label} escapes the repository: {relative}")
    return path


def write_once(path: Path, value: Mapping[str, Any]) -> None:
    encoded = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError as exc:
        if path.is_symlink() or path.read_bytes() != encoded:
            raise PromotionError(f"refusing to clobber immutable output: {path}") from exc
        return
    with os.fdopen(fd, "wb") as target:
        target.write(encoded)


def validate_selection(selection_path: Path, expected_sha256: str, repo: Path) -> tuple[Candidate, Path, dict[str, Any]]:
    if len(expected_sha256) != 64 or sha256_file(selection_path) != expected_sha256:
        raise PromotionError("selection manifest SHA256 mismatch")
    selection = load_object(selection_path, "selection manifest")
    if selection.get("format") != SELECTION_FORMAT or selection.get("schema_version") != 1:
        raise PromotionError("unsupported selection manifest format/schema")
    choices = selection.get("candidates")
    selected = selection.get("selected_candidate")
    if not isinstance(choices, list) or len(choices) != 1 or choices != [selected]:
        raise PromotionError("selection must contain exactly one complete candidate arm")
    if selected not in CANDIDATES:
        raise PromotionError(f"unsupported candidate: {selected!r}")
    candidate = CANDIDATES[selected]
    evidence_spec = selection.get("screen_evidence")
    if not isinstance(evidence_spec, Mapping):
        raise PromotionError("selection lacks pinned screen evidence")
    evidence_path = resolve_local(repo, evidence_spec.get("path"), "screen evidence")
    expected = evidence_spec.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64 or sha256_file(evidence_path) != expected:
        raise PromotionError("screen evidence SHA256 mismatch")
    evidence = load_object(evidence_path, "screen evidence")
    return candidate, evidence_path, evidence


def validate_screen_evidence(candidate: Candidate, evidence: Mapping[str, Any], plan: Mapping[str, Any]) -> dict[str, Any]:
    if evidence.get("format") != screen.FORMAT or evidence.get("outcome") != "success":
        raise PromotionError("screen evidence is not a successful stage result")
    if evidence.get("stage") != candidate.stage or evidence.get("population_n") != 32:
        raise PromotionError("screen evidence stage or population does not match candidate")
    ids = evidence.get("ids")
    expected_ids = [row["id"] for row in plan["items"]]
    if ids != expected_ids or evidence.get("ids_sha256") != stable_sha(expected_ids):
        raise PromotionError("screen evidence population identity changed")
    if evidence.get("source_commit") != screen.SOURCE_COMMIT:
        raise PromotionError("screen evidence source commit changed")
    arms = evidence.get("arms")
    if not isinstance(arms, list):
        raise PromotionError("screen evidence has no arm records")
    matches = [arm for arm in arms if isinstance(arm, Mapping) and arm.get("name") == candidate.evidence_arm]
    if len(matches) != 1:
        raise PromotionError("screen evidence does not identify exactly one candidate arm")
    arm = dict(matches[0])
    if arm.get("eval_id") != candidate.arm.eval_id or arm.get("arm") != candidate.arm.arm:
        raise PromotionError("screen evidence arm identity changed")
    score = arm.get("score")
    if not isinstance(score, Mapping) or score.get("scorer") != "math500@v1" or score.get("rows") != 32:
        raise PromotionError("candidate screen arm lacks a complete exact 32-row score")
    score_path = score.get("score_path")
    score_sha = score.get("score_sha256")
    if not isinstance(score_path, str) or not isinstance(score_sha, str) or len(score_sha) != 64:
        raise PromotionError("candidate screen score provenance is incomplete")
    return arm


def full_lock(repo: Path, output_root: Path, candidate: Candidate) -> Path:
    canonical_path = repo / screen.CANONICAL_LOCK
    canonical = load_object(canonical_path, "canonical item lock")
    entry = canonical.get("evals", {}).get("parity_math500@off", {})
    rows = entry.get("items")
    if canonical.get("schema_version") != 2 or not isinstance(rows, list) or len(rows) != 500 or entry.get("n") != 500:
        raise PromotionError("canonical lock is not the exact 500-item MATH population")
    if len({row.get("id") for row in rows if isinstance(row, Mapping)}) != 500:
        raise PromotionError("canonical lock contains malformed or duplicate IDs")
    ids = [row["id"] for row in rows]
    try:
        entry = screen.rendered_eval_lock(repo, candidate.arm.eval_id, ids)
    except screen.HarnessError as exc:
        raise PromotionError(f"cannot render selected candidate prompt lock: {exc}") from exc
    lock = {
        "schema_version": 2,
        "selection": {"kind": "pair_items_of", "pair": screen.MODEL_PINS["pair"]},
        "evals": {candidate.arm.eval_id: entry},
    }
    path = output_root / "control" / f"math500-full-{candidate.name}-lock.json"
    write_once(path, lock)
    return path


def run_checked(argv: Sequence[str], repo: Path, env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(argv, cwd=repo, env=dict(env), text=True, capture_output=True)
    if completed.returncode:
        details = "\n".join(part for part in (completed.stdout.strip(), completed.stderr.strip()) if part)
        raise PromotionError(
            f"command failed ({completed.returncode}): {' '.join(argv)}"
            + (f"\n{details}" if details else "")
        )
    return completed


def recovery_plan(argv: Sequence[str], repo: Path, env: Mapping[str, str]) -> dict[str, Any]:
    try:
        value = json.loads(run_checked(argv, repo, env).stdout)
    except json.JSONDecodeError as exc:
        raise PromotionError(f"exact recovery emitted invalid plan JSON: {exc}") from exc
    chunks = value.get("chunks")
    if value.get("format") != "kvt-exact-id-continuation-plan-v1" or not isinstance(chunks, list):
        raise PromotionError("exact recovery plan contract changed")
    if value.get("locked") != 500:
        raise PromotionError("exact recovery is not bound to all 500 locked items")
    return value


def rowlog_header(path: Path) -> Mapping[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise PromotionError(f"missing regular RowLog: {path}")
    lines = path.read_text().splitlines()
    if not lines:
        raise PromotionError(f"empty RowLog: {path}")
    header = json.loads(lines[0])
    if not isinstance(header, Mapping) or not isinstance(header.get("header"), Mapping):
        raise PromotionError(f"invalid RowLog header: {path}")
    return header["header"]


def rowlog_count(path: Path) -> int:
    rowlog_header(path)
    lines = path.read_text().splitlines()
    rows = [json.loads(line) for line in lines[1:] if line.strip()]
    if not all(isinstance(row, Mapping) for row in rows):
        raise PromotionError(f"invalid RowLog rows: {path}")
    return len(rows)


def resolve_physical_result(canonical: Path, result_key: object) -> Path:
    """Resolve one canonical result family to exactly one regular physical RowLog."""
    shard0 = canonical.with_name(f"{canonical.stem}.shard0{canonical.suffix}")
    family = [canonical, *sorted(canonical.parent.glob(f"{canonical.stem}.shard*{canonical.suffix}"))]
    observed = list(dict.fromkeys(path for path in family if path.exists() or path.is_symlink()))
    unsafe = [path for path in observed if path.is_symlink() or not path.is_file()]
    if unsafe:
        raise PromotionError(f"completed exact recovery has unsafe physical RowLog alternative: {unsafe[0]}")
    unexpected = [path for path in observed if path not in {canonical, shard0}]
    if unexpected:
        raise PromotionError(f"completed exact recovery has ambiguous physical RowLog alternatives: {unexpected[0]}")
    if len(observed) != 1:
        detail = "missing" if not observed else "ambiguous"
        raise PromotionError(f"completed exact recovery physical RowLog is {detail}: {canonical}")
    physical = observed[0]
    header = rowlog_header(physical)
    expected_shard = 0 if physical == shard0 else None
    if (header.get("result_key") != result_key or header.get("shard") != expected_shard
            or header.get("n_shards") != 1):
        raise PromotionError("completed exact recovery physical RowLog header drifted")
    return physical


def execute(selection_path: Path, selection_sha256: str, plan_path: Path, output_root: Path,
            max_chunks: int, chunk_max_items: int, placement: str) -> dict[str, Any]:
    if os.environ.get("KVT_NETWORK_FORBIDDEN") != "1":
        raise PromotionError("KVT_NETWORK_FORBIDDEN=1 is required")
    exposed = [name for name in FORBIDDEN_CREDENTIALS if os.environ.get(name)]
    if exposed:
        raise PromotionError(f"forbidden credential is present: {exposed[0]}")
    if not 1 <= max_chunks <= 32 or not 1 <= chunk_max_items <= 500:
        raise PromotionError("resume bounds require 1..32 chunks and 1..500 items per chunk")
    if placement not in {"native-1x80", "mapped-offload"}:
        raise PromotionError("unsupported placement")

    repo = screen.repo_root(plan_path)
    plan, ids, pins = screen.validate_inputs(plan_path, repo)
    if len(ids) != 32:
        raise PromotionError("promotion plan is not the exact screen")
    candidate, evidence_path, evidence = validate_selection(selection_path, selection_sha256, repo)
    evidence_arm = validate_screen_evidence(candidate, evidence, plan)
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    lock = full_lock(repo, output_root, candidate)
    env = {**os.environ, "KVT_NETWORK_FORBIDDEN": "1", "KVT_ROOT": str(output_root / "kvt")}
    argv = screen.recovery_argv(repo, lock, candidate.arm, chunk_max_items, placement)

    executed: list[dict[str, Any]] = []
    current = recovery_plan(argv, repo, env)
    canonical_result = Path(str(current.get("result", "")))
    for _ in range(max_chunks):
        chunks = current["chunks"]
        if not chunks:
            break
        command = [*argv, "--execute", "--chunk", "0", "--shard", "0", "--n-shards", "1"]
        run_checked(command, repo, env)
        executed.append({"chunk": chunks[0], "command": command})
        current = recovery_plan(argv, repo, env)
        if Path(str(current.get("result", ""))) != canonical_result:
            raise PromotionError("exact recovery canonical result path drifted during execution")

    complete = not current["chunks"]
    base = {
        "format": FORMAT,
        "candidate": candidate.name,
        "complete": complete,
        "selection_path": str(selection_path.resolve()),
        "selection_sha256": selection_sha256,
        "screen_evidence_path": str(evidence_path),
        "screen_evidence_sha256": sha256_file(evidence_path),
        "screen_arm": evidence_arm,
        "full_lock_path": str(lock),
        "full_lock_sha256": sha256_file(lock),
        "source_commit": screen.SOURCE_COMMIT,
        "models": screen.MODEL_PINS,
        "pins": pins,
        "eval_key": candidate.arm.eval_key,
        "score_key": candidate.arm.score_key,
        "executed_chunks": executed,
        "remaining_chunks": current["chunks"],
    }
    if not complete:
        return base

    result_path = resolve_physical_result(canonical_result, current.get("result_key"))
    if rowlog_count(result_path) < 500:
        raise PromotionError("completed exact recovery has fewer than 500 physical result rows")
    result_provenance = {
        "format": RESULT_PROVENANCE_FORMAT,
        **base,
        "result_path": str(result_path),
        "result_sha256": sha256_file(result_path),
        "result_key": current.get("result_key"),
        "population_n": 500,
    }
    result_record = output_root / "provenance" / f"result-{stable_sha(result_provenance)}.json"
    write_once(result_record, result_provenance)

    score_argv = [sys.executable, "-m", "campaigns.qwen38_flagship_hillclimb_20261122.exact_score_recovery",
                  "--pipeline", str(repo / screen.PIPELINE), "--score-key", candidate.arm.score_key,
                  "--item-lock", str(lock), "--base", str(canonical_result)]
    run_checked(score_argv, repo, env)
    score_path = canonical_result.with_suffix(".scores") / "math500@v1.jsonl"
    score_rows = rowlog_count(score_path)
    if score_rows < 500:
        raise PromotionError("exact scorer produced fewer than 500 physical score rows")
    score_provenance = {
        "format": SCORE_PROVENANCE_FORMAT,
        "candidate": candidate.name,
        "result_provenance_path": str(result_record),
        "result_provenance_sha256": sha256_file(result_record),
        "score_path": str(score_path),
        "score_sha256": sha256_file(score_path),
        "scorer": "math500@v1",
        "population_n": 500,
        "physical_score_rows": score_rows,
        "score_command": score_argv,
    }
    score_record = output_root / "provenance" / f"score-{stable_sha(score_provenance)}.json"
    write_once(score_record, score_provenance)
    return {**base, "result_provenance": str(result_record), "result_provenance_sha256": sha256_file(result_record),
            "score_provenance": str(score_record), "score_provenance_sha256": sha256_file(score_record)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-chunks", type=int, default=1)
    parser.add_argument("--chunk-max-items", type=int, default=32)
    parser.add_argument("--placement", choices=("native-1x80", "mapped-offload"), default="native-1x80")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = execute(args.selection, args.selection_sha256, args.plan, args.output_root,
                         args.max_chunks, args.chunk_max_items, args.placement)
    except (PromotionError, screen.HarnessError, OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
