#!/usr/bin/env python3
"""Operational local-only harness for the fixed 32-row MATH-500 promotion screen.

The guard runners own host authorization. This executable validates every frozen
input again, materializes a 32-row schema-v2 lock, and delegates generation and
scoring to the repository's exact recovery tools. It never performs discovery,
network access, or remote execution.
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

from campaigns.qwen38_flagship_hillclimb_20261122.math500_promotion_screen import validate_plan
from kvt.pipeline.dag import load_context
from kvt.pipeline.steps import eval_items_of

FORMAT = "qwen38-math500-stage-result-v1"
PLAN_SHA256 = "d90685a6101dfed6f6deb72cfccf423efcf9e0697e213373907a2593cb2b3220"
SOURCE_COMMIT = "cacdf71c8836bcde1f2d0757e7ebe75fa0f02b08"
PIPELINE = Path("configs/pipelines/qwen3.5-4b-q38-math500-promotion-20261124.toml")
EVAL_CONFIG = Path("configs/evals/math500_promotion_20261124.toml")
CANONICAL_LOCK = Path("campaigns/frozen_scoring_parity_20261122/item-lock.json")
RECOVERY = Path("campaigns/qwen38_flagship_hillclimb_20261122/exact_id_recovery.py")
SCORER = Path("campaigns/qwen38_flagship_hillclimb_20261122/exact_score_recovery.py")
SCORER_IMPL = Path("kvt/scoring/math500.py")
SCORER_WORKER = Path("kvt/scoring/workers/math_verify_worker.py")
EXPECTED_HASHES = {
    CANONICAL_LOCK: "783c3387b01f072def85078d9faa9575a26642ed338301b9bdea3183f67747a1",
    RECOVERY: "2102adc1b2903d8cfc71f5ee35f12c0e56d04d71ef2224d032d33131a00ecb38",
    SCORER_IMPL: "e11954c11cf3172920dfec5395d1cad89e18d8304abd5cee3308b2c0b14fdadc",
    SCORER_WORKER: "3751f5837630ad2221741a770479829e367b36e26ec7acee7521d51b39e0a678",
    SCORER: "eaa67619a4638c5558ca4bcb31a72fd4f3ebec6cb3df47ae85454456a4a5fae0",
    EVAL_CONFIG: "845d6cae463e447738ba4d728b377096191ed32324ae0ee786d63d2e3c2fc886",
    PIPELINE: "1e28abc3055d2757aefe2844f9dafdc5affa10fc5ee00ca1b912dfa8d4093129",
}
MODEL_PINS = {
    "source": "Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "receiver": "Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    "pair": "qwen3.5-4b__qwen3.8-27b",
}


class HarnessError(RuntimeError):
    pass


@dataclass(frozen=True)
class Arm:
    name: str
    eval_id: str
    arm: str

    @property
    def eval_key(self) -> str:
        if self.arm == "native:receiver":
            return f"native-qwen3.8-27b/hf/native/{self.eval_id}/eval/full"
        return f"eval-qwen3.5-4b__qwen3.8-27b/{self.arm}/{self.eval_id}/full"

    @property
    def score_key(self) -> str:
        nested = self.eval_key
        if nested.startswith("eval-"):
            nested = nested.replace("eval-", "eval/", 1)
        elif nested.startswith("native-"):
            nested = nested.replace("native-", "native/", 1)
        return f"score-math500/{nested}"


STAGES = {
    "formatting": (
        Arm("frozen_prompt_off", "promotion_math500_frozen@off", "native:receiver"),
        Arm("final_box_off", "promotion_math500_format@off", "native:receiver"),
    ),
    "thinking": (
        Arm("final_box_off", "promotion_math500_format@off", "native:receiver"),
        Arm("final_box_on_closed", "promotion_math500_format@on", "native:receiver"),
    ),
    "math_map": (
        Arm("generic_selected", "promotion_math500_format@off", "map:sup1k_s2_tok"),
        Arm("math_selected", "promotion_math500_format@off", "map:task_math500_t1024"),
        Arm("native_selected", "promotion_math500_format@off", "native:receiver"),
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prompt_digest(item: Any) -> str:
    """Match exact_id_recovery.prompt_digest without importing its model runtime."""
    history = [{"role": message.role, "content": message.content} for message in item.history]
    value = {
        "context": item.context,
        "question": item.question,
        "options": list(item.options),
        "history": history,
    }
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def stable_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_once(path: Path, value: Mapping[str, Any]) -> None:
    encoded = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        if path.is_symlink() or path.read_bytes() != encoded:
            raise HarnessError(f"refusing to clobber immutable output: {path}") from exc
        return
    with os.fdopen(fd, "wb") as target:
        target.write(encoded)


def repo_root(plan: Path) -> Path:
    expected = Path("campaigns/qwen38_flagship_hillclimb_20261122/math500-promotion-screen-20261124.json")
    resolved = plan.resolve()
    for parent in resolved.parents:
        candidate = parent / expected
        if candidate == resolved:
            return parent
    raise HarnessError("--plan is not the canonical repository promotion manifest")


def validate_inputs(plan_path: Path, repo: Path) -> tuple[dict[str, Any], tuple[str, ...], dict[str, str]]:
    if not plan_path.is_file() or plan_path.is_symlink() or sha256_file(plan_path) != PLAN_SHA256:
        raise HarnessError("promotion plan is missing, symlinked, or SHA256-mismatched")
    plan = json.loads(plan_path.read_text())
    ids = tuple(validate_plan(plan, repo=repo))
    if plan.get("source_commit") != SOURCE_COMMIT or len(ids) != 32:
        raise HarnessError("promotion source commit or population changed")
    pins = {str(path): expected for path, expected in EXPECTED_HASHES.items()}
    for relative, expected in EXPECTED_HASHES.items():
        path = repo / relative
        if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
            raise HarnessError(f"frozen input SHA256 mismatch: {relative}")
    for relative in (PIPELINE, EVAL_CONFIG, SCORER):
        path = repo / relative
        if not path.is_file() or path.is_symlink():
            raise HarnessError(f"missing exact harness input: {relative}")
    pins[str(plan_path.resolve().relative_to(repo))] = PLAN_SHA256
    return plan, ids, pins


def rendered_eval_lock(repo: Path, eval_id: str, ids: Sequence[str]) -> dict[str, Any]:
    """Render one eval's exact prompt digests and docs in the requested ID order."""
    ordered_ids = tuple(ids)
    if not ordered_ids or len(set(ordered_ids)) != len(ordered_ids):
        raise HarnessError("prompt lock requires nonempty unique ordered IDs")
    ctx = load_context(repo / PIPELINE)
    try:
        spec = ctx.evals.evals[eval_id]
    except KeyError as exc:
        raise HarnessError(f"promotion eval is absent from executable pipeline: {eval_id}") from exc
    rendered = eval_items_of(ctx, spec, "eval")
    by_id = {item.id: item for item in rendered}
    if len(by_id) != len(rendered):
        raise HarnessError(f"promotion eval rendered duplicate IDs: {eval_id}")
    try:
        items = [by_id[item_id] for item_id in ordered_ids]
    except KeyError as exc:
        raise HarnessError(f"promotion eval lacks locked ID {exc.args[0]}: {eval_id}") from exc
    rows = [{"id": item.id, "prompt_sha256": prompt_digest(item), "doc": item.doc} for item in items]
    if [row["id"] for row in rows] != list(ordered_ids):
        raise HarnessError(f"promotion eval did not preserve exact locked order: {eval_id}")
    return {"n": len(rows), "items": rows, "items_sha256": stable_sha(rows)}


def panel_lock(repo: Path, output_root: Path, ids: Sequence[str]) -> Path:
    if len(ids) != 32 or len(set(ids)) != 32:
        raise HarnessError("panel lock requires exactly 32 unique ordered IDs")
    eval_ids = sorted({arm.eval_id for arms in STAGES.values() for arm in arms})
    locked = {eval_id: rendered_eval_lock(repo, eval_id, ids) for eval_id in eval_ids}
    lock = {
        "schema_version": 2,
        "selection": {"kind": "pair_items_of", "pair": MODEL_PINS["pair"]},
        "evals": locked,
    }
    path = output_root / "control" / "math500-panel-lock.json"
    write_once(path, lock)
    return path


def scoring_lock(repo: Path, output_root: Path, panel_path: Path) -> Path:
    """Reorder the frozen panel rows into pipeline order for exact scoring."""
    try:
        panel = json.loads(panel_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise HarnessError(f"cannot read panel lock {panel_path}: {exc}") from exc
    if not isinstance(panel, Mapping) or panel.get("schema_version") != 2:
        raise HarnessError("scoring lock requires a schema-v2 panel lock")
    panel_evals = panel.get("evals")
    if not isinstance(panel_evals, Mapping) or not panel_evals:
        raise HarnessError("scoring lock requires nonempty panel evals")
    ctx = load_context(repo / PIPELINE)
    ordered_evals: dict[str, dict[str, Any]] = {}
    for eval_id, entry in panel_evals.items():
        if not isinstance(eval_id, str) or not isinstance(entry, Mapping):
            raise HarnessError("panel lock has a malformed eval entry")
        rows = entry.get("items")
        if not isinstance(rows, list) or entry.get("n") != len(rows) or len(rows) != 32:
            raise HarnessError(f"panel lock has a malformed 32-row entry for {eval_id}")
        if entry.get("items_sha256") != stable_sha(rows):
            raise HarnessError(f"panel lock item checksum mismatch for {eval_id}")
        by_id = {
            row.get("id"): row for row in rows
            if isinstance(row, Mapping) and isinstance(row.get("id"), str)
        }
        if len(by_id) != len(rows):
            raise HarnessError(f"panel lock has malformed or duplicate IDs for {eval_id}")
        try:
            spec = ctx.evals.evals[eval_id]
        except KeyError as exc:
            raise HarnessError(f"scoring eval is absent from executable pipeline: {eval_id}") from exc
        rendered = eval_items_of(ctx, spec, "eval")
        pipeline_ids = [item.id for item in rendered]
        if len(set(pipeline_ids)) != len(pipeline_ids):
            raise HarnessError(f"scoring eval rendered duplicate pipeline IDs: {eval_id}")
        ordered_rows = [by_id[item_id] for item_id in pipeline_ids if item_id in by_id]
        if len(ordered_rows) != len(rows) or {row["id"] for row in ordered_rows} != set(by_id):
            raise HarnessError(f"panel IDs are not an exact subset of pipeline items: {eval_id}")
        ordered_evals[eval_id] = {
            "n": len(ordered_rows), "items": ordered_rows,
            "items_sha256": stable_sha(ordered_rows),
        }
    lock = {
        "schema_version": 2,
        "selection": panel.get("selection"),
        "source_panel_lock_sha256": sha256_file(panel_path),
        "evals": ordered_evals,
    }
    path = output_root / "control" / "math500-scoring-lock.json"
    write_once(path, lock)
    return path


def placement_argv(arm: Arm, placement: str) -> list[str]:
    """Return the exact candidate-specific placement overrides, failing closed."""
    if arm.arm.startswith("map:"):
        if placement == "native-1x80":
            return ["--receiver-devices", "cuda:0", "--mapped-source-device", "cuda:0"]
        if placement == "mapped-offload":
            return ["--receiver-cpu-offload", "--mapped-source-device", "cuda:0"]
    elif arm.arm == "native:receiver":
        if placement == "native-1x80":
            return []
        if placement == "mapped-offload":
            return ["--native-cpu-offload"]
    else:
        raise HarnessError(f"unsupported recovery arm placement kind: {arm.arm}")
    raise HarnessError(f"unsupported recovery placement: {placement}")


def recovery_argv(repo: Path, lock: Path, arm: Arm, max_items: int, placement: str) -> list[str]:
    argv = [sys.executable, "-m", "campaigns.qwen38_flagship_hillclimb_20261122.exact_id_recovery",
            "--pipeline", str(repo / PIPELINE), "--step-key", arm.eval_key,
            "--item-lock", str(lock), "--gpus", "1x80", "--chunk-max-items", str(max_items)]
    return [*argv, *placement_argv(arm, placement)]


def run_checked(argv: Sequence[str], *, repo: Path, env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(argv, cwd=repo, env=dict(env), text=True, capture_output=True)
    if completed.returncode:
        raise HarnessError(f"command failed ({completed.returncode}): {' '.join(argv)}\n{completed.stderr.strip()}")
    return completed


def dry_plan(argv: Sequence[str], *, repo: Path, env: Mapping[str, str]) -> dict[str, Any]:
    try:
        value = json.loads(run_checked(argv, repo=repo, env=env).stdout)
    except json.JSONDecodeError as exc:
        raise HarnessError(f"exact recovery emitted invalid plan JSON: {exc}") from exc
    if value.get("format") != "kvt-exact-id-continuation-plan-v1":
        raise HarnessError("exact recovery plan format changed")
    return value


def score_evidence(repo: Path, lock: Path, arm: Arm, base: Path, env: Mapping[str, str]) -> dict[str, Any]:
    argv = [sys.executable, "-m", "campaigns.qwen38_flagship_hillclimb_20261122.exact_score_recovery",
            "--pipeline", str(repo / PIPELINE), "--score-key", arm.score_key,
            "--item-lock", str(lock), "--base", str(base)]
    run_checked(argv, repo=repo, env=env)
    score = base.with_suffix(".scores") / "math500@v1.jsonl"
    if not score.is_file():
        raise HarnessError(f"exact scorer did not create {score}")
    lines = score.read_text().splitlines()
    rows = [json.loads(line) for line in lines[1:] if line.strip()]
    correct = sum(bool(row.get("correct")) for row in rows)
    return {"scorer": "math500@v1", "rows": len(rows), "correct": correct,
            "accuracy": correct / len(rows) if rows else 0.0,
            "score_path": str(score), "score_sha256": sha256_file(score)}


def execute(mode: str, stage: str, plan_path: Path, output_root: Path, max_items: int,
            placement: str, gpu_uuid: str | None) -> dict[str, Any]:
    if not 1 <= max_items <= 32:
        raise HarnessError("--max-items must be between 1 and 32")
    if placement not in {"native-1x80", "mapped-offload"}:
        raise HarnessError("--placement must be native-1x80 or mapped-offload")
    if os.environ.get("KVT_NETWORK_FORBIDDEN") != "1":
        raise HarnessError("KVT_NETWORK_FORBIDDEN=1 is required")
    repo = repo_root(plan_path)
    plan, ids, pins = validate_inputs(plan_path, repo)
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    lock = panel_lock(repo, output_root, ids)
    score_lock = scoring_lock(repo, output_root, lock)
    env = {**os.environ, "KVT_NETWORK_FORBIDDEN": "1", "KVT_ROOT": str(output_root / "kvt")}
    arm_results: list[dict[str, Any]] = []
    selected: tuple[Arm, list[str], dict[str, Any]] | None = None
    for arm in STAGES[stage]:
        argv = recovery_argv(repo, lock, arm, max_items, placement)
        planned = dry_plan(argv, repo=repo, env=env)
        chunks = planned.get("chunks")
        if not isinstance(chunks, list):
            raise HarnessError("exact recovery plan lacks chunks")
        result = {"name": arm.name, "eval_id": arm.eval_id, "arm": arm.arm,
                  "result": planned.get("result"), "result_key": planned.get("result_key"),
                  "planned": planned.get("planned"), "chunks": chunks}
        if not chunks:
            result["score"] = score_evidence(repo, score_lock, arm, Path(str(planned["result"])), env)
        elif selected is None:
            selected = (arm, argv, planned)
        arm_results.append(result)
    action: dict[str, Any] = {"kind": "complete" if selected is None else mode}
    if selected is not None:
        arm, argv, planned = selected
        command = [*argv, "--probe-load" if mode == "probe-load" else "--execute", "--chunk", "0"]
        if mode == "execute":
            command += ["--shard", "0", "--n-shards", "1"]
        run_checked(command, repo=repo, env=env)
        action = {"kind": mode, "arm": arm.name, "chunk": planned["chunks"][0], "command": command}
    result = {"format": FORMAT, "mode": mode, "stage": stage, "placement": placement,
              "gpu_uuid": gpu_uuid, "outcome": "success", "source_commit": SOURCE_COMMIT,
              "ids": list(ids), "ids_sha256": stable_sha(list(ids)), "population_n": len(ids),
              "max_items": max_items, "models": MODEL_PINS, "pins": pins,
              "prompt_provenance": plan["prompt_provenance"], "scorer_provenance": plan["scorer_provenance"],
              "panel_lock": str(lock), "panel_lock_sha256": sha256_file(lock),
              "scoring_lock": str(score_lock), "scoring_lock_sha256": sha256_file(score_lock),
              "action": action, "arms": arm_results}
    evidence = output_root / "stages" / stage / f"{stable_sha(result)}.json"
    write_once(evidence, result)
    result["evidence_path"] = str(evidence)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe-load", "execute"))
    parser.add_argument("--stage", choices=tuple(STAGES), required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-items", type=int, required=True)
    parser.add_argument("--placement", choices=("native-1x80", "mapped-offload"), default="native-1x80")
    parser.add_argument("--gpu-uuid")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = execute(args.mode, args.stage, args.plan, args.output_root, args.max_items,
                         args.placement, args.gpu_uuid)
    except (HarnessError, OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
