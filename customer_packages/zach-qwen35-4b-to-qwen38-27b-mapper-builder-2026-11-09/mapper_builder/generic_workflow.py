"""Customer workflow for the validated generic KVT stage-2 warm start.

This module intentionally invokes a separately supplied, validated generic KVT
source tree. It does not copy model weights or credentials into this package.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .core import TARGET_GEOMETRY, load_json, validate_config_dict

INITIALIZER_FORMAT = "kvt-slotmap-v1"
INITIALIZER_DIGEST = "3b5ecb09a147fd9b"
PAIR = "qwen3.5-4b__qwen3.8-27b"
ENGINE_SHA256 = {
    "kvt/fit.py": "3dca7d096b73ed7e8929a33089ffd1d7f57077ec5dfa04e1f89d0a6b68fe19ea",
    "kvt/maps/artifact.py": "93077c70a2309dd0fd718f310e7825e96c110135f95b48fc402c9ac00b295e16",
    "kvt/pipeline/dag.py": "1e1053ca3e1dcbcd0336ddfeafc5d1c923a21953c2b74e429fddb5d83622b770",
}
SUPPORTED_TASKS = frozenset({
    "marker", "quality", "contractnli", "bamboo", "longhealth", "deveval",
    "qmsum", "math500", "bcb",
})


@dataclass(frozen=True)
class PreparedRun:
    command: tuple[str, ...]
    env: Mapping[str, str]
    pipeline: Path
    configs: Path
    installed_task_json: Path
    engine_root: Path
    output_dir: Path
    hot_root: Path
    task_name: str
    task_profile: Mapping[str, int]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _materialize_engine(source: Path, run_root: Path) -> Path:
    """Copy the pinned engine and patch only its warm-start DAG dependency."""
    for relative, expected in ENGINE_SHA256.items():
        path = source / relative
        if not path.is_file() or _sha256(path) != expected:
            got = _sha256(path) if path.is_file() else "missing"
            raise ValueError(f"generic engine pin mismatch for {relative}: {got} != {expected}")
    destination = run_root / "generic-engine"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source / "kvt", destination / "kvt")
    shutil.copytree(source / "configs", destination / "configs")
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        if (source / name).is_file():
            shutil.copy2(source / name, destination / name)

    dag = destination / "kvt" / "pipeline" / "dag.py"
    text = dag.read_text()
    old = """        if s1 is not None and s1.stats == \"moments\":\n            deps.append(self.stats(pair, self.moments_map(pair, name, s1.target_cov), s1.target_cov))\n            self.check_moments_device(pair, m, src, tgt, where)\n"""
    new = """        stage1_override = os.environ.get(\"KVT_STAGE1_MAP_OVERRIDE\")\n        if s1 is not None and s1.stats == \"moments\" and not stage1_override:\n            deps.append(self.stats(pair, self.moments_map(pair, name, s1.target_cov), s1.target_cov))\n            self.check_moments_device(pair, m, src, tgt, where)\n"""
    if old not in text:
        raise ValueError("generic DAG warm-start patch context not found")
    text = text.replace("from __future__ import annotations\n", "from __future__ import annotations\n\nimport os\n", 1)
    dag.write_text(text.replace(old, new, 1))
    return destination


def inspect_initializer(path: Path) -> dict[str, str]:
    """Read safetensors metadata and fail closed on format/digest.

    The generic engine performs the full tensor/structure digest verification
    when it loads the map. This lightweight check rejects legacy artifacts
    before a GPU process is launched.
    """
    if not path.is_file():
        raise ValueError(f"initializer not found: {path}")
    try:
        with path.open("rb") as handle:
            raw_length = handle.read(8)
            if len(raw_length) != 8:
                raise ValueError("truncated safetensors header length")
            header_length = struct.unpack("<Q", raw_length)[0]
            if header_length > 64 * 1024 * 1024:
                raise ValueError(f"unreasonable safetensors header length: {header_length}")
            raw_header = handle.read(header_length)
            if len(raw_header) != header_length:
                raise ValueError("truncated safetensors header")
        header = json.loads(raw_header)
        if not isinstance(header, dict) or not isinstance(header.get("__metadata__", {}), dict):
            raise ValueError("safetensors header metadata is not an object")
        metadata = dict(header.get("__metadata__", {}))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"cannot read initializer safetensors metadata: {path}: {exc}") from exc
    actual_format = metadata.get("format")
    actual_digest = metadata.get("digest")
    if actual_format != INITIALIZER_FORMAT:
        raise ValueError(
            f"initializer format {actual_format!r} is not {INITIALIZER_FORMAT!r}; "
            "legacy qwen35-hybrid-v1 artifacts are not accepted"
        )
    if actual_digest != INITIALIZER_DIGEST:
        raise ValueError(f"initializer digest {actual_digest!r} != required {INITIALIZER_DIGEST}")
    if "artifact_json" not in metadata:
        raise ValueError("initializer is missing artifact_json metadata")
    try:
        artifact = json.loads(metadata["artifact_json"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("initializer artifact_json metadata is invalid JSON") from exc
    if not isinstance(artifact, dict) or not isinstance(artifact.get("layers"), list):
        raise ValueError("initializer artifact_json does not describe a slot map")
    return {"format": actual_format, "digest": actual_digest}


def validate_task_json(path: Path) -> dict:
    data = load_json(path)
    docs = data.get("docs")
    if not isinstance(docs, list) or not docs:
        raise ValueError("task JSON must contain a non-empty docs array")
    stage1_docs = data.get("stage1_docs", docs)
    if not isinstance(stage1_docs, list) or not stage1_docs:
        raise ValueError("task JSON stage1_docs must be a non-empty array when present")
    for label, rows in (("docs", docs), ("stage1_docs", stage1_docs)):
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or row.get("split") not in {"train", "val"}:
                raise ValueError(f"task JSON {label} document {i} must have split 'train' or 'val'")
            if "doc_id" not in row or not isinstance(row.get("context"), str):
                raise ValueError(f"task JSON {label} document {i} must have doc_id and string context")
    doc_ids = [str(row["doc_id"]) for row in docs]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("task JSON docs contain duplicate doc_id values")
    available_docs = set(doc_ids)
    for split in ("train", "val"):
        rows = data.get(split)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"task JSON must contain a non-empty {split} array")
        seen: set[str] = set()
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"task JSON {split} item {i} must be an object")
            missing = [key for key in ("id", "doc_id", "question", "answer") if key not in row]
            if missing:
                raise ValueError(f"task JSON {split} item {i} is missing: {', '.join(missing)}")
            if str(row["doc_id"]) not in available_docs:
                raise ValueError(f"task JSON {split} item {i} references unknown doc_id {row['doc_id']!r}")
            if not isinstance(row["question"], str):
                raise ValueError(f"task JSON {split} item {i} question must be a string")
            row_id = str(row["id"])
            if row_id in seen:
                raise ValueError(f"task JSON {split} contains duplicate item id {row_id!r}")
            seen.add(row_id)
    return data


def _task_profile(data: Mapping[str, object]) -> dict[str, int]:
    docs = data.get("stage1_docs", data["docs"])
    assert isinstance(docs, list)
    train = data["train"]
    val = data["val"]
    assert isinstance(train, list) and isinstance(val, list)
    return {
        "docs_train": sum(row["split"] == "train" for row in docs),
        "docs_select": sum(row["split"] == "val" for row in docs),
        "items_train": len(train),
        "items_heldout": len(val),
    }


def _patch_toml_section(path: Path, section: str, values: Mapping[str, int | str | list[str]]) -> None:
    text = path.read_text()
    match = re.search(rf"(?ms)^\[{re.escape(section)}\]\n(?P<body>.*?)(?=^\[|\Z)", text)
    if match is None:
        raise ValueError(f"generic config {path} has no [{section}] section")
    body = match.group("body")
    for key, value in values.items():
        encoded = json.dumps(value) if isinstance(value, (str, list)) else str(value)
        pattern = re.compile(rf"(?m)^(\s*{re.escape(key)}\s*=\s*).*$")
        body, count = pattern.subn(lambda m: f"{m.group(1)}{encoded}", body, count=1)
        if count == 0:
            body += f"{key} = {encoded}\n"
    path.write_text(text[:match.start("body")] + body + text[match.end("body"):])


def _replace_assignment(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*).*$", re.MULTILINE)
    replaced, count = pattern.subn(lambda m: f'{m.group(1)}{json.dumps(value)}', text, count=1)
    if count != 1:
        raise ValueError(f"generic model config does not contain one {key} assignment")
    return replaced


def _prepare_configs(
    engine_root: Path,
    target: Path,
    *,
    task_name: str,
    task_profile: Mapping[str, int],
    trace_tokens: int,
    steps: int,
    effective_batch: int,
) -> tuple[Path, str]:
    destination = engine_root / "configs"
    if not destination.is_dir():
        raise ValueError(f"generic engine configs not found: {destination}")
    model = destination / "models" / "qwen3.8-27b.toml"
    text = model.read_text()
    text = _replace_assignment(text, "hf_id", str(target.resolve()))
    text = _replace_assignment(text, "tokenizer_id", str(target.resolve()))
    model.write_text(text)
    source_model = destination / "models" / "qwen3.5-4b.toml"
    source_model.write_text(_replace_assignment(source_model.read_text(), "hf_cache", "disk"))
    task_config = destination / "methods" / "_tasks.toml"
    task_table = tomllib.loads(task_config.read_text()).get(task_name)
    if not isinstance(task_table, dict) or not isinstance(task_table.get("bench"), str):
        raise ValueError(f"generic task recipe {task_name!r} has no bench binding")
    task_bench = task_table["bench"]
    _patch_toml_section(
        task_config,
        task_name,
        {**task_profile, "trace_tokens": trace_tokens},
    )
    recipes = destination / "recipes.toml"
    recipe_table = tomllib.loads(recipes.read_text()).get("maps", {}).get("task_{task}")
    if not isinstance(recipe_table, dict) or not isinstance(recipe_table.get("tasks"), list):
        raise ValueError("generic recipes.toml has no task map template")
    recipe_tasks = [str(name) for name in recipe_table["tasks"]]
    if task_name not in recipe_tasks:
        _patch_toml_section(recipes, 'maps."task_{task}"', {"tasks": [*recipe_tasks, task_name]})
    _patch_toml_section(
        destination / "methods" / "kvlingo-task.toml",
        "stage2.optim",
        {
            "steps": steps,
            "warmup_steps": max(1, int(0.05 * steps)),
            "eff_batch": effective_batch,
        },
    )
    return destination, task_bench


def prepare(args: argparse.Namespace, environ: Mapping[str, str] | None = None) -> PreparedRun:
    engine = args.engine_root.resolve()
    if not (engine / "kvt" / "fit.py").is_file() or not (engine / "kvt" / "maps" / "artifact.py").is_file():
        raise ValueError(f"--engine-root is not the validated generic KVT source tree: {engine}")
    target = args.target_checkpoint.resolve()
    validate_config_dict(load_json(target / "config.json"), TARGET_GEOMETRY, "target")
    if not any(p.is_file() for p in target.glob("*.safetensors")):
        raise ValueError("materialized target must contain safetensors weights")
    inspect_initializer(args.initializer.resolve())
    if args.task_name not in SUPPORTED_TASKS:
        raise ValueError(f"--task-name must be one of: {', '.join(sorted(SUPPORTED_TASKS))}")
    task_data = validate_task_json(args.task_json.resolve())
    if args.task_name == "marker":
        for split in ("train", "val"):
            for i, row in enumerate(task_data[split]):
                if row["answer"] not in {"A", "B"}:
                    raise ValueError(f"marker task {split} item {i} answer must be exactly 'A' or 'B'")
    for name in ("steps", "trace_tokens", "effective_batch"):
        if int(getattr(args, name)) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be at least 1")
    profile = _task_profile(task_data)
    if min(profile.values()) < 1:
        raise ValueError("task JSON needs at least one train and validation document and item")

    run_root = args.output_dir.resolve()
    hot = (args.hot_root or run_root / "hot").resolve()
    durable = (args.durable_root or run_root / "durable").resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    materialized_engine = _materialize_engine(engine, run_root)
    hot.mkdir(parents=True, exist_ok=True)
    durable.mkdir(parents=True, exist_ok=True)
    configs, task_bench = _prepare_configs(
        materialized_engine,
        target,
        task_name=args.task_name,
        task_profile=profile,
        trace_tokens=args.trace_tokens,
        steps=args.steps,
        effective_batch=args.effective_batch,
    )

    task_data_name = task_data.get("bench", task_bench)
    if not isinstance(task_data_name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", task_data_name):
        raise ValueError("task JSON bench must be a safe non-empty taskdata name when present")
    task_destination = hot / "data" / "eval-raw" / "taskdata" / f"{task_data_name}-v1.json"
    task_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.task_json.resolve(), task_destination)
    if task_bench != task_data_name:
        shutil.copyfile(args.task_json.resolve(), task_destination.with_name(f"{task_bench}-v1.json"))

    pipeline = run_root / "customer-stage2.toml"
    selection_mode = "off" if args.task_name == "marker" else "on"
    pipeline.write_text(
        "# Generated by qwen-generic-warm-start. Customer task data stays outside configs.\n"
        f"evals = [{json.dumps(args.task_name + '@' + selection_mode)}]\nthink = [\"off\"]\npass = \"screen\"\n"
        "allow_paid = true\nretries = 0\n\n"
        "[[jobs]]\n"
        f"pair = {json.dumps(PAIR)}\n"
        f"maps = [{json.dumps('task_' + args.task_name)}]\n"
        "arms = [\"map:task_*\"]\n"
    )

    env = dict(environ or os.environ)
    env.update({
        "KVT_HOT": str(hot),
        "KVT_DURABLE": str(durable),
        "KVT_CONFIGS": str(configs),
        "KVT_STAGE1_MAP_OVERRIDE": str(args.initializer.resolve()),
        "KVT_STAGE1_MAP_OVERRIDE_DIGEST": INITIALIZER_DIGEST,
        "HF_HUB_OFFLINE": "1" if args.offline else env.get("HF_HUB_OFFLINE", "0"),
        "TRANSFORMERS_OFFLINE": "1" if args.offline else env.get("TRANSFORMERS_OFFLINE", "0"),
    })
    command = (sys.executable, "-m", "kvt", "run", str(pipeline), "--only", "fit")
    return PreparedRun(
        command, env, pipeline, configs, task_destination, materialized_engine,
        run_root, hot, args.task_name, profile,
    )


def verify_plan(prepared: PreparedRun, *, gpus: str, runner=subprocess.run) -> str:
    command = (*prepared.command, "--plan", "--gpus", gpus)
    completed = runner(
        command, cwd=prepared.engine_root, env=dict(prepared.env),
        check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    output = completed.stdout or ""
    if completed.returncode != 0:
        raise RuntimeError(f"generic KVT warm-start plan failed ({completed.returncode}):\n{output}")
    plan_lines = [line.strip() for line in output.splitlines()]
    paid = re.search(r"paid OpenRouter steps:\s*(\d+)", output)
    if paid is not None and int(paid.group(1)) != 0:
        raise RuntimeError(f"warm-start plan unexpectedly contains paid API steps:\n{output}")
    if any("stats-" in line or line.startswith("stats ") for line in plan_lines):
        raise RuntimeError(f"warm-start plan unexpectedly contains a stage-1 stats step:\n{output}")
    if not any("fit-" in line or line.startswith("fit ") for line in plan_lines):
        raise RuntimeError(f"warm-start plan contains no fit step:\n{output}")
    return output


def finalize_output(prepared: PreparedRun, initializer: Path, *, started_ns: int = 0) -> dict[str, object]:
    """Copy the fitted KVT map into stable customer-facing output names."""
    candidates: list[tuple[int, Path, dict]] = []
    maps_root = prepared.hot_root / "maps" / PAIR
    for record_path in maps_root.glob("*/record.json"):
        try:
            record = load_json(record_path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if record.get("pair") != PAIR or record.get("map_name") != f"task_{prepared.task_name}":
            continue
        map_path = record_path.with_name("map.safetensors")
        if not map_path.is_file():
            continue
        modified = max(record_path.stat().st_mtime_ns, map_path.stat().st_mtime_ns)
        if started_ns and modified + 2_000_000_000 < started_ns:
            continue
        candidates.append((modified, map_path, record))
    if not candidates:
        raise RuntimeError(f"fit completed but no task_{prepared.task_name} map was found under {maps_root}")
    _, source_map, record = max(candidates, key=lambda item: item[0])
    output_map = prepared.output_dir / "mapper.safetensors"
    output_record = prepared.output_dir / "mapper-record.json"
    shutil.copy2(source_map, output_map)
    output_record.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    manifest = {
        "format": "qwen35-customer-refined-map-v1",
        "pair": PAIR,
        "task_name": prepared.task_name,
        "task_profile": dict(prepared.task_profile),
        "initializer": {
            "format": INITIALIZER_FORMAT,
            "digest": INITIALIZER_DIGEST,
            "sha256": _sha256(initializer),
        },
        "output": {
            "file": output_map.name,
            "bytes": output_map.stat().st_size,
            "sha256": _sha256(output_map),
            "digest": record.get("digest"),
            "run_key": record.get("run_key"),
        },
    }
    manifest_path = prepared.output_dir / "mapper-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen-generic-warm-start",
        description="Refine the validated generic SlotMap on frozen customer task JSON while skipping stage 1.",
    )
    parser.add_argument("--engine-root", type=Path, required=True, help="validated generic kv_lily_exp source tree")
    parser.add_argument("--target-checkpoint", type=Path, required=True, help="materialized Qwen3.8-27B checkpoint")
    parser.add_argument("--initializer", type=Path, required=True, help=f"{INITIALIZER_FORMAT} map {INITIALIZER_DIGEST}")
    parser.add_argument("--task-json", type=Path, required=True, help="customer-supplied frozen task split JSON")
    parser.add_argument("--task-name", required=True, choices=sorted(SUPPORTED_TASKS))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hot-root", type=Path)
    parser.add_argument("--durable-root", type=Path)
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plan-gpus", default="2x80", help="generic planner GPU shape, for example 2x80")
    parser.add_argument("--steps", type=int, default=160, help="stage-2 optimizer steps")
    parser.add_argument("--trace-tokens", type=int, default=1024, help="teacher continuation tokens per item")
    parser.add_argument("--effective-batch", type=int, default=8, help="stage-2 effective batch size")
    parser.add_argument("--execute", action="store_true", help="verify the no-stats plan, then run the expensive fit")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prepared = prepare(args)
    summary = {
        "initializer": {"format": INITIALIZER_FORMAT, "digest": INITIALIZER_DIGEST},
        "pipeline": str(prepared.pipeline),
        "configs": str(prepared.configs),
        "task_json": str(prepared.installed_task_json),
        "command": list(prepared.command),
        "stage1": "overridden",
        "stage2": "fit",
        "task_profile": dict(prepared.task_profile),
        "steps": args.steps,
        "trace_tokens": args.trace_tokens,
        "effective_batch": args.effective_batch,
    }
    print(json.dumps(summary, indent=2))
    if not args.execute:
        print("Prepared only. Re-run with --execute on the approved GPU host.")
        return 0
    verify_plan(prepared, gpus=args.plan_gpus)
    started_ns = time.time_ns()
    completed = subprocess.run(prepared.command, cwd=prepared.engine_root, env=dict(prepared.env), check=False)
    if completed.returncode != 0:
        return int(completed.returncode)
    manifest = finalize_output(prepared, args.initializer.resolve(), started_ns=started_ns)
    print(json.dumps({"status": "completed", "mapper": manifest["output"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
