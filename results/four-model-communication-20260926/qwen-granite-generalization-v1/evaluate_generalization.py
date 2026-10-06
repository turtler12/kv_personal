"""Classify only independently accepted Qwen generalization evidence."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import importlib.util

ROOT = Path(__file__).resolve().parent
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def bind(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"not a regular file: {path}")
    raw = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def same(left: Any, right: Any) -> bool:
    return (
        isinstance(left, dict)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def read(path: Path) -> dict[str, Any]:
    bind(path)
    return json.loads(path.read_text())


def load_comparator(config: dict[str, Any]) -> Any:
    path = ROOT / "compare_generalization.py"
    if not same(config.get("code", {}).get("comparator"), bind(path)):
        raise ValueError("frozen comparator binding changed")
    if not same(config.get("code", {}).get("postprocessor"), bind(Path(__file__))):
        raise ValueError("frozen postprocessor binding changed")
    spec = importlib.util.spec_from_file_location("qwen_generalization_comparator", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load frozen comparator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate() -> dict[str, Any]:
    acceptance_path = ROOT / "independent-acceptance-v1.json"
    physical_path = ROOT / "physical-closure-v1.json"
    result_path = ROOT / "retrieved-evaluation-v1/run-v1/result.json"
    config_path = ROOT / "protocol-gh200-v1.json"
    acceptance = read(acceptance_path)
    physical = read(physical_path)
    result = read(result_path)
    config = read(config_path)
    comparator = load_comparator(config)
    config_sha = bind(config_path)["sha256"]
    if (
        acceptance.get("schema")
        != "qwen-granite-generalization-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_QWEN_GENERALIZATION_PHASE"
        or acceptance.get("approved") is not True
        or acceptance.get("config_sha256") != config_sha
        or not same(acceptance.get("result"), bind(result_path))
        or not same(acceptance.get("physical_closure"), bind(physical_path))
        or result.get("schema") != "qwen-granite-generalization-result/v1"
        or result.get("evaluation_rows") != 128
        or result.get("training_performed") is not False
        or physical.get("schema") != "qwen-granite-generalization-physical-closure/v1"
        or physical.get("verdict") != "PASS_QWEN_GENERALIZATION_PHYSICAL_CLOSURE"
        or physical.get("new_tensor_files_rehashed") != 128
        or physical.get("checkpoint_files_statted") != 3
        or physical.get("historical_checkpoint_files_rehashed") != 0
        or physical.get("strict_zero_cleanup") is not True
        or physical.get("source_strict_zero_cleanup") is not True
        or physical.get("source_model_unchanged") is not True
        or physical.get("seeded_untrained_adapter_frozen") is not True
    ):
        raise ValueError("execution/provenance has not been independently accepted")
    for value in (acceptance, physical, result):
        if any(value.get(k) is not v for k, v in FLAGS.items()):
            raise ValueError("flags changed")
    data_path = (
        ROOT.parent / "olmo-granite-coverage-extension-v1" / "data-v1" / "cases-v1.json"
    )
    if not same(config["data"], bind(data_path)):
        raise ValueError("frozen local data binding changed")
    data = read(data_path)
    ids = data["validation_ids"]
    rows = {}
    evidence = {}
    for label in ("initialized_start", "fit_endpoint"):
        rel = f"run-v1/evaluation/{label}-measurements.jsonl"
        path = ROOT / "retrieved-evaluation-v1" / rel
        actual = bind(path)
        if not same(physical["files"][rel], actual) or not same(
            result["evaluations"][label]["measurements"], actual
        ):
            raise ValueError("measurement binding changed")
        values = [json.loads(x) for x in path.read_text().splitlines() if x]
        if len(values) != 64 or [x.get("case_id") for x in values] != ids:
            raise ValueError("measurement order changed")
        rows[label] = values
        evidence[label] = actual
    summary = comparator.summarize(rows)
    return {
        "schema": "qwen-granite-generalization-comparison/v1",
        **summary,
        "config": bind(config_path),
        "data": config["data"],
        "execution_acceptance": bind(acceptance_path),
        "physical_closure": bind(physical_path),
        "result": bind(result_path),
        "measurements": evidence,
        "scope": "Fixed evaluation-only Qwen3-to-Granite held-out diagnostic; no route qualification.",
        **FLAGS,
    }


if __name__ == "__main__":
    destination = ROOT / "comparison-v1.json"
    if destination.exists():
        raise FileExistsError("comparison already exists")
    destination.write_text(
        json.dumps(evaluate(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
