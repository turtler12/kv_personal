"""Recompute the predeclared multiquery development screen; never certify a route."""
import collections
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "mps-qwen-phi-train-multiquery-v1-memory4"
EXPECTED_INVENTORY = {"lookup": 32, "prose": 32, "relation": 32,
                      "comparison": 32, "natural": 256}


def sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value: {value}")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(), parse_constant=_reject_constant)


def read_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(line, parse_constant=_reject_constant)
            for line in path.read_text().splitlines()]
    indexed = {row["case_id"]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"duplicate case ID in {path}")
    return indexed


def require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def validate_launch_and_config(root: Path, run: Path, hypothesis: dict[str, Any],
                               hypothesis_sha256: str) -> tuple[
                                   dict[str, Any], str, str, str, str
                               ]:
    launch = read_json(root / "multiquery-memory4-train-v1-launch.json")
    if launch.get("execution_probe") is not False:
        raise ValueError("training launch metadata has the wrong mode")
    if launch.get("hypothesis_sha256") != hypothesis_sha256:
        raise ValueError("launch is not bound to the current hypothesis")
    if Path(launch.get("output", "")).resolve() != run.resolve():
        raise ValueError("launch output does not identify this run")
    amendment_path = root / "multiquery-memory4-amendment.json"
    amendment_sha256 = sha(amendment_path)
    amendment = read_json(amendment_path)
    if launch.get("memory_amendment_sha256") != amendment_sha256:
        raise ValueError("launch is not bound to the current memory amendment")
    if (amendment.get("schema") != "mesh-multiquery-memory-amendment/v4"
            or amendment.get("quality_certified") is not False
            or amendment.get("checkpoint_promotion_allowed") is not False
            or amendment.get("readiness_passed") is not False
            or amendment.get("scientific_hypothesis") != "iteration-multiquery-v1-hypothesis.json"
            or amendment.get("scientific_hypothesis_sha256") != hypothesis_sha256):
        raise ValueError("memory amendment is not bound to the scientific hypothesis")
    adapter_sha256 = amendment.get("frozen_adapter_sha256")
    if (not isinstance(adapter_sha256, str) or len(adapter_sha256) != 64
            or any(character not in "0123456789abcdef" for character in adapter_sha256)):
        raise ValueError("memory amendment lacks a valid frozen adapter hash")
    architectures_sha256 = amendment.get("frozen_architectures_sha256")
    if (not isinstance(architectures_sha256, str) or len(architectures_sha256) != 64
            or any(character not in "0123456789abcdef" for character in architectures_sha256)):
        raise ValueError("memory amendment lacks a valid frozen architectures hash")
    campaign_sha256 = amendment.get("frozen_campaign_sha256")
    if (not isinstance(campaign_sha256, str) or len(campaign_sha256) != 64
            or any(character not in "0123456789abcdef" for character in campaign_sha256)):
        raise ValueError("memory amendment lacks a valid frozen campaign hash")

    config = read_json(run / "config.json")
    if config.get("quality_certified") is not False:
        raise ValueError("development run config must remain uncertified")
    arguments = config.get("arguments")
    if not isinstance(arguments, dict):
        raise ValueError("run config lacks arguments")
    schedule = hypothesis["schedule"]
    expected = {
        "mode": "train", "source": hypothesis["source"], "target": hypothesis["target"],
        "device": "mps", "dtype": "float16", "attention": "eager",
        "target_supervision": hypothesis["target_supervision"],
        "switch_target_supervision": True, "adapter_kind": hypothesis["adapter_kind"],
        "rank": schedule["rank"], "residual_rank": schedule["residual_rank"],
        "queries_per_prefix": schedule["queries_per_prefix"], "steps": schedule["steps"],
        "eval_every": schedule["evaluate_every"], "lr": schedule["learning_rate"],
        "kl_weight": schedule["kl_weight"], "mse_weight": schedule["mse_weight"],
        "seed": schedule["seed"], "max_new_tokens": 8,
    }
    for key, value in expected.items():
        if arguments.get(key) != value:
            raise ValueError(f"run config argument differs from hypothesis: {key}")
    checkpoint_path = Path(arguments.get("checkpoint", ""))
    if checkpoint_path.name != "best.pt" or checkpoint_path.parent.name != "mps-qwen-phi-train-v2":
        raise ValueError("run config uses the wrong parent checkpoint")

    frozen = hypothesis["freeze_files"]
    manifest_path = Path(arguments.get("manifest", ""))
    if (not manifest_path.is_file()
            or sha(manifest_path) != frozen["candidate-v3-frozen-local.json"]
            or config.get("manifest_sha256") != frozen["candidate-v3-frozen-local.json"]):
        raise ValueError("run config manifest hash differs from hypothesis")
    train_hash = frozen["data-scale-v1/train.json"]
    dev_hash = frozen["data-scale-v1/dev.json"]
    cases_path = Path(arguments.get("cases", ""))
    source_cases = Path(arguments.get("source_capture", "")) / "cases.json"
    dev_source_cases = Path(arguments.get("dev_source_capture", "")) / "cases.json"
    if (not cases_path.is_file() or not source_cases.is_file() or not dev_source_cases.is_file()
            or sha(run / "cases.json") != train_hash
            or sha(cases_path) != train_hash or sha(source_cases) != train_hash
            or sha(dev_source_cases) != dev_hash):
        raise ValueError("run cases differ from the frozen training cases")
    execution_sources = config.get("execution_sources")
    if not isinstance(execution_sources, dict) or not execution_sources:
        raise ValueError("run config lacks execution source hashes")
    if execution_sources.get("mesh_adapter.py") != adapter_sha256:
        raise ValueError("run config does not use the memory amendment adapter")
    if execution_sources.get("mesh_architectures.py") != architectures_sha256:
        raise ValueError("run config does not use the memory amendment architectures")
    if execution_sources.get("mesh_campaign.py") != campaign_sha256:
        raise ValueError("run config does not use the memory amendment campaign")
    for name, digest in execution_sources.items():
        if sha(run / f"execution-{name}") != digest:
            raise ValueError(f"run execution source hash mismatch: {name}")
    manifest = read_json(manifest_path)
    models = config.get("models", {})
    if models != manifest.get("models"):
        raise ValueError("run model roster differs from the frozen manifest")
    for name in (hypothesis["source"], hypothesis["target"]):
        spec = models.get(name, {})
        if spec.get("identity") is None or spec.get("artifact_manifest", {}).get("manifest_sha256") is None:
            raise ValueError(f"run config lacks frozen model identity: {name}")
    return (
        config,
        amendment_sha256,
        adapter_sha256,
        architectures_sha256,
        campaign_sha256,
    )


def validate_trace(row: dict[str, Any], target_spec: dict[str, Any]) -> list[dict[str, Any]]:
    mapped = row.get("mapped")
    if not isinstance(mapped, dict) or not isinstance(mapped.get("forward_trace"), list):
        raise ValueError("mapped row lacks a forward trace")
    calls = mapped["forward_trace"]
    if not calls:
        raise ValueError("mapped row has an empty forward trace")
    artifact_sha = target_spec["artifact_manifest"]["manifest_sha256"]
    for call in calls:
        if (call.get("model_id") != "phi3"
                or call.get("model_artifacts_sha256") != artifact_sha
                or call.get("cache_present") is not True
                or call.get("used_native_prefix") is not False
                or call.get("generated_native_prefix") is not False
                or type(call.get("prefix_tokens_forwarded")) is not int
                or call["prefix_tokens_forwarded"] != 0
                or type(call.get("input_tokens")) is not int
                or call["input_tokens"] <= 0
                or type(call.get("cache_seq_length")) is not int
                or call["cache_seq_length"] <= 0):
            raise ValueError("mapped trace violates the source-only receiver contract")
    return calls


def validate_checkpoint_metadata(path: Path, step: int, config: dict[str, Any],
                                 hypothesis: dict[str, Any]) -> None:
    # mmap avoids materializing large adapter tensors; this runs only after DONE.
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved.get("step") != step or saved.get("quality_certified") is not False:
        raise ValueError(f"checkpoint metadata disagrees with scheduled step {step}")
    provenance = saved.get("provenance", {})
    source_spec = config["models"][hypothesis["source"]]
    target_spec = config["models"][hypothesis["target"]]
    frozen_train = read_json(Path(config["arguments"]["cases"]))
    dev_cases_path = Path(config["arguments"]["dev_source_capture"]) / "cases.json"
    frozen_dev = read_json(dev_cases_path)
    expected = {
        "source_identity": source_spec["identity"],
        "target_identity": target_spec["identity"],
        "source_artifacts_sha256": source_spec["artifact_manifest"]["manifest_sha256"],
        "target_artifacts_sha256": target_spec["artifact_manifest"]["manifest_sha256"],
        "train_cases_sha256": digest(frozen_train),
        "dev_cases_sha256": digest(frozen_dev),
        "parent_checkpoint_sha256": hypothesis["warmstart_sha256"],
        "native_model_weights_frozen": True,
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise ValueError(f"checkpoint provenance mismatch: {key}")
    if provenance.get("execution_sources") != config["execution_sources"]:
        raise ValueError("checkpoint execution-source provenance differs from run config")
    if (provenance.get("source_capture_lineage", {}).get("cases_sha256")
            != hypothesis["freeze_files"]["data-scale-v1/train.json"]
            or provenance.get("dev_source_capture_lineage", {}).get("cases_sha256")
            != hypothesis["freeze_files"]["data-scale-v1/dev.json"]):
        raise ValueError("checkpoint capture lineage differs from frozen cases")
    target_supervision = provenance.get("target_supervision", {})
    if (target_supervision.get("mode") != hypothesis["target_supervision"]
            or target_supervision.get("dtype") != config["arguments"]["dtype"]
            or target_supervision.get("attention") != config["arguments"]["attention"]):
        raise ValueError("checkpoint target-supervision provenance differs from run config")
    query = provenance.get("training_schedule", {}).get("query_objective", {})
    if (query.get("queries_per_prefix") != hypothesis["schedule"]["queries_per_prefix"]
            or query.get("query_reduction") != "equal_query_mean"
            or query.get("prefix_mse_applications_per_step") != 1
            or query.get("mapped_graph_recomputed_per_query") is not True):
        raise ValueError("checkpoint query-objective provenance differs from hypothesis")


def score(root: Path = ROOT, run: Path = RUN, *, write: bool = True) -> dict[str, Any]:
    hypothesis_path = root / "iteration-multiquery-v1-hypothesis.json"
    hypothesis = read_json(hypothesis_path)
    hypothesis_sha256 = sha(hypothesis_path)
    (
        config,
        amendment_sha256,
        adapter_sha256,
        architectures_sha256,
        campaign_sha256,
    ) = validate_launch_and_config(root, run, hypothesis, hypothesis_sha256)
    rule = hypothesis["development_promotion_screen"]
    schedule = hypothesis["schedule"]
    expected_steps = list(range(0, schedule["steps"] + 1, schedule["evaluate_every"]))
    if expected_steps[-1] != schedule["steps"]:
        raise ValueError("training steps must end on a scheduled evaluation")

    summary_paths = sorted(run.glob("dev-step-*-summary.json"))
    observed_steps = [int(path.name.split("-")[2]) for path in summary_paths]
    if observed_steps != expected_steps[:len(observed_steps)]:
        raise ValueError("development evaluations are not a contiguous scheduled prefix")
    if not observed_steps or observed_steps[0] != 0:
        raise ValueError("step-zero development baseline is missing")
    if (run / "FAILED.json").exists():
        raise ValueError("run failed; preserve execution failure instead of promoting checkpoints")
    complete = (run / "DONE.json").exists()
    if complete:
        done = read_json(run / "DONE.json")
        if done.get("quality_certified") is not False:
            raise ValueError("development DONE marker must remain uncertified")
        if observed_steps != expected_steps:
            raise ValueError("completed run lacks the full scheduled evaluation sequence")

    baseline = read_rows(run / "dev-step-00000.jsonl")
    if collections.Counter(row.get("category") for row in baseline.values()) != EXPECTED_INVENTORY:
        raise ValueError("baseline does not cover the frozen 384-case development inventory")
    natural_ids = {key for key, row in baseline.items() if row["category"] == "natural"}
    exact_ids = set(baseline) - natural_ids
    for key in exact_ids:
        require_bool(baseline[key].get("native_correct"), "native_correct")
        require_bool(baseline[key].get("mapped_correct"), "mapped_correct")
    base_regressions = sum(baseline[k]["native_correct"] and not baseline[k]["mapped_correct"]
                           for k in exact_ids)
    base_delta = sum(require_number(baseline[k].get("nll_delta"), "baseline nll_delta")
                     for k in natural_ids) / len(natural_ids)
    thresholds = {
        "native_regressions_maximum": math.floor(base_regressions * require_number(
            rule["native_regressions_maximum_fraction_of_reference"], "regression fraction")),
        "mean_nll_delta_maximum": base_delta * require_number(
            rule["mean_nll_delta_maximum_fraction_of_reference"], "NLL fraction"),
        "natural_documents_improved_minimum": rule["natural_documents_improved_minimum"],
    }
    if type(thresholds["natural_documents_improved_minimum"]) is not int:
        raise ValueError("natural improvement threshold must be an integer")

    target_spec = config["models"][hypothesis["target"]]
    evaluations = []
    checkpoint_paths: list[tuple[Path, int]] = []
    for step, summary_path in zip(observed_steps, summary_paths):
        rows_path = run / f"dev-step-{step:05d}.jsonl"
        rows = read_rows(rows_path)
        if (set(rows) != set(baseline)
                or collections.Counter(row.get("category") for row in rows.values()) != EXPECTED_INVENTORY
                or any(rows[k]["category"] != baseline[k]["category"] for k in rows)):
            raise ValueError("development case identity/category inventory changed")
        summary = read_json(summary_path)
        exact = [rows[k] for k in sorted(exact_ids)]
        natural = [rows[k] for k in sorted(natural_ids)]
        for row in exact:
            require_bool(row.get("native_correct"), "native_correct")
            require_bool(row.get("mapped_correct"), "mapped_correct")
        regressions = sum(row["native_correct"] and not row["mapped_correct"] for row in exact)
        mapped_correct = sum(row["mapped_correct"] for row in exact)
        native_correct = sum(row["native_correct"] for row in exact)
        calls = [call for row in rows.values() for call in validate_trace(row, target_spec)]
        deltas = []
        for row in natural:
            if (type(row.get("mapped", {}).get("scored_tokens")) is not int
                    or type(row.get("native", {}).get("scored_tokens")) is not int
                    or row["mapped"]["scored_tokens"] != 64
                    or row["native"]["scored_tokens"] != 64):
                raise ValueError("natural row must score 64 tokens")
            mapped_nll = require_number(row["mapped"].get("nll"), "mapped NLL")
            native_nll = require_number(row["native"].get("nll"), "native NLL")
            stored_delta = require_number(row.get("nll_delta"), "stored NLL delta")
            if abs((mapped_nll - native_nll) - stored_delta) > 1e-10:
                raise ValueError("natural NLL delta is invalid")
            deltas.append(stored_delta)
        delta = sum(deltas) / len(deltas)
        summary_values = (summary.get("native_regressions"), summary.get("mapped_correct"),
                          summary.get("native_correct"))
        if any(type(value) is not int for value in summary_values) or summary_values != (
                regressions, mapped_correct, native_correct):
            raise ValueError("summary disagrees with exact evidence rows")
        if abs(require_number(summary.get("mean_nll_delta"), "summary mean NLL delta") - delta) > 1e-10:
            raise ValueError("summary disagrees with natural evidence rows")
        improved = sum(require_number(rows[k]["nll_delta"], "paired NLL delta")
                       < require_number(baseline[k]["nll_delta"], "baseline paired NLL delta")
                       for k in natural_ids)
        conditions = {
            "native_regressions": regressions <= thresholds["native_regressions_maximum"],
            "natural_mean_nll": delta <= thresholds["mean_nll_delta_maximum"],
            "natural_documents_improved": improved >= thresholds["natural_documents_improved_minimum"],
        }
        checkpoint = run / ("initial.pt" if step == 0 else f"step-{step:05d}.pt")
        checkpoint_paths.append((checkpoint, step))
        evaluations.append({
            "step": step, "quality_certified": False, "mapped_correct": mapped_correct,
            "native_correct": native_correct, "native_regressions": regressions,
            "mean_nll_delta": delta, "natural_documents_improved": improved,
            "conditions": conditions, "joint_development_screen_passed": all(conditions.values()),
            "exact_mapped_response_histogram": dict(collections.Counter(
                row["mapped"]["response"] for row in exact)),
            "mapped_forward_calls": len(calls), "mapped_prefix_tokens_forwarded": 0,
            "checkpoint_sha256": sha(checkpoint), "rows_sha256": sha(rows_path),
        })

    if complete:
        for checkpoint, step in checkpoint_paths:
            validate_checkpoint_metadata(checkpoint, step, config, hypothesis)
    selected = min(evaluations, key=lambda item: (
        item["native_regressions"], item["mean_nll_delta"], -item["mapped_correct"], item["step"]))
    eligible = [row for row in evaluations if row["joint_development_screen_passed"]]
    promotable = (min(eligible, key=lambda item: (
        item["native_regressions"], item["mean_nll_delta"], -item["mapped_correct"], item["step"]))
                  if complete and eligible else None)
    result = {
        "quality_certified": False, "scope": "development screen only", "run_complete": complete,
        "hypothesis_sha256": hypothesis_sha256, "evaluator_sha256": sha(Path(__file__)),
        "memory_amendment_sha256": amendment_sha256, "mesh_adapter_sha256": adapter_sha256,
        "mesh_architectures_sha256": architectures_sha256,
        "mesh_campaign_sha256": campaign_sha256,
        "run_config_sha256": sha(run / "config.json"), "thresholds": thresholds,
        "evaluations": evaluations, "selected_step_from_completed_evaluations": selected["step"],
        "selected_joint_development_screen_passed": selected["joint_development_screen_passed"],
        "eligible_promotion_steps": [row["step"] for row in eligible],
        "promotion_candidate_step": promotable["step"] if promotable else None,
        "decision": ("inspect diagnostic evidence for next bounded hypothesis"
                     if complete and promotable is None else "continue current schedule"
                     if not complete else "prepare independent protocol-v2 qualification; not yet certified"),
    }
    if write:
        output = root / "multiquery-memory4-screen-progress.json"
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(output)
    return result


def main() -> None:
    print(json.dumps(score(), indent=2))


if __name__ == "__main__":
    main()
