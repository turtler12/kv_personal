"""Describe paired TRAIN endpoint changes after independent execution acceptance."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "olmo-granite-train-replay-v1"
CLASSIFICATION = "EXTENSION_TRAIN_REPLAY_COMPLETE_UNQUALIFIED"
FLAGS = {key: False for key in (
    "quality_certified", "qualification_allowed", "route_qualified",
    "promotion_allowed", "winner_selected",
)}
BUCKETS = ("approximately-256", "approximately-512")
CONTROLS = ("physical_source_zero", "within_bucket_wrong_source", "seeded_untrained")
ARMS = ("native_cached", "mapped_correct_source", *CONTROLS)


def binding(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected regular nonsymlink evidence")
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()}


def same(left: Any, right: Any) -> bool:
    return (isinstance(left, dict) and isinstance(right, dict)
            and all(left.get(k) == right.get(k) for k in ("bytes", "sha256")))


def read(path: Path) -> dict[str, Any]:
    binding(path)
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("expected evidence object")
    return value


def false_flags(value: dict[str, Any]) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError("nonqualifying flags changed")


def number(value: Any, *, kl: bool = False) -> float:
    if (type(value) not in (int, float) or not math.isfinite(value)
            or (kl and value < -1e-5)):
        raise ValueError("invalid finite metric")
    return float(value)


def validate_row(row: dict[str, Any], record: dict[str, Any]) -> list[int]:
    false_flags(row)
    if (row.get("schema") != "olmo-granite-train-replay-measurement/v1"
            or row.get("case_id") != record["case_id"]
            or row.get("article_sha256") != record["article_sha256"]
            or row.get("bucket") != record["prefix_bucket"]
            or row.get("selection") != record
            or row.get("scope") != "training_replay"
            or row.get("comparison_is_descriptive_only") is not True
            or set(row.get("arms", {})) != set(ARMS)):
        raise ValueError("TRAIN row identity changed")
    parity = row.get("parity", {})
    if (parity.get("passed") is not True
            or abs(number(parity.get("kl"), kl=True)) > 1e-5
            or abs(number(parity.get("nll_delta"))) > 1e-4
            or type(parity.get("argmax_matches")) is not int
            or parity["argmax_matches"] != 64):
        raise ValueError("native parity failed")
    targets = None
    for arm in ARMS:
        value = row["arms"][arm]
        number(value.get("kl"), kl=True)
        number(value.get("nll_delta"))
        proof = value.get("evidence", {}).get("suffix_proof", {})
        ids = proof.get("target_ids")
        if (not isinstance(ids, list) or len(ids) != 64
                or any(type(token) is not int or token < 0 for token in ids)
                or proof.get("scored_tokens") != 64):
            raise ValueError("target token proof changed")
        if targets is None:
            targets = ids
        elif ids != targets:
            raise ValueError("within-row target tokens changed")
    assert targets is not None
    return targets


def summarize(old: list[dict[str, Any]], new: list[dict[str, Any]],
              selection: dict[str, Any]) -> dict[str, Any]:
    records = selection["records"]
    ids = [r["case_id"] for r in records]
    if (len(records) != 64 or len(set(ids)) != 64
            or selection.get("selected_ids") != ids or len(old) != 64 or len(new) != 64):
        raise ValueError("fixed 64-case denominator changed")
    paired = []
    for record, before, after in zip(records, old, new, strict=True):
        if validate_row(before, record) != validate_row(after, record):
            raise ValueError("paired target tokens changed")
        metrics = {}
        for label, row in (("endpoint_02048", before), ("endpoint_04096", after)):
            arm = row["arms"]["mapped_correct_source"]
            metrics[label] = {"kl": number(arm["kl"], kl=True),
                              "nll_delta": number(arm["nll_delta"])}
        control_wins = all(
            metrics["endpoint_04096"][metric] < after["arms"][control][metric]
            for control in CONTROLS for metric in ("kl", "nll_delta")
        )
        paired.append({**record, **metrics,
                       "new_minus_old_kl": metrics["endpoint_04096"]["kl"] - metrics["endpoint_02048"]["kl"],
                       "new_minus_old_nll_delta": metrics["endpoint_04096"]["nll_delta"] - metrics["endpoint_02048"]["nll_delta"],
                       "new_beats_all_source_controls": control_wins})

    def group(rows: list[dict[str, Any]], expected: int) -> dict[str, Any]:
        if len(rows) != expected:
            raise ValueError("bucket or order-quartile denominator changed")
        means = {label: {metric: fmean(row[label][metric] for row in rows)
                         for metric in ("kl", "nll_delta")}
                 for label in ("endpoint_02048", "endpoint_04096")}
        return {
            "cases": expected, "means": means,
            "mean_new_minus_old": {
                metric: fmean(row["new_minus_old_" + metric] for row in rows)
                for metric in ("kl", "nll_delta")},
            "paired_counts": {
                metric: {"strictly_lower": sum(row["new_minus_old_" + metric] < 0 for row in rows),
                         "equal": sum(row["new_minus_old_" + metric] == 0 for row in rows),
                         "strictly_higher": sum(row["new_minus_old_" + metric] > 0 for row in rows)}
                for metric in ("kl", "nll_delta")},
            "new_cases_beating_all_source_controls": sum(row["new_beats_all_source_controls"] for row in rows),
            "absolute_references_descriptive_only": {
                label: {"mean_kl_at_most_0_02": values["kl"] <= 0.02,
                        "mean_nll_delta_at_most_0_02": values["nll_delta"] <= 0.02}
                for label, values in means.items()},
        }

    return {
        "classification": CLASSIFICATION,
        "by_bucket": {b: group([r for r in paired if r["prefix_bucket"] == b], 32) for b in BUCKETS},
        "by_bucket_and_order_quartile": {
            b: {str(q): group([r for r in paired if r["prefix_bucket"] == b
                              and r["order_quartile"] == q], 8)
                for q in range(1, 5)} for b in BUCKETS},
        "cases": paired,
        "scope": "Exposed TRAIN endpoint comparison; no causal, generalization or capacity-limit inference.",
        **FLAGS,
    }


def evidence_rows(directory: Path, physical: dict[str, Any],
                  wanted: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    names = [name for name, value in physical["files"].items() if same(value, wanted)]
    if len(names) != 1 or not names[0].endswith("-measurements.jsonl"):
        raise ValueError("measurement binding is missing or ambiguous")
    path = directory / names[0]
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("measurement path escaped")
    actual = binding(path)
    if not same(actual, wanted):
        raise ValueError("accepted measurement bytes changed")
    return [json.loads(line) for line in path.read_text().splitlines() if line], actual


def evaluate() -> dict[str, Any]:
    config_path = ROOT / "protocol-h100-v1.json"
    config = read(config_path)
    acceptance_path = ROOT / "replay-independent-acceptance-v1.json"
    physical_path = ROOT / "replay-physical-closure-v1.json"
    result_path = ROOT / "retrieved-replay-v1/run-v1/result.json"
    acceptance, physical, result = map(read, (acceptance_path, physical_path, result_path))
    if (acceptance.get("schema") != "olmo-granite-extension-train-replay-independent-acceptance/v1"
            or acceptance.get("verdict") != "ACCEPT_VALID_EXTENSION_TRAIN_REPLAY"
            or acceptance.get("approved") is not True
            or acceptance.get("config_sha256") != binding(config_path)["sha256"]
            or not same(acceptance.get("result"), binding(result_path))
            or not same(acceptance.get("physical_closure"), binding(physical_path))
            or result.get("schema") != "olmo-granite-extension-train-replay-result/v1"
            or result.get("config_sha256") != binding(config_path)["sha256"]
            or result.get("replay_rows") != 64 or result.get("replay_cases") != 64
            or result.get("classification") != CLASSIFICATION
            or result.get("training_performed") is not False
            or result.get("train_replay_performed") is not True
            or result.get("dev_evaluation_performed") is not False
            or physical.get("schema") != "olmo-granite-extension-train-replay-physical-closure/v1"
            or physical.get("verdict") != "PASS_EXTENSION_TRAIN_REPLAY_PHYSICAL_CLOSURE"
            or physical.get("config", {}).get("sha256") != binding(config_path)["sha256"]
            or not same(physical.get("result"), binding(result_path))
            or physical.get("source_files_statted") != 64
            or physical.get("native_reference_files_statted") != 64
            or physical.get("checkpoint_files_statted") != 2
            or physical.get("new_tensor_files") != 0
            or physical.get("historical_tensor_files_rehashed") != 0
            or physical.get("strict_zero_cleanup") is not True
            or physical.get("prehash_metadata_validated") is not True):
        raise ValueError("new replay execution has not been independently accepted")
    for value in (acceptance, physical, result):
        false_flags(value)
    if not same(config.get("code", {}).get("postprocessor"), binding(Path(__file__))):
        raise ValueError("frozen postprocessor changed")
    prospective_path = ROOT / "prospective-inputs-v1.json"
    prospective = read(prospective_path)
    if not same(config.get("prospective_inputs"), binding(prospective_path)):
        raise ValueError("prospective evidence changed")
    inputs = prospective["inputs"]
    loaded = {}
    for name in ("prior_selection", "prior_acceptance", "prior_physical", "prior_result"):
        path = Path(inputs[name]["path"])
        if not same(inputs[name], binding(path)):
            raise ValueError("frozen historical metadata changed")
        loaded[name] = read(path)
    prior_accept = loaded["prior_acceptance"]
    prior_physical = loaded["prior_physical"]
    prior_result = loaded["prior_result"]
    if (prior_accept.get("schema") != "olmo-granite-train-replay-independent-acceptance/v1"
            or prior_accept.get("approved") is not True
            or prior_accept.get("verdict") != "ACCEPT_VALID_TRAIN_REPLAY"
            or not same(prior_accept.get("result"), inputs["prior_result"])
            or not same(prior_accept.get("physical_closure"), inputs["prior_physical"])
            or prior_result.get("schema") != "olmo-granite-train-replay-result/v1"
            or prior_physical.get("verdict") != "PASS_TRAIN_REPLAY_PHYSICAL_CLOSURE"
            or not same(prior_physical.get("result"), inputs["prior_result"])):
        raise ValueError("original endpoint rows are not accepted")
    for value in (prior_accept, prior_physical, prior_result):
        false_flags(value)
    old, old_binding = evidence_rows(PRIOR / "retrieved-replay-v1", prior_physical,
                                    prior_result["replays"]["endpoint"]["measurements"])
    if set(result.get("evaluations", {})) != {"extended_endpoint"}:
        raise ValueError("unexpected evaluation candidate")
    new, new_binding = evidence_rows(ROOT / "retrieved-replay-v1", physical,
                                    result["evaluations"]["extended_endpoint"]["measurements"])
    return {"schema": "olmo-granite-extension-train-replay-comparison/v1",
            **summarize(old, new, loaded["prior_selection"]),
            "execution_acceptance": binding(acceptance_path),
            "physical_closure": binding(physical_path), "result": binding(result_path),
            "config": binding(config_path), "postprocessor": binding(Path(__file__)),
            "prior_result": inputs["prior_result"], "prior_acceptance": inputs["prior_acceptance"],
            "measurements": {"endpoint_02048": old_binding, "endpoint_04096": new_binding}}


if __name__ == "__main__":
    destination = ROOT / "comparison-v1.json"
    if destination.exists():
        raise FileExistsError("preserve the original comparison")
    output = evaluate()
    with destination.open("x") as stream:
        json.dump(output, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"classification": output["classification"], **FLAGS}, sort_keys=True))
