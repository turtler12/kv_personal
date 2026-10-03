"""Independent postprocessor for the fixed multisource TRAIN probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping


SCHEMA = "qwen-phi-multisource-probe-comparison/v1"
PROTOCOL_SCHEMA = "qwen-phi-multisource-probe-protocol/v1"
RESULT_SCHEMA = "qwen-phi-multisource-probe-result/v1"
EVIDENCE_SCHEMA = "qwen-phi-multisource-probe-evidence/v1"
PRIMARY = (1, 1, 2, 2, 7, 7, 8, 8, 9, 9, 9, 22, 22, 22, 22, 23,
           23, 23, 23, 26, 26, 27, 27, 27, 30, 30, 30, 30, 30, 35, 35, 35)
DEPTH = (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17,
         18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35)
TREATED = tuple(
    index for index, (primary, depth) in enumerate(zip(PRIMARY, DEPTH, strict=True))
    if depth not in {primary, 0}
)
UNTREATED = tuple(index for index in range(32) if index not in TREATED)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
GATES = {
    "mean_k_delta": 0.02,
    "mean_v_delta": 0.02,
    "joint_layers": 16,
    "bootstrap_lower_strictly_positive": True,
    "null_k_delta": 0.02,
    "null_v_delta": 0.02,
    "untreated_tolerance": 1e-10,
}


class ProbeComparisonError(ValueError):
    """Raised when probe evidence is incomplete or inconsistent."""


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ProbeComparisonError(f"expected JSON object: {path}")
    return value


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ProbeComparisonError(f"{label} publication flags changed")


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProbeComparisonError(f"{label} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ProbeComparisonError(f"{label} is not finite")
    return result


def _bound(value: Any, label: str) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or set(value) != {"path", "bytes", "sha256"}
        or not isinstance(value.get("path"), str)
        or isinstance(value.get("bytes"), bool)
        or not isinstance(value.get("bytes"), int)
        or value["bytes"] < 0
        or not isinstance(value.get("sha256"), str)
        or len(value["sha256"]) != 64
    ):
        raise ProbeComparisonError(f"invalid binding: {label}")
    return value


def _same_binding(value: Any, path: Path, label: str) -> None:
    record = _bound(value, label)
    if not path.is_file() or record["bytes"] != path.stat().st_size or record["sha256"] != sha(path):
        raise ProbeComparisonError(f"binding mismatch: {label}")


def _local_input(protocol_path: Path, record: Any, label: str) -> Path:
    observed = _bound(record, label)
    name = Path(observed["path"]).name
    candidates = (
        protocol_path.parent / "upload-v1" / name,
        protocol_path.parent / name,
        protocol_path.parent.parent
        / "gh200-admission-retry-v1/retrieved-v1/gh200/run-v1"
        / name,
    )
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size == observed["bytes"] and sha(candidate) == observed["sha256"]:
            return candidate
    raise ProbeComparisonError(f"bound local input absent: {label}")


def _protocol(path: Path, expected_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha(path) != expected_sha256:
        raise ProbeComparisonError("protocol SHA changed")
    value = _json(path)
    _false_flags(value, "protocol")
    if (
        value.get("schema") != PROTOCOL_SCHEMA
        or value.get("worker_id") != "gh200"
        or value.get("ridge_fraction") != 0.01
        or value.get("bootstrap_samples") != 10_000
        or value.get("bootstrap_seed") != 2026100203
        or value.get("primary_map") != list(PRIMARY)
        or value.get("depth_map") != list(DEPTH)
        or value.get("treated_targets") != list(TREATED)
        or value.get("untreated_targets") != list(UNTREATED)
        or value.get("support_gates") != GATES
    ):
        raise ProbeComparisonError("protocol scientific contract changed")
    _same_binding(value.get("postprocessor"), Path(__file__).resolve(), "postprocessor")
    samples_path = _local_input(path, value.get("samples"), "samples")
    samples = _json(samples_path)
    rows = samples.get("rows")
    if samples.get("schema") != "qwen-phi-multisource-samples/v1" or not isinstance(rows, list) or len(rows) != 128:
        raise ProbeComparisonError("sample manifest changed")
    expected_counts = {"fit": 32, "selection": 32, "validation": 64}
    counts = {split: sum(row.get("split") == split for row in rows) for split in expected_counts}
    case_ids = [row.get("case_id") for row in rows]
    if counts != expected_counts or len(set(case_ids)) != 128 or any(not isinstance(case_id, str) for case_id in case_ids):
        raise ProbeComparisonError("sample split or identity changed")
    acceptance_path = _local_input(path, value.get("audit_acceptance"), "audit_acceptance")
    audit_result_path = _local_input(path, value.get("audit_result"), "audit_result")
    mappings_path = _local_input(path, value.get("frozen_mappings"), "frozen_mappings")
    acceptance = _json(acceptance_path)
    audit_result = _json(audit_result_path)
    mappings = _json(mappings_path)
    _false_flags(acceptance, "audit acceptance")
    if (
        acceptance.get("schema")
        != "layer-audit-gh200-admission-retry-independent-acceptance/v1"
        or acceptance.get("verdict") != "PASS_EXECUTION_VALID_DIAGNOSTIC_RESULT"
        or acceptance.get("edge") != "qwen3_to_phi3"
        or acceptance.get("primary") != "primary_monotone"
        or acceptance.get("primary_mapping") != list(PRIMARY)
        or audit_result.get("edge") != "qwen3_to_phi3"
        or audit_result.get("primary") != "primary_monotone"
        or mappings.get("mappings", {}).get("primary_monotone", {}).get("source_by_target")
        != list(PRIMARY)
        or mappings.get("validation_not_read") is not True
    ):
        raise ProbeComparisonError("accepted audit provenance changed")
    accepted_bindings = acceptance.get("bindings")
    if not isinstance(accepted_bindings, dict):
        raise ProbeComparisonError("accepted audit bindings changed")
    for key, local in (("result", audit_result_path), ("frozen_mappings", mappings_path)):
        observed = accepted_bindings.get(key)
        if not isinstance(observed, dict) or observed != {
            "bytes": local.stat().st_size, "sha256": sha(local)
        }:
            raise ProbeComparisonError("accepted audit bindings changed")
    return value, samples


def _r2(mode: Mapping[str, Any], channel: str, label: str) -> float:
    error = _finite(mode.get(f"{channel}_error"), f"{label} error")
    total = _finite(mode.get(f"{channel}_total"), f"{label} total")
    if error < 0 or total <= 0:
        raise ProbeComparisonError(f"{label} error/total changed")
    return 1.0 - error / total


def _bootstrap(values: list[float], *, samples: int, seed: int) -> dict[str, float]:
    import torch

    tensor = torch.tensor(values, dtype=torch.float64)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    indices = torch.randint(0, len(values), (samples, len(values)), generator=generator)
    means = tensor[indices].mean(1).sort().values
    return {
        "mean": float(tensor.mean()),
        "lower": float(means[int(samples * 0.025)]),
        "upper": float(means[min(samples - 1, int(samples * 0.975))]),
    }


def _split(
    path: Path,
    *,
    split: str,
    fit_splits: list[str],
    expected_ids: list[str],
    protocol: Mapping[str, Any],
    accepted: Mapping[str, Any],
) -> dict[str, Any]:
    value = _json(path)
    _false_flags(value, f"{split} evidence")
    rows = value.get("rows")
    lambdas = value.get("lambdas")
    if (
        value.get("schema") != EVIDENCE_SCHEMA
        or value.get("split") != split
        or value.get("fit_splits") != fit_splits
        or value.get("case_ids") != expected_ids
        or not isinstance(rows, list)
        or len(rows) != len(expected_ids)
        or [row.get("case_id") for row in rows] != expected_ids
        or not isinstance(lambdas, dict)
        or set(lambdas) != {"baseline", "treatment", "shuffled"}
        or any(
            not isinstance(lambdas[mode], list) or len(lambdas[mode]) != 32
            for mode in lambdas
        )
    ):
        raise ProbeComparisonError(f"{split} evidence inventory changed")
    per_mode = {
        mode: {channel: [[] for _ in range(32)] for channel in ("k", "v")}
        for mode in ("baseline", "treatment", "shuffled")
    }
    for article, row in enumerate(rows):
        layers = row.get("layers")
        if not isinstance(layers, list) or len(layers) != 32:
            raise ProbeComparisonError(f"{split} layer inventory changed")
        for layer, layer_row in enumerate(layers):
            if not isinstance(layer_row, dict) or set(layer_row) != {
                "target_layer", "baseline", "treatment", "shuffled"
            } or layer_row.get("target_layer") != layer:
                raise ProbeComparisonError(f"{split} target layer changed")
            for mode in per_mode:
                values = layer_row.get(mode)
                if not isinstance(values, dict) or set(values) != {
                    "k_error", "k_total", "v_error", "v_total"
                }:
                    raise ProbeComparisonError(f"{split} score fields changed")
                for channel in ("k", "v"):
                    per_mode[mode][channel][layer].append(
                        _r2(values, channel, f"{split}/{article}/{layer}/{mode}/{channel}")
                    )
    macro = {
        mode: {channel: [fmean(values) for values in layers] for channel, layers in channels.items()}
        for mode, channels in per_mode.items()
    }
    baseline_replay_error = 0.0
    for target, source in enumerate(PRIMARY):
        baseline_replay_error = max(
            baseline_replay_error,
            abs(_finite(lambdas["baseline"][target], "baseline lambda")
                - _finite(accepted["lambdas"][source], "accepted lambda")),
        )
        for channel in ("k", "v"):
            expected_documents = [
                row[source][target]
                for row in accepted[f"document_{channel}_r2"]
            ]
            baseline_replay_error = max(
                baseline_replay_error,
                abs(macro["baseline"][channel][target]
                    - _finite(accepted[f"{channel}_r2"][source][target], "accepted R2")),
                *(abs(observed - _finite(expected, "accepted document R2"))
                  for observed, expected in zip(
                      per_mode["baseline"][channel][target], expected_documents,
                      strict=True,
                  )),
            )
    delta_k = [macro["treatment"]["k"][layer] - macro["baseline"]["k"][layer] for layer in TREATED]
    delta_v = [macro["treatment"]["v"][layer] - macro["baseline"]["v"][layer] for layer in TREATED]
    null_k = [macro["treatment"]["k"][layer] - macro["shuffled"]["k"][layer] for layer in TREATED]
    null_v = [macro["treatment"]["v"][layer] - macro["shuffled"]["v"][layer] for layer in TREATED]
    paired = [
        fmean(
            (
                (per_mode["treatment"]["k"][layer][article] - per_mode["baseline"]["k"][layer][article]
                 + per_mode["treatment"]["v"][layer][article] - per_mode["baseline"]["v"][layer][article]) / 2
            )
            for layer in TREATED
        )
        for article in range(len(rows))
    ]
    bootstrap = _bootstrap(
        paired, samples=int(protocol["bootstrap_samples"]), seed=int(protocol["bootstrap_seed"])
    )
    untreated_error = max(
        abs(per_mode["treatment"][channel][layer][article] - per_mode["baseline"][channel][layer][article])
        for layer in UNTREATED for channel in ("k", "v") for article in range(len(rows))
    )
    evidence = {
        "mean_k_delta": fmean(delta_k),
        "mean_v_delta": fmean(delta_v),
        "joint_improved_targets": sum(k > 0 and v > 0 for k, v in zip(delta_k, delta_v, strict=True)),
        "mean_k_delta_over_shuffled": fmean(null_k),
        "mean_v_delta_over_shuffled": fmean(null_v),
        "paired_document_bootstrap": bootstrap,
        "untreated_max_absolute_error": untreated_error,
    }
    evidence["gates"] = {
        "mean_k_delta": evidence["mean_k_delta"] >= GATES["mean_k_delta"],
        "mean_v_delta": evidence["mean_v_delta"] >= GATES["mean_v_delta"],
        "joint_improved_targets": evidence["joint_improved_targets"] >= GATES["joint_layers"],
        "bootstrap_lower": bootstrap["lower"] > 0,
        "null_k_delta": evidence["mean_k_delta_over_shuffled"] >= GATES["null_k_delta"],
        "null_v_delta": evidence["mean_v_delta_over_shuffled"] >= GATES["null_v_delta"],
        "untreated_equivalence": untreated_error <= GATES["untreated_tolerance"],
    }
    evidence["supported"] = all(evidence["gates"].values())
    evidence["baseline_replay_maximum_absolute_error"] = baseline_replay_error
    evidence["evidence"] = binding(path)
    return evidence


def compare(run: Path, protocol_path: Path, protocol_sha256: str) -> dict[str, Any]:
    protocol, samples = _protocol(protocol_path, protocol_sha256)
    result_path = run / "result.json"
    result = _json(result_path)
    _false_flags(result, "result")
    if (
        set(result) != {
            "schema", "protocol_sha256", "classification", "treated_targets",
            "untreated_targets", "fit_case_ids", "selection", "validation",
            "fit_provenance", "resource_observations", "probe_internal_only",
            "historically_exposed_train", *FLAGS,
        }
        or result.get("schema") != RESULT_SCHEMA
        or result.get("protocol_sha256") != protocol_sha256
        or result.get("treated_targets") != list(TREATED)
        or result.get("untreated_targets") != list(UNTREATED)
        or result.get("probe_internal_only") is not True
        or result.get("historically_exposed_train") is not True
    ):
        raise ProbeComparisonError("result metadata changed")
    rows = samples["rows"]
    audit_result = _json(_local_input(protocol_path, protocol["audit_result"], "audit_result"))
    mappings = _json(_local_input(protocol_path, protocol["frozen_mappings"], "frozen_mappings"))
    ids = {split: [row["case_id"] for row in rows if row["split"] == split] for split in ("fit", "selection", "validation")}
    if result.get("fit_case_ids") != ids["fit"]:
        raise ProbeComparisonError("FIT identity changed")
    computed = {}
    for split, fit_splits, accepted in (
        ("selection", ["fit"], mappings["inner_probe"]),
        ("validation", ["fit", "selection"], audit_result["outer_probe"]),
    ):
        section = result.get(split)
        if (
            not isinstance(section, dict)
            or set(section) != {
                "case_ids", "summary", "baseline_replay", "evidence"
            }
            or section.get("case_ids") != ids[split]
        ):
            raise ProbeComparisonError(f"{split} result inventory changed")
        evidence_path = run / f"{split}-evidence.json"
        _same_binding(section.get("evidence"), evidence_path, f"{split} evidence")
        computed[split] = _split(
            evidence_path, split=split, fit_splits=fit_splits,
            expected_ids=ids[split], protocol=protocol, accepted=accepted,
        )
        producer = section.get("summary")
        if not isinstance(producer, dict):
            raise ProbeComparisonError(f"{split} producer summary absent")
        for key in (
            "mean_k_delta", "mean_v_delta", "joint_improved_targets",
            "mean_k_delta_over_shuffled", "mean_v_delta_over_shuffled",
            "untreated_max_absolute_error",
        ):
            if abs(_finite(producer.get(key), f"producer {split} {key}") - float(computed[split][key])) > 1e-10:
                raise ProbeComparisonError(f"{split} producer arithmetic changed")
        producer_bootstrap = producer.get("paired_document_bootstrap")
        if not isinstance(producer_bootstrap, dict) or any(
            abs(_finite(producer_bootstrap.get(key), f"producer bootstrap {key}") - computed[split]["paired_document_bootstrap"][key]) > 1e-10
            for key in ("mean", "lower", "upper")
        ):
            raise ProbeComparisonError(f"{split} bootstrap changed")
        replay = section.get("baseline_replay")
        if (
            not isinstance(replay, dict)
            or replay.get("all_32_targets") is not True
            or replay.get("tolerance") != 1e-10
            or not 0 <= _finite(replay.get("maximum_absolute_error"), f"{split} replay") <= 1e-10
            or computed[split]["baseline_replay_maximum_absolute_error"] > 1e-10
            or abs(
                _finite(replay.get("maximum_absolute_error"), f"{split} replay")
                - computed[split]["baseline_replay_maximum_absolute_error"]
            ) > 1e-10
        ):
            raise ProbeComparisonError(f"{split} baseline replay changed")
        if producer.get("supported") is not computed[split]["supported"]:
            raise ProbeComparisonError(f"{split} supported flag changed")
    if result.get("fit_provenance") != {
        "fit_documents": 32,
        "refit_documents": 64,
        "samples_per_document": 8,
        "ridge_fraction": 0.01,
        "source_feature": "aligned_combined_k_then_v",
        "source_width": 2048,
        "target_width": 6144,
    }:
        raise ProbeComparisonError("fit/refit provenance changed")
    resources = result.get("resource_observations")
    if (
        not isinstance(resources, list)
        or len(resources) != 2
        or [row.get("stage") for row in resources if isinstance(row, dict)]
        != ["selection", "validation"]
    ):
        raise ProbeComparisonError("resource observation inventory changed")
    for row in resources:
        if not isinstance(row, dict) or set(row) != {
            "stage", "process_bytes", "allocated_bytes", "reserved_bytes",
            "peak_reserved_bytes",
        }:
            raise ProbeComparisonError("resource observation fields changed")
        numbers = []
        for key in (
            "process_bytes", "allocated_bytes", "reserved_bytes",
            "peak_reserved_bytes",
        ):
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ProbeComparisonError("resource observation value changed")
            numbers.append(value)
        if numbers[0] > 48 * 1024**3 or numbers[3] > 44 * 1024**3:
            raise ProbeComparisonError("resource observation exceeded fixed cap")
    classification = (
        "MULTISOURCE_PROBE_SUPPORTED"
        if all(computed[split]["supported"] for split in ("selection", "validation"))
        else "MULTISOURCE_PROBE_NOT_SUPPORTED"
    )
    if result.get("classification") != classification:
        raise ProbeComparisonError("producer classification changed")
    run_record = _json(run / "RUN.json")
    done = _json(run / "WORK-COMPLETE.json")
    cleanup = _json(run / "cleanup.json")
    _false_flags(run_record, "RUN")
    _false_flags(done, "DONE")
    if (
        (run / "FAILED.json").exists()
        or run_record.get("protocol_sha256") != protocol_sha256
        or done.get("protocol_sha256") != protocol_sha256
        or done.get("pid") != run_record.get("pid")
        or done.get("result_sha256") != sha(result_path)
        or cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    ):
        raise ProbeComparisonError("probe lifecycle changed")
    return {
        "schema": SCHEMA,
        "classification": classification,
        "protocol": binding(protocol_path),
        "result": binding(result_path),
        "postprocessor": binding(Path(__file__).resolve()),
        "splits": computed,
        "fixed_split_counts": {"fit": 32, "selection": 32, "validation": 64},
        "treated_targets": list(TREATED),
        "untreated_targets": list(UNTREATED),
        "probe_internal_only": True,
        "historically_exposed_train": True,
        **FLAGS,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = compare(args.run, args.protocol, args.protocol_sha256)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"classification": value["classification"], "output_sha256": sha(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
