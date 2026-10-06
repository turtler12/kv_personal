"""Frozen evaluation-only phase for the OLMo2-to-Granite route study."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback
from typing import Any, Mapping

CONFIG_SCHEMA = "olmo-granite-selected-layer-comparison-evaluation-config/v1"
RESULT_SCHEMA = "olmo-granite-selected-layer-comparison-evaluation-result/v1"
SEED = 2026100222
TIMEOUT = 1800
INNER_TIMEOUT = 1680
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 8192,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
SOURCE_IDENTITY = (
    "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84"
)
TARGET_IDENTITY = (
    "ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
)
TARGET_ARTIFACT = "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
LABELS = ("normalized_depth", "primary_monotone")
HELPER_IMPORT_ORDER = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_controls",
    "transfer_runtime",
    "selected_layer_training",
    "fit_probe",
)
HELPERS = set(HELPER_IMPORT_ORDER)
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "helpers",
    "fresh_dev_cases",
    "fresh_dev_acceptance",
    "capture_acceptance",
    "capture_result",
    "capture_physical_closure",
    "source_manifest",
    "training_acceptance",
    "training_result",
    "training_physical_closure",
    "initialization_acceptance",
    "initialization_result",
    "initialization_physical_closure",
    "calibration_acceptance",
    "calibration_result",
    "calibration_physical_closure",
    "primary_mapping",
    "normalized_depth_checkpoint",
    "normalized_depth_metadata",
    "primary_monotone_checkpoint",
    "primary_monotone_metadata",
    "normalized_depth_seeded_checkpoint",
    "normalized_depth_seeded_metadata",
    "normalized_depth_seeded_control_proof",
    "primary_monotone_seeded_checkpoint",
    "primary_monotone_seeded_metadata",
    "primary_monotone_seeded_control_proof",
    'baseline_training_acceptance',
    'baseline_training_result',
    'baseline_training_physical_closure',
    'baseline_evaluation_config',
    'baseline_evaluation_acceptance',
    'baseline_evaluation_result',
    'baseline_evaluation_physical_closure',
    'accepted_target_model_manifest',
    'checkpoint_stat_identities',
    "comparator",
    "manifest",
    "plan",
    "prospective_inputs",
    "plan_approval",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "models",
    "dimensions",
    "parity",
    "tensor_budget",
    "flags",
}
class EvaluationPhaseError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise EvaluationPhaseError("file binding fields changed")
    p = Path(str(value["path"]))
    if (
        not p.is_absolute()
        or not p.is_file()
        or p.is_symlink()
        or p.stat().st_size != value["bytes"]
        or sha256(p) != value["sha256"]
    ):
        raise EvaluationPhaseError(f"bound input changed: {p}")
    return p


def stat_check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise EvaluationPhaseError("file binding fields changed")
    p = Path(str(value["path"]))
    if (
        not p.is_absolute()
        or not p.is_file()
        or p.is_symlink()
        or p.stat().st_size != value["bytes"]
    ):
        raise EvaluationPhaseError(f"bound file identity changed: {p}")
    return p


def stat_identity(p: Path) -> dict[str, Any]:
    s = p.stat()
    return {
        "path": str(p),
        "bytes": s.st_size,
        "device": s.st_dev,
        "inode": s.st_ino,
        "mtime_ns": s.st_mtime_ns,
    }


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as f:
        f.write(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
        f.flush()
        os.fsync(f.fileno())


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise EvaluationPhaseError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_helpers(config: Mapping[str, Any]) -> dict[str, Any]:
    paths = {name: check(config["helpers"][name]) for name in HELPER_IMPORT_ORDER}
    for parent in reversed(list(dict.fromkeys(str(p.parent) for p in paths.values()))):
        if parent not in sys.path:
            sys.path.insert(0, parent)
    modules = {}
    for name in HELPER_IMPORT_ORDER:
        modules[name] = load_module(name, paths[name])
        if Path(str(modules[name].__file__)).resolve() != paths[name].resolve():
            raise EvaluationPhaseError(
                f"helper import resolved outside binding: {name}"
            )
    return modules


def prepare_output(output: Path) -> None:
    output.mkdir(parents=False, exist_ok=False)


def _false(record: Mapping[str, Any], label: str) -> None:
    for key, value in FLAGS.items():
        if record.get(key) is not value:
            raise EvaluationPhaseError(f"{label} {key} changed")


def same_content(left: Any, right: Mapping[str, Any]) -> bool:
    return isinstance(left, Mapping) and left.get("bytes") == right.get("bytes") and left.get("sha256") == right.get("sha256")


def read_bound(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = json.loads(check(config[name]).read_text())
    if not isinstance(value, dict):
        raise EvaluationPhaseError(f"{name} metadata is not an object")
    return value


def validate_acceptance(config: Mapping[str, Any], prefix: str, schema_prefix: str,
                        verdict: str) -> tuple[dict[str, Any], dict[str, Any]]:
    accepted = read_bound(config, prefix + "_acceptance")
    result = read_bound(config, prefix + "_result")
    physical = read_bound(config, prefix + "_physical_closure")
    if (accepted.get("schema") != schema_prefix + "-independent-acceptance/v1"
            or accepted.get("verdict") != verdict or accepted.get("approved") is not True
            or accepted.get("config_sha256") != result.get("config_sha256")
            or not same_content(accepted.get("result"), config[prefix + "_result"])
            or not same_content(accepted.get("physical_closure"), config[prefix + "_physical_closure"])
            or physical.get("schema") != schema_prefix + "-physical-closure/v1"
            or physical.get("config", {}).get("sha256") != result.get("config_sha256")
            or not same_content(physical.get("result"), config[prefix + "_result"])
            or physical.get("strict_zero_cleanup") is not True
            or physical.get("contains_tensors") is not False):
        raise EvaluationPhaseError(f"{prefix} lacks accepted physical closure")
    for value in (accepted, result, physical):
        _false(value, prefix)
    return result, physical


def validate_checkpoint_metadata(config: Mapping[str, Any], key: str,
                                 metadata_key: str, schema: str,
                                 label: str, step: int, mapping: str) -> dict[str, Any]:
    metadata = read_bound(config, metadata_key)
    basic = {"schema", "label", "step", "dimensions", "mapping", "seed",
             "checkpoint", "adapter_manifest", *FLAGS}
    expected = basic | ({"mapping_values"} if step == 0 and mapping == "primary_monotone" else {"objective"})
    if (set(metadata) != expected or metadata.get("schema") != schema
            or metadata.get("label") != label or metadata.get("step") != step
            or metadata.get("checkpoint") != config[key]
            or metadata.get("dimensions") != DIMENSIONS
            or metadata.get("mapping") != mapping
            or metadata.get("seed") != SEED
            or ((step != 0 or mapping == "normalized_depth") and metadata.get("objective") != "pure_kl")
            or (step == 0 and mapping == "primary_monotone" and metadata.get("mapping_values") != config["primary_mapping"])):
        raise EvaluationPhaseError(f"{metadata_key} lineage changed")
    _false(metadata, metadata_key)
    return metadata


def derive_checkpoint_anchor(
    config: Mapping[str, Any],
    baseline_evaluation_physical: Mapping[str, Any],
    training_physical: Mapping[str, Any],
    initialization_physical: Mapping[str, Any],
) -> dict[str, Any]:
    stat_keys = {"path", "bytes", "device", "inode", "mtime_ns"}

    def stat_row(value: Any, checkpoint: Mapping[str, Any], *, hashed: bool = False) -> dict[str, Any]:
        expected_keys = stat_keys | ({"sha256"} if hashed else set())
        if (not isinstance(value, Mapping) or set(value) != expected_keys
                or value.get("path") != checkpoint.get("path")
                or value.get("bytes") != checkpoint.get("bytes")
                or any(type(value.get(key)) is not int or value[key] <= 0
                       for key in stat_keys - {"path"})
                or (hashed and value.get("sha256") != checkpoint.get("sha256"))):
            raise EvaluationPhaseError("accepted checkpoint stat provenance changed")
        return {key: value[key] for key in stat_keys}

    def matching(rows: Any, checkpoint: Mapping[str, Any], *, hashed: bool = False) -> dict[str, Any]:
        if not isinstance(rows, list):
            raise EvaluationPhaseError("accepted checkpoint stat inventory changed")
        matches = [row for row in rows if isinstance(row, Mapping)
                   and row.get("path") == checkpoint.get("path")]
        if len(matches) != 1:
            raise EvaluationPhaseError("accepted checkpoint stat path is not unique")
        return stat_row(matches[0], checkpoint, hashed=hashed)

    if (baseline_evaluation_physical.get("historical_checkpoint_files_rehashed") != 0
            or training_physical.get("endpoint") != config["primary_monotone_checkpoint"]
            or initialization_physical.get("historical_tensor_files_rehashed") != 0):
        raise EvaluationPhaseError("accepted checkpoint physical provenance changed")
    baseline_rows = baseline_evaluation_physical.get("checkpoint_stat_identities")
    rows = [
        matching(baseline_rows, config["normalized_depth_checkpoint"]),
        stat_row(training_physical.get("endpoint_stat"), config["primary_monotone_checkpoint"]),
        matching(baseline_rows, config["normalized_depth_seeded_checkpoint"]),
        matching(initialization_physical.get("new_checkpoint_identities"),
                 config["primary_monotone_seeded_checkpoint"], hashed=True),
    ]
    if len({row["path"] for row in rows}) != 4:
        raise EvaluationPhaseError("accepted checkpoint paths are not distinct")
    return {
        "schema": "olmo-granite-selected-layer-comparison-evaluation-checkpoint-stat-anchors/v1",
        "files": rows,
        "historical_files_hashed": 0,
        "physical_closures": {
            name: {key: config[name + "_physical_closure"][key] for key in ("bytes", "sha256")}
            for name in ("baseline_evaluation", "training", "initialization")
        },
    }


def validate_prerequisites(config: Mapping[str, Any]) -> dict[str, Any]:
    # Every predecessor is accepted before any DEV source value or model import.
    training, training_physical = validate_acceptance(
        config,
        "training",
        "olmo-granite-selected-layer-training",
        "ACCEPT_VALID_SELECTED_LAYER_TRAINING_PHASE",
    )
    baseline, baseline_physical = validate_acceptance(
        config,
        "baseline_training",
        "olmo-granite-route-training",
        "ACCEPT_VALID_ROUTE_TRAINING_PHASE",
    )
    baseline_evaluation, baseline_evaluation_physical = validate_acceptance(
        config,
        "baseline_evaluation",
        "olmo-granite-route-evaluation",
        "ACCEPT_VALID_ROUTE_EVALUATION_PHASE",
    )
    baseline_evaluation_config = read_bound(config, "baseline_evaluation_config")
    initialization, initialization_physical = validate_acceptance(
        config,
        "initialization",
        "olmo-granite-selected-layer-initialization",
        "ACCEPT_VALID_MAP_SPECIFIC_INITIALIZATION",
    )
    calibration, calibration_physical = validate_acceptance(
        config,
        "calibration",
        "olmo-granite-selected-layer-calibration",
        "ACCEPT_VALID_TRAIN_ONLY_LAYER_CALIBRATION",
    )
    capture, capture_physical = validate_acceptance(
        config,
        "capture",
        "olmo-granite-selected-layer-source-capture",
        "ACCEPT_VALID_SELECTED_LAYER_SOURCE_CAPTURE",
    )
    if (
        training.get("schema") != "olmo-granite-selected-layer-training-result/v1"
        or training.get("updates") != 2048
        or training.get("fresh_optimizer") is not True
        or training.get("training_performed") is not True
        or training.get("evaluation_performed") is not False
        or not same_content(training.get("endpoint"), config["primary_monotone_metadata"])
        or training_physical.get("new_endpoint_files_rehashed") != 1
        or training_physical.get("source_files_statted") != 2048
        or training_physical.get("historical_source_files_rehashed") != 0
        or baseline.get("updates") != 2048
        or baseline.get("evaluation_performed") is not False
        or not same_content(baseline.get("endpoint"), config["normalized_depth_metadata"])
        or baseline_evaluation.get("dev_evaluation_performed") is not True
        or config["baseline_evaluation_config"]["sha256"] != baseline_evaluation.get("config_sha256")
        or not same_content(
            baseline_evaluation_config.get("seeded_untrained_checkpoint"),
            config["normalized_depth_seeded_checkpoint"],
        )
        or not same_content(
            baseline_evaluation_config.get("seeded_untrained_metadata"),
            config["normalized_depth_seeded_metadata"],
        )
        or not same_content(
            baseline_evaluation_config.get("seeded_control_proof"),
            config["normalized_depth_seeded_control_proof"],
        )
        or baseline_evaluation_physical.get("historical_checkpoint_files_rehashed") != 0
        or initialization.get("mapping") != "primary_monotone"
        or initialization.get("mapping_sha256") != canonical(config["primary_mapping"])
        or calibration.get("mapping", {}).get("source_by_target") != config["primary_mapping"]
        or calibration_physical.get("contains_tensors") is not False
    ):
        raise EvaluationPhaseError("accepted candidate lineage changed")

    data = read_bound(config, "fresh_dev_cases")
    fresh_acceptance = read_bound(config, "fresh_dev_acceptance")
    if (
        data.get("schema") != "olmo-granite-selected-layer-fresh-dev-preparation/v1"
        or fresh_acceptance.get("schema")
        != "olmo-granite-selected-layer-fresh-dev-independent-acceptance/v1"
        or fresh_acceptance.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or fresh_acceptance.get("approved") is not True
        or fresh_acceptance.get("final_dev_frozen") is not True
        or fresh_acceptance.get("cases") != 64
        or not same_content(fresh_acceptance.get("candidate"), config["fresh_dev_cases"])
        or fresh_acceptance.get("ordered_case_ids_sha256") != data.get("case_ids_sha256")
        or data.get("final_dev_frozen") is not False
        or data.get("availability_only") is not True
        or data.get("selection_outcome_blind") is not True
        or data.get("source_or_native_values_loaded") is not False
    ):
        raise EvaluationPhaseError("fresh DEV freeze changed")
    dev = data.get("cases")
    if (
        not isinstance(dev, list)
        or len(dev) != 64
        or [row.get("id") for row in dev] != data.get("case_ids")
        or canonical(data.get("case_ids")) != data.get("case_ids_sha256")
        or len({row.get("article_sha256") for row in dev}) != 64
        or any(row.get("study_split") != "candidate_validation" for row in dev)
        or any(
            sum(row.get("prefix_bucket") == bucket for row in dev) != 32
            for bucket in ("approximately-256", "approximately-512")
        )
    ):
        raise EvaluationPhaseError("fresh DEV inventory changed")

    source_manifest = read_bound(config, "source_manifest")
    rows = source_manifest.get("records")
    if (
        source_manifest.get("schema")
        != "olmo-granite-selected-layer-source-combined-manifest/v1"
        or not isinstance(rows, list)
        or len(rows) != 64
        or [row.get("case_id") for row in rows] != data["case_ids"]
        or any(row.get("study_split") != "candidate_validation" for row in rows)
        or capture.get("total_cases") != 64
        or capture.get("source_only") is not True
        or capture.get("recipient_forward_performed") is not False
        or not same_content(capture.get("combined_manifest"), config["source_manifest"])
        or capture_physical.get("new_tensor_bindings") != [row.get("file") for row in rows]
        or capture_physical.get("new_tensor_files_rehashed") != 64
        or capture_physical.get("historical_files_rehashed") != 0
    ):
        raise EvaluationPhaseError("accepted fresh DEV source capture changed")
    source_by_id = {row["case_id"]: row for row in rows}

    donor = data.get("wrong_source_ids")
    expected: dict[str, str] = {}
    for bucket in ("approximately-256", "approximately-512"):
        ids = [row["id"] for row in dev if row["prefix_bucket"] == bucket]
        expected.update(
            {case_id: ids[(index + 1) % len(ids)] for index, case_id in enumerate(ids)}
        )
    if not isinstance(donor, Mapping) or donor != expected or set(donor.values()) != set(source_by_id):
        raise EvaluationPhaseError("wrong-source permutation changed")
    cases_by_id = {row["id"]: row for row in dev}
    for evidence in data.get("wrong_source_evidence", []):
        case = cases_by_id[evidence["case_id"]]
        other = cases_by_id[donor[case["id"]]]
        if (
            evidence.get("donor_case_id") != other["id"]
            or evidence.get("method") != "cyclic_next_within_bucket_in_frozen_dev_order"
            or evidence.get("prefix_bucket") != case["prefix_bucket"]
            or evidence.get("case_article_sha256") != case["article_sha256"]
            or evidence.get("donor_article_sha256") != other["article_sha256"]
            or case["article_sha256"] == other["article_sha256"]
        ):
            raise EvaluationPhaseError("wrong-source evidence changed")

    metadata = {
        "normalized_depth": validate_checkpoint_metadata(
            config,
            "normalized_depth_checkpoint",
            "normalized_depth_metadata",
            "olmo-granite-route-training-checkpoint/v1",
            "endpoint-02048",
            2048,
            "normalized_depth",
        ),
        "primary_monotone": validate_checkpoint_metadata(
            config,
            "primary_monotone_checkpoint",
            "primary_monotone_metadata",
            "olmo-granite-selected-layer-training-checkpoint/v1",
            "endpoint-primary-monotone-02048",
            2048,
            "primary_monotone",
        ),
        "normalized_depth_seeded": validate_checkpoint_metadata(
            config,
            "normalized_depth_seeded_checkpoint",
            "normalized_depth_seeded_metadata",
            "olmo-granite-adapter-fit-checkpoint/v1",
            "seeded-untrained",
            0,
            "normalized_depth",
        ),
        "primary_monotone_seeded": validate_checkpoint_metadata(
            config,
            "primary_monotone_seeded_checkpoint",
            "primary_monotone_seeded_metadata",
            "olmo-granite-selected-layer-initialization-checkpoint/v1",
            "seeded-untrained",
            0,
            "primary_monotone",
        ),
    }
    if (
        not same_content(initialization.get("seeded_control"), config["primary_monotone_seeded_metadata"])
        or initialization_physical.get("historical_tensor_files_rehashed") != 0
    ):
        raise EvaluationPhaseError("mapping-matched seeded control lineage changed")
    seeded_proofs = {
        "normalized_depth": read_bound(config, "normalized_depth_seeded_control_proof"),
        "primary_monotone": read_bound(config, "primary_monotone_seeded_control_proof"),
    }
    for mapping, seeded_proof in seeded_proofs.items():
        if (
            seeded_proof.get("mapping") != mapping
            or (mapping == "primary_monotone" and seeded_proof.get("mapping_sha256") != canonical(config["primary_mapping"]))
            or seeded_proof.get("seed") != SEED
            or seeded_proof.get("pre_initialization_state_equal") is not True
            or seeded_proof.get("storage_aliased") is not False
            or seeded_proof.get("original_normalization_preserved") is not True
        ):
            raise EvaluationPhaseError(f"{mapping} seeded control proof changed")

    anchor = read_bound(config, "checkpoint_stat_identities")
    keys = (
        "normalized_depth_checkpoint",
        "primary_monotone_checkpoint",
        "normalized_depth_seeded_checkpoint",
        "primary_monotone_seeded_checkpoint",
    )
    anchored = anchor.get("files")
    expected_anchor = derive_checkpoint_anchor(
        config, baseline_evaluation_physical, training_physical, initialization_physical
    )
    if (
        anchor != expected_anchor
        or anchor.get("schema")
        != "olmo-granite-selected-layer-comparison-evaluation-checkpoint-stat-anchors/v1"
        or anchor.get("historical_files_hashed") != 0
        or not isinstance(anchored, list)
        or len(anchored) != 4
        or [row.get("path") for row in anchored] != [config[key]["path"] for key in keys]
    ):
        raise EvaluationPhaseError("checkpoint stat anchors changed")
    checkpoint_stats = dict(zip(keys, anchored))
    for key in keys:
        if checkpoint_stats[key] != stat_identity(stat_check(config[key])):
            raise EvaluationPhaseError("current checkpoint stat identity changed")

    model_manifest = read_bound(config, "accepted_target_model_manifest")
    if not same_content(training.get("model_before"), config["accepted_target_model_manifest"]):
        raise EvaluationPhaseError("accepted Granite parameter manifest changed")
    for name, value in (
        ("fresh DEV", data),
        ("fresh DEV acceptance", fresh_acceptance),
        ("capture", capture),
        ("capture closure", capture_physical),
        ("training", training),
        ("training closure", training_physical),
        ("baseline training", baseline),
        ("baseline closure", baseline_physical),
        ("baseline evaluation", baseline_evaluation),
        ("baseline evaluation closure", baseline_evaluation_physical),
        ("initialization", initialization),
        ("initialization closure", initialization_physical),
        ("calibration", calibration),
        ("calibration closure", calibration_physical),
        ("normalized-depth seeded control", seeded_proofs["normalized_depth"]),
        ("primary-monotone seeded control", seeded_proofs["primary_monotone"]),
    ):
        _false(value, name)
    return {
        "data": data,
        "dev": dev,
        "source_by_id": source_by_id,
        "donor": donor,
        "metadata": metadata,
        "accepted_model_manifest": model_manifest,
        "checkpoint_stats": checkpoint_stats,
    }

def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str
) -> dict[str, Any]:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or sha256(path) != claimed
    ):
        raise EvaluationPhaseError("config contract or SHA changed")
    if (
        config.get("worker_id") != "h100"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("dimensions") != DIMENSIONS
        or config.get("flags") != FLAGS
    ):
        raise EvaluationPhaseError("fixed evaluation contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != {
        "driver",
        "launcher",
    }:
        raise EvaluationPhaseError("helper/code inventory changed")
    for record in [
        *config["helpers"].values(),
        *config["code"].values(),
        config["fresh_dev_cases"],
        config["fresh_dev_acceptance"],
        config["capture_acceptance"],
        config["capture_result"],
        config["capture_physical_closure"],
        config["source_manifest"],
        config["training_acceptance"],
        config["training_result"],
        config["training_physical_closure"],
        config["initialization_acceptance"],
        config["initialization_result"],
        config["initialization_physical_closure"],
        config["calibration_acceptance"],
        config["calibration_result"],
        config["calibration_physical_closure"],
        config["normalized_depth_metadata"],
        config["primary_monotone_metadata"],
        config["normalized_depth_seeded_metadata"],
        config["normalized_depth_seeded_control_proof"],
        config["primary_monotone_seeded_metadata"],
        config["primary_monotone_seeded_control_proof"],
        config['baseline_training_acceptance'],
        config['baseline_training_result'],
        config['baseline_training_physical_closure'],
        config['baseline_evaluation_config'],
        config['baseline_evaluation_acceptance'],
        config['baseline_evaluation_result'],
        config['baseline_evaluation_physical_closure'],
        config['accepted_target_model_manifest'],
        config['checkpoint_stat_identities'],
        config["comparator"],
        config["manifest"],
        config["plan"],
        config["prospective_inputs"],
        config["plan_approval"],
    ]:
        check(record)
    for name in (
        "normalized_depth_checkpoint",
        "primary_monotone_checkpoint",
        "normalized_depth_seeded_checkpoint",
        "primary_monotone_seeded_checkpoint",
    ):
        stat_check(config[name])
    approval = read_bound(config, "plan_approval")
    if (
        approval.get("schema")
        != "olmo-granite-selected-layer-prospective-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_SELECTED_LAYER_STUDY_PLAN"
        or approval.get("approved") is not True
        or not same_content(approval.get("plan"), config["plan"])
        or not same_content(
            approval.get("prospective_inputs"), config["prospective_inputs"]
        )
    ):
        raise EvaluationPhaseError("prospective plan approval changed")
    _false(approval, "prospective plan approval")
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise EvaluationPhaseError("active driver is not bound")
    if (
        config.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/olmo-granite-selected-layer-comparison-v1/evaluation-v1/attempt-v1"
    ):
        raise EvaluationPhaseError("evaluation output root changed")
    if config.get("cuda") != {
        "device": "cuda:0",
        "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "protected_pid": 68068,
        "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30,
        "process_ceiling_bytes": 43 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise EvaluationPhaseError("CUDA resource contract changed")
    if config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769,
        "inode": 30718008,
    }:
        raise EvaluationPhaseError("lock contract changed")
    if config.get("models") != {
        "source": {
            "identity": SOURCE_IDENTITY,
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "target": {
            "identity": TARGET_IDENTITY,
            "artifact_manifest_sha256": TARGET_ARTIFACT,
            "load_dtype": "bfloat16",
            "execution_dtype": "float32",
        },
    }:
        raise EvaluationPhaseError("model contract changed")
    if config.get("parity") != {
        "kl_maximum": 1e-5,
        "nll_delta_maximum": 1e-4,
        "argmax_matches": 64,
    }:
        raise EvaluationPhaseError("parity contract changed")
    if config.get("tensor_budget") != {
        "native_reference_bytes_maximum": 1 << 30,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise EvaluationPhaseError("tensor budget changed")
    return validate_prerequisites(config)


def load_source(record: Mapping[str, Any], torch: Any) -> Mapping[str, Any]:
    p = stat_check(record["file"])
    before = stat_identity(p)
    if before != record.get("stat_identity"):
        raise EvaluationPhaseError("source stat identity changed")
    payload = torch.load(p, map_location="cpu", weights_only=True)
    if stat_identity(p) != before:
        raise EvaluationPhaseError("source changed during load")
    expected = "olmo-granite-selected-layer-source-capture/v1"
    source = payload.get("source")
    if (
        payload.get("schema") != expected
        or payload.get("case_id") != record.get("case_id")
        or payload.get("source_geometry") != record.get("source_geometry")
        or payload.get("article_sha256") != record.get("article_sha256")
        or canonical(payload.get("prefix_ids")) != record.get("prefix_ids_sha256")
        or getattr(source, "ndim", None) != 3
        or list(source.shape) != record.get("shape")
        or str(source.dtype) != record.get("dtype")
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise EvaluationPhaseError("source payload changed")
    return payload


def same_manifest_after_cpu_to_cuda(
    expected: Mapping[str, Any], observed: Mapping[str, Any]
) -> bool:
    manifest_keys = {"tensor_count", "finite", "tensors", "manifest_sha256"}
    tensor_keys = {
        "name",
        "shape",
        "count",
        "dtype",
        "device",
        "native_sha256",
        "finite",
    }
    if set(expected) != manifest_keys or set(observed) != manifest_keys:
        return False
    expected_count = expected.get("tensor_count")
    observed_count = observed.get("tensor_count")
    if (
        isinstance(expected_count, bool)
        or not isinstance(expected_count, int)
        or isinstance(observed_count, bool)
        or not isinstance(observed_count, int)
    ):
        return False
    expected_core = {key: expected[key] for key in manifest_keys - {"manifest_sha256"}}
    observed_core = {key: observed[key] for key in manifest_keys - {"manifest_sha256"}}
    if (
        expected.get("manifest_sha256") != canonical(expected_core)
        or observed.get("manifest_sha256") != canonical(observed_core)
        or expected_count != observed_count
        or expected.get("finite") is not True
        or observed.get("finite") is not True
        or not isinstance(expected.get("tensors"), list)
        or not isinstance(observed.get("tensors"), list)
        or len(expected["tensors"]) != expected_count
        or len(observed["tensors"]) != observed_count
    ):
        return False
    for expected_row, observed_row in zip(
        expected["tensors"], observed["tensors"], strict=True
    ):
        if (
            not isinstance(expected_row, Mapping)
            or not isinstance(observed_row, Mapping)
            or set(expected_row) != tensor_keys
            or set(observed_row) != tensor_keys
            or expected_row.get("device") != "cpu"
            or observed_row.get("device") != "cuda"
            or {key: expected_row[key] for key in tensor_keys - {"device"}}
            != {key: observed_row[key] for key in tensor_keys - {"device"}}
        ):
            return False
    return True


def load_adapter(
    config: Mapping[str, Any],
    label: str,
    mods: Mapping[str, Any],
    torch: Any,
    roster: Any,
    expected_stat: Mapping[str, Any],
) -> Any:
    key, metadata_key = {
        "normalized_depth": (
            "normalized_depth_checkpoint",
            "normalized_depth_metadata",
        ),
        "primary_monotone": ("primary_monotone_checkpoint", "primary_monotone_metadata"),
        "normalized_depth_seeded": (
            "normalized_depth_seeded_checkpoint",
            "normalized_depth_seeded_metadata",
        ),
        "primary_monotone_seeded": (
            "primary_monotone_seeded_checkpoint",
            "primary_monotone_seeded_metadata",
        ),
    }[label]
    mapping = "normalized_depth" if label.startswith("normalized_depth") else "primary_monotone"
    adapter_class = mods["selected_layer_training"].mapped_adapter_class(
        mods["mesh_adapter"].PositionAwareAdapter, mapping, torch
    )
    adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
    checkpoint_path = stat_check(config[key])
    before_stat = stat_identity(checkpoint_path)
    if before_stat != expected_stat:
        raise EvaluationPhaseError(f"{label} checkpoint stat identity changed")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if stat_identity(checkpoint_path) != before_stat:
        raise EvaluationPhaseError(f"{label} checkpoint changed during load")
    wanted = {
        "normalized_depth": ("endpoint-02048", 2048),
        "primary_monotone": ("endpoint-primary-monotone-02048", 2048),
        "normalized_depth_seeded": ("seeded-untrained", 0),
        "primary_monotone_seeded": ("seeded-untrained", 0),
    }[label]
    expected_schema = {
        "normalized_depth": "olmo-granite-route-training-checkpoint/v1",
        "primary_monotone": "olmo-granite-selected-layer-training-checkpoint/v1",
        "normalized_depth_seeded": "olmo-granite-adapter-fit-checkpoint/v1",
        "primary_monotone_seeded": "olmo-granite-selected-layer-initialization-checkpoint/v1",
    }[label]
    if (
        payload.get("schema") != expected_schema
        or (label != "primary_monotone_seeded" and payload.get("objective") != "pure_kl")
        or payload.get("label") != wanted[0]
        or payload.get("step") != wanted[1]
        or payload.get("dimensions") != DIMENSIONS
        or payload.get("mapping") != mapping
        or payload.get("seed") != SEED
        or not isinstance(payload.get("state_dict"), Mapping)
    ):
        raise EvaluationPhaseError(f"{label} checkpoint payload changed")
    if label == "primary_monotone_seeded" and payload.get("mapping_values") != config["primary_mapping"]:
        raise EvaluationPhaseError(f"{label} fixed mapping changed")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    adapter.to("cuda:0", dtype=torch.float32).eval().requires_grad_(False)
    expected = config[metadata_key]
    metadata = json.loads(check(expected).read_text())
    observed_manifest = mods["fit_probe"]._manifest(torch, roster, adapter)
    manifest_matches = (
        same_manifest_after_cpu_to_cuda(
            metadata["adapter_manifest"], observed_manifest
        )
        if label.endswith("_seeded")
        else observed_manifest == metadata["adapter_manifest"]
    )
    if not manifest_matches:
        raise EvaluationPhaseError(f"{label} adapter manifest changed")
    return adapter


def native_references(
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    runtime: Any,
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
) -> dict[str, Any]:
    refs = {}
    written = 0
    for index, case in enumerate(inputs["dev"]):
        rendered = mods["fit_probe"]._render(runtime, case, mods["mesh_rendering"])
        logits = None
        cpu = None
        try:
            logits = mods["transfer_runtime"].continuation_logits(
                runtime, rendered, purpose="frozen_native_full"
            )
            proof = mods["continuation_scoring"].validate_execution(
                runtime.trace,
                len(rendered["prefix_ids"]),
                rendered["continuation_ids"],
                execution_kind="native_full",
                prefix_ids=rendered["prefix_ids"],
                model_id="granite",
                purpose="frozen_native_full",
            )
            cpu = logits.detach().float().cpu()
            if (
                cpu.ndim != 3
                or list(cpu.shape[:2]) != [1, 64]
                or int(cpu.shape[2]) != 49159
                or int(runtime.model.config.vocab_size) != 49159
                or not bool(torch.isfinite(cpu).all())
                or len(rendered["target_ids"]) != 64
            ):
                raise EvaluationPhaseError("native reference logits changed")
            estimated = int(cpu.numel() * cpu.element_size()) + (2 << 20)
            if (
                written + estimated
                > config["tensor_budget"]["native_reference_bytes_maximum"]
                or shutil.disk_usage(out).free
                < estimated + config["tensor_budget"]["disk_reserve_bytes"]
            ):
                raise EvaluationPhaseError("native reference tensor budget changed")
            path = out / f"{index:02d}.pt"
            with path.open("xb") as stream:
                torch.save(
                    {
                        "schema": "olmo-granite-selected-layer-comparison-native-reference/v1",
                        "case_id": case["id"],
                        "article_sha256": case["article_sha256"],
                        "logits": cpu,
                        "target_ids": rendered["target_ids"],
                        "trace": list(runtime.trace),
                        "execution_proof": proof,
                    },
                    stream,
                )
            file = binding(path)
            written += file["bytes"]
            refs[case["id"]] = {
                "file": file,
                "logits": cpu,
                "target_ids_sha256": canonical(rendered["target_ids"]),
                "trace": list(runtime.trace),
                "execution_proof": proof,
                "shape": list(cpu.shape),
                "dtype": str(cpu.dtype),
            }
            append(
                resources,
                mods["fit_probe"].resource_row(
                    config,
                    mods["resource_guard"],
                    torch,
                    f"native-reference-{index + 1}",
                ),
            )
        finally:
            logits = cpu = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    if written > config["tensor_budget"]["native_reference_bytes_maximum"]:
        raise EvaluationPhaseError("native reference bytes changed")
    manifest = {
        "schema": "olmo-granite-selected-layer-comparison-native-reference-manifest/v1",
        "records": [
            {
                "case_id": case["id"],
                **{x: y for x, y in refs[case["id"]].items() if x != "logits"},
            }
            for case in inputs["dev"]
        ],
        "files": 64,
        "bytes": written,
        **FLAGS,
    }
    manifest_binding = write(out / "references.json", manifest)
    freeze = write(
        out / "NATIVE-REFERENCES-FROZEN.json",
        {
            "schema": "olmo-granite-selected-layer-comparison-native-references-frozen/v1",
            "manifest": manifest_binding,
            "cases": 64,
            "bytes": written,
            "candidate_evaluation_observed": False,
            **FLAGS,
        },
    )
    return {"rows": refs, "manifest": manifest_binding, "freeze": freeze}


def normalized_row(raw: Mapping[str, Any], bucket: str) -> dict[str, Any]:
    native = raw["arms"]["native_cached"]
    parity = native["parity"]
    native_metrics = native["metrics"]
    if (
        parity.get("passed") is not True
        or abs(parity.get("kl", float("inf"))) > 1e-5
        or abs(parity.get("nll_delta", float("inf"))) > 1e-4
        or parity.get("argmax_matches") != 64
    ):
        raise EvaluationPhaseError("native parity changed")
    arms = {
        "native_cached": {
            "kl": native_metrics["kl_native_to_arm"],
            "nll_delta": native_metrics["nll_delta"],
            "evidence": {
                key: value
                for key, value in native.items()
                if key not in {"metrics", "parity"}
            },
        }
    }
    for name in (
        "mapped_correct_source",
        "physical_source_zero",
        "within_bucket_wrong_source",
        "seeded_untrained",
    ):
        item = raw["arms"][name]
        metrics = item["metrics"]
        kl = metrics["kl_native_to_arm"]
        nll = metrics["nll_delta"]
        if (
            isinstance(kl, bool)
            or isinstance(nll, bool)
            or not isinstance(kl, (int, float))
            or not isinstance(nll, (int, float))
            or not math.isfinite(kl)
            or not math.isfinite(nll)
            or kl < -1e-5
        ):
            raise EvaluationPhaseError("evaluation metric changed")
        arms[name] = {
            "kl": kl,
            "nll_delta": nll,
            "evidence": {k: v for k, v in item.items() if k != "metrics"},
        }
    return {
        "case_id": raw["case_id"],
        "article_sha256": raw["article_sha256"],
        "bucket": bucket,
        "parity": parity,
        "arms": arms,
        **FLAGS,
    }


def evaluate_candidate(
    label: str,
    adapter: Any,
    untrained: Any,
    runtime: Any,
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    refs: Mapping[str, Any],
    out: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
    roster: Any,
) -> dict[str, Any]:
    rows = []
    path = out / f"{label}-measurements.jsonl"
    started = time.perf_counter()
    before = mods["fit_probe"]._manifest(torch, roster, adapter)
    before_binding = write(out / f"{label}-adapter-before.json", before)
    for index, case in enumerate(inputs["dev"]):
        correct = wrong = None
        try:
            correct = load_source(inputs["source_by_id"][case["id"]], torch)
            wrong_id = inputs["donor"][case["id"]]
            wrong = load_source(inputs["source_by_id"][wrong_id], torch)
            raw = mods["fit_probe"]._measure(
                runtime,
                case,
                {"cases": inputs["dev"]},
                {},
                {case["id"]: correct, wrong_id: wrong},
                refs,
                adapter,
                untrained,
                wrong_id,
                config,
                mods,
                torch,
            )
            row = normalized_row(raw, case["prefix_bucket"])
            row["candidate_mapping"] = label
            row["seeded_control_mapping"] = label
            row["seeded_control_checkpoint"] = dict(
                config[f"{label}_seeded_checkpoint"]
            )
            append(path, row)
            rows.append(row)
            append(
                resources,
                mods["fit_probe"].resource_row(
                    config, mods["resource_guard"], torch, f"case-{label}-{index + 1}"
                ),
            )
        finally:
            correct = wrong = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    after = mods["fit_probe"]._manifest(torch, roster, adapter)
    if after != before:
        raise EvaluationPhaseError(f"{label} adapter changed during evaluation")
    after_binding = write(out / f"{label}-adapter-after.json", after)
    return {
        "label": label,
        "rows": 64,
        "measurements": binding(path),
        "adapter_before": before_binding,
        "adapter_after": after_binding,
        "adapter_frozen": True,
        "evaluation_seconds": time.perf_counter() - started,
        "case_ids": [r["case_id"] for r in rows],
        **FLAGS,
    }


def evaluate_all_candidates(
    config: Mapping[str, Any],
    inputs: Mapping[str, Any],
    runtime: Any,
    native_rows: Mapping[str, Any],
    evaluation: Path,
    mods: Mapping[str, Any],
    torch: Any,
    resources: Path,
    roster: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    results: dict[str, Any] = {}
    controls: dict[str, Any] = {}
    for label in LABELS:
        control_label = f"{label}_seeded"
        untrained = load_adapter(
            config,
            control_label,
            mods,
            torch,
            roster,
            inputs["checkpoint_stats"][f"{control_label}_checkpoint"],
        )
        untrained_before = mods["fit_probe"]._manifest(torch, roster, untrained)
        untrained_before_binding = write(
            evaluation / f"{label}-seeded-untrained-before.json",
            untrained_before,
        )
        adapter = load_adapter(
            config,
            label,
            mods,
            torch,
            roster,
            inputs["checkpoint_stats"][f"{label}_checkpoint"],
        )
        append(
            resources,
            mods["fit_probe"].resource_row(
                config, mods["resource_guard"], torch, f"candidate-{label}-loaded"
            ),
        )
        results[label] = evaluate_candidate(
            label,
            adapter,
            untrained,
            runtime,
            config,
            inputs,
            native_rows,
            evaluation,
            mods,
            torch,
            resources,
            roster,
        )
        untrained_after = mods["fit_probe"]._manifest(torch, roster, untrained)
        if untrained_after != untrained_before:
            raise EvaluationPhaseError(
                f"{label} mapping-matched seeded control changed"
            )
        untrained_after_binding = write(
            evaluation / f"{label}-seeded-untrained-after.json",
            untrained_after,
        )
        controls[label] = {
            "mapping": label,
            "checkpoint": dict(config[f"{control_label}_checkpoint"]),
            "before": untrained_before_binding,
            "after": untrained_after_binding,
            "frozen": True,
            **FLAGS,
        }
        adapter.to("cpu")
        untrained.to("cpu")
        adapter = untrained = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        append(
            resources,
            mods["fit_probe"].resource_row(
                config, mods["resource_guard"], torch, f"candidate-{label}-complete"
            ),
        )
    return results, controls


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    inputs = validate_config(config, config_path, claimed)
    prepare_output(output)
    run = output
    write(
        run / "RUN.json",
        {
            "schema": "olmo-granite-selected-layer-comparison-evaluation-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
        },
    )
    mods = load_helpers(config)
    guard = mods["resource_guard"]
    admission = guard.resources(dict(config), admission=True)
    if admission["free_disk_bytes"] < sum(config["tensor_budget"].values()):
        raise EvaluationPhaseError("native reference budget would consume the disk reserve")
    write(
        run / "admission.json",
        {"schema": "olmo-granite-selected-layer-comparison-evaluation-admission/v1", **admission},
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise EvaluationPhaseError("CUDA environment changed")
    import torch
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / total, 0
    )
    write(
        run / "runtime-controls.json",
        {
            "schema": "olmo-granite-selected-layer-comparison-evaluation-runtime-controls/v1",
            "seed": SEED,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            **FLAGS,
        },
    )
    resources = run / "resources.jsonl"
    native_dir = run / "native"
    native_dir.mkdir()
    evaluation = run / "evaluation"
    evaluation.mkdir()
    runtime = adapter = untrained = None
    primary = None
    checkpoint_before = {
        name: stat_identity(stat_check(config[name]))
        for name in (
            "normalized_depth_checkpoint",
            "primary_monotone_checkpoint",
            "normalized_depth_seeded_checkpoint",
            "primary_monotone_seeded_checkpoint",
        )
    }
    if checkpoint_before != inputs["checkpoint_stats"]:
        raise EvaluationPhaseError("accepted checkpoint stat anchors changed")
    try:
        roster = mods["roster_runtime"]
        manifest = json.loads(check(config["manifest"]).read_text())
        runtime = mods["selected_layer_training"].build_bf16_runtime(
            manifest["models"]["granite"],
            torch=torch,
            transformers=transformers,
            rendering=mods["mesh_rendering"],
            roster=roster,
        )
        roster._validate_execution_domain(torch, runtime.model)
        if (
            runtime.identity != TARGET_IDENTITY
            or runtime.model_artifacts_sha256 != TARGET_ARTIFACT
        ):
            raise EvaluationPhaseError("Granite identity changed")
        model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        if model_before != inputs["accepted_model_manifest"]:
            raise EvaluationPhaseError("accepted Granite model manifest changed")
        write(run / "model-before.json", model_before)
        append(
            resources,
            mods["fit_probe"].resource_row(config, guard, torch, "target-model-loaded"),
        )
        native = native_references(
            config, inputs, runtime, native_dir, mods, torch, resources
        )
        append(
            resources,
            mods["fit_probe"].resource_row(
                config, guard, torch, "native-references-frozen"
            ),
        )
        results, controls = evaluate_all_candidates(
            config,
            inputs,
            runtime,
            native["rows"],
            evaluation,
            mods,
            torch,
            resources,
            roster,
        )
        model_after = mods["fit_probe"]._manifest(torch, roster, runtime.model)
        write(run / "model-after.json", model_after)
        if model_before != model_after:
            raise EvaluationPhaseError("Granite model changed")
        append(
            resources, mods["fit_probe"].resource_row(config, guard, torch, "completed")
        )
        gc.collect()
        cleanup = mods["fit_probe"]._cleanup(
            torch, roster, runtime, run / "cleanup.json"
        )
        runtime = None
        checkpoint_after = {
            name: stat_identity(stat_check(config[name])) for name in checkpoint_before
        }
        if checkpoint_after != checkpoint_before:
            raise EvaluationPhaseError("checkpoint identity changed during evaluation")
        checkpoint_identities = write(
            run / "checkpoint-identities.json",
            {
                "schema": "olmo-granite-selected-layer-comparison-evaluation-checkpoint-identities/v1",
                "before": checkpoint_before,
                "after": checkpoint_after,
                "unchanged": True,
                **FLAGS,
            },
        )
        inventory = write(
            run / "tensor-inventory.json",
            {
                "schema": "olmo-granite-selected-layer-comparison-evaluation-tensor-inventory/v1",
                "records": [
                    {"case_id": case["id"], "file": native["rows"][case["id"]]["file"]}
                    for case in inputs["dev"]
                ],
                "files": 64,
                "bytes": sum(row["file"]["bytes"] for row in native["rows"].values()),
                **FLAGS,
            },
        )
        result = {
            "schema": RESULT_SCHEMA,
            "config_sha256": claimed,
            "native_references": native["manifest"],
            "native_references_frozen": native["freeze"],
            "tensor_inventory": inventory,
            "checkpoint_identities": checkpoint_identities,
            "seeded_controls": controls,
            "evaluations": results,
            "resources": binding(resources),
            "model_before": binding(run / "model-before.json"),
            "model_after": binding(run / "model-after.json"),
            "cleanup": binding(run / "cleanup.json"),
            "strict_zero": cleanup["strict_zero"],
            "evaluation_rows": 128,
            "training_performed": False,
            "dev_evaluation_performed": True,
            **FLAGS,
        }
        rb = write(run / "result.json", result)
        write(
            run / "WORK-COMPLETE.json",
            {
                "schema": "olmo-granite-selected-layer-comparison-evaluation-work-complete/v1",
                "pid": os.getpid(),
                "completed_unix": time.time(),
                "config_sha256": claimed,
                "result": rb,
                "flags": FLAGS,
            },
        )
        return result
    except BaseException as error:
        primary = error
        try:
            write(
                run / "primary-error.json",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "traceback": traceback.format_exc(),
                    **FLAGS,
                },
            )
        except BaseException:
            pass
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        for value in (adapter, untrained):
            if value is not None:
                try:
                    value.to("cpu")
                except BaseException:
                    pass
        adapter = untrained = None
        gc.collect()
        if runtime is not None:
            try:
                mods["fit_probe"]._cleanup(
                    torch,
                    mods["roster_runtime"],
                    runtime,
                    run / "cleanup-error-state.json",
                )
            except BaseException as cleanup_error:
                try:
                    write(
                        run / "cleanup-error.json",
                        {
                            "error_type": type(cleanup_error).__name__,
                            "error_message": str(cleanup_error),
                            "primary_error": type(primary).__name__
                            if primary
                            else None,
                            **FLAGS,
                        },
                    )
                except BaseException:
                    pass


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    validate_config(config, config_path, claimed)
    imported = sorted(load_helpers(config))
    import torch

    if torch.cuda.is_initialized():
        raise EvaluationPhaseError("CPU validation initialized CUDA")
    return {
        "schema": "olmo-granite-selected-layer-comparison-evaluation-cpu-validation/v1",
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "imported_helpers": imported,
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def install_signal_handlers() -> dict[signal.Signals, Any]:
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {x: signal.getsignal(x) for x in signals}

    def stop(signum: int, _frame: Any) -> None:
        raise EvaluationPhaseError(f"received signal {signum}")

    for item in signals:
        signal.signal(item, stop)
    return previous


def restore_signal_handlers(previous: Mapping[signal.Signals, Any]) -> None:
    signal.setitimer(signal.ITIMER_REAL, 0)
    for item, handler in previous.items():
        signal.signal(item, handler)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--config-sha256", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--validate-only", action="store_true")
    a = p.parse_args()
    if a.validate_only:
        print(json.dumps(validate_only(a.config, a.config_sha256), sort_keys=True))
        return
    previous = install_signal_handlers()
    signal.setitimer(signal.ITIMER_REAL, INNER_TIMEOUT)
    try:
        execute(a.config, a.config_sha256, a.output)
    except BaseException as error:
        if a.output.is_dir() and not (a.output / "FAILED.json").exists():
            try:
                write(
                    a.output / "FAILED.json",
                    {
                        "schema": "olmo-granite-selected-layer-comparison-evaluation-failed/v1",
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                        "config_sha256": a.config_sha256,
                        **FLAGS,
                    },
                )
            except BaseException:
                pass
        raise
    finally:
        restore_signal_handlers(previous)


if __name__ == "__main__":
    main()
