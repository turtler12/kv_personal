from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent


def load_selector():
    spec = importlib.util.spec_from_file_location("qwen_extension_selector_tested", ROOT / "select_data.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_identity_extractors(tmp_path: Path) -> None:
    module = load_selector()
    value = {"article_sha256": "a" * 64, "candidate_article_sha256s": ["b" * 64, "invalid"], "source": [{"case_article_sha256": "c" * 64}]}
    assert module.article_identities(value) == {"a" * 64, "b" * 64, "c" * 64}
    path = tmp_path / "source.jsonl"
    path.write_text(json.dumps({"article_sha256": "a" * 64}) + "\n" + json.dumps({"article_sha256s": ["b" * 64]}) + "\n")
    assert module.identities_from_path(path) == {"a" * 64, "b" * 64}


def minimal_payload(module):
    rows = []
    for split, per in (("training", 64), ("candidate_validation", 8)):
        for bucket in module.BUCKETS:
            for stratum in module.STRATA:
                for index in range(per):
                    token = f"{split}:{bucket}:{stratum}:{index}"
                    rows.append({"id": token, "article_sha256": hashlib.sha256(token.encode()).hexdigest(), "study_split": split, "prefix_bucket": bucket, "granite_prefix_quantile_stratum": stratum, "render_checks": {"qwen3": {"prefix_tokens": 1}}})
    train = [row for row in rows if row["study_split"] == "training"]
    dev = [row for row in rows if row["study_split"] == "candidate_validation"]
    ordered_ids = sorted((row["id"] for row in train), key=lambda case_id: (hashlib.sha256(f"{module.SELECTION_SEED}:training-order:{case_id}".encode()).hexdigest(), case_id))
    order = [{"step": index, "epoch": 1, "case_id": case_id} for index, case_id in enumerate(ordered_ids, 1)]
    wrong = {}
    evidence = []
    for bucket in module.BUCKETS:
        bucket_rows = [row for row in dev if row["prefix_bucket"] == bucket]
        for index, row in enumerate(bucket_rows):
            donor = bucket_rows[(index + 1) % len(bucket_rows)]
            wrong[row["id"]] = donor["id"]
            evidence.append({"case_id": row["id"], "case_article_sha256": row["article_sha256"], "donor_case_id": donor["id"], "donor_article_sha256": donor["article_sha256"], "prefix_bucket": bucket, "method": "cyclic_next_within_bucket"})
    source_raw = 576 * 36 * 2048 * 4
    native_raw = 64 * 64 * 49159 * 4
    endpoint_raw = 278_282_560
    raw = source_raw + native_raw + endpoint_raw
    projection = {"source_capture_files": 576, "qwen_source_prefix_tokens": 576, "source_capture_raw_bytes": source_raw, "minimum_prefix_tokens": 1, "maximum_prefix_tokens": 1, "native_reference_files": 64, "native_reference_shape": [1, 64, 49159], "native_reference_raw_bytes": native_raw, "endpoint_checkpoint_files": 1, "endpoint_parameters": 69_079_040, "endpoint_checkpoint_raw_bytes": endpoint_raw, "optimizer_checkpoint_files": 0, "runtime_adamw_parameter_gradient_two_moment_bytes": 1_105_264_640, "new_tensor_files": 641, "new_tensor_raw_bytes": raw, "serialized_tensor_bytes_upper_bound": math.ceil(raw * 1.10) + 641 * (2 << 20)}
    exposure = {"accepted_fit_articles": 20, "accepted_fit_overlap": 0, "prior_generalization_articles": 64, "prior_generalization_overlap": 0, "all_recorded_studies_excluded": True}
    payload = {"schema": "qwen-granite-coverage-extension-data-availability-audit/v1", "selection_seed": module.SELECTION_SEED, "runtime_seed": module.RUNTIME_SEED, "candidate_training_cases": train, "candidate_validation_cases": dev, "training_order": order, "training_order_sha256": module.canonical(order), "wrong_source_ids": wrong, "wrong_source_evidence": evidence, "selection_chronology": ["candidate_validation", "training"], "explicit_exposure_checks": exposure, "storage_projection": projection, "source_prefix_tokens_total": 576, "projected_new_tensor_raw_bytes": raw, "availability_only": True, "model_forward_performed": False, "gpu_used": False, "network_used": False, **module.FLAGS}
    payload["payload_sha256"] = module.canonical(payload)
    return payload


def test_validation_accepts_exact_balanced_inventory() -> None:
    module = load_selector()
    module.validate_selection(minimal_payload(module))


@pytest.mark.parametrize("mutation", ["duplicate", "unbalanced", "scope", "order", "donor", "storage", "storage_missing", "storage_bool", "digest"])
def test_validation_fails_closed(mutation: str) -> None:
    module = load_selector()
    changed = copy.deepcopy(minimal_payload(module))
    if mutation == "duplicate":
        changed["candidate_validation_cases"][0]["article_sha256"] = changed["candidate_training_cases"][0]["article_sha256"]
    elif mutation == "unbalanced":
        changed["candidate_training_cases"][0]["granite_prefix_quantile_stratum"] = "q2"
    elif mutation == "scope":
        changed["gpu_used"] = True
    elif mutation == "order":
        changed["training_order"][0]["step"] = 2
    elif mutation == "donor":
        case_id = changed["candidate_validation_cases"][0]["id"]
        changed["wrong_source_ids"][case_id] = case_id
    elif mutation == "storage":
        changed["storage_projection"]["new_tensor_files"] = 640
    elif mutation == "storage_missing":
        del changed["storage_projection"]["new_tensor_raw_bytes"]
    elif mutation == "storage_bool":
        changed["storage_projection"]["source_capture_raw_bytes"] = True
    else:
        changed["payload_sha256"] = "0" * 64
    if mutation != "digest":
        changed["payload_sha256"] = module.canonical({key: value for key, value in changed.items() if key != "payload_sha256"})
    with pytest.raises(module.AuditError):
        module.validate_selection(changed)


def test_dependency_pins_are_current() -> None:
    module = load_selector()
    paths = {"coverage_prepare": module.RESULTS / "phi-granite-pure-kl-coverage-v1/prepare_data.py", "original_prepare": module.RESULTS / "phi-granite-natural-pilot-v1/prepare_data.py", "rendering": module.RESULTS / "phi-granite-natural-pilot-v1/mesh_rendering.py", "mesh_data": module.WORKSPACE / "research/router/research/real_kv_transfer/mesh_data.py", "exposure_closure": module.RESULTS / "olmo-granite-source-capacity-v1/next-data-audit-v1/exposure-closure-v1/exposure-closure-v1.json"}
    assert {name: module.binding(path)["sha256"] for name, path in paths.items()} == module.PINS
