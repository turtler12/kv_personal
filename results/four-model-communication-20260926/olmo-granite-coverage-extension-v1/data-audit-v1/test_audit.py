from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent


def load_audit():
    spec = importlib.util.spec_from_file_location("coverage_extension_audit_tested", ROOT / "audit.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_identity_extractor_supports_singular_plural_and_source_rows() -> None:
    module = load_audit()
    value = {
        "article_sha256": "a" * 64,
        "candidate_article_sha256s": ["b" * 64, "invalid"],
        "source": [{"case_article_sha256": "c" * 64}],
        "irrelevant_sha256": "d" * 64,
    }
    assert module.article_identities(value) == {"a" * 64, "b" * 64, "c" * 64}


def test_jsonl_identity_extraction(tmp_path: Path) -> None:
    module = load_audit()
    path = tmp_path / "source.jsonl"
    path.write_text(json.dumps({"article_sha256": "a" * 64}) + "\n" + json.dumps({"article_sha256s": ["b" * 64]}) + "\n")
    assert module.identities_from_path(path) == {"a" * 64, "b" * 64}


def minimal_payload(module):
    rows = []
    for split, per in (("training", 256), ("candidate_validation", 8)):
        for bucket in module.BUCKETS:
            for q in module.STRATA:
                for index in range(per):
                    token = f"{split}:{bucket}:{q}:{index}"
                    digest = __import__("hashlib").sha256(token.encode()).hexdigest()
                    rows.append({"id": token, "article_sha256": digest, "study_split": split, "prefix_bucket": bucket, "granite_prefix_quantile_stratum": q})
    train = [r for r in rows if r["study_split"] == "training"]
    dev = [r for r in rows if r["study_split"] == "candidate_validation"]
    payload = {
        "schema": "olmo-granite-coverage-extension-data-availability-audit/v1",
        "selection_seed": module.SELECTION_SEED,
        "runtime_seed": module.RUNTIME_SEED,
        "candidate_training_cases": train,
        "candidate_training_count": 2048,
        "candidate_validation_cases": dev,
        "candidate_validation_count": 64,
        "source_capture_projection": {"total_prefix_tokens": 2112, "projected_tensor_bytes": 2112 * 32 * 8192 * 4},
        "source_prefix_tokens_total": 2112,
        "projected_source_capture_raw_bytes": 2112 * 32 * 8192 * 4,
        "availability_only": True,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        **module.FLAGS,
    }
    payload["payload_sha256"] = module.canonical(payload)
    return payload


def test_validation_accepts_exact_balanced_inventory() -> None:
    module = load_audit()
    module.validate_selection(minimal_payload(module))


@pytest.mark.parametrize("mutation", ["duplicate", "unbalanced", "scope", "digest"])
def test_validation_fails_closed(mutation: str) -> None:
    module = load_audit()
    payload = minimal_payload(module)
    changed = copy.deepcopy(payload)
    if mutation == "duplicate":
        changed["candidate_validation_cases"][0]["article_sha256"] = changed["candidate_training_cases"][0]["article_sha256"]
    elif mutation == "unbalanced":
        changed["candidate_training_cases"][0]["granite_prefix_quantile_stratum"] = "q2"
    elif mutation == "scope":
        changed["gpu_used"] = True
    elif mutation == "digest":
        changed["payload_sha256"] = "0" * 64
    if mutation != "digest":
        changed["payload_sha256"] = module.canonical({k: v for k, v in changed.items() if k != "payload_sha256"})
    with pytest.raises(module.AuditError):
        module.validate_selection(changed)


def test_dependency_pins_are_current() -> None:
    module = load_audit()
    paths = {
        "coverage_prepare": module.RESULTS / "phi-granite-pure-kl-coverage-v1/prepare_data.py",
        "original_prepare": module.RESULTS / "phi-granite-natural-pilot-v1/prepare_data.py",
        "rendering": module.RESULTS / "phi-granite-natural-pilot-v1/mesh_rendering.py",
        "mesh_data": module.WORKSPACE / "research/router/research/real_kv_transfer/mesh_data.py",
        "exposure_closure": module.RESULTS / "olmo-granite-source-capacity-v1/next-data-audit-v1/exposure-closure-v1/exposure-closure-v1.json",
    }
    assert {name: module.binding(path)["sha256"] for name, path in paths.items()} == module.PINS
