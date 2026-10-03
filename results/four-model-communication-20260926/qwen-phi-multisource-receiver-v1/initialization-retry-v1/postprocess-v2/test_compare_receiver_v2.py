from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


HERE = Path(__file__).resolve().parent
RETRY = HERE.parent
PROTOCOL = RETRY / "protocol-gh200-v1.json"
RUN = RETRY / "retrieved-v1" / "gh200" / "run-v1"
PROTOCOL_SHA = "98df90e88c43feb41322560bba31739d753fbf202ea21e28da9fbb1eace83d98"
ORIGINAL_SHA = "4e321317ff50c0f325a124b4f11e215679a1d2378479cdfe46f39a5622a4fa16"


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_retry_artifacts_reproduce_original_failure_and_v2_success() -> None:
    original = load(RETRY / "upload-v1" / "compare_receiver.py", "receiver_original")
    repaired = load(HERE / "compare_receiver_v2.py", "receiver_v2")

    assert original.sha(RETRY / "upload-v1" / "compare_receiver.py") == ORIGINAL_SHA
    with pytest.raises(
        original.ReceiverComparisonError,
        match="protocol runtime contract changed",
    ):
        original.compare(RUN, PROTOCOL, PROTOCOL_SHA)

    result = repaired.compare(RUN, PROTOCOL, PROTOCOL_SHA)
    assert result["protocol"]["sha256"] == PROTOCOL_SHA
    assert result["original_postprocessor"]["sha256"] == ORIGINAL_SHA
    assert result["postprocessor"]["sha256"] == repaired.sha(
        HERE / "compare_receiver_v2.py"
    )
    assert result["decision"]["classification"] in {
        "MULTISOURCE_RECEIVER_RELATIVE_IMPROVEMENT_SUPPORTED",
        "MULTISOURCE_RECEIVER_NLL_TRADEOFF",
        "MULTISOURCE_RECEIVER_RELATIVE_IMPROVEMENT_NOT_SUPPORTED",
    }
    assert all(result[key] is False for key in repaired.FLAGS)


def test_v2_rejects_any_nonretry_protocol_digest() -> None:
    repaired = load(HERE / "compare_receiver_v2.py", "receiver_v2_wrong_sha")
    with pytest.raises(repaired.ReceiverComparisonError, match="protocol changed"):
        repaired.compare(RUN, PROTOCOL, "0" * 64)


def test_proof_digest_crosslinks_nested_and_flat_target_bindings() -> None:
    repaired = load(HERE / "compare_receiver_v2.py", "receiver_v2_proof")
    row = repaired._jsonl(
        RUN / "recipient/training/multisource/updates.jsonl"
    )[0]
    payload = repaired._json(RETRY / "upload-v1/cases-v1.json")
    case = {item["id"]: item for item in payload["cases"]}[row["case_id"]]
    rendered = case["render_checks"]["phi3"]
    proof = row["teacher_full_prefix_proof"]

    assert proof["target_ids_sha256"] != rendered["target_ids"]["sha256"]
    assert repaired._proof_targets_match_render(proof, rendered)
    mutated = {**proof, "target_ids": [*proof["target_ids"][:-1], 0]}
    assert not repaired._proof_targets_match_render(mutated, rendered)
