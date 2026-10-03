from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
SPEC = importlib.util.spec_from_file_location("audit_prepare", HERE / "prepare_data.py")
assert SPEC is not None and SPEC.loader is not None
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def _payload() -> dict[str, Any]:
    return json.loads((HERE / "cases-v1.json").read_text())


def _rehash(payload: dict[str, Any]) -> None:
    payload["payload_sha256"] = prepare.canonical(
        {key: value for key, value in payload.items() if key != "payload_sha256"}
    )


def test_frozen_payload_is_new_train_only_balanced_and_render_bound() -> None:
    payload = _payload()
    historical: set[str] = set()
    for path in RESULTS.rglob("*"):
        if (not path.is_file() or path.is_symlink() or HERE in path.resolve().parents
                or path.suffix.lower() not in {".json", ".jsonl", ".md", ".py", ".txt"}):
            continue
        historical.update(prepare.ARTICLE_RE.findall(path.read_text(errors="strict")))
    prepare.validate_payload(payload, exposed=historical)
    assert len(payload["cases"]) == 32
    assert all(row["split"] == "train" and row["study_split"] == "training"
               for row in payload["cases"])
    assert all(row["render_checks"]["phi3"]["target_ids"]["count"] == 64
               for row in payload["cases"])
    assert all(row["render_checks"][alias]["geometry_sha256"]
               == prepare.canonical(row["render_checks"][alias]["geometry"])
               for row in payload["cases"] for alias in prepare.ALIASES)


def test_explicit_scale_and_phi_granite_cohorts_are_disjoint() -> None:
    payload = _payload()
    selected = {row["article_sha256"] for row in payload["cases"]}
    for relative in ("natural-scale-pilot-v1/cases-v1.json",
                     "phi-granite-natural-pilot-v1/cases-v1.json"):
        historical = json.loads((RESULTS / relative).read_text())
        assert not selected & {row["article_sha256"] for row in historical["cases"]}


@pytest.mark.parametrize("mutation", ["dev", "target", "half", "donor", "geometry", "capture"])
def test_validator_rejects_partition_target_balance_and_binding_drift(mutation: str) -> None:
    payload = _payload()
    row = payload["cases"][0]
    if mutation == "dev":
        row["split"] = "dev"
    elif mutation == "target":
        row["render_checks"]["phi3"]["target_ids"]["count"] = 63
    elif mutation == "half":
        row["phi_prefix_half"] = 2
    elif mutation == "donor":
        payload["wrong_source_ids"][row["id"]] = row["id"]
    elif mutation == "geometry":
        row["render_checks"]["qwen3"]["geometry_sha256"] = "0" * 64
    else:
        row["source_capture_declaration"]["source_alias"] = "phi3"
    _rehash(payload)
    with pytest.raises(prepare.DataError):
        prepare.validate_payload(payload)


def test_donor_mapping_is_a_within_bucket_derangement() -> None:
    payload = _payload()
    indexed = {row["id"]: row for row in payload["cases"]}
    for case_id, donor_id in payload["wrong_source_ids"].items():
        assert case_id != donor_id
        assert indexed[case_id]["prefix_bucket"] == indexed[donor_id]["prefix_bucket"]
    assert len(set(payload["wrong_source_ids"].values())) == 32


def test_exposed_scan_ignores_binary_tensor_files(tmp_path: Path) -> None:
    digest = "1" * 64
    (tmp_path / "row.json").write_text('{"article_sha256":"' + digest + '"}')
    (tmp_path / "capture.pt").write_bytes(b'"article_sha256":"' + digest.encode() + b'"')
    assert prepare.exposed_article_hashes(tmp_path) == {digest}


def test_provenance_self_hash_and_local_bindings_are_exact() -> None:
    provenance = json.loads((HERE / "provenance-v1.json").read_text())
    body = dict(provenance)
    observed = body.pop("provenance_sha256")
    assert observed == prepare.canonical(body)
    for key, path in (("cases", HERE / "cases-v1.json"),
                      ("code", HERE / "prepare_data.py"),
                      ("tests", HERE / "test_prepare_data.py")):
        assert provenance[key]["bytes"] == path.stat().st_size
        assert provenance[key]["sha256"] == prepare.file_sha256(path)
    assert provenance["outcome_blind"] is True
    assert provenance["model_inference_performed"] is False
    assert provenance["gpu_used"] is False
