from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
PATH = HERE / "prepare_fresh_dev.py"
CALIBRATION = HERE / "calibration-v1"
SPEC = importlib.util.spec_from_file_location("prepare_fresh_dev_tested", PATH)
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def dump(path: Path, value: object) -> str:
    path.write_text(json.dumps(value, sort_keys=True))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows() -> list[dict[str, Any]]:
    made = []
    index = 0
    for bucket in module.BUCKETS:
        for stratum in module.STRATA:
            for _ in range(8):
                article = f"{index + 1000:064x}"
                made.append(
                    {
                        "id": f"case-{index:02d}",
                        "article_sha256": article,
                        "split": "dev",
                        "study_split": "candidate_validation",
                        "prefix_bucket": bucket,
                        "granite_prefix_quantile_stratum": stratum,
                        "render_checks": {
                            "olmo2": {"prefix_tokens": 300 + index},
                            "granite": {"prefix_tokens": 250 + index},
                        },
                    }
                )
                index += 1
    return made


def calibration_files(
    tmp_path: Path,
) -> tuple[Path, str, Path, str, Path, str, Path, str]:
    frozen = {
        "schema": module.MAP_SCHEMA,
        "mapping": {
            "source_by_target": [min(31, index * 32 // 40) for index in range(40)],
            "strategy": "monotone_maximum_sum",
            "source_layers": 32,
            "target_layers": 40,
            "train_documents": 32,
        },
        **module.FLAGS,
    }
    frozen_path = tmp_path / "FROZEN-MAPPING.json"
    frozen_sha = dump(frozen_path, frozen)
    frozen_binding = {
        "path": "/remote/FROZEN-MAPPING.json",
        "bytes": frozen_path.stat().st_size,
        "sha256": frozen_sha,
    }
    result = {
        "schema": module.RESULT_SCHEMA,
        "config_sha256": module.CALIBRATION_CONFIG_SHA256,
        "frozen_mapping": frozen_binding,
        "cases": 128,
        "target_prefix_forwards": 128,
        "suffix_forwards": 0,
        "tensor_files_created": 0,
        "training_performed": False,
        "dev_evaluation_performed": False,
        **module.FLAGS,
    }
    result_path = tmp_path / "result.json"
    result_sha = dump(result_path, result)
    physical = {
        "schema": module.PHYSICAL_SCHEMA,
        "verdict": module.PHYSICAL_VERDICT,
        "config": {"sha256": module.CALIBRATION_CONFIG_SHA256},
        "result": {
            "path": "/remote/result.json",
            "bytes": result_path.stat().st_size,
            "sha256": result_sha,
        },
        "source_files_statted": 128,
        "historical_source_files_rehashed": 0,
        "historical_tensor_files_rehashed": 0,
        "tensor_files_created": 0,
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        **module.FLAGS,
    }
    physical_path = tmp_path / "physical.json"
    physical_sha = dump(physical_path, physical)
    acceptance = {
        "schema": module.ACCEPTANCE_SCHEMA,
        "verdict": module.ACCEPTANCE_VERDICT,
        "approved": True,
        "config_sha256": module.CALIBRATION_CONFIG_SHA256,
        "result": {
            "path": "/local/result.json",
            "bytes": result_path.stat().st_size,
            "sha256": result_sha,
        },
        "physical_closure": {
            "path": "/local/physical.json",
            "bytes": physical_path.stat().st_size,
            "sha256": physical_sha,
        },
        **module.FLAGS,
    }
    acceptance_path = tmp_path / "acceptance.json"
    acceptance_sha = dump(acceptance_path, acceptance)
    return (
        acceptance_path, acceptance_sha, result_path, result_sha,
        physical_path, physical_sha, frozen_path, frozen_sha,
    )


def provenance_files(tmp_path: Path) -> tuple[Path, str, Path, str]:
    approval = HERE / "prospective-plan-review-v1.json"
    approval_sha = hashlib.sha256(approval.read_bytes()).hexdigest()
    paths = module.selection_paths()
    original = json.loads(paths["original_cases"].read_text())
    review = {
        "schema": "olmo-granite-selected-layer-fresh-dev-preparer-review/v1",
        "verdict": "APPROVE_METADATA_ONLY_FRESH_DEV_PREPARER",
        "approved": True,
        "preparer": module.binding(PATH),
        "tests": module.binding(Path(__file__)),
        "plan": module.binding(HERE / "PLAN.md"),
        "prospective_inputs": module.binding(HERE / "prospective-inputs-v1.json"),
        "prospective_plan_review": module.binding(approval),
        "dependencies": {
            name: module.binding(path) for name, path in paths.items()
        },
        "tokenizers": {
            alias: original["tokenizers"][alias] for alias in ("olmo2", "granite")
        },
        "parquet_files": original["corpus"]["pin"]["files"],
        **module.FLAGS,
    }
    review_path = tmp_path / "fresh-dev-preparer-review-v1.json"
    review_sha = dump(review_path, review)
    return approval, approval_sha, review_path, review_sha


def test_calibration_gate_binds_exact_accepted_map(tmp_path: Path) -> None:
    paths = calibration_files(tmp_path)
    observed = module.validate_calibration_gate(*paths)
    assert observed["primary_monotone_sha256"] == module.canonical(
        [min(31, index * 32 // 40) for index in range(40)]
    )
    changed = json.loads(paths[0].read_text())
    changed["approved"] = False
    changed_path = tmp_path / "changed.json"
    changed_sha = dump(changed_path, changed)
    with pytest.raises(module.PreparationError, match="not independently accepted"):
        module.validate_calibration_gate(changed_path, changed_sha, *paths[2:])


def test_actual_accepted_calibration_contract_and_validate_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    acceptance = CALIBRATION / "calibration-independent-acceptance-v1.json"
    result = CALIBRATION / "retrieved-calibration-v1/run-v1/result.json"
    physical = CALIBRATION / "calibration-physical-closure-v1.json"
    frozen = CALIBRATION / "retrieved-calibration-v1/run-v1/FROZEN-MAPPING.json"
    approval, approval_sha, review, review_sha = provenance_files(tmp_path)
    args = [
        "--calibration-acceptance", str(acceptance),
        "--calibration-acceptance-sha256",
        "809c708cf54df0b94f9047b4ea8ec8f9bd79a93a4086f26100e9c9d2fcc011f1",
        "--calibration-result", str(result),
        "--calibration-result-sha256",
        "a0b0a81325e14aaa76288fa7966cce82115de761fd1d96020b5130b7d339ca0e",
        "--calibration-physical-closure", str(physical),
        "--calibration-physical-closure-sha256",
        "eb0cb7e20592aa247a9fc41825caac1624e46f08f22a198be145d3aa054fa96c",
        "--frozen-map", str(frozen),
        "--frozen-map-sha256",
        "da8ad9c4f61c7734bc3c014fb38a6dd58a60da936f6a8434012a3c75baaf7319",
        "--plan-approval", str(approval),
        "--plan-approval-sha256", approval_sha,
        "--code-review", str(review),
        "--code-review-sha256", review_sha,
        "--validate-only",
    ]
    assert module.main(args) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["validated"] is True
    assert receipt["calibration"]["primary_monotone_sha256"] == (
        "66601e8fdf7a5d3b13538c491d2ae7dc8caded580397bbc77090ad52a42c00f5"
    )
    assert receipt["provenance"]["code_review"]["sha256"] == review_sha


def test_full_prepare_reaches_real_dependency_construction(tmp_path: Path) -> None:
    calibration_paths = calibration_files(tmp_path)
    calibration = module.validate_calibration_gate(*calibration_paths)
    approval, approval_sha, review, review_sha = provenance_files(tmp_path)
    provenance = module.validate_provenance(
        approval, approval_sha, review, review_sha
    )
    payload = module.prepare(
        calibration=calibration,
        provenance=provenance,
        selected_rows=rows(),
        exposure_override=({"f" * 64}, []),
    )
    assert payload["dependencies"]["selection_dependency_closure"]["dependencies"]["selector"]["sha256"] == module.binding(
        module.RESULTS / "phi-granite-pure-kl-coverage-v1/prepare_data.py"
    )["sha256"]
    assert payload["dependencies"]["plan"]["sha256"] == module.PLAN_SHA256
    assert payload["dependencies"]["code_review"]["sha256"] == review_sha
    output = tmp_path / "fresh-dev.json"
    module.write_once(output, payload)
    assert json.loads(output.read_text()) == payload


@pytest.mark.parametrize(
    ("asset", "message"),
    [
        ("selector", "reviewed selection dependency changed"),
        ("corpus_pin", "reviewed selection dependency changed"),
        ("tokenizer", "tokenizer pin changed"),
        ("parquet", "corpus parquet pin changed"),
    ],
)
def test_actual_selection_dependency_mutation_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    asset: str,
    message: str,
) -> None:
    approval, approval_sha, review, review_sha = provenance_files(tmp_path)
    provenance = module.validate_provenance(
        approval, approval_sha, review, review_sha
    )
    paths = module.selection_paths()
    original = json.loads(paths["original_cases"].read_text())
    if asset in paths:
        target = paths[asset]
    elif asset == "tokenizer":
        target = Path(original["tokenizers"]["olmo2"]["path"]) / "config.json"
    else:
        target = Path(original["corpus"]["pin"]["files"][0]["path"])
    read_regular = module.read_regular

    def changed(path: Path):
        raw, observed = read_regular(path)
        if path.resolve() == target.resolve():
            raw += b" "
            observed = {
                **observed,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        return raw, observed

    monkeypatch.setattr(module, "read_regular", changed)
    with pytest.raises(module.PreparationError, match=message):
        module.verify_selection_dependencies(provenance)


def test_gate_rejects_symlink(tmp_path: Path) -> None:
    paths = calibration_files(tmp_path)
    link = tmp_path / "map-link.json"
    link.symlink_to(paths[6])
    with pytest.raises(module.PreparationError, match="regular nonsymlink"):
        module.validate_calibration_gate(*paths[:6], link, paths[7])


def test_payload_is_balanced_deterministic_and_deranged() -> None:
    first = module.build_payload(
        rows(), exposed={"f" * 64}, exposure_inputs=[], quartile_proof={"frozen": True},
        calibration={"accepted": True}, dependencies={"fixed": True},
    )
    second = module.build_payload(
        list(reversed(rows())), exposed={"f" * 64}, exposure_inputs=[],
        quartile_proof={"frozen": True}, calibration={"accepted": True},
        dependencies={"fixed": True},
    )
    assert first == second
    assert all(value == 8 for bucket in first["counts"].values() for value in bucket.values())
    indexed = {row["id"]: row for row in first["cases"]}
    assert set(first["wrong_source_ids"]) == set(indexed)
    assert set(first["wrong_source_ids"].values()) == set(indexed)
    for case_id, donor_id in first["wrong_source_ids"].items():
        assert case_id != donor_id
        assert indexed[case_id]["prefix_bucket"] == indexed[donor_id]["prefix_bucket"]
        assert indexed[case_id]["article_sha256"] != indexed[donor_id]["article_sha256"]


@pytest.mark.parametrize("mutation", ["overlap", "balance", "split"])
def test_payload_rejects_invalid_fresh_dev(mutation: str) -> None:
    changed = rows()
    exposed = {"f" * 64}
    if mutation == "overlap":
        exposed.add(changed[0]["article_sha256"])
    elif mutation == "balance":
        changed[0]["granite_prefix_quantile_stratum"] = "q2"
    else:
        changed[0]["study_split"] = "training"
    with pytest.raises(module.PreparationError):
        module.build_payload(
            changed, exposed=exposed, exposure_inputs=[], quartile_proof={},
            calibration={}, dependencies={},
        )


def test_dynamic_exposure_inventory_includes_later_qwen_freeze(tmp_path: Path) -> None:
    current = tmp_path / "current"
    current.mkdir()
    qwen = tmp_path / "qwen-granite-coverage-extension-v1" / "data-v1"
    qwen.mkdir(parents=True)
    article = "a" * 64
    (qwen / "cases-v1.json").write_text(json.dumps({"article_sha256": article}))
    (current / "ignored.json").write_text(json.dumps({"article_sha256": "b" * 64}))
    found, inputs = module.exposure_inventory(tmp_path, current)
    assert found == {article, "b" * 64}
    assert len(inputs) == 2
    assert all(row["article_count"] == 1 for row in inputs)


def test_exposure_inventory_extracts_plural_and_donor_keys(tmp_path: Path) -> None:
    current = tmp_path / "current"
    current.mkdir()
    exposed = tmp_path / "study.json"
    identities = {"a" * 64, "b" * 64, "c" * 64}
    exposed.write_text(
        json.dumps(
            {
                "article_sha256s": ["a" * 64],
                "nested": {"donor_article_sha256": "b" * 64},
                "candidate_article_sha256s": ["c" * 64],
            }
        )
    )
    found, _ = module.exposure_inventory(tmp_path, current)
    assert found == identities


def test_exposure_inventory_fails_closed_on_invalid_json(tmp_path: Path) -> None:
    current = tmp_path / "current"
    current.mkdir()
    (tmp_path / "broken.json").write_text('{"article_sha256":')
    with pytest.raises(module.PreparationError, match="invalid JSON exposure"):
        module.exposure_inventory(tmp_path, current)


def test_exposure_inventory_fails_closed_on_read_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    current = tmp_path / "current"
    current.mkdir()
    broken = tmp_path / "unreadable.json"
    broken.write_text(json.dumps({"article_sha256": "a" * 64}))
    original = Path.read_bytes

    def fail_selected(path: Path) -> bytes:
        if path == broken:
            raise OSError("hostile read failure")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", fail_selected)
    with pytest.raises(module.PreparationError, match="cannot read exposure input"):
        module.exposure_inventory(tmp_path, current)


def test_actual_qwen_coverage_freeze_articles_are_extractable() -> None:
    path = (
        module.RESULTS
        / "qwen-granite-coverage-extension-v1/data-v1/cases-v1.json"
    )
    raw = path.read_bytes()
    found = module.identities_from_raw(path, raw)
    payload = json.loads(raw)
    expected = {
        row["article_sha256"]
        for row in [*payload["training_cases"], *payload["validation_cases"]]
    }
    assert len(expected) == 576
    assert expected <= found


def test_tensor_budget_matches_olmo_and_native_shapes() -> None:
    budget = module.tensor_budget(rows())
    tokens = sum(300 + index for index in range(64))
    assert budget["source_prefix_tokens"] == tokens
    assert budget["source_capture_raw_bytes"] == tokens * 32 * 8192 * 4
    assert budget["native_reference_raw_bytes"] == 64 * 64 * 49159 * 4
    assert budget["planned_tensor_files_to_stat"] == 128
    assert budget["historical_tensor_files_hashed"] == 0


def test_tensor_budget_fails_above_approved_source_cap() -> None:
    changed = rows()
    for row in changed:
        row["render_checks"]["olmo2"]["prefix_tokens"] = 20_000
    with pytest.raises(module.PreparationError, match="source tensor projection"):
        module.tensor_budget(changed)


def test_write_once_refuses_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "fresh-dev.json"
    module.write_once(output, {"schema": "test"})
    with pytest.raises(FileExistsError):
        module.write_once(output, {"schema": "changed"})
