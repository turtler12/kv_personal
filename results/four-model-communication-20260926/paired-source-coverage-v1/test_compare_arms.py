from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "coverage_compare_test", HERE / "compare_arms.py"
)
assert spec and spec.loader
C = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = C
spec.loader.exec_module(C)


def write(path: Path, value: Any) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, list):
        path.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in value))
    else:
        path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }


class Scorer:
    @staticmethod
    def validate_rows(_p, _s, _t, rows):
        result = {}
        for row in rows:
            exact = row["generation_ids"] == row["gold_ids"] and row["stopped_with_eos"]
            row["_derived_generation"] = {"exact_eos": exact}
            result[(row["inventory"], row["case_id"], row["arm"], row["variant"])] = row
        assert len(result) == 384
        return result

    @classmethod
    def score_rows(cls, p, s, t, rows):
        indexed = cls.validate_rows(p, s, t, rows)
        return {
            "cases": [
                {
                    "case_id": case["id"],
                    "native_valid": True,
                    "native_full_parity": {"valid": True},
                    "R": indexed[("primary", case["id"], "mapped", "original")]["R"],
                }
                for case in s["cases"]
            ],
            "quality_certified": False,
            "promotion_allowed": False,
        }


class Runtime:
    @staticmethod
    def validate_runtime_row(row, token_case, *, expected_runtime):
        assert row["case_id"] == token_case["case_id"]
        if any(
            row["runtime_provenance"].get(k) != v for k, v in expected_runtime.items()
        ):
            raise ValueError("runtime provenance changed")


def rows(ids: list[str], arm: str, mode: str = "pass"):
    out = []
    for i, case_id in enumerate(ids):
        for inventory, measurement in (
            ("primary", "split_native"),
            ("primary", "mapped"),
            ("primary", "source_zero"),
            ("auxiliary", "full_native"),
            ("auxiliary", "zero_target"),
            ("auxiliary", "no_context"),
        ):
            for variant in ("original", "counterfactual"):
                exact = measurement in {"split_native", "full_native"}
                if measurement == "mapped":
                    exact = i < (16 if arm == "broad" else 8)
                    if mode == "answer_only" and arm == "broad":
                        exact = exact and variant == "original"
                if measurement == "source_zero":
                    exact = False
                out.append(
                    {
                        "inventory": inventory,
                        "case_id": case_id,
                        "arm": measurement,
                        "variant": variant,
                        "gold_ids": [1 if variant == "original" else 2],
                        "generation_ids": [1 if variant == "original" else 2]
                        if exact
                        else [9 + i],
                        "stopped_with_eos": exact,
                        "R": 0.1 if arm == "broad" else 0.0,
                    }
                )
    return out


def fit(
    tmp: Path,
    arm: str,
    pair_ids: list[str],
    old_ids: list[str],
    prepared: dict,
    old_positive: int,
    new_positive: int,
):
    root = tmp / f"train-{arm}-v1"
    root.mkdir()
    schedule = (
        (pair_ids * 4) if arm == "broad" else ([old_ids[i % 16] for i in range(116)])
    )
    updates = [
        {
            "step": i + 1,
            "case_id": case,
            "arm": arm,
            "optimizer_updates": 1,
            "grad_norm": 1.0,
        }
        for i, case in enumerate(schedule)
    ]
    margin = []
    old_seen = new_seen = 0
    for case_id in pair_ids:
        for variant in ("original", "counterfactual"):
            original = case_id in old_ids
            index = old_seen if original else new_seen
            positive = index < (old_positive if original else new_positive)
            if original:
                old_seen += 1
            else:
                new_seen += 1
            value = 0.25 if positive else -0.25
            margin.append(
                {
                    "case_id": case_id,
                    "variant": variant,
                    "margin": value,
                    "positive": positive,
                    "fully_satisfied": False,
                    "original_subset": original,
                    "trained_in_arm": arm == "broad" or original,
                }
            )

    def stats(selected):
        return (len(selected), sum(x["positive"] for x in selected), 0)

    old = [x for x in margin if x["original_subset"]]
    new = [x for x in margin if not x["original_subset"]]
    summary = {
        "directions": 58,
        "positive_margins": sum(x["positive"] for x in margin),
        "fully_satisfied_margins": 0,
        "original_subset_directions": 32,
        "original_subset_positive_margins": stats(old)[1],
        "original_subset_fully_satisfied_margins": 0,
        "new_subset_directions": 26,
        "new_subset_positive_margins": stats(new)[1],
        "new_subset_fully_satisfied_margins": 0,
        "untrained_case_count": 0 if arm == "broad" else 13,
    }
    capture_body = {
        "schema": "paired-source-coverage-capture-manifest/v1",
        "prepared_sha256": prepared["prepared_sha256"],
        "case_count": 29,
        "capture_count": 58,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    capture_manifest = write(
        tmp / "capture-manifest.json",
        {**capture_body, "manifest_sha256": C._canonical_sha256(capture_body)},
    )
    protocol = write(
        tmp / f"training-protocol-{arm}-v1.json",
        {
            "schema": "paired-source-coverage-training-protocol/v1",
            "arm": arm,
            "updates": 116,
            "quality_certified": False,
            "promotion_allowed": False,
            "inputs": {
                "parent_checkpoint": {
                    "path": "/remote/parent.pt",
                    "sha256": "5" * 64,
                    "bytes": 500,
                },
                "capture_manifest": {
                    **capture_manifest,
                    "path": "/remote/capture-manifest.json",
                },
            },
        },
    )
    checkpoint_sha = ("1" if arm == "broad" else "2") * 64
    checkpoint = {
        "path": f"/remote/train-{arm}-v1/endpoint.pt",
        "sha256": checkpoint_sha,
        "bytes": 100 if arm == "broad" else 101,
        "step": 116,
        "source_identity": "source",
        "target_identity": "target",
        "state_manifest": {"x": 1},
    }
    result = {
        "schema": "paired-source-coverage-training-stage-result/v1",
        "arm": arm,
        "training_protocol_sha256": protocol["sha256"],
        "plan_sha256": ("3" if arm == "broad" else "4") * 64,
        "parent_checkpoint_sha256": "5" * 64,
        "parent_checkpoint": {
            "path": "/remote/parent.pt",
            "sha256": "5" * 64,
            "bytes": 500,
        },
        "source_identity": "source",
        "target_identity": "target",
        "updates": 116,
        "training_rows": 116,
        "case_count": 29,
        "prepared_sha256": prepared["prepared_sha256"],
        "capture_manifest_sha256": C._canonical_sha256(capture_body),
        "train_margins": summary,
        "checkpoint": checkpoint,
        "adapter": {"state_manifest": {"x": 1}},
        "final_cleanup": {"allocated_after_cublas_clear": 0},
        "quality_certified": False,
        "promotion_allowed": False,
    }
    stage_result = write(root / "result.json", result)
    pid = 7000 if arm == "broad" else 7001
    evidence = {
        "stage_result": stage_result,
        "stage_done": write(
            root / "DONE.json",
            {
                "pid": pid,
                "protocol_sha256": protocol["sha256"],
                "result_sha256": stage_result["sha256"],
                "quality_certified": False,
                "promotion_allowed": False,
            },
        ),
        "stage_exit": write(
            root.with_suffix(".exit.json"),
            {
                "pid": pid,
                "protocol_sha256": protocol["sha256"],
                "returncode": 0,
                "driver_running": False,
                "error": None,
            },
        ),
        "stage_release": write(
            root.with_name(root.name + "-release.json"),
            {
                "pid": pid,
                "protocol_sha256": protocol["sha256"],
                "result_sha256": stage_result["sha256"],
                "checkpoint_sha256": checkpoint_sha,
                "gpu_lane_released": True,
                "quality_certified": False,
            },
        ),
        "training_protocol": protocol,
        "capture_manifest": capture_manifest,
        "training_rows": write(root / "training.jsonl", updates),
        "margin_rows": write(root / "train-margins.jsonl", margin),
    }
    return evidence


def fixture(tmp: Path, mode="pass", broad_new=23):
    dev = [f"dev-{i:02d}" for i in range(32)]
    pairs = [f"train-{i:02d}" for i in range(29)]
    old = pairs[:16]
    protocol = {"protocol_sha256": "a" * 64}
    selection = {"cases": [{"id": x} for x in dev]}
    tokenization = {
        "runtime": {"source_identity": "source", "target_identity": "target"},
        "cases": [{"case_id": x} for x in dev],
    }
    frozen = {}
    for name, value in (
        ("protocol", protocol),
        ("selection", selection),
        ("tokenization", tokenization),
    ):
        frozen[name] = write(tmp / f"{name}.json", value)
    plan = tmp / "PLAN.md"
    plan.write_text("plan\n")
    frozen["plan"] = {
        "path": str(plan.resolve()),
        "sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
        "bytes": plan.stat().st_size,
    }
    scorer = tmp / "scorer.py"
    scorer.write_text("# scorer\n")
    runtime = tmp / "runtime.py"
    runtime.write_text("# runtime\n")
    setattr(Scorer, "__file__", str(scorer))
    setattr(Runtime, "__file__", str(runtime))
    frozen["scorer"] = {
        "path": str(scorer.resolve()),
        "sha256": hashlib.sha256(scorer.read_bytes()).hexdigest(),
        "bytes": scorer.stat().st_size,
    }
    frozen["runtime_validate"] = {
        "path": str(runtime.resolve()),
        "sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
        "bytes": runtime.stat().st_size,
    }
    frozen["runtime_config"] = write(
        tmp / "runtime-config.json",
        {"models": {"phi3": {"artifact_manifest": {"manifest_sha256": "c" * 64}}}},
    )
    prepared_body = {
        "schema": "paired-source-coverage-prepared/v1",
        "pairs": [{"case_id": x} for x in pairs],
        "selection": {"repetition_case_ids": old},
        "schedules": {
            "broad": pairs * 4,
            "repetition": [old[i % 16] for i in range(116)],
        },
    }
    prepared = {**prepared_body, "prepared_sha256": C._canonical_sha256(prepared_body)}
    prepared_binding = write(tmp / "prepared.json", prepared)
    fits = {
        "broad": fit(tmp, "broad", pairs, old, prepared, 28, broad_new),
        "repetition": fit(tmp, "repetition", pairs, old, prepared, 28, 0),
    }
    for value in fits.values():
        value["prepared"] = prepared_binding
    evaluations = {}
    for ai, arm in enumerate(C.ARMS):
        pid = 9000 + ai
        stage_result = json.loads(Path(fits[arm]["stage_result"]["path"]).read_text())
        checkpoint = {
            key: stage_result["checkpoint"][key] for key in ("path", "sha256", "bytes")
        }
        inputs = {
            "checkpoint": checkpoint,
            "source_manifest": {"sha256": "f" * 64},
            "endpoint_result": dict(fits[arm]["stage_result"]),
            "endpoint_done": dict(fits[arm]["stage_done"]),
            "endpoint_exit": dict(fits[arm]["stage_exit"]),
            "endpoint_release": dict(fits[arm]["stage_release"]),
            "training_protocol": dict(fits[arm]["training_protocol"]),
        }
        ep = {
            "schema": "paired-source-coverage-evaluation-protocol/v1",
            "arm": arm,
            "expected_rows": 384,
            "training_allowed": False,
            "quality_certified": False,
            "promotion_allowed": False,
            "inputs": inputs,
            "checkpoint_expectation": {
                "arm": arm,
                "step": 116,
                "source_identity": stage_result["source_identity"],
                "target_identity": stage_result["target_identity"],
                "parent_checkpoint_sha256": stage_result["parent_checkpoint_sha256"],
                "training_protocol_sha256": stage_result["training_protocol_sha256"],
                "training_plan_sha256": stage_result["plan_sha256"],
                "prepared_sha256": stage_result["prepared_sha256"],
                "capture_manifest_sha256": stage_result["capture_manifest_sha256"],
            },
        }
        epb = write(tmp / f"{arm}-protocol.json", ep)
        plan_sha = str(ai + 4) * 64
        eplan = {
            "plan_sha256": plan_sha,
            "bindings": {
                "checkpoint": checkpoint,
                "protocol": epb,
                "runtime_measure.py": {"sha256": "e" * 64},
                "runtime_validate.py": dict(frozen["runtime_validate"]),
                "scorer.py": dict(frozen["scorer"]),
            },
            "runtime_views": {"config": dict(frozen["runtime_config"])},
            "paired_source_evaluation": {
                "arm": arm,
                "protocol_sha256": epb["sha256"],
                "capture_plan_sha256": "d" * 64,
                "expected_rows": 384,
            },
        }
        planb = write(tmp / f"{arm}-plan.json", eplan)
        rr = rows(dev, arm, mode)
        for row in rr:
            row.update(
                source_capture_manifest_sha256="f" * 64,
                capture_plan_sha256="d" * 64,
                plan_sha256=plan_sha,
                runtime_provenance={
                    "model_identity": "target",
                    "source_identity": "source",
                    "process_artifact_id": f"cuda-counterfactual-recipient-{pid}",
                    "process_artifact_sha256": plan_sha,
                    "checkpoint_sha256": checkpoint["sha256"],
                    "runtime_measure_sha256": "e" * 64,
                    "model_artifacts_sha256": "c" * 64,
                },
            )
        raw = write(tmp / f"{arm}-rows.jsonl", rr)
        report = Scorer.score_rows(protocol, selection, tokenization, rr)
        score = write(tmp / f"{arm}-score.json", report)
        result = {
            "schema": "paired-source-endpoint-evaluation-result/v1",
            "physical_rows": 384,
            "runtime_validations": 384,
            "score_sha256": score["sha256"],
            "raw_rows_sha256": raw["sha256"],
            "evaluated_checkpoint": {
                "arm": arm,
                "step": 116,
                "sha256": checkpoint["sha256"],
            },
            "checkpoint_step": 116,
            "checkpoint_arm": arm,
            "checkpoint_sha256": checkpoint["sha256"],
            "checkpoint_evidence": {
                "arm": arm,
                "step": 116,
                "sha256": checkpoint["sha256"],
                "bytes": checkpoint["bytes"],
                "state_manifest": {"x": 1},
                "endpoint_stage_result_sha256": inputs["endpoint_result"]["sha256"],
            },
            "adapter_frozen": {
                "before_state_manifest": {"x": 1},
                "after_state_manifest": {"x": 1},
                "identical": True,
            },
            "final_cleanup": {"allocated_after_cublas_clear": 0},
            "quality_certified": False,
            "promotion_allowed": False,
        }
        rb = write(tmp / f"{arm}-result.json", result)
        done = write(
            tmp / f"{arm}-DONE.json",
            {
                "pid": pid,
                "arm": arm,
                "protocol_sha256": epb["sha256"],
                "result_sha256": rb["sha256"],
                "quality_certified": False,
                "promotion_allowed": False,
            },
        )
        exitb = write(
            tmp / f"{arm}-exit.json",
            {
                "pid": pid,
                "returncode": 0,
                "error": None,
                "driver_running": False,
                "protocol_sha256": epb["sha256"],
                "quality_certified": False,
            },
        )
        release = write(
            tmp / f"{arm}-release.json",
            {
                "pid": pid,
                "protocol_sha256": epb["sha256"],
                "result_sha256": rb["sha256"],
                "checkpoint_sha256": checkpoint["sha256"],
                "gpu_lane_released": True,
            },
        )
        evaluations[arm] = {
            "protocol": epb,
            "evaluation_plan": planb,
            "result": rb,
            "done": done,
            "exit": exitb,
            "release": release,
            "raw_rows": raw,
            "score": score,
        }
    reference = Scorer.score_rows(protocol, selection, tokenization, rows(dev, "broad"))
    for row in reference["cases"][30:]:
        row["native_valid"] = False
    frozen["reference_score"] = write(tmp / "reference.json", reference)
    contract = {
        "schema": "paired-source-coverage-development-decision/v1",
        "defined_before_new_capture_or_training": True,
        "formal_arms": {"control": "repetition", "treatment": "broad"},
        "frozen_native_valid_case_ids": dev[:30],
        "gates": dict(C.EXPECTED_GATES),
        "study_plan": {"sha256": frozen["plan"]["sha256"]},
        "train_fit_diagnostic": {
            "original_subset_case_ids": old,
            "repetition_trained_subset_positive_margin_count_min": 28,
            "broad_original_subset_positive_margin_count_min": 28,
            "broad_new_subset_positive_margin_count_min": 23,
            "broad_full_positive_margin_count_min": 51,
        },
        "quality_certified": False,
        "promotion_allowed": False,
    }
    frozen["decision_contract"] = write(tmp / "contract.json", contract)
    return frozen, evaluations, fits


def test_full_replay_passes_only_all_dev_and_train_gates(tmp_path):
    frozen, evaluations, fits = fixture(tmp_path)
    capture = json.loads(Path(fits["broad"]["capture_manifest"]["path"]).read_text())
    assert fits["broad"]["capture_manifest"]["sha256"] != capture["manifest_sha256"]
    result = C.compare_arms(
        Scorer, Runtime, frozen=frozen, evaluations=evaluations, train_fit=fits
    )
    assert result["advance_larger_development"] is True
    assert result["pair_exact_eos"] == {"broad": 16, "repetition": 8, "gain": 8}
    assert result["train_fit_diagnostic"]["broad"]["new"]["positive_gt_zero"] == 23
    assert (
        result["train_fit_diagnostic"]["repetition"]["original"]["positive_gt_zero"]
        == 28
    )
    assert result["quality_certified"] is False and result["promotion_allowed"] is False


def test_answer_only_does_not_satisfy_pair_gate(tmp_path):
    frozen, evaluations, fits = fixture(tmp_path, mode="answer_only")
    result = C.compare_arms(
        Scorer, Runtime, frozen=frozen, evaluations=evaluations, train_fit=fits
    )
    assert result["pair_exact_eos"]["broad"] == 0
    assert result["advance_larger_development"] is False


def test_broad_new_subset_fit_is_independently_required(tmp_path):
    frozen, evaluations, fits = fixture(tmp_path, broad_new=22)
    result = C.compare_arms(
        Scorer, Runtime, frozen=frozen, evaluations=evaluations, train_fit=fits
    )
    assert result["criteria"]["broad_new_positive_23_of_26"] is False
    assert result["advance_larger_development"] is False


def test_both_train_fit_inputs_are_required(tmp_path):
    frozen, evaluations, fits = fixture(tmp_path)
    fits.pop("repetition")
    with pytest.raises(C.ComparisonError, match="both TRAIN"):
        C.compare_arms(
            Scorer, Runtime, frozen=frozen, evaluations=evaluations, train_fit=fits
        )


def test_swapped_evaluation_or_stage_result_is_rejected(tmp_path):
    frozen, evaluations, fits = fixture(tmp_path)
    swapped = dict(evaluations)
    swapped["broad"], swapped["repetition"] = swapped["repetition"], swapped["broad"]
    with pytest.raises(C.ComparisonError, match="provenance"):
        C.compare_arms(
            Scorer, Runtime, frozen=frozen, evaluations=swapped, train_fit=fits
        )
    fits["broad"]["stage_result"] = fits["repetition"]["stage_result"]
    with pytest.raises(C.ComparisonError, match="evaluated endpoint"):
        C.compare_arms(
            Scorer, Runtime, frozen=frozen, evaluations=evaluations, train_fit=fits
        )


def test_missing_or_drifted_training_lifecycle_is_rejected(tmp_path):
    frozen, evaluations, fits = fixture(tmp_path)
    protocol = json.loads(Path(evaluations["broad"]["protocol"]["path"]).read_text())
    protocol["inputs"].pop("endpoint_release")
    contract = json.loads(Path(frozen["decision_contract"]["path"]).read_text())
    with pytest.raises(C.ComparisonError, match="lifecycle is not evaluation-bound"):
        C._train_fit(fits["broad"], "broad", protocol, contract)

    frozen, evaluations, fits = fixture(tmp_path / "drift")
    protocol = json.loads(
        Path(evaluations["repetition"]["protocol"]["path"]).read_text()
    )
    contract = json.loads(Path(frozen["decision_contract"]["path"]).read_text())
    release_path = Path(fits["repetition"]["stage_release"]["path"])
    release = json.loads(release_path.read_text())
    release["gpu_lane_released"] = False
    fits["repetition"]["stage_release"] = write(release_path, release)
    with pytest.raises(C.ComparisonError, match="lifecycle is not evaluation-bound"):
        C._train_fit(fits["repetition"], "repetition", protocol, contract)


def test_training_checkpoint_and_provenance_must_match_evaluated_endpoint(tmp_path):
    frozen, evaluations, fits = fixture(tmp_path)
    protocol = json.loads(Path(evaluations["broad"]["protocol"]["path"]).read_text())
    contract = json.loads(Path(frozen["decision_contract"]["path"]).read_text())
    protocol["inputs"]["checkpoint"]["sha256"] = "9" * 64
    with pytest.raises(C.ComparisonError, match="lifecycle or cleanup changed"):
        C._train_fit(fits["broad"], "broad", protocol, contract)

    protocol = json.loads(Path(evaluations["broad"]["protocol"]["path"]).read_text())
    protocol["checkpoint_expectation"]["training_plan_sha256"] = "8" * 64
    with pytest.raises(C.ComparisonError, match="lifecycle or cleanup changed"):
        C._train_fit(fits["broad"], "broad", protocol, contract)


def test_runtime_and_fixed_id_mutations_fail_closed(tmp_path):
    frozen, evaluations, fits = fixture(tmp_path)
    path = Path(evaluations["broad"]["raw_rows"]["path"])
    rr = [json.loads(x) for x in path.read_text().splitlines()]
    rr[0]["runtime_provenance"]["checkpoint_sha256"] = "0" * 64
    evaluations["broad"]["raw_rows"] = write(path, rr)
    result_path = Path(evaluations["broad"]["result"]["path"])
    result = json.loads(result_path.read_text())
    result["raw_rows_sha256"] = evaluations["broad"]["raw_rows"]["sha256"]
    evaluations["broad"]["result"] = write(result_path, result)
    for key in ("done", "release"):
        p = Path(evaluations["broad"][key]["path"])
        value = json.loads(p.read_text())
        value["result_sha256"] = evaluations["broad"]["result"]["sha256"]
        evaluations["broad"][key] = write(p, value)
    with pytest.raises(ValueError, match="runtime provenance"):
        C.compare_arms(
            Scorer, Runtime, frozen=frozen, evaluations=evaluations, train_fit=fits
        )


def test_legacy_binding_exception_is_exact_and_narrow():
    digest = next(iter(C.LEGACY_BINDINGS))
    right = {"path": "/local", "sha256": digest, "bytes": 1}
    assert C._same_payload({"path": C.LEGACY_BINDINGS[digest], "sha256": digest}, right)
    assert not C._same_payload({"path": "/foreign", "sha256": digest}, right)
    assert not C._same_payload(
        {"path": C.LEGACY_BINDINGS[digest], "sha256": digest, "extra": 1}, right
    )
