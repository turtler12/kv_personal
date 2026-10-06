"""Local, synthetic successor rows over the already frozen development fixture."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

import validate_early_layer_paired_v1 as validator


@pytest.fixture(scope="module")
def data() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    cases = validator.read(
        validator.DEFAULT_EVIDENCE / "campaign-v13/development/paired-cases.json"
    )
    reference = validator.jsonl(
        validator.DEFAULT_EVIDENCE
        / validator.REFERENCE
        / "development/paired-rows.jsonl"
    )
    anchors = validator.reference_index(validator.case_index(cases), reference)
    rows = []
    for case in cases:
        for context in validator.CONTEXTS:
            for arm in validator.ARMS + (
                (validator.SWAP_ARM,) if context == "swapped" else ()
            ):
                active = "original" if arm == validator.SWAP_ARM else context
                anchor = anchors[
                    (case["id"], active, "native" if arm == "native" else "mapped")
                ]
                # Hybrid fixtures deliberately include rescue/regression cases.
                if arm in {"early20", "early20_source_zero"}:
                    anchor = anchors[(case["id"], active, "native")]
                answer, ids, terminated = (
                    anchor["answer"],
                    anchor["generated_ids"],
                    anchor["terminated"],
                )
                original = terminated and validator.normalized(
                    answer
                ) == validator.normalized(case["answer"])
                swapped = terminated and validator.normalized(
                    answer
                ) == validator.normalized(case["wrong_answer"])
                tokens, suffix = case["target_prefix_tokens"], anchor["suffix_tokens"]
                trace = [suffix] + [1] * (len(ids) if terminated else len(ids) - 1)
                eos = 151645 if terminated else None
                rows.append(
                    {
                        "schema_version": validator.SCHEMA,
                        "case": case["id"],
                        "bucket": case["bucket"],
                        "context": validator.SWAP_CONTEXT
                        if arm == validator.SWAP_ARM
                        else context,
                        "arm": arm,
                        "gold": case["answer"],
                        "counterfactual_gold": case["wrong_answer"],
                        "counterfactual_answer_changed": validator.normalized(
                            case["answer"]
                        )
                        != validator.normalized(case["wrong_answer"]),
                        "native_layers": 80
                        if arm == "native"
                        else 0
                        if arm == "mapped"
                        else 20,
                        "source_features_zeroed": arm == "early20_source_zero",
                        "upper_target_cache_zeroed": arm == "early20_only",
                        "partial_native_prefill": False,
                        "reference_kind": arm if arm in {"native", "mapped"} else None,
                        "reference_parity": True
                        if arm in {"native", "mapped"}
                        else None,
                        "cache_geometry": {
                            "layers": 80,
                            "tokens": tokens,
                            "key_shape": [1, 8, tokens, 128],
                            "value_shape": [1, 8, tokens, 128],
                            "dtype": "torch.bfloat16",
                            "layer_devices": validator.LAYER_DEVICES,
                        },
                        "checkpoint_sha256": validator.CHECKPOINT_SHA256,
                        "generated_ids": ids,
                        "terminated": terminated,
                        "answer": answer,
                        "terminal_eos_id": eos,
                        "first_token_id": ids[0] if ids else eos,
                        "original_correct": original,
                        "swapped_correct": swapped,
                        "original_first_token_nll": 0.25,
                        "swapped_first_token_nll": 0.25,
                        "first_logits_sha256": "a" * 64,
                        "finite_logits": True,
                        "prefix_cache_tokens": tokens,
                        "suffix_tokens": suffix,
                        "first_result_cache_tokens": tokens + suffix,
                        "final_cache_tokens": tokens + sum(trace),
                        "target_forward_lengths": trace,
                        "correct": swapped if active == "swapped" else original,
                        "expected_first_token_nll": 0.25,
                    }
                )
    return rows, cases, reference


def validate(data: tuple[Any, Any, Any]) -> dict[str, Any]:
    return validator.validate_rows(*data, [151643, 151645])


def test_complete_product_independent_summary_matches_frozen_engine(
    data: tuple[Any, Any, Any],
) -> None:
    result = validate(data)
    assert (
        result["rows_checked"],
        result["unique_cases"],
        result["reference_anchors"],
    ) == (2816, 256, 1024)
    assert len(result["engine_summary"]["groups"]) == 44
    assert len(result["engine_summary"]["mapped_baseline_outcomes"]) == 24
    spec = importlib.util.spec_from_file_location(
        "frozen_early_layer_engine_for_test",
        validator.HERE / "diagnostic_early_layer_paired_v1.py",
    )
    assert spec and spec.loader
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    assert result["engine_summary"] == engine.summarize(data[0], data[1])
    assert (
        sum(
            v["requests"]
            for k, v in result["source_only_swap"].items()
            if k.endswith("/changed")
        )
        == 64
    )
    assert (
        sum(
            v["requests"]
            for k, v in result["source_only_swap"].items()
            if k.endswith("/unchanged")
        )
        == 192
    )
    assert (
        result["engine_summary"]["mapped_baseline_outcomes"]["8192/original/early20"][
            "rescues"
        ]
        == 4
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "duplicate",
        "order",
        "extra_field",
        "label",
        "checkpoint",
        "bool_as_int",
        "eos_missing",
        "eos_forbidden",
        "eos_in_ids",
        "unterminated_short",
        "first_token",
        "forward",
        "cache_growth",
        "dtype",
        "device",
        "shape",
        "nll_nan",
        "nll_negative",
        "active_nll",
        "hash",
        "anchor",
        "native20",
        "source_zero",
        "target_zero",
        "partial_prefill",
        "reference_flag",
        "source_swap_label",
    ],
)
def test_row_contract_mutations_refuse(
    data: tuple[Any, Any, Any], mutation: str
) -> None:
    rows, cases, reference = copy.deepcopy(data)
    row = rows[0]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = rows[0]
    elif mutation == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif mutation == "extra_field":
        row["private_payload"] = []
    elif mutation == "label":
        row["gold"] = "forged"
    elif mutation == "checkpoint":
        row["checkpoint_sha256"] = "b" * 64
    elif mutation == "bool_as_int":
        row["finite_logits"] = 1
    elif mutation == "eos_missing":
        row["terminal_eos_id"] = None
    elif mutation == "eos_forbidden":
        row["terminal_eos_id"] = 42
    elif mutation == "eos_in_ids":
        row["generated_ids"] = [151645]
    elif mutation == "unterminated_short":
        row.update(terminated=False, terminal_eos_id=None)
    elif mutation == "first_token":
        row["first_token_id"] += 1
    elif mutation == "forward":
        row["target_forward_lengths"] = [1, 1]
    elif mutation == "cache_growth":
        row["final_cache_tokens"] += 1
    elif mutation == "dtype":
        row["cache_geometry"]["dtype"] = "torch.float16"
    elif mutation == "device":
        row["cache_geometry"]["layer_devices"][0] = "cuda:0"
    elif mutation == "shape":
        row["cache_geometry"]["key_shape"][1] = 4
    elif mutation == "nll_nan":
        row["original_first_token_nll"] = float("nan")
    elif mutation == "nll_negative":
        row["original_first_token_nll"] = -1
    elif mutation == "active_nll":
        row["expected_first_token_nll"] = 2
    elif mutation == "hash":
        row["first_logits_sha256"] = "invalid"
    elif mutation == "anchor":
        row["generated_ids"][0] += 1
        row["first_token_id"] += 1
    elif mutation == "native20":
        row["native_layers"] = 20
    elif mutation == "source_zero":
        rows[3]["source_features_zeroed"] = False
    elif mutation == "target_zero":
        rows[4]["upper_target_cache_zeroed"] = False
    elif mutation == "partial_prefill":
        rows[2]["partial_native_prefill"] = True
    elif mutation == "reference_flag":
        row["reference_parity"] = False
    elif mutation == "source_swap_label":
        changed = next(
            r
            for r in rows
            if r["context"] == validator.SWAP_CONTEXT
            and r["counterfactual_answer_changed"]
        )
        changed["correct"] = not changed["original_correct"]
    with pytest.raises(ValueError):
        validate((rows, cases, reference))


def test_nonterminated_and_immediate_eos_geometry(data: tuple[Any, Any, Any]) -> None:
    rows, cases, reference = copy.deepcopy(data)
    row = rows[2]
    tokens, suffix = row["prefix_cache_tokens"], row["suffix_tokens"]
    row.update(
        generated_ids=list(range(8)),
        answer="unfinished",
        terminated=False,
        terminal_eos_id=None,
        first_token_id=0,
        original_correct=False,
        swapped_correct=False,
        correct=False,
        target_forward_lengths=[suffix] + [1] * 7,
        final_cache_tokens=tokens + suffix + 7,
    )
    validate((rows, cases, reference))
    row.update(
        generated_ids=[],
        answer="",
        terminated=True,
        terminal_eos_id=151643,
        first_token_id=151643,
        target_forward_lengths=[suffix],
        final_cache_tokens=tokens + suffix,
    )
    validate((rows, cases, reference))


def test_unresolved_pins_refuse_before_file_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(validator, "DONE_SHA256", None)
    with pytest.raises(ValueError, match="unresolved"):
        validator.audit(tmp_path)
    assert not list(tmp_path.iterdir())


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


@pytest.fixture
def proof_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: tuple[Any, Any, Any]
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    result = validate(data)
    evidence = tmp_path / "evidence"
    here = tmp_path / "source"
    here.mkdir()
    script = here / "audit_early_layer_paired_decode_v1.py"
    script.write_text("# synthetic CPU source fixture\n")
    monkeypatch.setattr(validator, "HERE", here)
    monkeypatch.setattr(validator, "CPU_AUDITOR_SHA256", validator.sha(script))
    manifest_path = evidence / validator.CPU_SOURCE / "deployment-manifest.json"
    save(
        manifest_path,
        {
            "version": validator.CPU_SOURCE,
            "files": {script.name: validator.CPU_AUDITOR_SHA256},
        },
    )
    monkeypatch.setattr(
        validator, "CPU_SOURCE_MANIFEST_SHA256", validator.sha(manifest_path)
    )
    paths = [
        f"{validator.CAMPAIGN}/{name}"
        for name in ("rows.jsonl", "DONE.json", "provenance.json")
    ]
    paths += [f"{validator.CAMPAIGN}-{name}.json" for name in ("supervisor", "exit")]
    paths += [
        f"{validator.SOURCE}/deployment-manifest.json",
        f"{validator.REFERENCE}/development/paired-rows.jsonl",
        f"{validator.REFERENCE}/development/selection.json",
        f"{validator.REFERENCE}/independent-development-validation.json",
        "cases.json",
    ]
    for name in paths:
        save(evidence / name, {"synthetic_fixture": name})
    public = validator.read(validator.DEFAULT_EVIDENCE / "public-model-manifest.json")
    save(evidence / "public-model-manifest.json", public)
    frozen = {"cases": evidence / "cases.json"}
    artifacts = validator.cpu_artifacts(evidence, frozen)
    directory = evidence / validator.CAMPAIGN / "audits-v1"
    common = {
        "auditor_sha256": validator.CPU_AUDITOR_SHA256,
        "audit_source_manifest_sha256": validator.CPU_SOURCE_MANIFEST_SHA256,
    }
    save(
        directory / "RESERVED.json",
        {
            "schema_version": validator.CPU_SCHEMA,
            "status": "reserved",
            "campaign": validator.CAMPAIGN,
            "started_at": 11.0,
            "machine_id_sha256": validator.MACHINE_ID_SHA256,
            "artifact_sha256": artifacts,
            **common,
        },
    )
    proof = {
        "schema_version": validator.CPU_SCHEMA,
        "campaign": validator.CAMPAIGN,
        "status": "passed",
        "validation_passed": True,
        "cpu_only": True,
        "cuda_initialized": False,
        "model_parameters_loaded": False,
        "checkpoint_payloads_loaded": False,
        "final_data_bytes_read": False,
        "likelihood_values_recomputed": False,
        "final_data_used": False,
        "checkpoint_payloads_transferred": False,
        "frozen_dataset_contents_transferred": False,
        "private_arrays_emitted": False,
        "saved_outputs_altered": False,
        "source_version": validator.CPU_SOURCE,
        "target_model_id": public["target"]["repository"],
        "target_revision": public["target"]["revision"],
        "context_requests_checked": 2560,
        "allowed_eos_ids_sha256": validator.hash_json([151643, 151645]),
        "artifact_sha256": artifacts,
        "decoded_sequence_sha256": result["decoded_sequence_sha256"],
        "target_files_sha256": {
            x["file"]: x["sha256"]
            for x in public["target"]["files"]
            if x["file"]
            in {
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "merges.txt",
                "vocab.json",
            }
        },
        "reservation_sha256": validator.sha(directory / "RESERVED.json"),
        **common,
    }
    for name in (
        "rows_checked",
        "unique_cases",
        "reference_anchors",
        "source_only_swap_checked",
        "source_only_swap_changed",
        "source_only_swap_unchanged",
        "unique_token_sequences_decoded",
    ):
        proof[name] = result[name]
    for name in (
        "decoded_answers_verified",
        "correctness_verified",
        "terminal_eos_verified",
        "cache_geometry_verified",
        "forward_trace_verified",
        "control_metadata_verified",
        "reference_parity_verified",
        "complete_product_verified",
        "suffix_answer_tokenization_verified",
        "source_only_swap_labels_verified",
    ):
        proof[name] = True
    for alias, key in {
        "rows_sha256": "rows",
        "diagnostic_done_sha256": "diagnostic_done",
        "provenance_sha256": "provenance",
        "source_manifest_sha256": "diagnostic_source_manifest",
        "paired_cases_sha256": "paired_cases",
        "reference_rows_sha256": "reference_rows",
        "selected_checkpoint_sha256": "selected_checkpoint",
    }.items():
        proof[alias] = artifacts[key]
    save(directory / "cpu-decode-audit.json", proof)
    monkeypatch.setattr(
        validator,
        "CPU_PROOF_SHA256",
        validator.sha(directory / "cpu-decode-audit.json"),
    )
    save(
        directory / "DONE.json",
        {
            "schema_version": validator.CPU_SCHEMA,
            "status": "complete",
            "validation_passed": True,
            "audit_sha256": validator.CPU_PROOF_SHA256,
            "reservation_sha256": validator.sha(directory / "RESERVED.json"),
            **common,
            "rows_checked": 2816,
            "cpu_only": True,
            "cuda_initialized": False,
            "finished_at": 12.0,
        },
    )
    monkeypatch.setattr(
        validator, "CPU_DONE_SHA256", validator.sha(directory / "DONE.json")
    )
    launch = {
        "command": [
            f"{validator.REMOTE_ROOT}/runtime-v2/bin/python",
            "-u",
            f"{validator.REMOTE_ROOT}/{validator.CPU_SOURCE}/audit_early_layer_paired_decode_v1.py",
            "--root",
            validator.REMOTE_ROOT,
        ],
        "cpu_only": True,
        "source_manifest_sha256": validator.CPU_SOURCE_MANIFEST_SHA256,
        "pid": 123,
        "started": 10.0,
    }
    save(evidence / validator.CPU_RUN / "auditor-launch.json", launch)
    save(
        evidence / validator.CPU_RUN / "auditor-exit.json",
        {**launch, "exit_code": 0, "finished": 13.0},
    )
    monkeypatch.setattr(
        validator,
        "CPU_WRAPPER_EXIT_SHA256",
        validator.sha(evidence / validator.CPU_RUN / "auditor-exit.json"),
    )
    save(
        evidence / validator.CPU_RUN / "DONE.json",
        {
            "exit_code": 0,
            "task": "decode",
            "proof_sha256": validator.CPU_PROOF_SHA256,
            "audit_done_sha256": validator.CPU_DONE_SHA256,
            "finished": 14.0,
        },
    )
    return evidence, frozen, result


def test_completed_cpu_proof_contract(proof_fixture: tuple[Any, Any, Any]) -> None:
    assert validator.validate_cpu_proof(*proof_fixture)["validation_passed"] is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_only_swap_changed", 256),
        ("decoded_answers_verified", 1),
        ("likelihood_values_recomputed", True),
        ("decoded_sequence_sha256", "b" * 64),
        ("reservation_sha256", "c" * 64),
        ("final_data_bytes_read", True),
        ("checkpoint_payloads_loaded", True),
        ("reference_anchors", 512),
    ],
)
def test_cpu_semantic_mutation_refuses_even_after_repin(
    proof_fixture: tuple[Any, Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
) -> None:
    evidence, frozen, result = proof_fixture
    path = evidence / validator.CAMPAIGN / "audits-v1/cpu-decode-audit.json"
    proof = validator.read(path)
    proof[field] = value
    save(path, proof)
    monkeypatch.setattr(validator, "CPU_PROOF_SHA256", validator.sha(path))
    with pytest.raises(ValueError, match="decode proof"):
        validator.validate_cpu_proof(evidence, frozen, result)


def test_cpu_proof_cannot_be_missing(proof_fixture: tuple[Any, Any, Any]) -> None:
    evidence, _, _ = proof_fixture
    (evidence / validator.CAMPAIGN / "audits-v1/cpu-decode-audit.json").unlink()
    with pytest.raises(FileNotFoundError):
        validator.validate_cpu_proof(*proof_fixture)


def test_cpu_wrapper_failed_refuses_even_after_repin(
    proof_fixture: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence, _, _ = proof_fixture
    path = evidence / validator.CPU_RUN / "auditor-exit.json"
    value = validator.read(path)
    value["exit_code"] = 1
    save(path, value)
    monkeypatch.setattr(validator, "CPU_WRAPPER_EXIT_SHA256", validator.sha(path))
    with pytest.raises(ValueError, match="wrapper exit"):
        validator.validate_cpu_proof(*proof_fixture)


@pytest.mark.parametrize(
    "path",
    [
        f"{validator.CAMPAIGN}/ERROR.json",
        f"{validator.CAMPAIGN}/audits-v1/FAILED.json",
        f"{validator.REFERENCE}/final",
        f"{validator.REFERENCE}-final-worker.log",
        f"{validator.CPU_RUN}-launch-FAILED.json",
    ],
)
def test_failure_and_final_firewall(tmp_path: Path, path: str) -> None:
    save(tmp_path / path, {})
    with pytest.raises(ValueError, match="failure or final"):
        validator.no_failure_or_final(tmp_path)


def test_transfer_rejects_added_private_array(tmp_path: Path) -> None:
    save(tmp_path / "safe.json", {})
    receipt = {
        "kind": "development",
        "host": "ubuntu@209.20.157.40",
        "remote_root": validator.REMOTE_ROOT,
        "checkpoint_or_tensor_payloads_transferred": False,
        "private_training_arrays_transferred": False,
        "frozen_dataset_contents_transferred": False,
        "final_artifacts_transferred": False,
        "collector_sha256": "a" * 64,
        "transfer_utility_sha256": "b" * 64,
        "artifact_sha256": {"safe.json": validator.sha(tmp_path / "safe.json")},
        "artifact_bytes": {"safe.json": (tmp_path / "safe.json").stat().st_size},
    }
    save(tmp_path / "transfer.json", receipt)
    validator.validate_transfer(tmp_path, "transfer.json", {"safe.json"}, "development")
    receipt["artifact_sha256"]["private/checkpoint.pt"] = "c" * 64
    save(tmp_path / "transfer.json", receipt)
    with pytest.raises(ValueError, match="transfer hashes"):
        validator.validate_transfer(
            tmp_path, "transfer.json", {"safe.json"}, "development"
        )


def test_actual_frozen_metadata_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    original_bound = validator.bound

    def existing_manifest_alias(path: Path, digest: str | None) -> dict[str, Any]:
        if (
            path
            == validator.DEFAULT_EVIDENCE
            / validator.SOURCE
            / "deployment-manifest.json"
        ):
            path = validator.HERE / "deployment-manifest-early-layer-paired-v1.json"
        return original_bound(path, digest)

    monkeypatch.setattr(validator, "bound", existing_manifest_alias)
    frozen = validator.frozen_inputs(validator.DEFAULT_EVIDENCE)
    assert len(frozen["inputs"]) == 9
    assert len(frozen["training"]["checkpoint_sha256"]) == 5
    assert (
        frozen["files"]["hardest-record-color-v1/train/checkpoints/step-00096.pt"]
        == validator.CHECKPOINT_SHA256
    )
    assert validator.sha(frozen["cases"]) == frozen["reference"]["paired_cases_sha256"]
    # Existing canonical proof fixes the actual device schema; free-memory observations vary.
    placement = copy.deepcopy(frozen["reference_provenance"]["placement"])
    placement["cuda_devices"][0]["free_bytes"] -= 1
    validator.validate_placement(placement, frozen["reference_provenance"]["placement"])
    placement["target_layer_devices"][0] = "cuda:0"
    with pytest.raises(ValueError, match="placement"):
        validator.validate_placement(
            placement, frozen["reference_provenance"]["placement"]
        )


@pytest.fixture
def terminal_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, Any]]:
    original_bound = validator.bound

    def alias(path: Path, digest: str | None) -> dict[str, Any]:
        if (
            path
            == validator.DEFAULT_EVIDENCE
            / validator.SOURCE
            / "deployment-manifest.json"
        ):
            path = validator.HERE / "deployment-manifest-early-layer-paired-v1.json"
        return original_bound(path, digest)

    monkeypatch.setattr(validator, "bound", alias)
    frozen = validator.frozen_inputs(validator.DEFAULT_EVIDENCE)
    evidence = tmp_path / "synthetic-terminal"
    save(
        evidence / validator.SOURCE / "deployment-manifest.json",
        {"version": validator.SOURCE, "files": validator.SOURCE_FILES},
    )
    save(
        evidence / validator.CAMPAIGN / "rows.jsonl",
        {"fixture": "metadata tests do not inspect quality rows"},
    )
    reference = frozen["reference"]
    provenance = {
        "schema_version": validator.SCHEMA,
        "diagnostic_only": True,
        "serving_speed_claim": False,
        "final_data_used": False,
        "partial_native_prefill": False,
        "request_count": 2816,
        "contexts": list(validator.CONTEXTS),
        "arms": list(validator.ARMS),
        "source_only_swap_arm": validator.SWAP_ARM,
        "early_native_layers": 20,
        "target_layers": 80,
        **frozen["bindings"],
        "training": frozen["training"],
        "bound_files_sha256": frozen["files"],
        "policy_sha256": validator.POLICY_SHA256,
        "plan_sha256": validator.PLAN_SHA256,
        "independent_audit_sha256": validator.REFERENCE_AUDIT_SHA256,
        "checkpoint_sha256": validator.CHECKPOINT_SHA256,
        "selection_sha256": reference["selection_sha256"],
        "paired_cases_sha256": validator.sha(frozen["cases"]),
        "paired_rows_sha256": reference["paired_rows_sha256"],
        "policy": frozen["policy"],
    }
    save(evidence / validator.CAMPAIGN / "provenance.json", provenance)
    done = {
        "schema_version": validator.SCHEMA,
        "status": "complete",
        "requests": 2816,
        "rows_sha256": validator.sha(evidence / validator.CAMPAIGN / "rows.jsonl"),
        "provenance_sha256": validator.sha(
            evidence / validator.CAMPAIGN / "provenance.json"
        ),
        "script_sha256": validator.DIAGNOSTIC_SHA256,
        "unmixed_reference_parity_required": True,
        "diagnostic_only": True,
        "general_language_claim": False,
        "serving_speed_claim": False,
        "partial_native_prefill": False,
        "final_data_used": False,
        "placement": frozen["reference_provenance"]["placement"],
        "numerical_policy": {
            **frozen["reference_provenance"]["numerical_policy"],
            "inference_mode": True,
            "grad_enabled": False,
        },
    }
    save(evidence / validator.CAMPAIGN / "DONE.json", done)
    monkeypatch.setattr(
        validator,
        "DONE_SHA256",
        validator.sha(evidence / validator.CAMPAIGN / "DONE.json"),
    )
    terminal = {
        "exit_code": 0,
        "done_sha256": validator.DONE_SHA256,
        "worker_pid": 1235,
        "finished": 14.0,
    }
    save(evidence / f"{validator.CAMPAIGN}-exit.json", terminal)
    monkeypatch.setattr(
        validator,
        "TERMINAL_EXIT_SHA256",
        validator.sha(evidence / f"{validator.CAMPAIGN}-exit.json"),
    )
    supervisor = {
        "status": "complete",
        "campaign": validator.CAMPAIGN,
        "source_manifest_sha256": validator.SOURCE_MANIFEST_SHA256,
        "policy_sha256": validator.POLICY_SHA256,
        "independent_audit_sha256": validator.REFERENCE_AUDIT_SHA256,
        "verified_inputs": frozen["inputs"],
        "verified_training": frozen["training"],
        "frozen_source_bindings": frozen["bindings"],
        "completed": terminal,
        "worker_pid": 1235,
        "pid": 1234,
        "lock_inode": 123,
        "started": 12.0,
        "admission": frozen["reference_admission"],
        "command": [
            f"{validator.REMOTE_ROOT}/runtime-v2/bin/python",
            "-u",
            f"{validator.REMOTE_ROOT}/{validator.SOURCE}/diagnostic_early_layer_paired_v1.py",
            "--root",
            validator.REMOTE_ROOT,
            "--output",
            f"{validator.REMOTE_ROOT}/{validator.CAMPAIGN}",
        ],
    }
    save(evidence / f"{validator.CAMPAIGN}-supervisor.json", supervisor)
    monkeypatch.setattr(
        validator,
        "TERMINAL_SUPERVISOR_SHA256",
        validator.sha(evidence / f"{validator.CAMPAIGN}-supervisor.json"),
    )
    binding = {
        "source_version": validator.SOURCE,
        "source_manifest_sha256": validator.SOURCE_MANIFEST_SHA256,
        "source_files_sha256": validator.SOURCE_FILES,
        "policy_sha256": validator.POLICY_SHA256,
        "independent_audit_sha256": validator.REFERENCE_AUDIT_SHA256,
        "input_sha256": frozen["inputs"],
    }
    deployed = {
        **binding,
        "phase": "deploy",
        "status": "deployed",
        "diagnostic_launched": False,
        "checkpoint_payloads_transferred": False,
        "private_tensors_transferred": False,
        "frozen_datasets_transferred": False,
        "private_training_arrays_transferred": False,
        "final_artifacts_transferred": False,
    }
    save(evidence / f"{validator.SOURCE}-deployment.json", deployed)
    reserved = {
        **binding,
        "phase": "launch",
        "deployment_receipt_sha256": validator.sha(
            evidence / f"{validator.SOURCE}-deployment.json"
        ),
        "lock_inode": 123,
        "started": 10.0,
        "admission": frozen["reference_admission"],
    }
    save(evidence / f"{validator.CAMPAIGN}-launch-RESERVED.json", reserved)
    launch = {
        **reserved,
        "status": "launched",
        "pid": 1234,
        "finished": 11.0,
        "reservation_sha256": validator.sha(
            evidence / f"{validator.CAMPAIGN}-launch-RESERVED.json"
        ),
    }
    save(evidence / f"{validator.CAMPAIGN}-launch.json", launch)
    names = validator.transfer_files()
    transfer = {
        "kind": "development",
        "host": "ubuntu@209.20.157.40",
        "remote_root": validator.REMOTE_ROOT,
        "checkpoint_or_tensor_payloads_transferred": False,
        "private_training_arrays_transferred": False,
        "frozen_dataset_contents_transferred": False,
        "final_artifacts_transferred": False,
        "collector_sha256": "a" * 64,
        "transfer_utility_sha256": "b" * 64,
        "artifact_sha256": {name: validator.sha(evidence / name) for name in names},
        "artifact_bytes": {name: (evidence / name).stat().st_size for name in names},
    }
    save(evidence / f"{validator.CAMPAIGN}-completed-transfer.json", transfer)
    return evidence, frozen


def test_completed_terminal_contract(terminal_fixture: tuple[Any, Any]) -> None:
    assert validator.validate_terminal(*terminal_fixture)[0]["status"] == "complete"


@pytest.mark.parametrize(
    "field,value",
    [
        ("requests", 2815),
        ("general_language_claim", True),
        ("partial_native_prefill", True),
        ("final_data_used", 0),
        ("script_sha256", "a" * 64),
    ],
)
def test_terminal_mutations_refuse_after_repin(
    terminal_fixture: tuple[Any, Any],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
) -> None:
    evidence, _ = terminal_fixture
    path = evidence / validator.CAMPAIGN / "DONE.json"
    done = validator.read(path)
    done[field] = value
    save(path, done)
    monkeypatch.setattr(validator, "DONE_SHA256", validator.sha(path))
    with pytest.raises(ValueError, match="DONE differs"):
        validator.validate_terminal(*terminal_fixture)


def test_provenance_cannot_drop_checkpoint_or_training_binding(
    terminal_fixture: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence, _ = terminal_fixture
    path = evidence / validator.CAMPAIGN / "provenance.json"
    provenance = validator.read(path)
    del provenance["bound_files_sha256"][
        "hardest-record-color-v1/train/checkpoints/step-00096.pt"
    ]
    save(path, provenance)
    done_path = evidence / validator.CAMPAIGN / "DONE.json"
    done = validator.read(done_path)
    done["provenance_sha256"] = validator.sha(path)
    save(done_path, done)
    monkeypatch.setattr(validator, "DONE_SHA256", validator.sha(done_path))
    with pytest.raises(ValueError, match="provenance differs"):
        validator.validate_terminal(*terminal_fixture)


@pytest.mark.parametrize("mutation", ["busy", "memory", "wrong_gpu"])
def test_gpu_admission_mutations(
    terminal_fixture: tuple[Any, Any], mutation: str
) -> None:
    _, frozen = terminal_fixture
    admission = copy.deepcopy(frozen["reference_admission"])
    placement = frozen["reference_provenance"]["placement"]
    if mutation == "busy":
        admission["compute_processes"] += (
            "GPU-" + placement["cuda_devices"][0]["uuid"] + ", 12, unauthorized\n"
        )
    elif mutation == "memory":
        admission["gpus"][0][2] = "73999"
    else:
        admission["gpus"][0][1] = "GPU-wrong"
    with pytest.raises(ValueError, match="GPU"):
        validator.validate_admission(admission, placement)


def test_cpu_transport_contract_and_terminal_rebinding(
    proof_fixture: tuple[Any, Any, Any],
) -> None:
    evidence, _, _ = proof_fixture
    terminal_names = [
        f"{validator.CAMPAIGN}/{name}"
        for name in ("rows.jsonl", "DONE.json", "provenance.json")
    ]
    terminal_names += [
        f"{validator.CAMPAIGN}-supervisor.json",
        f"{validator.CAMPAIGN}-exit.json",
        f"{validator.SOURCE}/deployment-manifest.json",
    ]
    binding = {
        "source_version": validator.CPU_SOURCE,
        "source_manifest_sha256": validator.CPU_SOURCE_MANIFEST_SHA256,
        "source_files_sha256": {
            "audit_early_layer_paired_decode_v1.py": validator.CPU_AUDITOR_SHA256
        },
        "terminal_sha256": {
            name: validator.sha(evidence / name) for name in terminal_names
        },
    }
    save(
        evidence / f"{validator.CPU_SOURCE}-deployment.json",
        {
            **binding,
            "phase": "deploy",
            "status": "deployed",
            "audit_launched": False,
            "checkpoint_payloads_transferred": False,
            "private_inputs_transferred": False,
            "private_arrays_transferred": False,
            "logs_transferred": False,
        },
    )
    reservation = {
        **binding,
        "phase": "launch",
        "cpu_only": True,
        "cuda_visible_devices": "",
        "runner_sha256": "b" * 64,
        "lock_inode": 123,
        "started": 8.0,
    }
    reserved_path = evidence / f"{validator.CPU_RUN}-launch-RESERVED.json"
    save(reserved_path, reservation)
    save(
        evidence / f"{validator.CPU_RUN}-launch.json",
        {
            **reservation,
            "status": "launched",
            "pid": 122,
            "finished": 9.0,
            "reservation_sha256": validator.sha(reserved_path),
        },
    )
    names = {
        f"{validator.CPU_SOURCE}/deployment-manifest.json",
        f"{validator.CPU_SOURCE}-deployment.json",
        f"{validator.CPU_RUN}-launch-RESERVED.json",
        f"{validator.CPU_RUN}-launch.json",
    }
    names |= {
        f"{validator.CPU_RUN}/{name}"
        for name in ("auditor-launch.json", "auditor-exit.json", "DONE.json")
    }
    names |= {
        f"{validator.CAMPAIGN}/audits-v1/{name}"
        for name in ("RESERVED.json", "cpu-decode-audit.json", "DONE.json")
    }
    save(
        evidence / f"{validator.CAMPAIGN}-cpu-audit-transfer.json",
        {
            "kind": "completed_cpu_audits",
            "host": "ubuntu@209.20.157.40",
            "remote_root": validator.REMOTE_ROOT,
            "checkpoint_or_tensor_payloads_transferred": False,
            "private_training_arrays_transferred": False,
            "frozen_dataset_contents_transferred": False,
            "final_artifacts_transferred": False,
            "collector_sha256": "c" * 64,
            "transfer_utility_sha256": "d" * 64,
            "artifact_sha256": {name: validator.sha(evidence / name) for name in names},
            "artifact_bytes": {
                name: (evidence / name).stat().st_size for name in names
            },
        },
    )
    validator.validate_cpu_transport(evidence)
    save(evidence / validator.CAMPAIGN / "provenance.json", {"mutated": True})
    with pytest.raises(ValueError, match="CPU deployment"):
        validator.validate_cpu_transport(evidence)
