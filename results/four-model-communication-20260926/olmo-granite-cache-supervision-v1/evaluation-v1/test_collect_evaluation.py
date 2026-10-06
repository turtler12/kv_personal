"""Focused prehash and resource-contract checks for the evaluation retry."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import pathlib
from pathlib import Path

import pytest


SPEC = importlib.util.spec_from_file_location(
    "coverage_collector_test", Path(__file__).with_name("collect_evaluation.py")
)
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)

PHASE_SPEC = importlib.util.spec_from_file_location(
    "cache_supervision_eval_phase_test", Path(__file__).with_name("evaluate_phase.py")
)
assert PHASE_SPEC and PHASE_SPEC.loader
phase = importlib.util.module_from_spec(PHASE_SPEC)
PHASE_SPEC.loader.exec_module(phase)


def dev_data() -> dict:
    cases = []
    for index in range(64):
        bucket = "approximately-256" if index < 32 else "approximately-512"
        cases.append(
            {
                "id": f"case-{index}",
                "article_sha256": f"article-{index}",
                "prefix_bucket": bucket,
                "granite_prefix_quantile_stratum": f"q{index % 4 + 1}",
                "study_split": "candidate_validation",
            }
        )
    donors = {
        case["id"]: cases[(index // 32) * 32 + (index + 1) % 32]["id"]
        for index, case in enumerate(cases)
    }
    evidence = [
        {
            "case_id": case["id"],
            "donor_case_id": donors[case["id"]],
            "method": "cyclic_next_within_bucket_in_frozen_dev_order",
            "prefix_bucket": case["prefix_bucket"],
            "case_article_sha256": case["article_sha256"],
            "donor_article_sha256": cases[
                next(i for i, value in enumerate(cases) if value["id"] == donors[case["id"]])
            ]["article_sha256"],
        }
        for case in cases
    ]
    case_ids = [case["id"] for case in cases]
    return {
        "cases": cases,
        "case_ids": case_ids,
        "case_ids_sha256": subject.canonical(case_ids),
        "wrong_source_ids": donors,
        "wrong_source_evidence": evidence,
    }


def test_exact_dev_order_and_frozen_donors_are_required():
    data = dev_data()
    cases, donors = subject.validate_dev_contract(data)
    assert len(cases) == len(donors) == 64
    data["case_ids"].reverse()
    with pytest.raises(ValueError, match="DEV order"):
        subject.validate_dev_contract(data)


def test_wrong_source_must_remain_within_bucket():
    data = dev_data()
    data["wrong_source_ids"]["case-0"] = "case-32"
    data["wrong_source_evidence"][0]["donor_case_id"] = "case-32"
    data["wrong_source_evidence"][0]["donor_article_sha256"] = "article-32"
    with pytest.raises(ValueError, match="wrong-source"):
        subject.validate_dev_contract(data)


def measurement(case: dict, donor_id: str) -> dict:
    seeded_checkpoint = {"path": "/seeded.pt", "bytes": 1, "sha256": "c" * 64}
    native_reference = {"path": "/native.pt", "bytes": 1, "sha256": "a" * 64}
    def evidence(source_id: str) -> dict:
        return {
            "source_case_id": source_id,
            "suffix_proof": {"execution_kind": "cached_suffix", "scored_tokens": 64},
            "suffix_trace": [{"cache_present": True, "prefix_tokens_forwarded": 0}],
        }

    arms = {}
    for name, source_id in (
        ("native_cached", case["id"]),
        ("mapped_correct_source", case["id"]),
        ("physical_source_zero", case["id"]),
        ("within_bucket_wrong_source", donor_id),
        ("seeded_untrained", case["id"]),
    ):
        row = evidence(source_id)
        if name == "native_cached":
            row["frozen_native_reference"] = {"path": "/native.pt", "bytes": 1, "sha256": "a"}
            row["prefix_trace"] = [
                {
                    "purpose": "native_prefix",
                    "cache_present": False,
                    "used_native_prefix": True,
                }
            ]
        if name in {"mapped_correct_source", "seeded_untrained"}:
            row["control_proof"] = {
                "control": "correct_source",
                "source_case_id": case["id"],
                "recipient_case_id": case["id"],
            }
        if name == "physical_source_zero":
            row["control_proof"] = {
                "control": "physical_pre_adapter_source_zero",
                "source_case_id": case["id"],
                "recipient_case_id": case["id"],
                "nonzero_values": 0,
                "applied_before_adapter": True,
            }
        if name == "within_bucket_wrong_source":
            row["control_proof"] = {
                "control": "mismatched_shuffled_source",
                "wrong_source_case_id": donor_id,
                "recipient_case_id": case["id"],
            }
        arms[name] = {"kl": 0.1, "nll_delta": 0.0, "evidence": row}
    return {
        "case_id": case["id"],
        "article_sha256": case["article_sha256"],
        "bucket": case["prefix_bucket"],
        "granite_prefix_quantile_stratum": case.get(
            "granite_prefix_quantile_stratum", "q1"
        ),
        "native_reference": native_reference,
        "candidate_mapping": "primary_monotone",
        "seeded_control_mapping": "primary_monotone",
        "seeded_control_checkpoint": seeded_checkpoint,
        "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        "arms": arms,
        **subject.FLAGS,
    }


def test_all_native_parity_and_physical_source_zero_are_required():
    data = dev_data()
    case = data["cases"][0]
    donor = data["wrong_source_ids"][case["id"]]
    row = measurement(case, donor)
    subject.validate_measurement_row(
        row,
        case,
        donor,
        candidate_label="pure_kl_primary_monotone",
        seeded_checkpoint=row["seeded_control_checkpoint"],
        native_reference=row["native_reference"],
    )
    row["parity"]["argmax_matches"] = 63
    with pytest.raises(ValueError, match="parity"):
        subject.validate_measurement_row(
            row,
            case,
            donor,
            candidate_label="pure_kl_primary_monotone",
            seeded_checkpoint=row["seeded_control_checkpoint"],
            native_reference=row["native_reference"],
        )
    row = measurement(case, donor)
    row["arms"]["physical_source_zero"]["evidence"]["control_proof"]["nonzero_values"] = 1
    with pytest.raises(ValueError, match="source-zero"):
        subject.validate_measurement_row(
            row,
            case,
            donor,
            candidate_label="pure_kl_primary_monotone",
            seeded_checkpoint=row["seeded_control_checkpoint"],
            native_reference=row["native_reference"],
        )


def test_exact_64_native_inventory_rejects_extra_before_hash(tmp_path):
    attempt = tmp_path / "attempt-v1"
    native = attempt / "run-v1/native"
    native.mkdir(parents=True)
    declared = []
    for index in range(64):
        path = native / f"{index:02d}.pt"
        path.write_bytes(b"not-hashed-by-this-helper")
        declared.append(path)
    subject.validate_native_inventory(attempt, declared)
    (attempt / "run-v1/extra.pt").write_bytes(b"extra")
    with pytest.raises(ValueError, match="exactly 64"):
        subject.validate_native_inventory(attempt, declared)


def test_remote_checker_has_stat_only_historical_contract():
    text = subject.REMOTE_CHECK
    assert "historical_source_files_rehashed':0" in text
    assert "historical_checkpoint_files_rehashed':0" in text
    assert "prehash-metadata-validated" in text
    assert "set(observed_tensors)!=set(declared)" in text
    assert "source_files_statted':64" in text
    assert "checkpoint_files_statted':3" in text
    assert "new_native_reference_files_rehashed':64" in text
    assert "before=stat(path);observed=bind(path);after=stat(path)" in text
    assert "phase.validate_config(config,config_path,config_sha)" in text
    assert "pathlib.Path(source_by[cid]['file']['path'])" in text
    assert "protected_pid_preserved':CUDA['protected_pid']" in text
    assert "gpu_owners!={CUDA['protected_pid']}" in text
    assert "pure_kl_primary_monotone_checkpoint" in text
    assert "kl_cache_primary_monotone_checkpoint" in text
    assert "seeded_untrained_checkpoint" in text
    assert "qwen-granite" not in text
    compile(text, "REMOTE_CHECK", "exec")


def test_embedded_top_keys_and_labels_match_frozen_producer() -> None:
    tree = ast.parse(subject.REMOTE_CHECK)
    assignments = {
        target.id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id in {"TOP", "LABELS"}
    }
    assert assignments["TOP"] == phase.TOP_KEYS
    assert assignments["LABELS"] == phase.LABELS == subject.LABELS


def _identity(path: Path) -> dict[str, int | str]:
    observed = path.stat()
    return {
        "path": str(path), "bytes": observed.st_size, "device": observed.st_dev,
        "inode": observed.st_ino, "mtime_ns": observed.st_mtime_ns,
    }


def test_native_stat_closure_rejects_same_size_replacement(tmp_path: Path) -> None:
    path = tmp_path / "native.pt"
    path.write_bytes(b"first")
    before = _identity(path)
    declared = {"path": str(path), "bytes": 5, "sha256": subject.sha256(path)}
    path.unlink()
    path.write_bytes(b"other")
    after = _identity(path)
    observed = {"path": str(path), "bytes": 5, "sha256": subject.sha256(path)}
    with pytest.raises(ValueError, match="native tensor identity changed"):
        subject.validate_native_stat_closure(before, after, declared, observed)


def test_historical_stat_closure_never_uses_content_hash() -> None:
    accepted = {"path": "/accepted/endpoint.pt", "bytes": 7, "device": 1, "inode": 2, "mtime_ns": 3}
    assert subject.validate_historical_stat_closure(accepted, accepted, accepted) == accepted
    with pytest.raises(ValueError, match="historical tensor identity changed"):
        subject.validate_historical_stat_closure(accepted, {**accepted, "inode": 4}, accepted)


def test_h100_resource_contract_preserves_service_and_owns_only_child():
    text = subject.REMOTE_CHECK
    assert "'protected_pid':68068" in text
    assert "not owners<={CUDA['protected_pid'],launch['pid']}" in text
    assert "CUDA['protected_pid'] not in owners" in text
    assert "{x['pid'] for x in row['processes']}!={CUDA['protected_pid'],launch['pid']}" in text
    assert "row['own_bytes']!=sum(x['used_bytes'] for x in row['processes'] if x['pid']==launch['pid'])" in text
    assert "gpu_owners!={CUDA['protected_pid']}" in text


def test_remote_checker_binds_five_arms_and_two_fixed_candidates():
    text = subject.REMOTE_CHECK
    for value in ("native_cached", "mapped_correct_source", "physical_source_zero", "within_bucket_wrong_source", "seeded_untrained"):
        assert value in text
    assert "LABELS=('pure_kl_primary_monotone','kl_cache_primary_monotone')" in text
    assert "result['evaluation_rows']!=128" in text
    assert "parity['argmax_matches']!=64" in text
    assert "control.get('nonzero_values')!=0" in text
    assert "control.get('wrong_source_case_id')!=did" in text


def test_token_proof_replay_rejects_hostile_digest_or_reference() -> None:
    prefix = [10, 11]
    targets = list(range(20, 84))
    suffix_inputs = [19, *targets[:-1]]
    case = {
        "id": "case-0",
        "article_sha256": "article-0",
        "prefix_bucket": "approximately-256",
        "render_checks": {"granite": {
            "prefix_ids": {"count": len(prefix), "sha256": subject.canonical(prefix)},
            "continuation_ids": {
                "count": 65,
                "sha256": subject.canonical([*suffix_inputs, targets[-1]]),
            },
            "target_ids": {"count": 64, "sha256": subject.canonical(targets)},
        }},
    }
    file = {"path": "/native.pt", "bytes": 1, "sha256": "a" * 64}
    full_inputs = [*prefix, *suffix_inputs]
    native = {
        "file": file,
        "target_ids_sha256": subject.canonical(targets),
        "trace": [{
            "input_ids_sha256": subject.canonical([full_inputs]),
            "model_id": "granite",
            "model_artifacts_sha256": "artifact",
            "process_id": 7,
            "purpose": "frozen_native_full",
            "cache_present": False,
            "used_native_prefix": True,
        }],
        "execution_proof": {
            "consumed_input_ids": full_inputs,
            "target_ids": targets,
            "input_ids_sha256": subject.canonical([full_inputs]),
            "target_ids_sha256": subject.canonical([targets]),
            "execution_kind": "native_full",
        },
    }
    row = measurement(case, "case-1")
    for arm_name, arm in row["arms"].items():
        arm["evidence"]["suffix_proof"].update({
            "consumed_input_ids": suffix_inputs,
            "target_ids": targets,
            "input_ids_sha256": subject.canonical([suffix_inputs]),
            "target_ids_sha256": subject.canonical([targets]),
        })
        arm["evidence"]["suffix_trace"][0].update({
            "input_ids_sha256": subject.canonical([suffix_inputs]),
            "process_id": 7,
            "model_id": "granite",
            "model_artifacts_sha256": "artifact",
            "purpose": arm_name,
            "used_native_prefix": False,
        })
    native_evidence = row["arms"]["native_cached"]["evidence"]
    native_evidence["frozen_native_reference"] = file
    native_evidence["prefix_proof"] = {
        "input_tokens": 2,
        "consumed_input_ids": prefix,
        "input_ids_sha256": subject.canonical([prefix]),
        "resulting_cache_tokens": 2,
    }
    native_evidence["prefix_trace"][0].update({
        "process_id": 7,
        "model_id": "granite",
        "model_artifacts_sha256": "artifact",
        "generated_native_prefix": True,
        "input_ids_sha256": subject.canonical([prefix]),
    })
    subject.validate_token_proofs(
        native, row, case, launch_pid=7, target_artifact="artifact"
    )
    row["arms"]["native_cached"]["evidence"]["frozen_native_reference"] = {
        **file,
        "sha256": "b" * 64,
    }
    with pytest.raises(ValueError, match="native prefix token proof changed"):
        subject.validate_token_proofs(
            native, row, case, launch_pid=7, target_artifact="artifact"
        )
    row["arms"]["native_cached"]["evidence"]["frozen_native_reference"] = file
    native["execution_proof"]["target_ids"] = targets[::-1]
    with pytest.raises(ValueError, match="native token proof changed"):
        subject.validate_token_proofs(
            native, row, case, launch_pid=7, target_artifact="artifact"
        )


def _binding(path: Path) -> dict[str, object]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": subject.sha256(path),
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def _execute_embedded_proof_replay(tmp_path: Path, *, hostile: bool = False) -> None:
    run = tmp_path / "run-v1"
    native_dir = run / "native"
    evaluation = run / "evaluation"
    native_dir.mkdir(parents=True)
    evaluation.mkdir()
    prefix = [10, 11]
    targets = list(range(20, 84))
    suffix_inputs = [19, *targets[:-1]]
    full_inputs = [*prefix, *suffix_inputs]
    cases = []
    records = []
    for index in range(64):
        case = {
            "id": f"case-{index}",
            "article_sha256": f"article-{index}",
            "prefix_bucket": "approximately-256" if index < 32 else "approximately-512",
            "granite_prefix_quantile_stratum": f"q{index % 4 + 1}",
            "render_checks": {"granite": {
                "prefix_ids": {"count": 2, "sha256": subject.canonical(prefix)},
                "continuation_ids": {
                    "count": 65,
                    "sha256": subject.canonical([*suffix_inputs, targets[-1]]),
                },
                "target_ids": {"count": 64, "sha256": subject.canonical(targets)},
            }},
        }
        cases.append(case)
        file = {
            "path": str(native_dir / f"{index:02d}.pt"),
            "bytes": 1,
            "sha256": f"{index:064x}"[-64:],
        }
        records.append({
            "case_id": case["id"],
            "file": file,
            "target_ids_sha256": subject.canonical(targets),
            "trace": [{
                "input_ids_sha256": subject.canonical([full_inputs]),
                "model_id": "granite",
                "model_artifacts_sha256": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a",
                "process_id": 7,
                "purpose": "frozen_native_full",
                "cache_present": False,
                "used_native_prefix": True,
            }],
            "execution_proof": {
                "consumed_input_ids": full_inputs,
                "target_ids": targets,
                "input_ids_sha256": subject.canonical([full_inputs]),
                "target_ids_sha256": subject.canonical([targets]),
                "execution_kind": "native_full",
            },
            "shape": [1, 64, 49159],
            "dtype": "torch.float32",
        })
    if hostile:
        records[0]["execution_proof"]["target_ids_sha256"] = "0" * 64
    refs = {
        "schema": "olmo-granite-cache-supervision-native-reference-manifest/v1",
        "records": records,
        "files": 64,
        "bytes": 64,
        **subject.FLAGS,
    }
    refs_path = native_dir / "references.json"
    _write_json(refs_path, refs)
    _write_json(native_dir / "NATIVE-REFERENCES-FROZEN.json", {
        "schema": "olmo-granite-cache-supervision-native-references-frozen/v1",
        "manifest": _binding(refs_path),
        "cases": 64,
        "bytes": 64,
        "candidate_evaluation_observed": False,
        **subject.FLAGS,
    })
    cpu_manifest = {
        "finite": True,
        "manifest_sha256": "m" * 64,
        "tensor_count": 1,
        "tensors": [{
            "name": "weight", "shape": [1], "dtype": "torch.float32",
            "device": "cpu", "count": 1, "finite": True, "native_sha256": "n" * 64,
        }],
    }
    cuda_manifest = json.loads(json.dumps(cpu_manifest))
    cuda_manifest["tensors"][0]["device"] = "cuda"
    config: dict[str, object] = {
        "tensor_budget": {"native_reference_bytes_maximum": 1 << 30},
        "seeded_untrained_checkpoint": {"path": "/seed.pt", "bytes": 1, "sha256": "s" * 64},
    }
    result = {"evaluations": {}}
    ids = [case["id"] for case in cases]
    donors = {ids[index]: ids[(index // 32) * 32 + (index + 1) % 32] for index in range(64)}
    for label in subject.LABELS:
        metadata = tmp_path / f"{label}.json"
        _write_json(metadata, {"adapter_manifest": {}})
        config[f"{label}_metadata"] = _binding(metadata)
        before = evaluation / f"{label}-adapter-before.json"
        after = evaluation / f"{label}-adapter-after.json"
        _write_json(before, {})
        _write_json(after, {})
        rows = []
        for index, case in enumerate(cases):
            row = measurement(case, donors[case["id"]])
            row["native_reference"] = records[index]["file"]
            row["seeded_control_checkpoint"] = config["seeded_untrained_checkpoint"]
            for arm_name, arm in row["arms"].items():
                arm["evidence"]["suffix_proof"].update({
                    "consumed_input_ids": suffix_inputs,
                    "target_ids": targets,
                    "input_ids_sha256": subject.canonical([suffix_inputs]),
                    "target_ids_sha256": subject.canonical([targets]),
                })
                arm["evidence"]["suffix_trace"][0].update({
                    "input_ids_sha256": subject.canonical([suffix_inputs]),
                    "process_id": 7,
                    "model_id": "granite",
                    "model_artifacts_sha256": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a",
                    "purpose": arm_name,
                    "used_native_prefix": False,
                })
            native_evidence = row["arms"]["native_cached"]["evidence"]
            native_evidence["frozen_native_reference"] = records[index]["file"]
            native_evidence["prefix_proof"] = {
                "input_tokens": 2,
                "consumed_input_ids": prefix,
                "input_ids_sha256": subject.canonical([prefix]),
                "resulting_cache_tokens": 2,
            }
            native_evidence["prefix_trace"][0].update({
                "process_id": 7,
                "model_id": "granite",
                "model_artifacts_sha256": "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a",
                "generated_native_prefix": True,
                "input_ids_sha256": subject.canonical([prefix]),
            })
            rows.append(row)
        measurement_path = evaluation / f"{label}-measurements.jsonl"
        measurement_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        result["evaluations"][label] = {
            "label": label, "rows": 64, "measurements": _binding(measurement_path),
            "adapter_before": _binding(before), "adapter_after": _binding(after),
            "adapter_frozen": True, "evaluation_seconds": 1.0, "case_ids": ids,
            **subject.FLAGS,
        }
    seeded_metadata = tmp_path / "seeded.json"
    _write_json(seeded_metadata, {"adapter_manifest": cpu_manifest})
    config["seeded_untrained_metadata"] = _binding(seeded_metadata)
    seed_before = evaluation / "seeded-untrained-before.json"
    seed_after = evaluation / "seeded-untrained-after.json"
    _write_json(seed_before, cuda_manifest)
    _write_json(seed_after, cuda_manifest)
    result["seeded_control"] = {
        "mapping": "primary_monotone",
        "checkpoint": config["seeded_untrained_checkpoint"],
        "before": _binding(seed_before), "after": _binding(seed_after), "frozen": True,
        **subject.FLAGS,
    }
    start = subject.REMOTE_CHECK.index("refs=read(run/'native/references.json')")
    end = subject.REMOTE_CHECK.index("model_before=read", start)
    block = subject.REMOTE_CHECK[start:end]
    namespace = {
        "run": run, "config": config, "cases": cases, "ids": ids,
        "donors": donors, "indexed": {case["id"]: case for case in cases},
        "LABELS": subject.LABELS, "ARMS": subject.ARMS, "FLAGS": subject.FLAGS,
        "launch": {"pid": 7}, "result": result, "pathlib": pathlib,
        "json": json, "hashlib": __import__("hashlib"), "math": math,
    }
    helpers_start = subject.REMOTE_CHECK.index("def sha")
    helpers_end = subject.REMOTE_CHECK.index("for name,want")
    exec(subject.REMOTE_CHECK[helpers_start:helpers_end], namespace)
    exec(block, namespace)


def test_actual_embedded_proof_replay_accepts_producer_shape_and_rejects_digest(
    tmp_path: Path,
) -> None:
    _execute_embedded_proof_replay(tmp_path / "valid")
    with pytest.raises(RuntimeError, match="native reference digest changed"):
        _execute_embedded_proof_replay(tmp_path / "hostile", hostile=True)


def test_outputs_are_metadata_only_and_once_only():
    module_file = subject.__file__
    assert isinstance(module_file, str)
    source = Path(module_file).read_text()
    assert 'ROOT / "retrieved-evaluation-v1"' in source
    assert 'ROOT / "evaluation-physical-closure-v1.json"' in source
    assert 'ROOT / "evaluation-collector-error-v1.json"' in source
    assert 'any(Path(name).suffix == ".pt" for name in transported)' in source
    assert "evaluation collection output already exists" in source
