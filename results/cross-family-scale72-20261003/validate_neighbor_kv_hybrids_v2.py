"""Validate completed development-only K/V hybrid metadata and generated rows.

This local validator never loads models, checkpoints, or final-set contents.
It requires an independently produced original-host CPU tokenizer/decode audit.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, cast


HERE = Path(__file__).resolve().parent
DEFAULT_EVIDENCE = HERE / "remote-evidence"
REMOTE_ROOT = "/home/ubuntu/cross-family-scale72-20261003"
CAMPAIGN = "neighbor-kv-hybrid-v1"
SOURCE = "kv-hybrid-src-v1"
SCHEMA = "scale72-neighbor-kv-hybrid-diagnostic/v2"
SOURCE_MANIFEST_SHA256 = "5c7161e4a752aeda9b67023da65b9785d624496cfe45e42a37d79c84eee6339e"
CPU_SOURCE_MANIFEST_SHA256 = "b5751e7882bbc77944871ad6559c7e221a4447c7feeef878f36728dab939d060"
CHECKPOINT_SHA256 = "430e54a5990af6fefc442e055ff4df9edb6cd4f5a3e66e4151dda93fc2c58ec2"
INDEPENDENT_AUDIT_SHA256 = "790cb6fea51e93659af0c2a06940b5ab8692ca725f982f4804a876cd516c45e7"
TARGET_MODEL = "Qwen/Qwen2.5-72B-Instruct"
TARGET_REVISION = "1793d8dc84ca3da170f80213bdb82b082f9a65c0"
LENGTHS = (1024, 2048, 4096, 8192)
CONTEXTS = ("original", "swapped")
ARM_SOURCES = {
    "native_k_native_v": ("native", "native"),
    "mapped_k_mapped_v": ("mapped", "mapped"),
    "native_k_mapped_v": ("native", "mapped"),
    "mapped_k_native_v": ("mapped", "native"),
}
FROZEN_BINDINGS = {
    "evaluation_source_manifest_sha256": "312c58ff407d93bf57694b8cff8cbfa6c3a3ff23fe62535aecd57d80653539d9",
    "training_source_manifest_sha256": "7a0ac78ae0c8d2fda5c2007892e32f47cd52de58ef9262d0cdeabe2d104a0f31",
    "production_source_manifest_sha256": "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6",
    "evaluator_sha256": "767f1b014faedc3457885cc0b03f9d45ca0f647872a35581756aca70f2d46531",
}
INPUT_FILES = {
    "neighbor-margin-evaluation-v1/development/DONE.json",
    "neighbor-margin-evaluation-v1/development/REJECTED.json",
    "neighbor-margin-evaluation-v1/development/paired-cases.json",
    "neighbor-margin-evaluation-v1/development/paired-rows.jsonl",
    "neighbor-margin-evaluation-v1/development/selection.json",
    "neighbor-margin-v1/config.json", "neighbor-margin-v1/train/DONE.json",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode()).hexdigest()


def normalized(value: str) -> str:
    return value.casefold().strip().strip(". !\n")


def finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def sequence_hash(rows: list[dict[str, Any]]) -> str:
    return hash_json([[row[name] for name in (
        "case", "context", "arm", "generated_ids", "answer", "terminated", "terminal_eos_id",
    )] for row in rows])


def _paths(evidence: Path) -> dict[str, Path]:
    output = evidence / CAMPAIGN
    reference = evidence / "neighbor-margin-evaluation-v1"
    return {
        "evidence": evidence, "output": output, "rows": output / "rows.jsonl",
        "done": output / "DONE.json", "provenance": output / "provenance.json",
        "cpu_audit": output / "audits-v2/cpu-decode-audit.json",
        "auditor": HERE / "audit_neighbor_kv_hybrids_decode_v2.py",
        "cpu_runner": HERE / "run_neighbor_kv_hybrids_decode_v2.py",
        "cpu_manifest": evidence / "kv-hybrid-cpu-audit-src-v2/deployment-manifest.json",
        "cpu_exit": evidence / f"{CAMPAIGN}-cpu-audit-v2-exit.json",
        "source_manifest": evidence / SOURCE / "deployment-manifest.json",
        "supervisor": evidence / f"{CAMPAIGN}-supervisor.json",
        "exit": evidence / f"{CAMPAIGN}-exit.json",
        "deployment": evidence / f"{CAMPAIGN}-deploy-receipt.json",
        "launch": evidence / f"{CAMPAIGN}-launch-receipt.json",
        "policy": HERE / "neighbor-kv-hybrid-policy-v1.json",
        "reference": reference,
        "cases": reference / "development/paired-cases.json",
        "reference_rows": reference / "development/paired-rows.jsonl",
        "selection": reference / "development/selection.json",
        "reference_audit": reference / "independent-development-validation.json",
        "reference_decode_audit": reference / "audits-v1/generated-token-decode-audit.json",
        "reference_supervisor": evidence / "neighbor-margin-evaluation-v1-development-supervisor.json",
        "config": evidence / "neighbor-margin-v1/config.json",
        "train_done": evidence / "neighbor-margin-v1/train/DONE.json",
        "public": evidence / "public-model-manifest.json",
    }


def _validate_sources(paths: dict[str, Path]) -> dict[str, Any]:
    files = {
        "diagnostic_neighbor_kv_hybrids_v2.py": HERE / "diagnostic_neighbor_kv_hybrids_v2.py",
        "supervise_neighbor_kv_hybrids_v1.py": HERE / "supervise_neighbor_kv_hybrids_v1.py",
        "policy.json": paths["policy"],
        "dev-next-iteration-analysis-v10.md": HERE / "dev-next-iteration-analysis-v10.md",
        "independent-development-validation.json": paths["reference_audit"],
    }
    deployment = read(paths["deployment"])
    digests = {name: sha(path) for name, path in files.items()}
    manifest = {"version": SOURCE, "files": digests}
    manifest_sha = hashlib.sha256(
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    ).hexdigest()
    require(manifest_sha == SOURCE_MANIFEST_SHA256
            and sha(paths["source_manifest"]) == manifest_sha
            and read(paths["source_manifest"]) == manifest
            and deployment.get("source_manifest_sha256") == manifest_sha
            and deployment.get("files") == digests
            and deployment.get("source") == f"{REMOTE_ROOT}/{SOURCE}"
            and deployment.get("private_tensors_transferred") is False
            and deployment.get("frozen_datasets_transferred") is False,
            "immutable diagnostic source/deployment differs")
    policy = read(paths["policy"])
    expected = {
        "schema_version": "scale72-neighbor-kv-hybrid-policy/v1",
        "campaign": CAMPAIGN, "source_version": SOURCE,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "independent_audit_sha256": INDEPENDENT_AUDIT_SHA256,
        "requests": 2048, "development_only": True, "training": False,
        "final_data_access": False, "serving_speed_claim": False,
        "cuda_visible_devices": "0,1,2,3",
        "plan_sha256": digests["dev-next-iteration-analysis-v10.md"],
    }
    require(all(policy.get(key) == value for key, value in expected.items())
            and isinstance(policy.get("input_sha256"), dict)
            and set(policy["input_sha256"]) == INPUT_FILES,
            "frozen diagnostic policy differs")
    require(all(policy["input_sha256"][name] == sha(paths["evidence"] / name)
                for name in INPUT_FILES), "frozen diagnostic input hash differs")
    return policy


def _validate_reference(paths: dict[str, Path]) -> list[int]:
    audit = read(paths["reference_audit"])
    selection = read(paths["selection"])
    train = read(paths["train_done"])
    require(sha(paths["reference_audit"]) == INDEPENDENT_AUDIT_SHA256
            and audit.get("campaign") == "neighbor-margin-evaluation-v1"
            and audit.get("protocol_valid") is True
            and audit.get("scientific_acceptance_passed") is False
            and audit.get("cases") == 256 and audit.get("raw_rows") == 3840
            and audit.get("verdict") == "REJECTED.json"
            and audit.get("selected_adaptation_step") == selection.get("step") == 64
            and audit.get("selected_checkpoint_sha256")
            == selection.get("checkpoint_sha256") == CHECKPOINT_SHA256
            and train.get("checkpoint_sha256", {}).get("step-00064.pt") == CHECKPOINT_SHA256
            and audit.get("candidate_train_done_sha256") == sha(paths["train_done"])
            and audit.get("selection_sha256") == sha(paths["selection"])
            and audit.get("paired_cases_sha256") == sha(paths["cases"])
            and audit.get("paired_rows_sha256") == sha(paths["reference_rows"])
            and audit.get("completed_cpu_audit_sha256", {}).get("decode_audit")
            == sha(paths["reference_decode_audit"]), "independent reference audit differs")
    decoded = read(paths["reference_decode_audit"])
    require(decoded.get("validation_passed") is True and decoded.get("cpu_only") is True
            and decoded.get("artifact_sha256", {}).get("development_supervisor")
            == sha(paths["reference_supervisor"])
            and decoded.get("tokenizer", {}).get("public_model_manifest_sha256")
            == sha(paths["public"]), "reference supervisor/public-model binding differs")
    allowed = decoded.get("terminal_eos_ids")
    require(isinstance(allowed, list) and bool(allowed)
            and all(type(token) is int and token >= 0 for token in allowed)
            and allowed == sorted(set(allowed)), "reference terminal EOS policy differs")
    return allowed


def reference_index(
    cases: dict[str, dict[str, Any]], rows: list[dict[str, Any]],
) -> dict[tuple[str, str, str], tuple[list[int], bool, str]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        require(row.get("case") in cases, "reference row case differs")
        groups[(row["case"], row["arm"])].append(row)
    result = {}
    names = {
        ("original", "native"): ("native", 3),
        ("original", "mapped"): ("sparse", 3),
        ("swapped", "native"): ("wrong_native", 1),
        ("swapped", "mapped"): ("wrong_source", 1),
    }
    for case in cases:
        for (context, kind), (arm, count) in names.items():
            values = groups[(case, arm)]
            require(len(values) == count, "reference anchor count differs")
            behavior = (values[0]["generated_ids"], values[0]["terminated"], values[0]["answer"])
            require(all((row["generated_ids"], row["terminated"], row["answer"]) == behavior
                        for row in values), "reference anchor repeats differ")
            if arm == "native":
                split = groups[(case, "split_native")]
                require(len(split) == 1
                        and (split[0]["generated_ids"], split[0]["terminated"], split[0]["answer"])
                        == behavior, "native/split-native reference differs")
            result[(case, context, kind)] = behavior
    return result


def validate_rows(
    rows: list[dict[str, Any]], frozen_cases: list[dict[str, Any]],
    reference_rows: list[dict[str, Any]], eos_ids: list[int],
) -> dict[str, Any]:
    require(len(frozen_cases) == 256 and all(isinstance(case, dict) for case in frozen_cases),
            "frozen case count differs")
    cases = {case["id"]: case for case in frozen_cases}
    require(len(cases) == 256 and all(isinstance(key, str) and key for key in cases)
            and all(type(case.get("bucket")) is int for case in cases.values())
            and Counter(case["bucket"] for case in cases.values())
            == Counter({length: 64 for length in LENGTHS}), "frozen case product differs")
    anchors = reference_index(cases, reference_rows)
    expected = {(case, context, arm) for case in cases for context in CONTEXTS for arm in ARM_SOURCES}
    require(len(rows) == len(expected) == 2048, "hybrid raw-row count differs")
    seen = set()
    groups: dict[str, dict[str, int]] = {}
    outcomes: dict[tuple[str, str], dict[str, bool]] = defaultdict(dict)
    for row in rows:
        key = (row.get("case"), row.get("context"), row.get("arm"))
        require(key in expected and key not in seen, "hybrid case/context/arm product differs")
        seen.add(key)
        case_id, context, arm = cast(tuple[str, str, str], key)
        case = cases[case_id]
        require(type(row.get("bucket")) is int and row["bucket"] == case["bucket"],
                "hybrid row bucket differs")
        key_source, value_source = ARM_SOURCES[arm]
        kind = key_source if key_source == value_source else None
        require(row.get("key_source") == key_source and row.get("value_source") == value_source
                and row.get("reference_kind") == kind
                and row.get("reference_parity") is (True if kind is not None else None),
                "hybrid arm sources/reference flags differ")
        ids, answer, terminated = row.get("generated_ids"), row.get("answer"), row.get("terminated")
        eos = row.get("terminal_eos_id")
        require(isinstance(ids, list) and all(type(token) is int and 0 <= token < 152064 for token in ids)
                and not set(ids).intersection(eos_ids)
                and isinstance(answer, str) and type(terminated) is bool,
                "hybrid generated sequence differs")
        ids = cast(list[int], ids)
        answer = cast(str, answer)
        terminated = cast(bool, terminated)
        require((terminated and len(ids) <= 7 and type(eos) is int and eos in eos_ids)
                or (not terminated and len(ids) == 8 and eos is None),
                "observed terminal EOS/length differs")
        require(type(row.get("first_token_id")) is int
                and row["first_token_id"] == (ids[0] if ids else eos),
                "hybrid first token differs")
        expected_answer = case["answer"] if context == "original" else case["wrong_answer"]
        correct = terminated and normalized(answer) == normalized(expected_answer)
        require(type(row.get("correct")) is bool and row["correct"] is correct,
                "hybrid active-context correctness differs")
        require(finite(row.get("expected_first_token_nll")) and row["expected_first_token_nll"] >= 0
                and row.get("finite_logits") is True
                and isinstance(row.get("first_logits_sha256"), str)
                and re.fullmatch(r"[0-9a-f]{64}", row["first_logits_sha256"]) is not None,
                "hybrid logits/NLL evidence differs")
        tokens = case["target_prefix_tokens"]
        geometry = row.get("cache_geometry", {})
        require(type(tokens) is int and case["bucket"] <= tokens < case["bucket"] + 12
                and all(type(value) is int for value in geometry.get("key_shape", []))
                and all(type(value) is int for value in geometry.get("value_shape", []))
                and geometry == {
                    "layers": 80, "tokens": tokens, "key_shape": [1, 8, tokens, 128],
                    "value_shape": [1, 8, tokens, 128], "dtype": "torch.bfloat16",
                }, "hybrid cache geometry differs")
        if kind is not None:
            require((ids, terminated, answer) == anchors[(case_id, context, kind)],
                    "unmixed frozen reference anchor differs")
        group = groups.setdefault(f"{case['bucket']}/{context}/{arm}", {
            "requests": 0, "correct": 0, "reference_parity": 0,
        })
        group["requests"] += 1
        group["correct"] += int(correct)
        group["reference_parity"] += int(kind is not None)
        outcomes[(case_id, context)][arm] = correct
    require(seen == expected and all(group["requests"] == 64 for group in groups.values()),
            "hybrid full balanced product differs")
    conditional = {}
    for hybrid in ("native_k_mapped_v", "mapped_k_native_v"):
        conditional[hybrid + "_conditional_rescue"] = sum(
            arms["native_k_native_v"] and not arms["mapped_k_mapped_v"] and arms[hybrid]
            for arms in outcomes.values()
        )
        conditional[hybrid + "_native_regression"] = sum(
            arms["native_k_native_v"] and not arms[hybrid] for arms in outcomes.values()
        )
    return {"groups": dict(sorted(groups.items())), "conditional_outcomes": dict(sorted(conditional.items()))}


def _validate_placement(done: dict[str, Any], config: dict[str, Any]) -> None:
    placement = done.get("placement", {})
    mapping = placement.get("hf_device_map", {})
    layers = [1] * 27 + [2] * 27 + [3] * 26
    require([mapping.get(f"model.layers.{index}") for index in range(80)] == layers
            and all(type(mapping.get(f"model.layers.{index}")) is int for index in range(80))
            and mapping.get("model.embed_tokens") == 1
            and mapping.get("model.norm") == mapping.get("lm_head") == 3
            and placement.get("source_input_device") == "cuda:0"
            and placement.get("mapper_devices") == ["cuda:0"]
            and placement.get("participating_cuda_devices") == [f"cuda:{i}" for i in range(4)]
            and placement.get("target_layer_devices") == [f"cuda:{i}" for i in layers]
            and placement.get("target_input_device") == placement.get("target_embedding_device") == "cuda:1"
            and placement.get("target_norm_device") == placement.get("target_lm_head_device") == "cuda:3",
            "hybrid placement differs")
    expected_numerical = {
        "seed": config["seed"], "torch_num_threads": 8, "grad_enabled": False,
        "float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False,
        "cuda_visible_devices": "0,1,2,3",
    }
    require(hash_json(done.get("numerical_policy")) == hash_json(expected_numerical),
            "hybrid numerical policy differs")


def _validate_receipts(paths: dict[str, Path], done: dict[str, Any]) -> None:
    receipt, exit_row, launch = read(paths["supervisor"]), read(paths["exit"]), read(paths["launch"])
    command = [f"{REMOTE_ROOT}/runtime-v2/bin/python", "-u",
               f"{REMOTE_ROOT}/{SOURCE}/diagnostic_neighbor_kv_hybrids_v2.py",
               "--root", REMOTE_ROOT, "--output", f"{REMOTE_ROOT}/{CAMPAIGN}"]
    require(receipt.get("campaign") == CAMPAIGN and receipt.get("status") == "complete"
            and receipt.get("command") == command
            and receipt.get("source_manifest_sha256") == SOURCE_MANIFEST_SHA256
            and receipt.get("policy_sha256") == sha(paths["policy"])
            and receipt.get("independent_audit_sha256") == INDEPENDENT_AUDIT_SHA256
            and receipt.get("frozen_source_bindings") == FROZEN_BINDINGS
            and receipt.get("completed") == exit_row
            and type(exit_row.get("exit_code")) is int and exit_row["exit_code"] == 0
            and exit_row.get("done_sha256") == sha(paths["done"])
            and type(receipt.get("pid")) is int and receipt["pid"] > 0
            and type(receipt.get("worker_pid")) is int and receipt["worker_pid"] > 0
            and exit_row.get("worker_pid") == receipt["worker_pid"]
            and finite(receipt.get("started")) and finite(exit_row.get("finished"))
            and exit_row["finished"] >= receipt["started"]
            and type(receipt.get("lock_inode")) is int and receipt["lock_inode"] > 0
            and launch.get("pid") == receipt["pid"] and launch.get("status") == "launched"
            and launch.get("source_manifest_sha256") == SOURCE_MANIFEST_SHA256,
            "hybrid supervisor/exit/launch receipt differs")
    admission = receipt.get("admission", {})
    devices = admission.get("gpus", [])
    require(isinstance(devices, list) and all(isinstance(row, list) and len(row) == 3 for row in devices),
            "hybrid GPU admission geometry differs")
    chosen = {int(index): (uuid, int(free)) for index, uuid, free in devices if int(index) in range(4)}
    require(sum(int(index) in range(4) for index, _, _ in devices) == 4
            and set(chosen) == set(range(4)) and len({value[0] for value in chosen.values()}) == 4
            and all(free >= 74000 for _, free in chosen.values())
            and isinstance(admission.get("compute_processes"), str)
            and all(line.split(",")[0].strip() not in {value[0] for value in chosen.values()}
                    for line in admission["compute_processes"].splitlines()),
            "hybrid selected-GPU admission differs")
    actual_devices = done.get("placement", {}).get("cuda_devices", [])
    require(len(actual_devices) == 4
            and {row.get("index") for row in actual_devices} == set(range(4))
            and all(row.get("name") == "NVIDIA H100 80GB HBM3"
                    and "GPU-" + str(row.get("uuid")) == chosen[row["index"]][0]
                    for row in actual_devices), "hybrid admitted/runtime GPUs differ")


def _validate_provenance(paths: dict[str, Path]) -> None:
    provenance = read(paths["provenance"])
    reference_training = read(paths["reference_supervisor"])["verified_training"]
    expected = {
        "schema_version": SCHEMA, "diagnostic_only": True, "quality_or_speed_claim": False,
        "final_data_used": False, "request_count": 2048,
        "contexts": list(CONTEXTS), "arms": list(ARM_SOURCES),
        **FROZEN_BINDINGS, "training": reference_training,
        "independent_audit_sha256": INDEPENDENT_AUDIT_SHA256,
        "selection_sha256": sha(paths["selection"]), "paired_cases_sha256": sha(paths["cases"]),
        "paired_rows_sha256": sha(paths["reference_rows"]), "checkpoint_sha256": CHECKPOINT_SHA256,
    }
    require(provenance == expected, "hybrid frozen training/input provenance differs")


def _validate_cpu_audit(paths: dict[str, Path], rows: list[dict[str, Any]], eos_ids: list[int]) -> None:
    require(paths["cpu_audit"].is_file(), "independent original-host CPU decode audit is required")
    audit = read(paths["cpu_audit"])
    public = read(paths["public"])
    target_files = {row["file"]: row["sha256"] for row in public["target"]["files"]}
    required_files = {name: target_files[name] for name in (
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    )}
    expected = {
        "schema_version": "scale72-neighbor-kv-hybrid-cpu-decode-audit/v1",
        "status": "passed", "cpu_only": True, "cuda_initialized": False,
        "final_data_used": False, "checkpoint_payloads_transferred": False,
        "frozen_dataset_contents_transferred": False,
        "rows_sha256": sha(paths["rows"]), "paired_cases_sha256": sha(paths["cases"]),
        "selection_sha256": sha(paths["selection"]), "checkpoint_sha256": CHECKPOINT_SHA256,
        "diagnostic_done_sha256": sha(paths["done"]), "provenance_sha256": sha(paths["provenance"]),
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "target_model_id": TARGET_MODEL, "target_revision": TARGET_REVISION,
        "target_files_sha256": required_files,
        "rows_checked": 2048,
        "unique_token_sequences_decoded": len({tuple(row["generated_ids"]) for row in rows}),
        "terminal_eos_ids_allowed": eos_ids,
        "cache_geometry_verified": True, "expected_answer_single_token_verified": True,
        "decoded_sequence_sha256": sequence_hash(rows), "failures": [],
        "auditor_sha256": sha(paths["auditor"]),
    }
    require(all(audit.get(key) == value and type(audit.get(key)) is type(value)
                for key, value in expected.items()), "independent CPU decode audit binding differs")
    manifest, exit_row = read(paths["cpu_manifest"]), read(paths["cpu_exit"])
    require(sha(paths["cpu_manifest"]) == CPU_SOURCE_MANIFEST_SHA256
            and manifest == {
                "version": "kv-hybrid-cpu-audit-src-v2", "files": {
                    paths["auditor"].name: sha(paths["auditor"]),
                    paths["cpu_runner"].name: sha(paths["cpu_runner"]),
                },
            }
            and type(exit_row.get("exit_code")) is int and exit_row["exit_code"] == 0
            and exit_row.get("audit_sha256") == sha(paths["cpu_audit"])
            and finite(exit_row.get("started")) and finite(exit_row.get("finished"))
            and exit_row["finished"] >= exit_row["started"]
            and exit_row.get("command") == [
                f"{REMOTE_ROOT}/runtime-v2/bin/python", "-u",
                f"{REMOTE_ROOT}/kv-hybrid-cpu-audit-src-v2/{paths['auditor'].name}",
            ], "independent CPU audit source/exit binding differs")


def audit(evidence: Path) -> dict[str, Any]:
    paths = _paths(evidence)
    require(not (paths["output"] / "ERROR.json").exists()
            and not (evidence / f"{CAMPAIGN}-FAILED.json").exists()
            and not (paths["output"] / "final").exists()
            and not (paths["reference"] / "final").exists(),
            "hybrid error or forbidden final-stage artifacts exist")
    _validate_sources(paths)
    eos_ids = _validate_reference(paths)
    rows, cases, done = jsonl(paths["rows"]), read(paths["cases"]), read(paths["done"])
    summary = validate_rows(rows, cases, jsonl(paths["reference_rows"]), eos_ids)
    require(done.get("schema_version") == SCHEMA and done.get("status") == "complete"
            and type(done.get("requests")) is int and done["requests"] == 2048
            and done.get("rows_sha256") == sha(paths["rows"])
            and hash_json(done.get("summary")) == hash_json(summary)
            and done.get("unmixed_reference_parity_required") is True
            and done.get("diagnostic_only") is True and done.get("general_language_claim") is False
            and done.get("serving_speed_claim") is False and done.get("final_data_used") is False
            and done.get("script_sha256") == sha(HERE / "diagnostic_neighbor_kv_hybrids_v2.py"),
            "hybrid completion/independent summary differs")
    _validate_placement(done, read(paths["config"]))
    _validate_receipts(paths, done)
    _validate_provenance(paths)
    _validate_cpu_audit(paths, rows, eos_ids)
    return {
        "schema_version": "independent-scale72-neighbor-kv-hybrid-validation/v1",
        "campaign": CAMPAIGN, "protocol_valid": True, "diagnostic_only": True,
        "development_only": True, "training": False, "final_data_used": False,
        "quality_or_speed_claim": False, "general_language_claim": False,
        "checkpoint_sha256": CHECKPOINT_SHA256, "cases": 256, "rows": len(rows),
        "unmixed_anchor_rows": 1024, "summary": summary,
        "observed_terminal_eos_ids": sorted({row["terminal_eos_id"] for row in rows if row["terminated"]}),
        "terminal_eos_ids_allowed": eos_ids,
        "artifact_sha256": {name: sha(paths[name]) for name in (
            "rows", "done", "provenance", "supervisor", "exit", "cpu_audit", "cpu_exit",
            "cpu_manifest", "source_manifest", "policy", "reference_audit",
        )},
        "validator_sha256": sha(Path(__file__)),
        "scope": "adaptive synthetic eight-record recall development diagnostic; hybrid rescue does not uniquely establish causality",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.evidence_root.resolve())
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: result[key] for key in ("campaign", "protocol_valid", "rows")}))


if __name__ == "__main__":
    main()
