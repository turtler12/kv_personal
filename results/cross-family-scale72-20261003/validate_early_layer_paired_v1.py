"""Strict local validation of completed early-layer paired-cache diagnostics.

Reads only already retrieved development rows and metadata. Original-host CPU
proofs are mandatory; this diagnostic cannot establish scientific acceptance or
serving speed, and this module never loads models or private training payloads.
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
CAMPAIGN = "early-layer-paired-v1"
SOURCE = "early-layer-paired-src-v1"
CPU_SOURCE = "early-layer-paired-audit-src-v1"
REFERENCE = "hardest-record-color-evaluation-v1"
SCHEMA = "scale72-early-layer-paired-diagnostic/v1"
SOURCE_MANIFEST_SHA256 = "4544867dbd4a48e381c89ceb6c9ed2521f90e373daa6b7a81ea61b828e957b42"
CHECKPOINT_SHA256 = "e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425"
REFERENCE_AUDIT_SHA256 = "47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da"
POLICY_SHA256 = "8a480c0423e3a7f244f47a9cbb08f36fa9a15f5c7ca6285801198d772c1a62d0"
PLAN_SHA256 = "d37b92f8bff988fa1451528881d5a8e766dc76d802c6a7e70084df36def5f255"
DIAGNOSTIC_SHA256 = "ded11f2cbb4bf9cd1e184c4f29addc1f54aee1992afcc579c62e5d99c038b588"
SUPERVISOR_SHA256 = "0a81d0f7eb9c54026ebc1d1314ad7babefb4cca1653f51a1b0165cd0a5fff314"
PRODUCTION_MANIFEST_SHA256 = "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
TRAINING_MANIFEST_SHA256 = "06565608728663d20a3c27aa3e07f6a679faa989eeee91b79dfa0d8e5b761184"
EVALUATION_MANIFEST_SHA256 = "2b2f9ef460d4079dba3d3e00022e81bbab71ee4ba6c2f453e19c7e9c199ed06f"
EVALUATOR_SHA256 = "0922941fc74e9e4af4b0099189bdfe4f567e53ec9c50971bdefeacca8d4ad608"
# Resolve only from completed immutable evidence; unresolved values refuse audit().
DONE_SHA256: str | None = "4c4c1050e07f2e74bcb55984597b179298a0335ebbf0654091b0a4a75e223829"
TERMINAL_SUPERVISOR_SHA256: str | None = "a486b4b1de3618bdc0fcf09e1c0056f37b4872dbacb68f86ddfce6da5c5ca88b"
TERMINAL_EXIT_SHA256: str | None = "dfa08888aaf7ea5837de59f794e46f6e6bdbd0c4b30ba963931aeebe030cf346"
CPU_AUDITOR_SHA256: str | None = "94919dabae8ec3690dc03948d8259d97016e6bfffce4912498e747d28c630e6e"
CPU_SOURCE_MANIFEST_SHA256: str | None = "8477324edae891ebafeb2ec51f61b0b12a3e190a2d9892483f59dd5c88e6db42"
CPU_PROOF_SHA256: str | None = "f9ef0d536ea953c3563d19a12393a48684b06567b15e0ee4b7dcb922c1e9cb9b"
CPU_DONE_SHA256: str | None = "199fe7f4f661447a3acd472e84ef27bfa511c849bec2d9a5bf47c8412e7d3002"
CPU_WRAPPER_EXIT_SHA256: str | None = "af6e226f623cda715d529c1c278955ff28e9f3fbc89b287a52fdde42d8832c53"
CPU_RUN = "early-layer-paired-cpu-audit-run-v1"
CPU_SCHEMA = "scale72-early-layer-paired-decode-audit/v1"
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
LENGTHS = (1024, 2048, 4096, 8192)
CONTEXTS = ("original", "swapped")
ARMS = ("native", "mapped", "early20", "early20_source_zero", "early20_only")
SWAP_CONTEXT, SWAP_ARM = "source_only_swap", "native_original_mapped_swapped"
LAYER_DEVICES = ["cuda:1"] * 27 + ["cuda:2"] * 27 + ["cuda:3"] * 26
SEQUENCE_FIELDS = ("case", "context", "arm", "generated_ids", "answer", "terminated",
                   "terminal_eos_id", "original_correct", "swapped_correct", "correct")
SOURCE_FILES = {
    "diagnostic_early_layer_paired_v1.py": DIAGNOSTIC_SHA256,
    "supervise_early_layer_paired_v1.py": SUPERVISOR_SHA256,
    "policy.json": POLICY_SHA256, "dev-next-iteration-analysis-v14.md": PLAN_SHA256,
    "independent-development-validation.json": REFERENCE_AUDIT_SHA256,
}
ROW_FIELDS = {
    "schema_version", "case", "bucket", "context", "arm", "gold", "counterfactual_gold",
    "counterfactual_answer_changed", "native_layers", "source_features_zeroed",
    "upper_target_cache_zeroed", "partial_native_prefill", "reference_kind", "reference_parity",
    "cache_geometry", "checkpoint_sha256", "generated_ids", "terminated", "answer",
    "terminal_eos_id", "first_token_id", "original_correct", "swapped_correct",
    "original_first_token_nll", "swapped_first_token_nll", "first_logits_sha256",
    "finite_logits", "prefix_cache_tokens", "suffix_tokens", "first_result_cache_tokens",
    "final_cache_tokens", "target_forward_lengths", "correct", "expected_first_token_nll",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def hash_json(value: Any) -> str:
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def exact(actual: Any, expected: Any, message: str) -> None:
    require(encoded(actual) == encoded(expected), message)


def is_sha(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def normalized(value: str) -> str:
    return value.casefold().strip().strip(". !\n")


def sequence_hash(rows: list[dict[str, Any]]) -> str:
    return hash_json([[row[field] for field in SEQUENCE_FIELDS] for row in rows])


def require_resolved_pins() -> None:
    require(all(is_sha(value) for value in (DONE_SHA256, TERMINAL_SUPERVISOR_SHA256,
            TERMINAL_EXIT_SHA256, CPU_AUDITOR_SHA256, CPU_SOURCE_MANIFEST_SHA256,
            CPU_PROOF_SHA256, CPU_DONE_SHA256, CPU_WRAPPER_EXIT_SHA256)),
            "completed diagnostic/CPU evidence pins are unresolved")


def case_index(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    require(len(cases) == 256, "frozen case count differs")
    indexed = {}
    for case in cases:
        case_id = case.get("id")
        require(isinstance(case_id, str) and bool(case_id) and case_id not in indexed,
                "frozen case identity differs")
        require(type(case.get("bucket")) is int and case["bucket"] in LENGTHS
                and type(case.get("target_prefix_tokens")) is int
                and case["target_prefix_tokens"] >= case["bucket"]
                and all(isinstance(case.get(field), str) and bool(case[field])
                        for field in ("answer", "wrong_answer", "base_id")), "frozen case fields differ")
        indexed[cast(str, case_id)] = case
    require(Counter(case["bucket"] for case in cases) == Counter({length: 64 for length in LENGTHS}),
            "frozen length balance differs")
    bases = {case["base_id"] for case in cases}
    require(len(bases) == 8 and all(Counter(case["bucket"] for case in cases if case["base_id"] == base)
            == Counter({length: 8 for length in LENGTHS}) for base in bases), "frozen shared bases differ")
    for length in LENGTHS:
        require(sum(normalized(case["answer"]) != normalized(case["wrong_answer"])
                    for case in cases if case["bucket"] == length) == 16,
                "frozen changed/unchanged counterfactual balance differs")
    return indexed


def reference_index(cases: dict[str, dict[str, Any]], rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    counts = {"native": 3, "sparse": 3, "dense": 3, "split_native": 1,
              "wrong_native": 1, "wrong_source": 1, "source_zero": 1, "target_zero": 1, "no_context": 1}
    expected = {(case, arm, repeat) for case in cases for arm, count in counts.items() for repeat in range(count)}
    require(len(rows) == len(expected) == 3840, "reference product count differs")
    indexed = {}
    for row in rows:
        key = (row.get("case"), row.get("arm"), row.get("repeat"))
        require(type(row.get("repeat")) is int and key in expected and key not in indexed,
                "reference row product differs")
        case = cases[cast(str, row["case"])]
        exact([row.get(k) for k in ("bucket", "gold", "counterfactual_gold", "checkpoint_sha256")],
              [case["bucket"], case["answer"], case["wrong_answer"], CHECKPOINT_SHA256],
              "reference identity/checkpoint differs")
        require(type(row.get("terminated")) is bool and isinstance(row.get("generated_ids"), list)
                and all(type(token) is int and 0 <= token < 152064 for token in row["generated_ids"])
                and isinstance(row.get("answer"), str) and type(row.get("suffix_tokens")) is int
                and row["suffix_tokens"] > 0 and row.get("target_prefix_tokens") == case["target_prefix_tokens"],
                "reference output/geometry differs")
        indexed[key] = row
    require(set(indexed) == expected, "reference product incomplete")
    result = {}
    fields = ("generated_ids", "terminated", "answer", "suffix_tokens", "target_prefix_tokens")
    for case in cases:
        for context, arm, label in (("original", "native", "native"), ("original", "sparse", "mapped"),
                                    ("swapped", "wrong_native", "native"), ("swapped", "wrong_source", "mapped")):
            row = indexed[(case, arm, 0)]
            for repeat in range(counts[arm]):
                exact([indexed[(case, arm, repeat)][f] for f in fields], [row[f] for f in fields],
                      "reference repeated output drift")
            if arm == "native":
                exact([indexed[(case, "split_native", 0)][f] for f in fields], [row[f] for f in fields],
                      "reference native/split drift")
            result[(case, context, label)] = row
    return result


def validate_rows(rows: list[dict[str, Any]], frozen_cases: list[dict[str, Any]],
                  reference_rows: list[dict[str, Any]], eos_ids: list[int]) -> dict[str, Any]:
    cases = case_index(frozen_cases)
    anchors = reference_index(cases, reference_rows)
    require(eos_ids == [151643, 151645], "pinned terminal EOS IDs differ")
    expected_order = [(case["id"], context, arm) for case in frozen_cases for context in CONTEXTS
                      for arm in ARMS + ((SWAP_ARM,) if context == "swapped" else ())]
    expected_order = [(case, SWAP_CONTEXT if arm == SWAP_ARM else context, arm)
                      for case, context, arm in expected_order]
    require(len(rows) == len(expected_order) == 2816, "diagnostic row count differs")
    indexed: dict[tuple[str, str, str], dict[str, Any]] = {}
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for row, expected in zip(rows, expected_order, strict=True):
        require(set(row) == ROW_FIELDS, "diagnostic row fields differ")
        key = (row.get("case"), row.get("context"), row.get("arm"))
        require(key == expected and key not in indexed, "case/context/arm product or order differs")
        case_id, context, arm = expected
        case = cases[case_id]
        active = "swapped" if context == "swapped" else "original"
        exact([row.get(k) for k in ("schema_version", "bucket", "gold", "counterfactual_gold", "checkpoint_sha256")],
              [SCHEMA, case["bucket"], case["answer"], case["wrong_answer"], CHECKPOINT_SHA256],
              "diagnostic case/checkpoint fields differ")
        changed = normalized(case["answer"]) != normalized(case["wrong_answer"])
        exact({k: row.get(k) for k in ("counterfactual_answer_changed", "native_layers", "source_features_zeroed",
                                       "upper_target_cache_zeroed", "partial_native_prefill", "reference_kind", "reference_parity")},
              {"counterfactual_answer_changed": changed,
               "native_layers": 80 if arm == "native" else 0 if arm == "mapped" else 20,
               "source_features_zeroed": arm == "early20_source_zero", "upper_target_cache_zeroed": arm == "early20_only",
               "partial_native_prefill": False, "reference_kind": arm if arm in ARMS[:2] else None,
               "reference_parity": True if arm in ARMS[:2] else None}, "control semantics differ")
        ids, answer, terminated, eos = row.get("generated_ids"), row.get("answer"), row.get("terminated"), row.get("terminal_eos_id")
        require(isinstance(ids, list) and all(type(token) is int and 0 <= token < 152064 for token in ids)
                and not set(ids).intersection(eos_ids) and isinstance(answer, str) and type(terminated) is bool,
                "generated sequence differs")
        ids, answer, terminated = cast(list[int], ids), cast(str, answer), cast(bool, terminated)
        require((terminated and len(ids) < 8 and type(eos) is int and eos in eos_ids)
                or (not terminated and len(ids) == 8 and eos is None), "observed EOS/length differs")
        exact(row["first_token_id"], ids[0] if ids else eos, "first token differs")
        original = terminated and normalized(answer) == normalized(case["answer"])
        swapped = terminated and normalized(answer) == normalized(case["wrong_answer"])
        exact([row["original_correct"], row["swapped_correct"], row["correct"], row["finite_logits"]],
              [original, swapped, swapped if active == "swapped" else original, True], "correctness/finite flags differ")
        require(is_sha(row["first_logits_sha256"]) and all(finite(row[k]) and row[k] >= 0 for k in
                ("original_first_token_nll", "swapped_first_token_nll", "expected_first_token_nll")), "NLL/logit hash differs")
        exact(row["expected_first_token_nll"], row[f"{active}_first_token_nll"], "active NLL differs")
        if not changed:
            exact(row["original_first_token_nll"], row["swapped_first_token_nll"], "unchanged-label NLL differs")
        tokens = case["target_prefix_tokens"]
        suffix = anchors[(case_id, "swapped" if context == "swapped" else "original", "mapped")]["suffix_tokens"]
        geometry = {"layers": 80, "tokens": tokens, "key_shape": [1, 8, tokens, 128],
                    "value_shape": [1, 8, tokens, 128], "dtype": "torch.bfloat16", "layer_devices": LAYER_DEVICES}
        exact(row["cache_geometry"], geometry, "cache geometry/device/dtype differs")
        trace = [suffix] + [1] * (len(ids) if terminated else len(ids) - 1)
        exact([row[k] for k in ("prefix_cache_tokens", "suffix_tokens", "first_result_cache_tokens", "final_cache_tokens", "target_forward_lengths")],
              [tokens, suffix, tokens + suffix, tokens + sum(trace), trace], "forward/cache trace differs")
        if arm in ARMS[:2]:
            anchor = anchors[(case_id, context, arm)]
            exact([ids, terminated, answer], [anchor[k] for k in ("generated_ids", "terminated", "answer")],
                  "unmixed reference anchor differs")
        indexed[expected] = row
        group = groups[f"{case['bucket']}/{context}/{arm}"]
        group.update(requests=1, correct=int(row["correct"]), original_correct=int(original), swapped_correct=int(swapped))
    require(len(indexed) == 2816 and len(groups) == 44 and all(v["requests"] == 64 for v in groups.values()),
            "complete balanced diagnostic product differs")
    outcomes = {}
    swaps = {}
    for length in LENGTHS:
        case_ids = [case_id for case_id, case in cases.items() if case["bucket"] == length]
        for context in CONTEXTS:
            for arm in ARMS[2:]:
                counts = dict.fromkeys(("requests", "mapped_failures", "mapped_successes", "rescues", "regressions",
                    "native_correct_mapped_failures", "native_correct_rescues", "native_incorrect_requests"), 0)
                for case_id in case_ids:
                    n, m, h = (indexed[(case_id, context, a)]["correct"] for a in ("native", "mapped", arm))
                    changes = (1, int(not m), int(m), int(not m and h), int(m and not h),
                               int(n and not m), int(n and not m and h), int(not n))
                    for field, value in zip(counts, changes, strict=True):
                        counts[field] += value
                outcomes[f"{length}/{context}/{arm}"] = counts
        for group_name, changed in (("changed", True), ("unchanged", False)):
            selected = [case_id for case_id in case_ids if (normalized(cases[case_id]["answer"])
                        != normalized(cases[case_id]["wrong_answer"])) is changed]
            require(len(selected) == (16 if changed else 48), "source-only swap group balance differs")
            swap_rows = [indexed[(case_id, SWAP_CONTEXT, SWAP_ARM)] for case_id in selected]
            swaps[f"{length}/{group_name}"] = {
                "requests": len(selected), "original_correct": sum(r["original_correct"] for r in swap_rows),
                "swapped_correct": sum(r["swapped_correct"] for r in swap_rows),
                "neither_correct": sum(not r["original_correct"] and not r["swapped_correct"] for r in swap_rows),
                "original_success_regressions_vs_early20": sum(indexed[(case_id, "original", "early20")]["correct"]
                    and not indexed[(case_id, SWAP_CONTEXT, SWAP_ARM)]["original_correct"] for case_id in selected),
                "original_failure_rescues_vs_early20": sum(not indexed[(case_id, "original", "early20")]["correct"]
                    and indexed[(case_id, SWAP_CONTEXT, SWAP_ARM)]["original_correct"] for case_id in selected),
            }
    return {"engine_summary": {"groups": {k: dict(v) for k, v in sorted(groups.items())},
                "mapped_baseline_outcomes": outcomes, "complete_unique_product": True},
            "source_only_swap": swaps, "rows_checked": 2816, "unique_cases": 256,
            "reference_anchors": 1024, "source_only_swap_checked": 256,
            "source_only_swap_changed": 64, "source_only_swap_unchanged": 192,
            "unique_token_sequences_decoded": len({tuple(row["generated_ids"]) for row in rows}),
            "decoded_sequence_sha256": sequence_hash(rows)}


def fields(actual: dict[str, Any], expected: dict[str, Any], message: str) -> None:
    exact({key: actual.get(key) for key in expected}, expected, message)


def bound(path: Path, digest: str | None) -> dict[str, Any]:
    require(is_sha(digest) and sha(path) == digest, "immutable file differs: " + str(path))
    value = read(path)
    require(isinstance(value, dict), "metadata must be an object: " + str(path))
    return value


def transfer_files() -> set[str]:
    return {f"{SOURCE}/deployment-manifest.json", f"{SOURCE}-deployment.json",
            f"{CAMPAIGN}-launch-RESERVED.json", f"{CAMPAIGN}-launch.json",
            f"{CAMPAIGN}-supervisor.json", f"{CAMPAIGN}-exit.json",
            f"{CAMPAIGN}/provenance.json", f"{CAMPAIGN}/rows.jsonl", f"{CAMPAIGN}/DONE.json"}


def validate_transfer(evidence: Path, name: str, expected: set[str], kind: str) -> None:
    receipt = read(evidence / name)
    fields(receipt, {"kind": kind, "host": "ubuntu@209.20.157.40", "remote_root": REMOTE_ROOT,
        "checkpoint_or_tensor_payloads_transferred": False, "private_training_arrays_transferred": False,
        "frozen_dataset_contents_transferred": False, "final_artifacts_transferred": False}, "transfer scope differs")
    exact(receipt.get("artifact_sha256"), {name: sha(evidence / name) for name in expected}, "transfer hashes differ")
    exact(receipt.get("artifact_bytes"), {name: (evidence / name).stat().st_size for name in expected}, "transfer sizes differ")
    require(all(is_sha(receipt.get(k)) for k in ("collector_sha256", "transfer_utility_sha256")),
            "transfer utility identity is missing")


def no_failure_or_final(evidence: Path) -> None:
    paths = [f"{CAMPAIGN}/ERROR.json", f"{CAMPAIGN}-FAILED.json", f"{CAMPAIGN}-launch-FAILED.json",
             f"{CAMPAIGN}/audits-v1/FAILED.json", f"{CPU_RUN}/FAILED.json", f"{CPU_RUN}-launch-FAILED.json",
             f"{REFERENCE}/final"]
    paths += [f"{REFERENCE}-final{suffix}" for suffix in ("-supervisor.json", "-exit.json", "-FAILED.json",
        "-worker.log", "-RESERVED.json", ".log", "-supervisor.log", "-launch.json", "-launch-reserved.json", "-launch-FAILED.json")]
    require(not any((evidence / name).exists() for name in paths), "failure or final artifacts exist")


def frozen_inputs(evidence: Path) -> dict[str, Any]:
    """Resolve existing metadata and the byte-identical V13 case alias; no payload reads."""
    policy = bound(HERE / "early-layer-paired-policy-v1.json", POLICY_SHA256)
    require(sha(HERE / "dev-next-iteration-analysis-v14.md") == PLAN_SHA256, "frozen plan differs")
    manifest = bound(evidence / SOURCE / "deployment-manifest.json", SOURCE_MANIFEST_SHA256)
    exact(manifest, {"version": SOURCE, "files": SOURCE_FILES}, "source inventory differs")
    for name in ("diagnostic_early_layer_paired_v1.py", "supervise_early_layer_paired_v1.py"):
        require(sha(HERE / name) == SOURCE_FILES[name], "reviewed source differs")
    cases = evidence / "campaign-v13/development/paired-cases.json"
    inputs = policy["input_sha256"]
    for relative, digest in inputs.items():
        path = cases if relative == f"{REFERENCE}/development/paired-cases.json" else evidence / relative
        require(sha(path) == digest, "frozen metadata input differs: " + relative)
    reference = bound(evidence / REFERENCE / "independent-development-validation.json", REFERENCE_AUDIT_SHA256)
    fields(reference, {"protocol_valid": True, "scientific_acceptance_passed": False, "campaign": REFERENCE,
        "raw_rows": 3840, "cases": 256, "selected_adaptation_step": 96, "selected_checkpoint_sha256": CHECKPOINT_SHA256,
        "paired_cases_sha256": sha(cases), "paired_rows_sha256": inputs[f"{REFERENCE}/development/paired-rows.jsonl"],
        "selection_sha256": inputs[f"{REFERENCE}/development/selection.json"],
        "candidate_train_done_sha256": inputs["hardest-record-color-v1/train/DONE.json"]}, "canonical reference differs")
    gates = reference.get("acceptance_gates", {})
    require(len(gates) == 79 and all(type(v) is bool for v in gates.values()) and sum(gates.values()) == 75,
            "reference rejection gates differ")
    selection = read(evidence / REFERENCE / "development/selection.json")
    checkpoint = "hardest-record-color-v1/train/checkpoints/step-00096.pt"
    fields(selection, {"step": 96, "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint": f"{REMOTE_ROOT}/{checkpoint}"}, "selected checkpoint differs")
    bindings = {"evaluation_source_manifest_sha256": EVALUATION_MANIFEST_SHA256,
        "training_source_manifest_sha256": TRAINING_MANIFEST_SHA256,
        "production_source_manifest_sha256": PRODUCTION_MANIFEST_SHA256, "evaluator_sha256": EVALUATOR_SHA256}
    files = {f"{SOURCE}/deployment-manifest.json": SOURCE_MANIFEST_SHA256,
             **{f"{SOURCE}/{name}": digest for name, digest in SOURCE_FILES.items()}, **inputs,
             f"{REFERENCE}/independent-development-validation.json": REFERENCE_AUDIT_SHA256,
             checkpoint: CHECKPOINT_SHA256}
    for version, path, digest in (
        ("hardest-record-color-evaluation-src-v1", evidence / "hardest-record-color-evaluation-src-v1/deployment-manifest.json", EVALUATION_MANIFEST_SHA256),
        ("hardest-record-color-src-v1", evidence / "hardest-record-color-src-v1/deployment-manifest.json", TRAINING_MANIFEST_SHA256),
        ("src-v10", HERE / "deployment-manifest-v10.json", PRODUCTION_MANIFEST_SHA256),
    ):
        source = bound(path, digest)
        require(source.get("version") == version and isinstance(source.get("files"), dict)
                and all(is_sha(v) for v in source["files"].values()), "predecessor source manifest differs")
        files[f"{version}/deployment-manifest.json"] = digest
        files.update({f"{version}/{name}": digest for name, digest in source["files"].items()})
    reference_supervisor = read(evidence / f"{REFERENCE}-development-supervisor.json")
    training = reference_supervisor["verified_training"]
    reference_provenance = read(evidence / REFERENCE / "provenance.json")
    require(sha(evidence / REFERENCE / "provenance.json") == reference["provenance_sha256"], "reference provenance differs")
    require(sha(evidence / "public-model-manifest.json") == reference_provenance["public_model_manifest_sha256"],
            "public model manifest differs")
    return {"policy": policy, "inputs": inputs, "bindings": bindings, "files": files, "cases": cases,
            "training": training, "reference": reference, "reference_provenance": reference_provenance,
            "reference_admission": reference_supervisor["admission"]}


def validate_placement(actual: dict[str, Any], reference: dict[str, Any]) -> None:
    # Memory free bytes vary; identity, placement, and physical device geometry do not.
    exact({k: v for k, v in actual.items() if k != "cuda_devices"},
          {k: v for k, v in reference.items() if k != "cuda_devices"}, "runtime placement differs")
    devices = actual.get("cuda_devices", [])
    require(len(devices) == 4, "CUDA device count differs")
    for actual_device, prior in zip(devices, reference["cuda_devices"], strict=True):
        fields(actual_device, {k: v for k, v in prior.items() if k != "free_bytes"}, "physical GPU identity differs")
        require(type(actual_device.get("free_bytes")) is int
                and 0 <= actual_device["free_bytes"] <= actual_device["total_bytes"], "GPU memory observation differs")


def validate_admission(admission: dict[str, Any], placement: dict[str, Any]) -> None:
    gpus = admission.get("gpus", [])
    require(isinstance(gpus, list) and len(gpus) == 8 and all(isinstance(row, list) and len(row) == 3 for row in gpus),
            "GPU admission snapshot differs")
    exact([row[0] for row in gpus], [str(index) for index in range(8)], "GPU admission indices differ")
    selected = {"GPU-" + device["uuid"] for device in placement["cuda_devices"]}
    require({row[1] for row in gpus[:4]} == selected and all(isinstance(row[2], str)
            and row[2].isdigit() and int(row[2]) >= 74000 for row in gpus[:4]), "GPU admission identity/free memory differs")
    processes = admission.get("compute_processes")
    require(isinstance(processes, str) and not any(line.split(",")[0].strip() in selected
            for line in cast(str, processes).splitlines()) and finite(admission.get("time")), "selected GPUs were not idle at admission")


def validate_terminal(evidence: Path, frozen: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    done = bound(evidence / CAMPAIGN / "DONE.json", DONE_SHA256)
    supervisor = bound(evidence / f"{CAMPAIGN}-supervisor.json", TERMINAL_SUPERVISOR_SHA256)
    terminal = bound(evidence / f"{CAMPAIGN}-exit.json", TERMINAL_EXIT_SHA256)
    provenance = read(evidence / CAMPAIGN / "provenance.json")
    fields(done, {"schema_version": SCHEMA, "status": "complete", "requests": 2816,
        "rows_sha256": sha(evidence / CAMPAIGN / "rows.jsonl"),
        "provenance_sha256": sha(evidence / CAMPAIGN / "provenance.json"), "script_sha256": DIAGNOSTIC_SHA256,
        "unmixed_reference_parity_required": True, "diagnostic_only": True, "general_language_claim": False,
        "serving_speed_claim": False, "partial_native_prefill": False, "final_data_used": False}, "diagnostic DONE differs")
    fields(provenance, {"schema_version": SCHEMA, "diagnostic_only": True, "serving_speed_claim": False,
        "final_data_used": False, "partial_native_prefill": False, "request_count": 2816,
        "contexts": list(CONTEXTS), "arms": list(ARMS), "source_only_swap_arm": SWAP_ARM,
        "early_native_layers": 20, "target_layers": 80, **frozen["bindings"], "training": frozen["training"],
        "bound_files_sha256": frozen["files"], "policy_sha256": POLICY_SHA256, "plan_sha256": PLAN_SHA256,
        "independent_audit_sha256": REFERENCE_AUDIT_SHA256, "checkpoint_sha256": CHECKPOINT_SHA256,
        "selection_sha256": frozen["reference"]["selection_sha256"], "paired_cases_sha256": sha(frozen["cases"]),
        "paired_rows_sha256": frozen["reference"]["paired_rows_sha256"], "policy": frozen["policy"]}, "diagnostic provenance differs")
    fields(supervisor, {"status": "complete", "campaign": CAMPAIGN, "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "policy_sha256": POLICY_SHA256, "independent_audit_sha256": REFERENCE_AUDIT_SHA256,
        "verified_inputs": frozen["inputs"], "verified_training": frozen["training"],
        "frozen_source_bindings": frozen["bindings"], "completed": terminal,
        "command": [f"{REMOTE_ROOT}/runtime-v2/bin/python", "-u", f"{REMOTE_ROOT}/{SOURCE}/diagnostic_early_layer_paired_v1.py",
                    "--root", REMOTE_ROOT, "--output", f"{REMOTE_ROOT}/{CAMPAIGN}"]}, "diagnostic supervisor differs")
    require(not any(k in supervisor for k in ("error", "traceback", "has_failure")), "supervisor failure evidence exists")
    fields(terminal, {"exit_code": 0, "done_sha256": DONE_SHA256, "worker_pid": supervisor.get("worker_pid")}, "worker terminal differs")
    require(all(type(supervisor.get(k)) is int and supervisor[k] > 0 for k in ("pid", "worker_pid", "lock_inode"))
            and finite(supervisor.get("started")) and finite(terminal.get("finished"))
            and terminal["finished"] >= supervisor["started"], "supervisor identity/timing differs")
    validate_placement(done.get("placement", {}), frozen["reference_provenance"]["placement"])
    validate_admission(supervisor.get("admission", {}), done["placement"])
    exact(done.get("numerical_policy"), {**frozen["reference_provenance"]["numerical_policy"],
        "inference_mode": True, "grad_enabled": False}, "numerical policy differs")
    deployed = read(evidence / f"{SOURCE}-deployment.json")
    source_binding = {"source_version": SOURCE, "source_manifest_sha256": SOURCE_MANIFEST_SHA256, "source_files_sha256": SOURCE_FILES,
        "policy_sha256": POLICY_SHA256, "independent_audit_sha256": REFERENCE_AUDIT_SHA256, "input_sha256": frozen["inputs"]}
    fields(deployed, {**source_binding, "phase": "deploy", "status": "deployed", "diagnostic_launched": False,
        "checkpoint_payloads_transferred": False, "private_tensors_transferred": False, "frozen_datasets_transferred": False,
        "private_training_arrays_transferred": False, "final_artifacts_transferred": False}, "deployment receipt differs")
    reserved = read(evidence / f"{CAMPAIGN}-launch-RESERVED.json")
    fields(reserved, {**source_binding, "phase": "launch", "deployment_receipt_sha256": sha(evidence / f"{SOURCE}-deployment.json")},
           "launch reservation differs")
    validate_admission(reserved.get("admission", {}), done["placement"])
    launch = read(evidence / f"{CAMPAIGN}-launch.json")
    exact(launch, {**reserved, "status": "launched", "pid": supervisor["pid"],
        "reservation_sha256": sha(evidence / f"{CAMPAIGN}-launch-RESERVED.json"), "finished": launch.get("finished")}, "launch receipt differs")
    require(reserved.get("lock_inode") == supervisor["lock_inode"] and finite(launch.get("finished"))
            and finite(reserved.get("started")) and reserved["started"] <= launch["finished"] <= terminal["finished"], "launch order/lock differs")
    validate_transfer(evidence, f"{CAMPAIGN}-completed-transfer.json", transfer_files(), "development")
    return done, provenance


def cpu_artifacts(evidence: Path, frozen: dict[str, Any]) -> dict[str, str]:
    paths = {"rows": f"{CAMPAIGN}/rows.jsonl", "diagnostic_done": f"{CAMPAIGN}/DONE.json",
        "provenance": f"{CAMPAIGN}/provenance.json", "diagnostic_supervisor": f"{CAMPAIGN}-supervisor.json",
        "diagnostic_exit": f"{CAMPAIGN}-exit.json", "diagnostic_source_manifest": f"{SOURCE}/deployment-manifest.json",
        "reference_rows": f"{REFERENCE}/development/paired-rows.jsonl", "selection": f"{REFERENCE}/development/selection.json",
        "independent_development_audit": f"{REFERENCE}/independent-development-validation.json",
        "public_model_manifest": "public-model-manifest.json", "audit_source_manifest": f"{CPU_SOURCE}/deployment-manifest.json"}
    return {**{key: sha(evidence / name) for key, name in paths.items()}, "paired_cases": sha(frozen["cases"]),
            "selected_checkpoint": CHECKPOINT_SHA256}


def validate_cpu_proof(evidence: Path, frozen: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    directory = evidence / CAMPAIGN / "audits-v1"
    manifest = bound(evidence / CPU_SOURCE / "deployment-manifest.json", CPU_SOURCE_MANIFEST_SHA256)
    exact(manifest, {"version": CPU_SOURCE, "files": {"audit_early_layer_paired_decode_v1.py": CPU_AUDITOR_SHA256}},
          "CPU auditor source inventory differs")
    require(sha(HERE / "audit_early_layer_paired_decode_v1.py") == CPU_AUDITOR_SHA256, "reviewed CPU auditor differs")
    proof = bound(directory / "cpu-decode-audit.json", CPU_PROOF_SHA256)
    terminal = bound(directory / "DONE.json", CPU_DONE_SHA256)
    reservation = read(directory / "RESERVED.json")
    artifacts = cpu_artifacts(evidence, frozen)
    counts = {key: result[key] for key in ("rows_checked", "unique_cases", "reference_anchors", "source_only_swap_checked",
        "source_only_swap_changed", "source_only_swap_unchanged", "unique_token_sequences_decoded")}
    common = {"auditor_sha256": CPU_AUDITOR_SHA256, "audit_source_manifest_sha256": CPU_SOURCE_MANIFEST_SHA256}
    fields(reservation, {"schema_version": CPU_SCHEMA, "status": "reserved", "campaign": CAMPAIGN,
        "machine_id_sha256": MACHINE_ID_SHA256, "artifact_sha256": artifacts, **common}, "CPU reservation differs")
    public = read(evidence / "public-model-manifest.json")["target"]
    fields(public, {"repository": "Qwen/Qwen2.5-72B-Instruct", "revision": "1793d8dc84ca3da170f80213bdb82b082f9a65c0"},
           "pinned target tokenizer identity differs")
    tokenizer_files = {item["file"]: item["sha256"] for item in public["files"] if item["file"] in
        {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"}}
    require(len(tokenizer_files) == 6, "target tokenizer manifest incomplete")
    expected = {"schema_version": CPU_SCHEMA, "campaign": CAMPAIGN, "status": "passed", "validation_passed": True, "cpu_only": True,
        "cuda_initialized": False, "model_parameters_loaded": False, "checkpoint_payloads_loaded": False,
        "final_data_bytes_read": False, "likelihood_values_recomputed": False, "artifact_sha256": artifacts,
        "final_data_used": False, "checkpoint_payloads_transferred": False, "frozen_dataset_contents_transferred": False,
        "private_arrays_emitted": False, "saved_outputs_altered": False, "source_version": CPU_SOURCE,
        "target_model_id": public["repository"], "target_revision": public["revision"],
        "context_requests_checked": 2560, "allowed_eos_ids_sha256": hash_json([151643, 151645]),
        "decoded_sequence_sha256": result["decoded_sequence_sha256"], "target_files_sha256": tokenizer_files,
        "reservation_sha256": sha(directory / "RESERVED.json"), **common, **counts}
    for field in ("decoded_answers_verified", "correctness_verified", "terminal_eos_verified", "cache_geometry_verified",
                  "forward_trace_verified", "control_metadata_verified", "reference_parity_verified", "complete_product_verified",
                  "suffix_answer_tokenization_verified", "source_only_swap_labels_verified"):
        expected[field] = True
    for alias, key in {"rows_sha256": "rows", "diagnostic_done_sha256": "diagnostic_done", "provenance_sha256": "provenance",
        "source_manifest_sha256": "diagnostic_source_manifest", "paired_cases_sha256": "paired_cases",
        "reference_rows_sha256": "reference_rows", "selected_checkpoint_sha256": "selected_checkpoint"}.items():
        expected[alias] = artifacts[key]
    fields(proof, expected, "original-host decode proof differs")
    fields(terminal, {"schema_version": CPU_SCHEMA, "status": "complete", "validation_passed": True,
        "audit_sha256": CPU_PROOF_SHA256, "reservation_sha256": sha(directory / "RESERVED.json"), **common,
        "rows_checked": 2816, "cpu_only": True, "cuda_initialized": False}, "CPU auditor DONE differs")
    require(finite(reservation.get("started_at")) and finite(terminal.get("finished_at"))
            and terminal["finished_at"] >= reservation["started_at"], "CPU auditor timing differs")
    wrapper_exit = bound(evidence / CPU_RUN / "auditor-exit.json", CPU_WRAPPER_EXIT_SHA256)
    wrapper_launch = read(evidence / CPU_RUN / "auditor-launch.json")
    fields(wrapper_launch, {"command": [f"{REMOTE_ROOT}/runtime-v2/bin/python", "-u",
        f"{REMOTE_ROOT}/{CPU_SOURCE}/audit_early_layer_paired_decode_v1.py", "--root", REMOTE_ROOT],
        "cpu_only": True, "source_manifest_sha256": CPU_SOURCE_MANIFEST_SHA256}, "CPU wrapper command differs")
    exact(wrapper_exit, {**wrapper_launch, "exit_code": 0, "finished": wrapper_exit.get("finished")}, "CPU wrapper exit differs")
    require(type(wrapper_launch.get("pid")) is int and wrapper_launch["pid"] > 0
            and finite(wrapper_launch.get("started")) and finite(wrapper_exit.get("finished"))
            and wrapper_launch["started"] <= reservation["started_at"] <= terminal["finished_at"] <= wrapper_exit["finished"],
            "CPU wrapper process/timing differs")
    wrapper_done = read(evidence / CPU_RUN / "DONE.json")
    fields(wrapper_done, {"exit_code": 0, "task": "decode", "proof_sha256": CPU_PROOF_SHA256,
        "audit_done_sha256": CPU_DONE_SHA256}, "CPU wrapper DONE differs")
    require(finite(wrapper_done.get("finished")) and wrapper_done["finished"] >= wrapper_exit["finished"],
            "CPU wrapper completion timing differs")
    return proof


def validate_cpu_transport(evidence: Path) -> None:
    terminal_names = [f"{CAMPAIGN}/{name}" for name in ("rows.jsonl", "DONE.json", "provenance.json")]
    terminal_names += [f"{CAMPAIGN}-supervisor.json", f"{CAMPAIGN}-exit.json", f"{SOURCE}/deployment-manifest.json"]
    binding = {"source_version": CPU_SOURCE, "source_manifest_sha256": CPU_SOURCE_MANIFEST_SHA256,
        "source_files_sha256": {"audit_early_layer_paired_decode_v1.py": CPU_AUDITOR_SHA256},
        "terminal_sha256": {name: sha(evidence / name) for name in terminal_names}}
    deployment = read(evidence / f"{CPU_SOURCE}-deployment.json")
    fields(deployment, {**binding, "phase": "deploy", "status": "deployed", "audit_launched": False,
        "checkpoint_payloads_transferred": False, "private_inputs_transferred": False,
        "private_arrays_transferred": False, "logs_transferred": False}, "CPU deployment differs")
    reservation_path = evidence / f"{CPU_RUN}-launch-RESERVED.json"
    reservation, launch = read(reservation_path), read(evidence / f"{CPU_RUN}-launch.json")
    fields(reservation, {**binding, "phase": "launch", "cpu_only": True, "cuda_visible_devices": ""}, "CPU launch reservation differs")
    require(is_sha(reservation.get("runner_sha256")) and type(reservation.get("lock_inode")) is int
            and reservation["lock_inode"] > 0 and finite(reservation.get("started")), "CPU runner/lock identity differs")
    exact(launch, {**reservation, "status": "launched", "pid": launch.get("pid"), "finished": launch.get("finished"),
        "reservation_sha256": sha(reservation_path)}, "CPU launch receipt differs")
    require(type(launch.get("pid")) is int and launch["pid"] > 0 and finite(launch.get("finished"))
            and launch["finished"] >= reservation["started"], "CPU launch process/timing differs")
    expected = {f"{CPU_SOURCE}/deployment-manifest.json", f"{CPU_SOURCE}-deployment.json",
        f"{CPU_RUN}-launch-RESERVED.json", f"{CPU_RUN}-launch.json"}
    expected |= {f"{CPU_RUN}/{name}" for name in ("auditor-launch.json", "auditor-exit.json", "DONE.json")}
    expected |= {f"{CAMPAIGN}/audits-v1/{name}" for name in ("RESERVED.json", "cpu-decode-audit.json", "DONE.json")}
    validate_transfer(evidence, f"{CAMPAIGN}-cpu-audit-transfer.json", expected, "completed_cpu_audits")


def audit(evidence: Path = DEFAULT_EVIDENCE) -> dict[str, Any]:
    require_resolved_pins()
    no_failure_or_final(evidence)
    # Require all successful CPU products before reading any new quality rows.
    bound(evidence / CAMPAIGN / "audits-v1/cpu-decode-audit.json", CPU_PROOF_SHA256)
    bound(evidence / CAMPAIGN / "audits-v1/DONE.json", CPU_DONE_SHA256)
    bound(evidence / CPU_RUN / "auditor-exit.json", CPU_WRAPPER_EXIT_SHA256)
    frozen = frozen_inputs(evidence)
    done, _ = validate_terminal(evidence, frozen)
    result = validate_rows(jsonl(evidence / CAMPAIGN / "rows.jsonl"), read(frozen["cases"]),
        jsonl(evidence / REFERENCE / "development/paired-rows.jsonl"), [151643, 151645])
    exact(done.get("summary"), result["engine_summary"], "saved engine summary differs from independent recomputation")
    validate_cpu_proof(evidence, frozen, result)
    validate_cpu_transport(evidence)
    no_failure_or_final(evidence)
    return {"schema_version": "scale72-early-layer-paired-independent-validation/v1", "campaign": CAMPAIGN,
        "protocol_valid": True, "diagnostic_only": True, "scientific_acceptance_evaluated": False,
        "serving_speed_claim": False, "final_data_used": False, "private_payloads_read": False,
        "rows_sha256": done["rows_sha256"], "checkpoint_sha256": CHECKPOINT_SHA256, "selected_step": 96,
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256, "diagnostic_done_sha256": DONE_SHA256,
        "terminal_supervisor_sha256": TERMINAL_SUPERVISOR_SHA256, "terminal_exit_sha256": TERMINAL_EXIT_SHA256,
        "cpu_proof_sha256": CPU_PROOF_SHA256, "cpu_done_sha256": CPU_DONE_SHA256,
        "cpu_wrapper_exit_sha256": CPU_WRAPPER_EXIT_SHA256, "auditor_sha256": CPU_AUDITOR_SHA256,
        "audit_source_manifest_sha256": CPU_SOURCE_MANIFEST_SHA256, "reference_audit_sha256": REFERENCE_AUDIT_SHA256,
        "validator_sha256": sha(Path(__file__)), "rows_checked": 2816, "unique_cases": 256, "reference_anchors": 1024,
        "decoded_sequence_sha256": result["decoded_sequence_sha256"],
        "recomputed_summary": {**result["engine_summary"], "source_only_swap": result["source_only_swap"]},
        "limitations": ["Synthetic development diagnostic: eight shared fact sets across four lengths.",
            "Full native 80-layer prefill is retained; this does not measure serving speed.",
            "New terminal EOS IDs are observed; historical anchors bind saved token IDs, termination flags, and answers.",
            "CPU proof recomputes decoding and labels, not model likelihoods or hidden tensors."]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.evidence)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
