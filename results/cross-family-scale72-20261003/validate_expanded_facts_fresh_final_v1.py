"""Local raw-row validator for expanded-facts fresh-final evidence."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
DEFAULT_EVIDENCE = HERE / "remote-evidence"
OUTPUT_NAME = "expanded-facts-fresh-final-v1"
CHECKPOINT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
CONFIG_SHA256 = "8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd"
TRAIN_DONE_SHA256 = "67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524"
LENGTHS = (1024, 2048, 4096, 8192)
ACCEPTANCE_GATE_COUNT = 79
V13_VALIDATOR_SHA256 = "4fd3dad65ef8f2a39b292da3f17a8993c53e3aa7b2a28a8736484daab20cedff"
V11_VALIDATOR_SHA256 = "2786f030d49370f72a8a7f9652ef075b6c28543c6ac99c884bf10e20c2f5e287"
ROW_CONTRACT_SHA256 = "ed55887eb1789df8831e255d89e705727e7246f768d966cf2b4cc7d09cbebb33"
ADMISSION_PROOF_SHA256 = {
    "expanded-facts-evaluation-v1/independent-development-validation.json": "6f9dcd8ffad1b918bc0eb6a63e4bd72582c6496094b60ea625874796de96352b",
    "expanded-facts-evaluation-v1/audits-v1/development-tokenizer-audit.json": "f7701f51ba0c6737d0855c73b469cd5adcd4a4de1ff00b5eeda876d677311270",
    "expanded-facts-evaluation-v1/audits-v1/checkpoint-hash-validation.json": "b9ba2f850d4676c50532801ff35ee396bbe05c7fe747bd69ebc4965b1aedd3e0",
    "expanded-facts-evaluation-v1/audits-v1/completed-cpu-audits.json": "62f34bf7dab29897eba9ed30df1beeee8f42b2a01c2fd008f60c263be67334dd",
    "expanded-facts-evaluation-v1/audits-v1/generated-token-decode-audit.json": "2abfd4f337177f2ad5343c6d7e232e7d1e94fd4a4915788294cdae8b3efb863d",
}

# Filled from the single immutable final and its completed CPU audit.
FRESH_FINAL_SOURCE_SHA256: dict[str, str | None] = {
    "expanded-facts-fresh-final-src-v1/deployment-manifest.json": "3c8daec236fba00a8ee661e6a5e9f62519698650d600307348e8a5e009f4075d",
    "expanded-facts-fresh-final-src-v1/evaluate_expanded_facts_fresh_final_v1.py": "a7c397c4c8cb6b104e527a3bedeb89147c47f8ad8627d01f2fffbd5e58579cf2",
    "expanded-facts-fresh-final-src-v1/supervise_expanded_facts_fresh_final_v1.py": "c20d8261ff82d4db58ab64ad5bd108c3070c56dd09929f1d04a05881945e9d66",
}
FINAL_ARTIFACT_SHA256: dict[str, str | None] = {
    "expanded-facts-fresh-final-v1-final-supervisor.json": "ba5478fa5fed8b1bed1d531ad1746d36fcdc78f9fefd9fb97e8b808e697d16b1",
    "expanded-facts-fresh-final-v1-final-exit.json": "6104c7ef6384f577454d2657e171f768f107b400d186a1a4069ddf1e16239e21",
    "expanded-facts-fresh-final-v1/provenance.json": "18dc43a5e503cec5021f5f832c39e22ed19baba0870a9c07f83d880935b23210",
    "expanded-facts-fresh-final-v1/final/DONE.json": "75c3cf4b9d2523a1c947a30671a53477c4f81a73030ee16b97444f061bd75373",
    "expanded-facts-fresh-final-v1/final/warmup-8k.json": "b42cfe3a9ed8e907acc95610d61a097fa8bcda055908785e606f7aeffe7b131e",
    "expanded-facts-fresh-final-v1/final/rows.jsonl": "6a18d671b876d7748d81e20144592398f413b825f15e0e79344659987d2c4177",
    "expanded-facts-fresh-final-v1/final/summary.json": "ed8f85fd125daf212e197224dfd99c3b4b8cfeaa32ffbaad7475a042b713fb81"
}
CPU_AUDIT_SHA256: dict[str, str | None] = {
    "completed-expanded-facts-fresh-final-audit-src-v1/deployment-manifest.json": "68718058cd5dc4f5a62b7b6eada9272ae34d16bb446501d163ba3e6bedabd42d",
    "completed-expanded-facts-fresh-final-audit-src-v1/run_completed_expanded_facts_fresh_final_audit_v1.py": "0946052a3342da591ee96d0de71b01c00ca29138d954c1a2c2e372af911951d6",
    "expanded-facts-fresh-final-v1/audits-v1/final-cpu-audit-RESERVED.json": "a6bf36b104c97ca076f66df2e88196608e114ca68083f8fa94a502e6cc99459a",
    "expanded-facts-fresh-final-v1/audits-v1/final-cpu-audit.json": "5f2ad433d05cadc13b12e245eb9f4987ce1c503c45300719d1260e25d9901a5e",
    "expanded-facts-fresh-final-v1/audits-v1/DONE.json": "4bccad5bbfafaaeb75428577409eeb3cec5e3377f357e6f3cb20b2c4abf3e630"
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def require_pins() -> None:
    values = {**FRESH_FINAL_SOURCE_SHA256, **FINAL_ARTIFACT_SHA256, **CPU_AUDIT_SHA256}
    unresolved = sorted(name for name, value in values.items()
                        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None)
    if unresolved:
        raise RuntimeError("unresolved fresh-final validation pins: " + ", ".join(unresolved))


def _module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import reviewed final validator")
    module = importlib.util.module_from_spec(spec)
    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prior
    return module


def reviewed_contract() -> Any:
    v13 = HERE / "validate_results_v13.py"
    v11 = HERE / "validate_results_v11.py"
    row = HERE.parent / "cross-family-sparse-scale32-20261002/validate_final.py"
    if (digest(v13) != V13_VALIDATOR_SHA256 or digest(v11) != V11_VALIDATOR_SHA256
            or digest(row) != ROW_CONTRACT_SHA256):
        raise RuntimeError("reviewed historical final contract differs")
    module = _module(v13, "expanded_facts_fresh_final_historical_contract")
    if (digest(module.legacy.CONTRACT_PATH) != ROW_CONTRACT_SHA256
            or Path(module.__file__ or "").resolve() != v13.resolve()):
        raise RuntimeError("reviewed historical final contract origin differs")
    return module


def verify_hashes(evidence: Path) -> dict[str, str]:
    local_final_sources = {
        "expanded-facts-fresh-final-src-v1/evaluate_expanded_facts_fresh_final_v1.py":
            HERE / "evaluate_expanded_facts_fresh_final_v1.py",
        "expanded-facts-fresh-final-src-v1/supervise_expanded_facts_fresh_final_v1.py":
            HERE / "supervise_expanded_facts_fresh_final_v1.py",
    }
    actual = {
        name: digest(local_final_sources.get(name, evidence / name)) for name in (
            *FRESH_FINAL_SOURCE_SHA256, *FINAL_ARTIFACT_SHA256, *CPU_AUDIT_SHA256)}
    expected = {**FRESH_FINAL_SOURCE_SHA256, **FINAL_ARTIFACT_SHA256, **CPU_AUDIT_SHA256}
    if actual != expected:
        raise RuntimeError("retrieved fresh-final evidence differs from frozen pins")
    manifest = read(evidence / "expanded-facts-fresh-final-src-v1/deployment-manifest.json")
    if (manifest.get("version") != "expanded-facts-fresh-final-src-v1"
            or manifest.get("files") != {
                Path(name).name: FRESH_FINAL_SOURCE_SHA256[name]
                for name in local_final_sources}):
        raise RuntimeError("retrieved final manifest differs from reviewed local source")
    return actual


def verify_lineage(evidence: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    verify_hashes(evidence)
    output = evidence / OUTPUT_NAME
    if ((evidence / f"{OUTPUT_NAME}-final-FAILED.json").exists()
            or (output / "audits-v1/final-cpu-audit-FAILED.json").exists()
            or (output / "data/final.json").exists()
            or (output / "final/cases.json").exists()):
        raise RuntimeError("retrieved fresh-final evidence contains failure or private cases")
    done = read(output / "final/DONE.json")
    provenance = read(output / "provenance.json")
    verified_training = provenance.get("verified_training", {})
    supervisor = read(evidence / f"{OUTPUT_NAME}-final-supervisor.json")
    exit_receipt = read(evidence / f"{OUTPUT_NAME}-final-exit.json")
    proof = read(output / "audits-v1/final-cpu-audit.json")
    audit_done = read(output / "audits-v1/DONE.json")
    reservation_path = output / "audits-v1/final-cpu-audit-RESERVED.json"
    audit_source_dir = evidence / "completed-expanded-facts-fresh-final-audit-src-v1"
    audit_manifest_path = audit_source_dir / "deployment-manifest.json"
    audit_manifest = read(audit_manifest_path)
    audit_script = audit_source_dir / "run_completed_expanded_facts_fresh_final_audit_v1.py"
    expected_audit_source = {
        "source_version": "completed-expanded-facts-fresh-final-audit-src-v1",
        "source_manifest_sha256": digest(audit_manifest_path),
        "auditor_sha256": digest(audit_script),
    }
    if (supervisor.get("status") != "complete" or supervisor.get("retry_allowed") is not False
            or exit_receipt.get("exit_code") != 0
            or exit_receipt.get("done_sha256") != digest(output / "final/DONE.json")
            or done.get("schema_version") != "scale72-expanded-facts-fresh-final/v1"
            or done.get("status") != "complete" or done.get("evaluation_completed") is not True
            or done.get("checkpoint_sha256") != CHECKPOINT_SHA256
            or done.get("raw_rows") != 3840 or done.get("cases") != 256
            or provenance.get("selected_checkpoint_sha256") != CHECKPOINT_SHA256
            or verified_training.get("config_sha256") != CONFIG_SHA256
            or verified_training.get("train_done_sha256") != TRAIN_DONE_SHA256
            or verified_training.get("checkpoint_sha256", {}).get("step-00512.pt")
            != CHECKPOINT_SHA256
            or proof.get("schema_version")
            != "scale72-expanded-facts-fresh-final-cpu-audit/v1"
            or proof.get("validation_passed") is not True or proof.get("cpu_only") is not True
            or proof.get("cuda_initialized") is not False or proof.get("campaign") != OUTPUT_NAME
            or proof.get("checkpoint_sha256") != CHECKPOINT_SHA256
            or proof.get("config_sha256") != CONFIG_SHA256
            or proof.get("train_done_sha256") != TRAIN_DONE_SHA256
            or proof.get("private_final_cases_exported") is not False
            or proof.get("private_token_arrays_exported") is not False
            or proof.get("native_split_no_context_initial_trace_verified") is not True
            or proof.get("raw_geometry_audit", {}).get(
                "arm_specific_cache_geometry_verified") is not True
            or proof.get("terminal_sha256") != FINAL_ARTIFACT_SHA256
            or proof.get("admission_proof_sha256") != ADMISSION_PROOF_SHA256
            or proof.get("source") != expected_audit_source
            or proof.get("reservation_sha256") != digest(reservation_path)
            or audit_done.get("status") != "complete" or audit_done.get("exit_code") != 0
            or audit_done.get("proof_sha256") != digest(
                output / "audits-v1/final-cpu-audit.json")
            or audit_done.get("reservation_sha256") != digest(reservation_path)
            or {name: audit_done.get(name) for name in expected_audit_source}
            != expected_audit_source
            or audit_manifest.get("version") != expected_audit_source["source_version"]
            or audit_manifest.get("files") != {
                audit_script.name: expected_audit_source["auditor_sha256"]}):
        raise RuntimeError("fresh-final terminal or CPU proof lineage differs")
    artifact_paths = {
        "rows": output / "final/rows.jsonl", "summary": output / "final/summary.json",
        "warmup": output / "final/warmup-8k.json", "provenance": output / "provenance.json",
    }
    if any(done.get("artifact_sha256", {}).get(name) != digest(path)
           for name, path in artifact_paths.items()):
        raise RuntimeError("fresh-final DONE artifact binding differs")
    decode = proof.get("decode_audit", {})
    if (decode.get("rows") != 3840 or decode.get("cases") != 256
            or decode.get("rows_per_case") != 15
            or decode.get("rows_sha256") != digest(output / "final/rows.jsonl")
            or decode.get("cases_sha256") != proof.get("final_data_sha256")
            or decode.get("all_answers_redecoded_exactly") is not True
            or decode.get("all_correctness_recomputed") is not True
            or decode.get("no_terminal_eos_ids_retained") is not True
            or decode.get("termination_trace_geometry_valid") is not True
            or done.get("artifact_sha256", {}).get("final_data") != proof.get("final_data_sha256")):
        raise RuntimeError("fresh-final decode/private-data proof differs")
    if (type(proof.get("supervision_eos_id")) is not int
            or proof.get("generated_terminal_eos_limitation") != (
                "generated_ids omits the terminal EOS ID; the audit verifies the terminated flag "
                "and exact forward/cache trace geometry but cannot recover the omitted terminal ID")):
        raise RuntimeError("fresh-final supervision/runtime EOS distinction differs")
    return {"done": done, "provenance": provenance, "supervisor": supervisor}, proof


def projected_cases(rows: list[dict[str, Any]], proof: dict[str, Any]) -> list[dict[str, Any]]:
    projection = proof.get("case_projection")
    allowed = {"case_id", "bucket", "base_id_sha256",
               "original_identity_sha256", "wrong_identity_sha256"}
    if (not isinstance(projection, list) or len(projection) != 256
            or proof.get("case_projection_sha256") != hash_json(projection)
            or any(not isinstance(item, dict) or set(item) != allowed for item in projection)):
        raise RuntimeError("fresh-final safe case projection differs")
    pattern = re.compile(r"[0-9a-f]{64}")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    row_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for row in rows:
        case_id = row.get("case")
        if isinstance(case_id, str) and case_id not in row_groups:
            order.append(case_id)
        row_groups[str(case_id)].append(row)
    if order != [item.get("case_id") for item in projection]:
        raise RuntimeError("fresh-final projected case order differs from raw rows")
    cases = []
    for item in projection:
        case_id, bucket = item.get("case_id"), item.get("bucket")
        if (not isinstance(case_id, str) or type(bucket) is not int or bucket not in LENGTHS
                or any(not isinstance(item.get(name), str)
                       or pattern.fullmatch(item[name]) is None for name in allowed - {"case_id", "bucket"})):
            raise RuntimeError("fresh-final projected one-way identifiers differ")
        case_rows = row_groups[case_id]
        if len(case_rows) != 15:
            raise RuntimeError("fresh-final projected row count differs")
        gold = {row.get("gold") for row in case_rows}
        wrong = {row.get("counterfactual_gold") for row in case_rows}
        if (len(gold) != 1 or len(wrong) != 1
                or any(row.get("bucket") != bucket for row in case_rows)):
            raise RuntimeError("fresh-final projected row labels differ")
        groups[item["base_id_sha256"]].append(item)
        cases.append({"id": case_id, "bucket": bucket,
                      "answer": next(iter(gold)), "wrong_answer": next(iter(wrong))})
    if (Counter(item["bucket"] for item in projection)
            != Counter({length: 64 for length in LENGTHS}) or len(groups) != 64
            or len({item["case_id"] for item in projection}) != 256
            or len({item[name] for item in projection
                    for name in ("original_identity_sha256", "wrong_identity_sha256")}) != 128
            or any(item["original_identity_sha256"] == item["wrong_identity_sha256"]
                   for item in projection)):
        raise RuntimeError("fresh-final projected case cardinality differs")
    for group in groups.values():
        if (len(group) != 4 or {item["bucket"] for item in group} != set(LENGTHS)
                or len({item["original_identity_sha256"] for item in group}) != 1
                or len({item["wrong_identity_sha256"] for item in group}) != 1):
            raise RuntimeError("fresh-final projected shared-base geometry differs")
    expected_claims = {
        "case_count": 256, "unique_case_ids": 256, "unique_base_ids": 64,
        "unique_factual_identities": 128,
        "length_counts": {str(length): 64 for length in LENGTHS},
        "each_base_occurs_once_per_length": True,
        "original_and_wrong_identity_stable_across_lengths": True,
        "all_final_identities_owned_by_test_split": True,
        "train_dev_warmup_identity_overlap": 0, "historical_exclusion_overlap": 0,
        "teacher_forcing_answer_eos_pairs_checked": 512,
    }
    if any(proof.get(name) != value for name, value in expected_claims.items()):
        raise RuntimeError("fresh-final private-case aggregate proof differs")
    return cases


def audit(evidence: Path) -> dict[str, Any]:
    require_pins()
    terminal, proof = verify_lineage(evidence)
    output = evidence / OUTPUT_NAME
    raw_rows = jsonl(output / "final/rows.jsonl")
    cases = projected_cases(raw_rows, proof)
    historical = reviewed_contract()
    contract = historical.legacy.contract
    contract.CHECKPOINT = CHECKPOINT_SHA256
    indexed = contract.check_rows(raw_rows, cases, stage="fresh_final", controls=True)
    metrics = historical.legacy._metrics(raw_rows, cases, indexed, bootstrap=True)
    summary = read(output / "final/summary.json")
    historical.legacy._require_summary(
        summary, metrics, raw_rows, cases, indexed, label="fresh final")
    gates = historical.legacy._acceptance_gates(
        metrics, raw_rows, cases, indexed, development_policy=False)
    done = terminal["done"]
    if (not isinstance(gates, dict) or len(gates) != ACCEPTANCE_GATE_COUNT
            or any(type(value) is not bool for value in gates.values())
            or done.get("quality_gates") != gates
            or done.get("failed_quality_gates")
            != sorted(name for name, passed in gates.items() if not passed)
            or done.get("quality_passed") is not all(gates.values())
            or summary.get("gates") != {
                "dense_sparse_generated_token_eos_exact": gates[
                    "dense_sparse_generated_token_eos_exact"],
                "all_timing_logits_finite": gates["all_timing_logits_finite"],
            }):
        raise RuntimeError("fresh-final reported quality gates differ from raw rows")
    return {
        "schema_version": "independent-scale72-expanded-facts-fresh-final-validation/v1",
        "validation_passed": True, "protocol_valid": True,
        "quality_acceptance_passed": all(gates.values()),
        "speed_acceptance_passed": gates["sparse_8k_paired_savings_positive"],
        "checkpoint_sha256": CHECKPOINT_SHA256, "raw_rows": len(raw_rows),
        "cases": len(cases), "unique_base_ids": 64, "quality_gates": gates,
        "metrics": metrics, "raw_rows_sha256": digest(output / "final/rows.jsonl"),
        "summary_sha256": digest(output / "final/summary.json"),
        "cpu_audit_sha256": digest(output / "audits-v1/final-cpu-audit.json"),
        "reviewed_v13_validator_sha256": V13_VALIDATOR_SHA256,
        "reviewed_row_contract_sha256": ROW_CONTRACT_SHA256,
        "private_final_cases_read_locally": False,
        "generated_terminal_eos_limitation": proof["generated_terminal_eos_limitation"],
        "scope": "synthetic eight-record recall; no general-language capability claim",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit(args.evidence.resolve())
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
