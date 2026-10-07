"""CPU-only private-case audit for the completed expanded-facts fresh final."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

sys.dont_write_bytecode = True

ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
OUTPUT_NAME = "expanded-facts-fresh-final-v1"
SOURCE_NAME = "completed-expanded-facts-fresh-final-audit-src-v1"
SOURCE_FILES = {"run_completed_expanded_facts_fresh_final_audit_v1.py"}
HELPER_SOURCE = "completed-expanded-facts-audit-src-v1"
HELPER_MANIFEST_SHA256 = "089c19556dc6d3d7705ee4154183c0b70791927a5610df9fb0a97bed070635f5"
HELPER_FILES = {
    "run_completed_expanded_facts_audits_v1.py":
        "12f56af4a5b5849d35cdeb8c2f977f1b59b6f81ba04174519f0d32c4154f6da7",
    "run_completed_expanded_facts_decode_audit_v1.py":
        "ddbbc0ed458a732e654b16d3e7d8c87babdd5e813b153ba20d13fa15bbbd14f7",
}
MACHINE_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
CONFIG_SHA256 = "8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd"
TRAIN_DONE_SHA256 = "67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524"
CHECKPOINT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
LENGTHS = (1024, 2048, 4096, 8192)
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"

# Bound only after the final source and one immutable final attempt exist.
FRESH_FINAL_SOURCE_SHA256: dict[str, str | None] = {
    "deployment-manifest.json": "3c8daec236fba00a8ee661e6a5e9f62519698650d600307348e8a5e009f4075d",
    "evaluate_expanded_facts_fresh_final_v1.py": "a7c397c4c8cb6b104e527a3bedeb89147c47f8ad8627d01f2fffbd5e58579cf2",
    "supervise_expanded_facts_fresh_final_v1.py": "c20d8261ff82d4db58ab64ad5bd108c3070c56dd09929f1d04a05881945e9d66",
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
ADMISSION_PROOF_SHA256: dict[str, str | None] = {
    "expanded-facts-evaluation-v1/independent-development-validation.json": "6f9dcd8ffad1b918bc0eb6a63e4bd72582c6496094b60ea625874796de96352b",
    "expanded-facts-evaluation-v1/audits-v1/development-tokenizer-audit.json": "f7701f51ba0c6737d0855c73b469cd5adcd4a4de1ff00b5eeda876d677311270",
    "expanded-facts-evaluation-v1/audits-v1/checkpoint-hash-validation.json": "b9ba2f850d4676c50532801ff35ee396bbe05c7fe747bd69ebc4965b1aedd3e0",
    "expanded-facts-evaluation-v1/audits-v1/completed-cpu-audits.json": "62f34bf7dab29897eba9ed30df1beeee8f42b2a01c2fd008f60c263be67334dd",
    "expanded-facts-evaluation-v1/audits-v1/generated-token-decode-audit.json": "2abfd4f337177f2ad5343c6d7e232e7d1e94fd4a4915788294cdae8b3efb863d",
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


def write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def require_pins() -> None:
    expected_source = {
        "deployment-manifest.json", "evaluate_expanded_facts_fresh_final_v1.py",
        "supervise_expanded_facts_fresh_final_v1.py",
    }
    expected_final = {
        "expanded-facts-fresh-final-v1-final-supervisor.json",
        "expanded-facts-fresh-final-v1-final-exit.json",
        "expanded-facts-fresh-final-v1/provenance.json",
        "expanded-facts-fresh-final-v1/final/DONE.json",
        "expanded-facts-fresh-final-v1/final/warmup-8k.json",
        "expanded-facts-fresh-final-v1/final/rows.jsonl",
        "expanded-facts-fresh-final-v1/final/summary.json",
    }
    if set(FRESH_FINAL_SOURCE_SHA256) != expected_source or set(FINAL_ARTIFACT_SHA256) != expected_final:
        raise RuntimeError("fresh-final CPU audit pin inventory differs")
    values = {**FRESH_FINAL_SOURCE_SHA256, **FINAL_ARTIFACT_SHA256, **ADMISSION_PROOF_SHA256}
    unresolved = sorted(name for name, value in values.items()
                        if not isinstance(value, str) or len(value) != 64)
    if unresolved:
        raise RuntimeError("unresolved fresh-final CPU audit pins: " + ", ".join(unresolved))


def require_cpu_admission(root: Path) -> int:
    if root != ROOT or root.resolve() != root:
        raise RuntimeError("fresh-final CPU audit requires canonical original host")
    if Path(sys.executable).absolute() != root / "runtime-v2/bin/python":
        raise RuntimeError("fresh-final CPU audit requires pinned interpreter")
    if digest(Path("/etc/machine-id")) != MACHINE_SHA256:
        raise RuntimeError("fresh-final CPU audit host identity differs")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("fresh-final CPU audit requires hidden CUDA")
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        raise RuntimeError("fresh-final CPU audit initialized CUDA")
    raw = os.environ.get(LOCK_ENV, "")
    if not raw.isdecimal():
        raise RuntimeError("fresh-final CPU audit requires inherited campaign lock")
    fd = int(raw)
    actual, expected = os.fstat(fd), (root / "h100-campaign.lock").stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise RuntimeError("fresh-final CPU audit lock inode differs")
    with (root / "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise RuntimeError("fresh-final CPU audit lock is not held")
    return actual.st_ino


def _module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import frozen CPU helper: " + path.name)
    module = importlib.util.module_from_spec(spec)
    prior = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prior
    if Path(module.__file__ or "").resolve() != path.resolve():
        raise RuntimeError("frozen CPU helper origin differs")
    return module


def load_helpers(root: Path) -> tuple[Any, Any]:
    directory = root / HELPER_SOURCE
    manifest_path = directory / "deployment-manifest.json"
    manifest = read(manifest_path)
    if (digest(manifest_path) != HELPER_MANIFEST_SHA256
            or manifest.get("version") != HELPER_SOURCE
            or manifest.get("files") != HELPER_FILES
            or set(path.name for path in directory.iterdir())
            != set(HELPER_FILES) | {"deployment-manifest.json"}
            or any(digest(directory / name) != wanted
                   for name, wanted in HELPER_FILES.items())):
        raise RuntimeError("frozen completed-audit helper source differs")
    return (
        _module(directory / "run_completed_expanded_facts_audits_v1.py",
                "fresh_final_completed_audit_helper"),
        _module(directory / "run_completed_expanded_facts_decode_audit_v1.py",
                "fresh_final_decode_audit_helper"),
    )


def verify_source(root: Path) -> dict[str, Any]:
    directory = Path(__file__).resolve().parent
    manifest_path = directory / "deployment-manifest.json"
    manifest = read(manifest_path)
    if (directory != root / SOURCE_NAME or manifest.get("version") != SOURCE_NAME
            or set(manifest.get("files", {})) != SOURCE_FILES
            or set(path.name for path in directory.iterdir())
            != SOURCE_FILES | {"deployment-manifest.json"}
            or any(digest(directory / name) != wanted
                   for name, wanted in manifest["files"].items())):
        raise RuntimeError("fresh-final CPU audit source differs")
    return {"source_version": SOURCE_NAME, "source_manifest_sha256": digest(manifest_path),
            "auditor_sha256": manifest["files"][Path(__file__).name]}


def verify_terminal(root: Path) -> dict[str, Any]:
    final_source = root / "expanded-facts-fresh-final-src-v1"
    final_manifest = read(final_source / "deployment-manifest.json")
    actual_source = {
        "deployment-manifest.json": digest(
            root / "expanded-facts-fresh-final-src-v1/deployment-manifest.json"),
        "evaluate_expanded_facts_fresh_final_v1.py": digest(
            root / "expanded-facts-fresh-final-src-v1/evaluate_expanded_facts_fresh_final_v1.py"),
        "supervise_expanded_facts_fresh_final_v1.py": digest(
            root / "expanded-facts-fresh-final-src-v1/supervise_expanded_facts_fresh_final_v1.py"),
    }
    actual_final = {name: digest(root / name) for name in FINAL_ARTIFACT_SHA256}
    actual_admission = {name: digest(root / name) for name in ADMISSION_PROOF_SHA256}
    if (actual_source != FRESH_FINAL_SOURCE_SHA256 or actual_final != FINAL_ARTIFACT_SHA256
            or actual_admission != ADMISSION_PROOF_SHA256):
        raise RuntimeError("fresh-final terminal or admission bytes differ")
    if (final_manifest.get("version") != "expanded-facts-fresh-final-src-v1"
            or set(final_manifest.get("files", {})) != {
                "evaluate_expanded_facts_fresh_final_v1.py",
                "supervise_expanded_facts_fresh_final_v1.py"}
            or final_manifest["files"].get("evaluate_expanded_facts_fresh_final_v1.py")
            != actual_source["evaluate_expanded_facts_fresh_final_v1.py"]
            or final_manifest["files"].get("supervise_expanded_facts_fresh_final_v1.py")
            != actual_source["supervise_expanded_facts_fresh_final_v1.py"]):
        raise RuntimeError("fresh-final source manifest contract differs")
    output = root / OUTPUT_NAME
    if ((root / f"{OUTPUT_NAME}-final-FAILED.json").exists()
            or (output / "final-FAILED.json").exists()):
        raise RuntimeError("fresh-final terminal contains failure marker")
    supervisor = read(root / f"{OUTPUT_NAME}-final-supervisor.json")
    exit_receipt = read(root / f"{OUTPUT_NAME}-final-exit.json")
    done = read(output / "final/DONE.json")
    provenance = read(output / "provenance.json")
    verified_training = provenance.get("verified_training", {})
    development_cpu = read(
        root / "expanded-facts-evaluation-v1/audits-v1/development-tokenizer-audit.json")
    preparation_validation = development_cpu.get("expanded_training_preparation_validation", {})
    placement = provenance.get("placement", {})
    development_binding = provenance.get("development_runtime_binding", {})
    layer_devices = placement.get("target_layer_devices")
    numerical = provenance.get("numerical_policy", {})
    if (supervisor.get("status") != "complete" or supervisor.get("campaign") != OUTPUT_NAME
            or supervisor.get("phase") != "final" or supervisor.get("retry_allowed") is not False
            or exit_receipt.get("exit_code") != 0
            or exit_receipt.get("done_sha256") != actual_final[
                f"{OUTPUT_NAME}/final/DONE.json"]
            or done.get("schema_version") != "scale72-expanded-facts-fresh-final/v1"
            or done.get("status") != "complete" or done.get("evaluation_completed") is not True
            or done.get("raw_rows") != 3840 or done.get("cases") != 256
            or done.get("selected_step") != 512
            or done.get("checkpoint_sha256") != CHECKPOINT_SHA256
            or provenance.get("selected_checkpoint_sha256") != CHECKPOINT_SHA256
            or verified_training.get("config_sha256") != CONFIG_SHA256
            or verified_training.get("train_done_sha256") != TRAIN_DONE_SHA256
            or verified_training.get("checkpoint_sha256", {}).get("step-00512.pt")
            != CHECKPOINT_SHA256
            or provenance.get("final_data_read_after_admission") is not True
            or provenance.get("final_cases_copied") is not False
            or supervisor.get("final_done_sha256") != actual_final[
                f"{OUTPUT_NAME}/final/DONE.json"]
            or supervisor.get("final_artifact_sha256") != done.get("artifact_sha256")
            or supervisor.get("postrun_admission_recheck")
            != provenance.get("pinned_admission_sha256")
            or placement != development_binding.get("placement")
            or numerical != development_binding.get("numerical_policy")
            or provenance.get("model_dtype") != {
                "source": "bfloat16", "target": "bfloat16"}
            or numerical.get("float32_matmul_precision") != "highest"
            or numerical.get("cuda_matmul_allow_tf32") is not False
            or placement.get("mapper_devices") != ["cuda:0"]
            or placement.get("source_input_device") != "cuda:0"
            or not isinstance(layer_devices, list) or len(layer_devices) != 80
            or preparation_validation.get("final_identities_covered_by_test_superset") is not True
            or development_cpu.get("final_data_bytes_read") is not False):
        raise RuntimeError("fresh-final terminal metadata differs")
    artifact_paths = {
        "rows": output / "final/rows.jsonl", "summary": output / "final/summary.json",
        "warmup": output / "final/warmup-8k.json", "provenance": output / "provenance.json",
    }
    if any(done.get("artifact_sha256", {}).get(name) != digest(path)
           for name, path in artifact_paths.items()):
        raise RuntimeError("fresh-final DONE artifact binding differs")
    return {"source": actual_source, "final": actual_final, "admission": actual_admission,
            "supervisor": supervisor, "exit": exit_receipt, "done": done,
            "provenance": provenance, "development_tokenizer_audit": development_cpu}


def verify_frozen_private_inputs(root: Path, development: dict[str, Any],
                                 config: dict[str, Any], parent: Path,
                                 adoption: dict[str, Any], excluded_path: Path) -> None:
    public_path, staging_path = root / "public-model-manifest.json", root / "staging-DONE.json"
    public = read(public_path)
    if (digest(root / "expanded-facts-v1/config.json") != development.get("config_sha256")
            or digest(parent / "adoption.json") != development.get("adoption_sha256")
            or digest(excluded_path) != development.get("excluded_identities_sha256")
            or digest(public_path) != development.get("public_model_manifest_sha256")
            or digest(staging_path) != development.get("staging_done_sha256")
            or read(staging_path).get("models") != public):
        raise RuntimeError("fresh-final frozen tokenizer/exclusion input binding differs")
    inherited = adoption.get("inherited_artifacts", {})
    for split in ("train", "dev", "test", "warmup", "final"):
        relative = f"data/{split}.json"
        if digest(parent / relative) != inherited.get(relative):
            raise RuntimeError("fresh-final frozen split bytes differ: " + split)
    models = development.get("models", {})
    for role in ("source", "target"):
        model = models.get(role, {})
        model_path = Path(config[role])
        if model.get("path") != str(model_path) or public.get(role, {}).get("path") != str(model_path):
            raise RuntimeError("fresh-final frozen model path differs: " + role)
        files = model.get("files_sha256", {})
        if not isinstance(files, dict) or any(
                digest(model_path / name) != wanted for name, wanted in files.items()):
            raise RuntimeError("fresh-final frozen tokenizer/model bytes differ: " + role)


def verify_initial_trace(row: dict[str, Any], target: int, suffix: int, empty: int) -> None:
    trace, arm = row.get("target_forward_lengths"), row.get("arm")
    if not isinstance(trace, list) or not trace:
        raise RuntimeError("fresh-final initial trace geometry differs")
    if arm in {"native", "wrong_native"}:
        valid = row.get("target_input_tokens") == target + suffix and trace[0] == target + suffix
    elif arm == "split_native":
        valid = row.get("target_input_tokens") == suffix and trace[:2] == [target, suffix]
    elif arm == "no_context":
        valid = row.get("target_input_tokens") == empty and trace[0] == empty
    else:
        valid = True
    if not valid:
        raise RuntimeError("fresh-final native/split/no-context trace geometry differs")


def private_case_audit(root: Path, audit_helper: Any, decode_helper: Any,
                       terminal: dict[str, Any]) -> dict[str, Any]:
    output = root / OUTPUT_NAME
    parent = root / "campaign-v13"
    cases_path = parent / "data/final.json"
    cases = read(cases_path)
    rows = jsonl(output / "final/rows.jsonl")
    adoption = read(parent / "adoption.json")
    expected_final = adoption.get("inherited_artifacts", {}).get("data/final.json")
    if (not isinstance(cases, list) or len(cases) != 256 or digest(cases_path) != expected_final
            or terminal["done"].get("artifact_sha256", {}).get("final_data") != expected_final):
        raise RuntimeError("private fresh-final dataset binding differs")
    parent_config = read(parent / "config.json")
    excluded_config = parent_config.get("excluded_identities", {})
    excluded_path = Path(excluded_config.get("path", ""))
    if digest(excluded_path) != excluded_config.get("sha256"):
        raise RuntimeError("historical identity exclusion binding differs")
    excluded = set(read(excluded_path))
    config = read(root / "expanded-facts-v1/config.json")
    verify_frozen_private_inputs(
        root, terminal["development_tokenizer_audit"], config, parent, adoption, excluded_path)
    owners: dict[str, str] = {}
    for split in ("train", "dev", "test", "warmup"):
        for case in read(parent / f"data/{split}.json"):
            for field in ("prefix", "wrong_prefix"):
                identity = audit_helper.identity(case[field])
                if identity in excluded or (identity in owners and owners[identity] != split):
                    raise RuntimeError("frozen identity split/exclusion differs")
                owners[identity] = split
    target_path, model_bindings, terminal_ids = decode_helper.model_bindings(root, config)
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    source_tokenizer = AutoTokenizer.from_pretrained(config["source"], local_files_only=True)
    target_tokenizer = AutoTokenizer.from_pretrained(target_path, local_files_only=True)
    packer, packer_sha = audit_helper.production_teacher_forcing_packer(root)
    eos = audit_helper.first_generation_eos(read(target_path / "generation_config.json"))
    projection: list[dict[str, Any]] = []
    geometry: list[Any] = []
    identities: set[str] = set()
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_case_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_by_case: dict[str, int] = {}
    target_by_case: dict[str, int] = {}
    suffix_by_case: dict[str, int] = {}
    for row in rows:
        by_case_rows[str(row.get("case"))].append(row)
    for case in cases:
        case_id, base_id = case.get("id"), case.get("base_id")
        original = audit_helper.identity(case["prefix"])
        wrong = audit_helper.identity(case["wrong_prefix"])
        if (not isinstance(case_id, str) or not isinstance(base_id, str)
                or original == wrong or owners.get(original) != "test"
                or owners.get(wrong) != "test" or {original, wrong} & excluded):
            raise RuntimeError("fresh-final private case membership differs")
        bucket = int(case["bucket"])
        base_hash = hashlib.sha256(base_id.encode()).hexdigest()
        item = {"case_id": case_id, "bucket": bucket, "base_id_sha256": base_hash,
                "original_identity_sha256": original, "wrong_identity_sha256": wrong}
        projection.append(item)
        groups[base_hash].append(item)
        identities.update((original, wrong))
        source = list(source_tokenizer.encode(case["prefix"], add_special_tokens=False))
        wrong_source = list(source_tokenizer.encode(case["wrong_prefix"], add_special_tokens=False))
        target = list(target_tokenizer.encode(case["prefix"], add_special_tokens=False))
        wrong_target = list(target_tokenizer.encode(case["wrong_prefix"], add_special_tokens=False))
        suffix = list(target_tokenizer.encode(case["suffix"], add_special_tokens=False))
        answer = list(target_tokenizer.encode(case["answer"], add_special_tokens=False))
        wrong_answer = list(target_tokenizer.encode(case["wrong_answer"], add_special_tokens=False))
        empty = list(target_tokenizer.encode(case["empty"], add_special_tokens=False))
        if (bucket not in LENGTHS or len(source) != len(wrong_source)
                or len(target) != len(wrong_target) or len(answer) != 1
                or len(wrong_answer) != 1 or case.get("target_prefix_tokens") != len(target)
                or target + suffix != list(target_tokenizer.encode(
                    case["prefix"] + case["suffix"], add_special_tokens=False))
                or wrong_target + suffix != list(target_tokenizer.encode(
                    case["wrong_prefix"] + case["suffix"], add_special_tokens=False))
                or suffix + answer != list(target_tokenizer.encode(
                    case["suffix"] + case["answer"], add_special_tokens=False))
                or suffix + wrong_answer != list(target_tokenizer.encode(
                    case["suffix"] + case["wrong_answer"], add_special_tokens=False))):
            raise RuntimeError("fresh-final private token geometry differs")
        audit_helper.verify_teacher_forcing_pair(
            packer, target_tokenizer, case, suffix, answer, wrong_answer, eos)
        geometry.append([
            case_id, base_hash, original, wrong, audit_helper.token_hash(source),
            audit_helper.token_hash(wrong_source), audit_helper.token_hash(target),
            audit_helper.token_hash(wrong_target), audit_helper.token_hash(suffix),
            audit_helper.token_hash(answer + [eos]),
            audit_helper.token_hash(wrong_answer + [eos]), bucket,
        ])
        source_by_case[case_id] = len(source)
        target_by_case[case_id] = len(target)
        suffix_by_case[case_id] = len(suffix)
        for row in by_case_rows[case_id]:
            expected_source = len(source) if row.get("arm") in {
                "dense", "sparse", "wrong_source", "source_zero", "target_zero"} else 0
            if (row.get("bucket") != bucket or row.get("source_tokens") != expected_source
                    or row.get("target_prefix_tokens") != len(target)
                    or row.get("suffix_tokens") != len(suffix)):
                raise RuntimeError("fresh-final raw-row private geometry differs")
            verify_initial_trace(row, len(target), len(suffix), len(empty))
    if (len({item["case_id"] for item in projection}) != 256
            or Counter(item["bucket"] for item in projection)
            != Counter({length: 64 for length in LENGTHS})
            or len(groups) != 64 or len(identities) != 128):
        raise RuntimeError("fresh-final private case cardinality differs")
    for group in groups.values():
        if (len(group) != 4 or {item["bucket"] for item in group} != set(LENGTHS)
                or len({item["original_identity_sha256"] for item in group}) != 1
                or len({item["wrong_identity_sha256"] for item in group}) != 1):
            raise RuntimeError("fresh-final shared-base geometry differs")
    raw_geometry = audit_helper.verify_paired_raw_geometry(
        output / "final/rows.jsonl", source_by_case, target_by_case, suffix_by_case)
    decode = decode_helper.audit_rows(
        target_tokenizer, rows_path=output / "final/rows.jsonl", cases_path=cases_path,
        expected_stage="fresh_final", checkpoint_sha256=CHECKPOINT_SHA256,
        terminal_ids=terminal_ids, expected_cases=256)
    return {
        "final_data_sha256": digest(cases_path), "case_projection": projection,
        "case_projection_sha256": hash_json(projection), "case_geometry_sha256": hash_json(geometry),
        "case_count": 256, "unique_case_ids": 256, "unique_base_ids": 64,
        "unique_factual_identities": 128,
        "length_counts": {str(length): 64 for length in LENGTHS},
        "each_base_occurs_once_per_length": True,
        "original_and_wrong_identity_stable_across_lengths": True,
        "all_final_identities_owned_by_test_split": True,
        "train_dev_warmup_identity_overlap": 0, "historical_exclusion_overlap": 0,
        "teacher_forcing_answer_eos_pairs_checked": 512,
        "teacher_forcing_packer_sha256": packer_sha,
        "supervision_eos_id": eos, "model_bindings": model_bindings,
        "decode_audit": decode,
        "raw_geometry_audit": raw_geometry,
        "native_split_no_context_initial_trace_verified": True,
        "generated_terminal_eos_limitation": (
            "generated_ids omits the terminal EOS ID; the audit verifies the terminated flag "
            "and exact forward/cache trace geometry but cannot recover the omitted terminal ID"),
        "private_final_cases_exported": False, "private_token_arrays_exported": False,
    }


def audit(root: Path) -> dict[str, Any]:
    require_pins()
    lock_inode = require_cpu_admission(root)
    source = verify_source(root)
    terminal = verify_terminal(root)
    audit_helper, decode_helper = load_helpers(root)
    audit_dir = root / OUTPUT_NAME / "audits-v1"
    audit_dir.mkdir()
    reservation = audit_dir / "final-cpu-audit-RESERVED.json"
    write_new(reservation, {
        "schema_version": "scale72-expanded-facts-fresh-final-cpu-audit-reservation/v1",
        "status": "reserved", "pid": os.getpid(), "time": time.time(),
        "lock_inode": lock_inode, **source, "terminal_sha256": terminal["final"],
    })
    proof_path = audit_dir / "final-cpu-audit.json"
    try:
        private = private_case_audit(root, audit_helper, decode_helper, terminal)
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            raise RuntimeError("fresh-final CPU audit initialized CUDA")
        proof = {
            "schema_version": "scale72-expanded-facts-fresh-final-cpu-audit/v1",
            "validation_passed": True, "cpu_only": True, "cuda_initialized": False,
            "campaign": OUTPUT_NAME, "checkpoint_sha256": CHECKPOINT_SHA256,
            "config_sha256": CONFIG_SHA256, "train_done_sha256": TRAIN_DONE_SHA256,
            "source": source, "terminal_sha256": terminal["final"],
            "admission_proof_sha256": terminal["admission"],
            "reservation_sha256": digest(reservation), **private,
        }
        write_new(proof_path, proof)
        done = {
            "schema_version": "scale72-expanded-facts-fresh-final-cpu-audit-done/v1",
            "status": "complete", "exit_code": 0, "cpu_only": True,
            "cuda_initialized": False, "proof_sha256": digest(proof_path),
            "reservation_sha256": digest(reservation), **source,
        }
        write_new(audit_dir / "DONE.json", done)
        return proof
    except Exception as error:
        write_new(audit_dir / "final-cpu-audit-FAILED.json", {
            "schema_version": "scale72-expanded-facts-fresh-final-cpu-audit-failure/v1",
            "status": "failed", "time": time.time(), "error_type": type(error).__name__,
            "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "reservation_sha256": digest(reservation), "partial_output_preserved": True,
        })
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    audit(args.root.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
