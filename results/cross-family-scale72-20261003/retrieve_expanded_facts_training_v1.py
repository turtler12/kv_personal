"""Retrieve completed expanded-facts training aggregates without private inputs or tensors."""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
from typing import Any

import inspect_expanded_facts_v1 as admission
import retrieve_record_order_training_v1 as transfer


HERE = Path(__file__).resolve().parent
CANDIDATE = "expanded-facts-v1"
SOURCE_MANIFEST_SHA256 = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
TRAIN_CONFIG_SHA256: str | None = '8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd'
TRAIN_DONE_SHA256: str | None = '67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524'
CHECKPOINT_SHA256: dict[str, str | None] = {
    "step-00000.pt": "98c81b9346a094b091bb262bd2dbfbd2eb8d124d13dfe983893945f1a1b4e21c",
    "step-00128.pt": "9027ed70c790ab3ac624c08c50b1fe8e39f3ab7c1af7e66c8cf6d2aaa77f52fe",
    "step-00256.pt": "315091c912b3af01d31628e1baa330a04890409d7b91c47758c3f2c3c53f3fd3",
    "step-00384.pt": "d6f03bba085f611f434e4fabfee25946bb2c44c0934d564bfca98c3b195922f8",
    "step-00512.pt": "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
}
TRAIN_ARTIFACTS = {
    "events_sha256": f"{CANDIDATE}/train/events.jsonl",
    "coverage_sha256": f"{CANDIDATE}/train/coverage.json",
    "models_sha256": f"{CANDIDATE}/train/models.json",
    "training_policy_sha256": f"{CANDIDATE}/train/training-policy.json",
}
STATE_PROOF = f"{CANDIDATE}/train/state-proof.json"
TRAIN_FILES = set(TRAIN_ARTIFACTS.values())
TRAIN_PRIVATE_KEYS = {
    "answer", "answers", "base_id", "case", "case_id", "colors", "context_ids",
    "input_ids", "input_text", "negative_token_ids", "permutation", "prefix", "question",
    "records", "schedule", "source_ids", "state_dict", "suffix", "target_ids", "text",
    "token_ids", "traceback", "tensors", "wrong_answer", "wrong_identity", "error",
}
PUBLIC_MODEL_EOS = {"source": [128001, 128008, 128009], "target": [151643, 151645]}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def is_hash(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def require_pins() -> None:
    expected = {f"step-{step:05d}.pt" for step in (0, 128, 256, 384, 512)}
    if set(CHECKPOINT_SHA256) != expected:
        raise RuntimeError("expanded-facts checkpoint pin inventory differs")
    values = (TRAIN_CONFIG_SHA256, TRAIN_DONE_SHA256, *CHECKPOINT_SHA256.values())
    if any(not is_hash(value) for value in values):
        raise RuntimeError("completed expanded-facts training pins are unresolved")


def training_private_free(value: Any) -> None:
    if isinstance(value, dict):
        if set(value) & TRAIN_PRIVATE_KEYS:
            raise ValueError("private expanded-facts training fields cannot be transferred")
        for key, child in value.items():
            sensitive = (key in {"id", "ids", "label", "labels"}
                         or key.endswith(("_id", "_ids", "_text", "_prefix", "_suffix")))
            if sensitive and type(child) not in (int, float, bool, type(None)):
                raise ValueError("private expanded-facts training field family cannot be transferred")
            if (key.endswith("_sha256")
                    and not (is_hash(child) or isinstance(child, list) and child
                             and all(is_hash(item) for item in child))):
                raise ValueError("training hash metadata differs")
            training_private_free(child)
    elif isinstance(value, list):
        for child in value:
            training_private_free(child)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite expanded-facts training metadata")


def validate_models(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != {
        "source", "target", "source_frozen", "target_frozen", "placement", "numerical_policy"
    }:
        raise ValueError("public model profile shape differs")
    checked = copy.deepcopy(value)
    for role, expected_eos in PUBLIC_MODEL_EOS.items():
        config = checked.get(role)
        if not isinstance(config, dict):
            raise ValueError("public model config differs")
        if "prefix" in config:
            if config["prefix"] is not None:
                raise ValueError("non-null model prefix is private")
            config.pop("prefix")
        if "eos_token_id" in config and isinstance(config["eos_token_id"], list):
            if config["eos_token_id"] != expected_eos:
                raise ValueError("public model EOS profile differs")
            config.pop("eos_token_id")
    training_private_free(checked)


def event_private_free(value: Any, key: str = "") -> None:
    if isinstance(value, dict):
        if set(value) & TRAIN_PRIVATE_KEYS:
            raise ValueError("private expanded-facts event fields cannot be transferred")
        for child_key, child in value.items():
            if (child_key.endswith(("_id", "_ids")) and not child_key.endswith("_sha256")
                    and type(child) not in (int, float, bool, type(None))):
                raise ValueError("private expanded-facts event identity fields cannot be transferred")
            event_private_free(child, child_key)
    elif isinstance(value, list):
        for child in value:
            event_private_free(child, key)
    elif isinstance(value, str):
        if not key.endswith("_sha256") or not is_hash(value):
            raise ValueError("training events may contain only one-way hashes and scalar statistics")
    elif type(value) not in (int, float, bool, type(None)):
        raise ValueError("training event metadata differs")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite expanded-facts event metadata")


def training_payload_private_free(relative: str, raw: bytes) -> None:
    if relative == TRAIN_ARTIFACTS["events_sha256"]:
        for line in raw.splitlines():
            event_private_free(json.loads(line))
        return
    value = json.loads(raw)
    if relative == TRAIN_ARTIFACTS["models_sha256"]:
        validate_models(value)
    else:
        training_private_free(value)


def training_bundle_files(root: Path, relatives: set[str]) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for relative in sorted(relatives):
        raw = transfer.safe_path(root, relative).read_bytes()
        training_payload_private_free(relative, raw)
        files[relative] = {"sha256": digest(raw), "bytes": len(raw),
                           "base64": base64.b64encode(raw).decode("ascii")}
    return files


def validate_rows(root: Path) -> None:
    events = [json.loads(line) for line in transfer.safe_path(
        root, TRAIN_ARTIFACTS["events_sha256"]).read_text().splitlines()]
    coverage = transfer.read_json(root, TRAIN_ARTIFACTS["coverage_sha256"])
    expected_steps = list(range(1, 513))
    if (not isinstance(coverage, list)
            or any(not isinstance(row, dict) for row in events + coverage)
            or any(type(row.get("step")) is not int for row in events + coverage)
            or [row.get("step") for row in events] != expected_steps
            or [row.get("step") for row in coverage] != expected_steps
            or any("base_id" in row or not is_hash(row.get("base_id_sha256")) for row in coverage)
            or any("base_id" in row or not is_hash(row.get("base_id_sha256")) for row in events)
            or len({row["base_id_sha256"] for row in events}) != 512
            or len({row["base_id_sha256"] for row in coverage}) != 512
            or any(event["base_id_sha256"] != covered["base_id_sha256"]
                   or type(event.get("assigned_length")) is not int
                   or event.get("assigned_length") != covered.get("assigned_length")
                   for event, covered in zip(events, coverage, strict=True))
            or any(not isinstance(row.get("context_id_sha256"), list)
                   or len(row["context_id_sha256"]) != 4
                   or len(set(row["context_id_sha256"])) != 4
                   or not all(is_hash(item) for item in row["context_id_sha256"])
                   for row in events)
            or any(row.get("contexts") != 4 or row.get("questions") != 32
                   or row.get("supervised_tokens") != 64 for row in coverage)
            or {length: sum(row.get("assigned_length") == length for row in coverage)
                for length in (1024, 2048, 4096, 8192)}
            != {length: 128 for length in (1024, 2048, 4096, 8192)}):
        raise ValueError("expanded-facts training aggregates are incomplete or expose raw identities")


def collect_training(root: Path) -> dict[str, Any]:
    require_pins()
    inspected = admission.collect(root)
    result: dict[str, Any] = {
        "kind": "training", "complete": False, "time": inspected.get("time"),
        "remote_root": str(root), "supervisor": inspected.get("supervisor", {}), "files": {},
    }
    if inspected.get("complete") is not True:
        return result
    if admission.SOURCE_MANIFEST_SHA256 != SOURCE_MANIFEST_SHA256:
        raise ValueError("frozen inspector source pin differs")
    config_name = f"{CANDIDATE}/config.json"
    done_name = f"{CANDIDATE}/train/DONE.json"
    if (transfer.file_hash(root, config_name) != TRAIN_CONFIG_SHA256
            or transfer.file_hash(root, done_name) != TRAIN_DONE_SHA256):
        raise ValueError("completed expanded-facts config or train DONE differs")
    done = transfer.read_json(root, done_name)
    config = transfer.read_json(root, config_name)
    state_proof = transfer.read_json(root, STATE_PROOF)
    training_policy = transfer.read_json(root, TRAIN_ARTIFACTS["training_policy_sha256"])
    if (done.get("schema_version") != "scale72-expanded-facts/v1"
            or done.get("updates") != 512
            or done.get("checkpoint_sha256") != CHECKPOINT_SHA256
            or done.get("checkpoint_sha256", {}).keys() != CHECKPOINT_SHA256.keys()
            or done.get("contexts_per_update") != 4
            or done.get("questions_per_update") != 32
            or done.get("supervised_tokens_per_update") != 64
            or done.get("unique_training_bases") != 512
            or done.get("total_contexts") != 2048
            or done.get("total_questions") != 16384
            or done.get("total_supervised_tokens") != 32768
            or done.get("captures_persisted") is not False
            or done.get("development_or_final_evaluated") is not False
            or done.get("adaptive_candidate") is not True
            or done.get("causal_diversity_claim") is not False
            or config.get("schema_version") != "scale72-expanded-facts/v1"
            or config.get("candidate") != CANDIDATE or config.get("updates") != 512
            or config.get("checkpoint_steps") != [0, 128, 256, 384, 512]
            or state_proof.get("schema_version") != "scale72-expanded-facts/v1"
            or state_proof.get("checkpoint_steps") != [0, 128, 256, 384, 512]
            or state_proof.get("all_floating_state_finite") is not True
            or state_proof.get("frozen_state_bit_identical_all_checkpoints") is not True
            or training_policy.get("config_sha256") != TRAIN_CONFIG_SHA256):
        raise ValueError("expanded-facts training completion identity differs")
    if any(done.get(field) != transfer.file_hash(root, relative)
           for field, relative in TRAIN_ARTIFACTS.items()):
        raise ValueError("expanded-facts completed aggregate hash differs")
    if done.get("state_proof_sha256") != transfer.file_hash(root, STATE_PROOF):
        raise ValueError("expanded-facts state proof binding differs")
    validate_rows(root)
    result["files"] = training_bundle_files(root, TRAIN_FILES)
    if (transfer.file_hash(root, config_name) != TRAIN_CONFIG_SHA256
            or transfer.file_hash(root, done_name) != TRAIN_DONE_SHA256
            or any(result["files"][relative]["sha256"] != done[field]
                   for field, relative in TRAIN_ARTIFACTS.items())):
        raise ValueError("expanded-facts completion changed while collecting")
    result["complete"] = True
    return result


def remote_script() -> str:
    inspector_constants = {
        "SOURCE": admission.SOURCE, "OUTPUT": admission.OUTPUT,
        "SOURCE_MANIFEST_SHA256": admission.SOURCE_MANIFEST_SHA256,
        "EXPECTED_UPDATES": admission.EXPECTED_UPDATES,
        "SAFE_STRING_FIELDS": admission.SAFE_STRING_FIELDS,
        "SAFE_INT_FIELDS": admission.SAFE_INT_FIELDS,
        "PRIVATE_KEYS": admission.PRIVATE_KEYS,
    }
    own_constants = {name: globals()[name] for name in (
        "CANDIDATE", "SOURCE_MANIFEST_SHA256", "TRAIN_CONFIG_SHA256", "TRAIN_DONE_SHA256",
        "CHECKPOINT_SHA256", "TRAIN_ARTIFACTS", "STATE_PROOF", "TRAIN_FILES", "TRAIN_PRIVATE_KEYS",
        "PUBLIC_MODEL_EOS")}
    inspector_source = "\n".join(inspect.getsource(fn) for fn in (
        admission.completed_files, admission.private_free, admission.safe_receipt,
        admission.line_count, admission.collect))
    own_source = "\n".join(inspect.getsource(fn) for fn in (
        digest, is_hash, require_pins, training_private_free, validate_models, event_private_free,
        training_payload_private_free, training_bundle_files, validate_rows, collect_training))
    extra = ("import copy,hashlib,math,re,sys\ntransfer=sys.modules[__name__]\nadmission=sys.modules[__name__]\n"
             + "\n".join(f"{key}={value!r}" for key, value in inspector_constants.items())
             + "\n" + inspector_source + "\n"
             + "\n".join(f"{key}={value!r}" for key, value in own_constants.items())
             + "\n" + own_source)
    return transfer.remote_script("collect_training", extra)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    require_pins()
    result = transfer.run_remote(remote_script())
    if not result["complete"]:
        print(json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2))
        return 2
    evidence = HERE / "remote-evidence"
    manifest = transfer.install_bundle(result, evidence, TRAIN_FILES,
                                       f"{CANDIDATE}-training-aggregates-transfer.json", Path(__file__))
    print(json.dumps({"transfer_manifest": str(manifest), "files": sorted(result["files"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
