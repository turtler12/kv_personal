"""Original-host CPU-only audit of the completed 2,816-request paired-cache probe."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
CAMPAIGN = "early-layer-paired-v1"
SOURCE = "early-layer-paired-src-v1"
AUDIT_SOURCE = "early-layer-paired-audit-src-v1"
SCHEMA = "scale72-early-layer-paired-decode-audit/v1"
ROW_SCHEMA = "scale72-early-layer-paired-diagnostic/v1"
EVALUATION = "hardest-record-color-evaluation-v1"
SOURCE_MANIFEST_SHA256 = "4544867dbd4a48e381c89ceb6c9ed2521f90e373daa6b7a81ea61b828e957b42"
ENGINE_SHA256 = "ded11f2cbb4bf9cd1e184c4f29addc1f54aee1992afcc579c62e5d99c038b588"
INDEPENDENT_AUDIT_SHA256 = "47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da"
CHECKPOINT_SHA256 = "e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425"
MACHINE_ID_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
PUBLIC_MANIFEST_SHA256 = "3afe5d99b403a36af77a8e0c7e5709091bc4543a9f30d329a2b38109020b20ea"
TARGET = "Qwen/Qwen2.5-72B-Instruct"
REVISION = "1793d8dc84ca3da170f80213bdb82b082f9a65c0"
LENGTHS = (1024, 2048, 4096, 8192)
CONTEXTS = ("original", "swapped")
ARMS = ("native", "mapped", "early20", "early20_source_zero", "early20_only")
SWAP_ARM = "native_original_mapped_swapped"
SWAP_CONTEXT = "source_only_swap"
LAYER_DEVICES = ["cuda:1"] * 27 + ["cuda:2"] * 27 + ["cuda:3"] * 26
# Filled only from the completed, independently retrieved terminal artifacts.
TERMINAL_SHA256: dict[str, str | None] = {
    f"{CAMPAIGN}/rows.jsonl": "c68bd005502a8426f98d844399fa4a144c093b5c979964476fe5bbc0a757ca33",
    f"{CAMPAIGN}/DONE.json": "4c4c1050e07f2e74bcb55984597b179298a0335ebbf0654091b0a4a75e223829",
    f"{CAMPAIGN}/provenance.json": "3d612f7beff544acf3b566b12e055edcb995feeb6bcff93397584e51762e4e08",
    f"{CAMPAIGN}-supervisor.json": "a486b4b1de3618bdc0fcf09e1c0056f37b4872dbacb68f86ddfce6da5c5ca88b",
    f"{CAMPAIGN}-exit.json": "dfa08888aaf7ea5837de59f794e46f6e6bdbd0c4b30ba963931aeebe030cf346",
}
TARGET_FILES = {
    "config.json": "14ca217334fe0fd10148413592d68c99eeb33431ed89c1afa130fee560be2a29",
    "generation_config.json": "ea35dfb6fc5051b01114f9b995820d55dab01ed33ee490f6378b442af82c09f9",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def same(left: Any, right: Any) -> bool:
    # JSON equality preserves boolean/integer distinctions, unlike Python ==.
    try:
        return hash_json(left) == hash_json(right)
    except (TypeError, ValueError):
        return False


def normalize(text: str) -> str:
    return text.casefold().strip().strip(". !\n")


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def safe(root: Path, relative: str) -> Path:
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or path.resolve() != path:
        raise ValueError("unsafe or symlinked audit artifact path")
    return path


def refuse_conflicts(root: Path) -> None:
    forbidden = [f"{CAMPAIGN}/ERROR.json", f"{CAMPAIGN}-FAILED.json", f"{CAMPAIGN}-launch-FAILED.json",
                 f"{EVALUATION}/final"]
    forbidden += [f"{EVALUATION}-final{suffix}" for suffix in (
        "-supervisor.json", "-exit.json", "-FAILED.json", ".log", "-supervisor.log", "-worker.log",
        "-launch.json", "-launch-reserved.json", "-launch-FAILED.json", "-RESERVED.json",
    )]
    if any(safe(root, relative).exists() for relative in forbidden):
        raise ValueError("failure or final artifacts conflict with completed diagnostic")


def verify_completed(root: Path) -> dict[str, Path]:
    expected_pins = {f"{CAMPAIGN}/{name}" for name in ("rows.jsonl", "DONE.json", "provenance.json")}
    expected_pins |= {f"{CAMPAIGN}-supervisor.json", f"{CAMPAIGN}-exit.json"}
    if (set(TERMINAL_SHA256) != expected_pins
            or any(not isinstance(value, str) or len(value) != 64 for value in TERMINAL_SHA256.values())):
        raise RuntimeError("completed diagnostic terminal hash pins are unresolved")
    refuse_conflicts(root)
    for relative, digest in TERMINAL_SHA256.items():
        if sha(safe(root, relative)) != digest:
            raise ValueError("completed diagnostic terminal hash differs")
    paths = {
        "rows": safe(root, f"{CAMPAIGN}/rows.jsonl"),
        "diagnostic_done": safe(root, f"{CAMPAIGN}/DONE.json"),
        "provenance": safe(root, f"{CAMPAIGN}/provenance.json"),
        "diagnostic_supervisor": safe(root, f"{CAMPAIGN}-supervisor.json"),
        "diagnostic_exit": safe(root, f"{CAMPAIGN}-exit.json"),
        "diagnostic_source_manifest": safe(root, f"{SOURCE}/deployment-manifest.json"),
        "paired_cases": safe(root, f"{EVALUATION}/development/paired-cases.json"),
        "reference_rows": safe(root, f"{EVALUATION}/development/paired-rows.jsonl"),
        "selection": safe(root, f"{EVALUATION}/development/selection.json"),
        "selected_checkpoint": safe(root, "hardest-record-color-v1/train/checkpoints/step-00096.pt"),
        "independent_development_audit": safe(root, f"{EVALUATION}/independent-development-validation.json"),
        "public_model_manifest": safe(root, "public-model-manifest.json"),
    }
    if (sha(paths["diagnostic_source_manifest"]) != SOURCE_MANIFEST_SHA256
            or sha(paths["independent_development_audit"]) != INDEPENDENT_AUDIT_SHA256
            or sha(paths["public_model_manifest"]) != PUBLIC_MANIFEST_SHA256):
        raise ValueError("frozen source/development/public-model manifest differs")
    manifest = read(paths["diagnostic_source_manifest"])
    expected_files = {"diagnostic_early_layer_paired_v1.py", "supervise_early_layer_paired_v1.py",
                      "policy.json", "dev-next-iteration-analysis-v14.md", "independent-development-validation.json"}
    if manifest.get("version") != SOURCE or set(manifest.get("files", {})) != expected_files:
        raise ValueError("diagnostic source inventory differs")
    for name, digest in manifest["files"].items():
        if sha(safe(root, f"{SOURCE}/{name}")) != digest:
            raise ValueError("diagnostic source file differs")
    done, provenance, supervisor, exit_record, selection, audit = (
        read(paths[name]) for name in ("diagnostic_done", "provenance", "diagnostic_supervisor",
                                       "diagnostic_exit", "selection", "independent_development_audit"))
    if (supervisor.get("status") != "complete" or supervisor.get("campaign") != CAMPAIGN
            or supervisor.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256
            or any(key in supervisor for key in ("error", "failure", "traceback"))
            or supervisor.get("has_failure") is True
            or not same(supervisor.get("completed"), exit_record)
            or type(exit_record.get("exit_code")) is not int or exit_record["exit_code"] != 0
            or type(exit_record.get("worker_pid")) is not int
            or supervisor.get("worker_pid") != exit_record["worker_pid"]
            or exit_record.get("done_sha256") != sha(paths["diagnostic_done"])):
        raise ValueError("diagnostic terminal supervisor/exit receipt differs")
    expected_done = {"schema_version": ROW_SCHEMA, "status": "complete", "requests": 2816,
                     "script_sha256": ENGINE_SHA256, "rows_sha256": sha(paths["rows"]),
                     "provenance_sha256": sha(paths["provenance"]), "diagnostic_only": True,
                     "unmixed_reference_parity_required": True, "general_language_claim": False,
                     "serving_speed_claim": False, "partial_native_prefill": False, "final_data_used": False}
    if any(not same(done.get(key), value) for key, value in expected_done.items()):
        raise ValueError("diagnostic DONE binding differs")
    expected_provenance = {"schema_version": ROW_SCHEMA, "request_count": 2816,
                           "checkpoint_sha256": CHECKPOINT_SHA256, "independent_audit_sha256": INDEPENDENT_AUDIT_SHA256,
                           "paired_cases_sha256": sha(paths["paired_cases"]),
                           "paired_rows_sha256": sha(paths["reference_rows"]), "selection_sha256": sha(paths["selection"]),
                           "contexts": list(CONTEXTS), "arms": list(ARMS), "source_only_swap_arm": SWAP_ARM,
                           "early_native_layers": 20, "target_layers": 80,
                           "diagnostic_only": True, "serving_speed_claim": False,
                           "partial_native_prefill": False, "final_data_used": False}
    if (any(not same(provenance.get(key), value) for key, value in expected_provenance.items())
            or audit.get("protocol_valid") is not True or audit.get("scientific_acceptance_passed") is not False
            or audit.get("paired_cases_sha256") != expected_provenance["paired_cases_sha256"]
            or audit.get("paired_rows_sha256") != expected_provenance["paired_rows_sha256"]
            or audit.get("selection_sha256") != expected_provenance["selection_sha256"]
            or audit.get("selected_checkpoint_sha256") != CHECKPOINT_SHA256
            or selection.get("step") != 96 or selection.get("checkpoint_sha256") != CHECKPOINT_SHA256
            or selection.get("checkpoint") != str(paths["selected_checkpoint"])
            or sha(paths["selected_checkpoint"]) != CHECKPOINT_SHA256):
        raise ValueError("diagnostic data/selection/checkpoint provenance differs")
    return paths


def prepare_cases(cases: Any, tokenizer: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(cases, list) or len(cases) != 256:
        raise ValueError("frozen paired case count differs")
    result = {}
    token_cache: dict[str, list[int]] = {}

    def encode(text: str) -> list[int]:
        if text not in token_cache:
            token_cache[text] = list(tokenizer.encode(text, add_special_tokens=False))
        return token_cache[text]

    for case in cases:
        case_id, bucket = case.get("id"), case.get("bucket")
        if (not isinstance(case_id, str) or not case_id or case_id in result
                or type(bucket) is not int or bucket not in LENGTHS
                or any(not isinstance(case.get(key), str) or not case[key] for key in (
                    "prefix", "wrong_prefix", "suffix", "answer", "wrong_answer"))):
            raise ValueError("frozen paired case identity/text geometry differs")
        prefix, swapped, suffix = encode(case["prefix"]), encode(case["wrong_prefix"]), encode(case["suffix"])
        if (not prefix or not suffix or len(prefix) != len(swapped)
                or encode(case["prefix"] + case["suffix"]) != prefix + suffix
                or encode(case["wrong_prefix"] + case["suffix"]) != swapped + suffix):
            raise ValueError("prefix/suffix token boundary or swapped geometry differs")
        for answer in (case["answer"], case["wrong_answer"]):
            answer_ids = encode(answer)
            if len(answer_ids) != 1 or encode(case["suffix"] + answer) != suffix + answer_ids:
                raise ValueError("suffix/answer token boundary differs")
        result[case_id] = {"bucket": bucket, "prefix_tokens": len(prefix), "suffix_tokens": len(suffix),
                           "answer": case["answer"], "wrong_answer": case["wrong_answer"],
                           "changed": normalize(case["answer"]) != normalize(case["wrong_answer"])}
    if Counter(case["bucket"] for case in result.values()) != Counter({length: 64 for length in LENGTHS}):
        raise ValueError("paired length balance differs")
    if Counter(case["bucket"] for case in result.values() if case["changed"]) != Counter({length: 16 for length in LENGTHS}):
        raise ValueError("paired changed-answer strata differ")
    return result


def references(rows: list[dict[str, Any]], cases: dict[str, Any]) -> dict[tuple[str, str, str], tuple[list[int], bool]]:
    counts = {"native": 3, "dense": 3, "sparse": 3, "split_native": 1, "wrong_native": 1,
              "wrong_source": 1, "source_zero": 1, "target_zero": 1, "no_context": 1}
    expected = {(case, arm, repeat) for case in cases for arm, count in counts.items() for repeat in range(count)}
    indexed = {}
    for row in rows:
        key = (row.get("case"), row.get("arm"), row.get("repeat"))
        if (key not in expected or key in indexed or type(row.get("repeat")) is not int
                or row.get("checkpoint_sha256") != CHECKPOINT_SHA256):
            raise ValueError("completed reference product differs")
        indexed[key] = row
    if set(indexed) != expected:
        raise ValueError("completed reference product is incomplete")
    result = {}
    for case in cases:
        def behavior(arm: str) -> tuple[list[int], bool]:
            items = [indexed[(case, arm, repeat)] for repeat in range(counts[arm])]
            first = items[0]
            if (not isinstance(first.get("generated_ids"), list)
                    or any(type(token) is not int for token in first["generated_ids"])
                    or type(first.get("terminated")) is not bool
                    or any(not same([row.get("generated_ids"), row.get("terminated")],
                                    [first["generated_ids"], first["terminated"]]) for row in items)):
                raise ValueError("completed reference outputs/termination differ across repeats")
            return first["generated_ids"], first["terminated"]
        if behavior("native") != behavior("split_native"):
            raise ValueError("completed native/split-native reference differs")
        for context, native, mapped in (("original", "native", "sparse"), ("swapped", "wrong_native", "wrong_source")):
            result[(case, context, "native")] = behavior(native)
            result[(case, context, "mapped")] = behavior(mapped)
    return result


def inspect_row(row: dict[str, Any], cases: dict[str, Any], tokenizer: Any, eos_ids: set[int],
                anchors: dict[Any, Any]) -> list[str]:
    errors = []
    case_id = row.get("case")
    case = cases.get(case_id) if isinstance(case_id, str) else None
    context, arm = row.get("context"), row.get("arm")
    if case is None or not ((context in CONTEXTS and arm in ARMS) or (context == SWAP_CONTEXT and arm == SWAP_ARM)):
        return ["unknown case/context/arm"]
    ids = row.get("generated_ids")
    if (not isinstance(ids, list) or len(ids) > 8
            or any(type(token) is not int or token < 0 or token >= len(tokenizer) for token in ids)):
        return ["invalid generated IDs"]
    decoded = tokenizer.decode(ids, skip_special_tokens=True).strip()
    terminated, terminal = row.get("terminated"), row.get("terminal_eos_id")
    if type(terminated) is not bool:
        errors.append("termination flag is not boolean")
    elif terminated:
        if type(terminal) is not int or terminal not in eos_ids or len(ids) > 7:
            errors.append("observed terminal EOS or termination position differs")
    elif terminal is not None or len(ids) != 8:
        errors.append("nonterminated generation did not reach fixed limit")
    if any(token in eos_ids for token in ids):
        errors.append("nonterminal generated IDs contain EOS")
    if type(row.get("first_token_id")) is not int or row["first_token_id"] != (ids[0] if ids else terminal):
        errors.append("first token differs from generation")
    original = terminated is True and normalize(decoded) == normalize(case["answer"])
    swapped = terminated is True and normalize(decoded) == normalize(case["wrong_answer"])
    active = "swapped" if context == "swapped" else "original"
    prefix, suffix = case["prefix_tokens"], case["suffix_tokens"]
    trace = [suffix] + [1] * (len(ids) if terminated is True else max(0, len(ids) - 1))
    geometry = {"layers": 80, "tokens": prefix, "key_shape": [1, 8, prefix, 128],
                "value_shape": [1, 8, prefix, 128], "dtype": "torch.bfloat16", "layer_devices": LAYER_DEVICES}
    expected = {
        "schema_version": ROW_SCHEMA, "checkpoint_sha256": CHECKPOINT_SHA256, "bucket": case["bucket"],
        "answer": decoded, "gold": case["answer"], "counterfactual_gold": case["wrong_answer"],
        "counterfactual_answer_changed": case["changed"], "original_correct": original, "swapped_correct": swapped,
        "correct": swapped if active == "swapped" else original, "finite_logits": True,
        "native_layers": 80 if arm == "native" else 0 if arm == "mapped" else 20,
        "source_features_zeroed": arm == "early20_source_zero", "upper_target_cache_zeroed": arm == "early20_only",
        "partial_native_prefill": False, "reference_kind": arm if arm in {"native", "mapped"} else None,
        "reference_parity": True if arm in {"native", "mapped"} else None, "cache_geometry": geometry,
        "prefix_cache_tokens": prefix, "suffix_tokens": suffix, "first_result_cache_tokens": prefix + suffix,
        "final_cache_tokens": prefix + sum(trace), "target_forward_lengths": trace,
    }
    for field, value in expected.items():
        if field not in row or not same(row[field], value):
            errors.append("saved field differs: " + field)
    for field in ("original_first_token_nll", "swapped_first_token_nll", "expected_first_token_nll"):
        value = row.get(field)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            errors.append("invalid recorded likelihood: " + field)
    if not same(row.get("expected_first_token_nll"), row.get(f"{active}_first_token_nll")):
        errors.append("active expected likelihood differs")
    digest = row.get("first_logits_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        errors.append("first logit digest is malformed")
    if arm in {"native", "mapped"} and not same([ids, terminated], list(anchors.get((row["case"], context, arm), ()))):
        errors.append("unmixed baseline output/termination drift")
    return errors


def audit_rows(rows: list[dict[str, Any]], cases: dict[str, Any], tokenizer: Any,
               eos_ids: set[int], anchors: dict[Any, Any]) -> dict[str, Any]:
    expected = {(case, context, arm) for case in cases for context in CONTEXTS for arm in ARMS}
    expected |= {(case, SWAP_CONTEXT, SWAP_ARM) for case in cases}
    if len(rows) != 2816 or len(cases) != 256 or len(anchors) != 1024:
        raise ValueError("diagnostic/reference count differs")
    seen = set()
    groups: Counter[str] = Counter()
    for index, row in enumerate(rows):
        key = (row.get("case"), row.get("context"), row.get("arm"))
        if key not in expected or key in seen:
            raise ValueError("duplicate or unexpected diagnostic product")
        seen.add(key)
        errors = inspect_row(row, cases, tokenizer, eos_ids, anchors)
        if errors:
            raise ValueError(f"decode validation refused row {index}: " + "; ".join(errors))
        groups[f'{row["bucket"]}/{row["context"]}/{row["arm"]}'] += 1
    if seen != expected or len(groups) != 44 or any(count != 64 for count in groups.values()):
        raise ValueError("diagnostic complete balanced product differs")
    changed = sum(case["changed"] for case in cases.values())
    if changed != 64:
        raise ValueError("source-only changed/unchanged labels differ")
    fields = ("case", "context", "arm", "generated_ids", "answer", "terminated", "terminal_eos_id",
              "original_correct", "swapped_correct", "correct")
    return {"rows_checked": len(rows), "unique_cases": len(cases), "reference_anchors": len(anchors),
            "context_requests_checked": 2560, "source_only_swap_checked": 256,
            "source_only_swap_changed": changed, "source_only_swap_unchanged": 256 - changed,
            "decoded_sequence_sha256": hash_json([[row[field] for field in fields] for row in rows]),
            "unique_token_sequences_decoded": len({tuple(row["generated_ids"]) for row in rows}),
            "decoded_answers_verified": True, "correctness_verified": True, "terminal_eos_verified": True,
            "cache_geometry_verified": True, "forward_trace_verified": True, "control_metadata_verified": True,
            "reference_parity_verified": True, "complete_product_verified": True,
            "suffix_answer_tokenization_verified": True, "source_only_swap_labels_verified": True,
            "likelihood_values_recomputed": False}


def require_cpu_host_lock(root: Path) -> None:
    if root != ROOT or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU audit requires canonical root and hidden CUDA devices")
    if sha(Path("/etc/machine-id")) != MACHINE_ID_SHA256:
        raise RuntimeError("CPU audit requires the pinned original host")
    value = os.environ.get("EARLY_LAYER_PAIRED_LOCK_FD", "")
    if not value.isdecimal():
        raise RuntimeError("inherited campaign lock FD is required")
    descriptor = int(value)
    actual, expected = os.fstat(descriptor), (root / "h100-campaign.lock").stat()
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise RuntimeError("inherited campaign lock inode differs")
    with (root / "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise RuntimeError("campaign lock is not held")
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)


def audit(root: Path) -> dict[str, Any]:
    require_cpu_host_lock(root)
    script = Path(__file__).resolve()
    manifest_path = safe(root, f"{AUDIT_SOURCE}/deployment-manifest.json")
    manifest = read(manifest_path)
    if (script != root / AUDIT_SOURCE / "audit_early_layer_paired_decode_v1.py"
            or manifest.get("version") != AUDIT_SOURCE
            or manifest.get("files") != {script.name: sha(script)}):
        raise ValueError("CPU auditor source/origin differs")
    paths = verify_completed(root)
    paths["audit_source_manifest"] = manifest_path
    artifacts = {name: sha(path) for name, path in paths.items()}
    directory = safe(root, f"{CAMPAIGN}/audits-v1")
    directory.mkdir(exist_ok=False)
    reserved = directory / "RESERVED.json"
    write_new(reserved, {"schema_version": SCHEMA, "campaign": CAMPAIGN, "status": "reserved",
                        "started_at": time.time(), "machine_id_sha256": MACHINE_ID_SHA256,
                        "auditor_sha256": sha(script), "audit_source_manifest_sha256": sha(manifest_path),
                        "artifact_sha256": artifacts})
    try:
        import torch
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU audit unexpectedly initialized CUDA")
        public = read(paths["public_model_manifest"])["target"]
        target_path = root / f"models/models--Qwen--Qwen2.5-72B-Instruct/snapshots/{REVISION}"
        if (public.get("repository") != TARGET or public.get("revision") != REVISION
                or public.get("path") != str(target_path)):
            raise ValueError("pinned public target identity differs")
        public_files = {item["file"]: item["sha256"] for item in public["files"]}
        if (any(public_files.get(name) != digest or sha(target_path / name) != digest
                for name, digest in TARGET_FILES.items())
                or {path.name for path in target_path.iterdir()} != set(public_files)):
            raise ValueError("pinned tokenizer/config file content or inventory differs")
        transformers = importlib.import_module("transformers")
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            target_path, local_files_only=True, trust_remote_code=False, use_fast=True)
        eos = read(target_path / "generation_config.json")["eos_token_id"]
        eos_ids = {eos} if type(eos) is int else set(eos) if isinstance(eos, list) else set()
        if not eos_ids or any(type(token) is not int or token < 0 or token >= len(tokenizer) for token in eos_ids):
            raise ValueError("pinned generation EOS IDs differ")
        cases = prepare_cases(read(paths["paired_cases"]), tokenizer)
        anchors = references(jsonl(paths["reference_rows"]), cases)
        summary = audit_rows(jsonl(paths["rows"]), cases, tokenizer, eos_ids, anchors)
        if torch.cuda.is_initialized():
            raise RuntimeError("CPU audit unexpectedly initialized CUDA")
        refuse_conflicts(root)
        if (any(sha(path) != artifacts[name] for name, path in paths.items())
                or any(sha(target_path / name) != digest for name, digest in TARGET_FILES.items())
                or sha(script) != manifest["files"][script.name]):
            raise ValueError("bound audit inputs changed during verification")
        proof = {
            "schema_version": SCHEMA, "campaign": CAMPAIGN, "status": "passed", "validation_passed": True,
            "cpu_only": True, "cuda_initialized": False, "model_parameters_loaded": False,
            "checkpoint_payloads_loaded": False, "final_data_bytes_read": False, "final_data_used": False,
            "checkpoint_payloads_transferred": False, "frozen_dataset_contents_transferred": False,
            "private_arrays_emitted": False, "saved_outputs_altered": False, "artifact_sha256": artifacts,
            "rows_sha256": artifacts["rows"], "diagnostic_done_sha256": artifacts["diagnostic_done"],
            "provenance_sha256": artifacts["provenance"], "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "paired_cases_sha256": artifacts["paired_cases"], "reference_rows_sha256": artifacts["reference_rows"],
            "selected_checkpoint_sha256": CHECKPOINT_SHA256, "source_version": AUDIT_SOURCE,
            "audit_source_manifest_sha256": artifacts["audit_source_manifest"], "auditor_sha256": sha(script),
            "reservation_sha256": sha(reserved), "target_model_id": TARGET, "target_revision": REVISION,
            "target_files_sha256": TARGET_FILES, "allowed_eos_ids_sha256": hash_json(sorted(eos_ids)),
            **summary,
        }
        write_new(directory / "cpu-decode-audit.json", proof)
        write_new(directory / "DONE.json", {
            "schema_version": SCHEMA, "campaign": CAMPAIGN, "status": "complete", "validation_passed": True,
            "audit_sha256": sha(directory / "cpu-decode-audit.json"), "reservation_sha256": sha(reserved),
            "auditor_sha256": sha(script), "audit_source_manifest_sha256": artifacts["audit_source_manifest"],
            "rows_checked": 2816, "cpu_only": True, "cuda_initialized": False, "finished_at": time.time(),
        })
        return proof
    except BaseException as error:
        write_new(directory / "FAILED.json", {
            "schema_version": SCHEMA, "campaign": CAMPAIGN, "status": "failed",
            "error_type": type(error).__name__, "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "auditor_sha256": sha(script), "audit_source_manifest_sha256": artifacts["audit_source_manifest"],
            "reservation_sha256": sha(reserved), "failed_at": time.time(),
        })
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    proof = audit(args.root.resolve())
    print(json.dumps({"validation_passed": True, "rows_checked": proof["rows_checked"], "cuda_initialized": False}))


if __name__ == "__main__":
    main()
