"""Once-only original-host CPU preparation of fresh 8K/16K/32K total budgets.

Private cases remain on the original host. Only hashes, lengths, counts and
one-way identity/answer projections are transferable. No model inference,
checkpoint load, prior outcome selection, or old final-data read is performed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SOURCE = "context-extension-src-v1"
CAMPAIGN = "context-extension-v1"
SCHEMA = "scale72-context-extension-preparation/v1"
SEED = 202610067
BUCKETS = (8192, 16384, 32768)
MAX_NEW_TOKENS = 8
MEASURED_BASES = 64
SMOKE_BASES = 1
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"
SOURCE_FILES = {"prepare_context_extension_v1.py", "evaluate_context_extension_v1.py",
                "supervise_context_extension_v1.py", "audit_context_extension_v1.py"}
MACHINE_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
CHECKPOINT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
TOTAL_BUDGET_POLICY = "target_prefix_tokens + suffix_tokens + max_new_tokens <= bucket"
FACT = re.compile(r"The (\w+) box is (\w+)\.")
INPUT_SHA256 = {
    "src-v10/deployment-manifest.json": "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6",
    "public-model-manifest.json": "3afe5d99b403a36af77a8e0c7e5709091bc4543a9f30d329a2b38109020b20ea",
    "training-identity-registry-v1/registry.json": "b2b7cb031e4647e5e821153d5bb7a8895bfc690acc438c75d352cda6c02fcf62",
    "training-identity-registry-v1/DONE.json": "8be4c834cb8673314864dc25d866c0c4dfb070545639c28b2825ce2d158318bf",
    "expanded-facts-src-v1/deployment-manifest.json": "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d",
    "expanded-facts-v1/config.json": "8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd",
    "expanded-facts-v1/prepare/DONE.json": "74b0b54341003c9663d697bbd6b5e2526aa9edf6b7baef784f49873557c89581",
    "expanded-facts-v1/prepare/independent-audit.json": "732dc13731405c1d97351c24e56ca963d6c430505f8f3c70be9ea4b526d26195",
    "expanded-facts-v1/prepare/schedule.json": "c48180ceb42ca0897108281f06419e07a8cdf5e8c2ed3902d31119faedaf8f6f",
    "expanded-facts-v1/train/DONE.json": "67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524",
    "expanded-facts-fresh-final-v1/audits-v1/final-cpu-audit.json": "5f2ad433d05cadc13b12e245eb9f4987ce1c503c45300719d1260e25d9901a5e",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def text_sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def safe(root: Path, relative: str) -> Path:
    path = root / relative
    require(not Path(relative).is_absolute() and ".." not in Path(relative).parts
            and path.resolve() == path, "noncanonical or symlinked path")
    return path


def write_new(path: Path, value: Any) -> None:
    with path.open("xb") as stream:
        stream.write(canonical(value))
    path.chmod(0o444)


def identity(prefix: str) -> str:
    facts = sorted(FACT.findall(prefix))
    require(len(facts) == 8 and len({name for name, _ in facts}) == 8, "eight distinct records required")
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


def is_digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def verify_host(root: Path) -> int:
    require(root == ROOT and root.resolve() == root, "original host root required")
    require(Path(sys.executable).absolute() == root / "runtime-v2/bin/python", "pinned interpreter required")
    require(sha(Path("/etc/machine-id")) == MACHINE_SHA256, "original host identity differs")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only CUDA environment required")
    require(os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1",
            "offline model access required")
    torch = sys.modules.get("torch")
    require(torch is None or not torch.cuda.is_initialized(), "CUDA initialized")
    value = os.environ.get(LOCK_ENV, "")
    require(value.isdecimal(), "inherited campaign lock required")
    fd = int(value)
    actual, wanted = os.fstat(fd), safe(root, "h100-campaign.lock").stat()
    require((actual.st_dev, actual.st_ino) == (wanted.st_dev, wanted.st_ino), "lock inode differs")
    with safe(root, "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
        fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
    raise ValueError("inherited campaign lock is not held")


def verify_sources(root: Path) -> str:
    path = safe(root, f"{SOURCE}/deployment-manifest.json")
    pin = os.environ.get("CONTEXT_EXTENSION_MANIFEST_SHA256")
    require(is_digest(pin) and sha(path) == pin, "reviewed source manifest pin unresolved or changed")
    manifest = read(path)
    require(manifest.get("version") == SOURCE and set(manifest.get("files", {})) == SOURCE_FILES,
            "source manifest inventory differs")
    require({p.name for p in path.parent.iterdir()} == SOURCE_FILES | {"deployment-manifest.json"},
            "source directory inventory differs")
    for name, digest in manifest["files"].items():
        require(sha(safe(root, f"{SOURCE}/{name}")) == digest, "source bytes changed")
    require(Path(__file__).resolve() == root / SOURCE / "prepare_context_extension_v1.py",
            "preparer origin differs")
    return sha(path)


def verify_inputs(root: Path) -> dict[str, str]:
    actual = {relative: sha(safe(root, relative)) for relative in INPUT_SHA256}
    require(actual == INPUT_SHA256, "pinned input bytes differ")
    return actual


def exclusion_union(registry: list[str], schedule: list[dict[str, Any]],
                    final_projection: list[dict[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    require(len(registry) == 1428 and registry == sorted(set(registry))
            and all(is_digest(value) for value in registry), "registry identity coverage differs")
    require(len(schedule) == 512 and [row.get("update") for row in schedule] == list(range(1, 513))
            and all(type(row.get("update")) is int for row in schedule), "expanded schedule coverage differs")
    known, retained, additions = set(registry), set(), set()
    bases: set[str] = set()
    for index, row in enumerate(schedule):
        case = row["case"]
        pair = (identity(case["prefix"]), identity(case["wrong_prefix"]))
        require(list(pair) == [case["original_identity"], case["wrong_identity"]]
                and pair[0] != pair[1] and not (set(pair) & (retained | additions)),
                "training factual identity differs or repeats")
        require(isinstance(row["base_id"], str) and row["base_id"] == case["base_id"]
                and row["base_id"] not in bases, "training base identity differs")
        bases.add(row["base_id"])
        (retained if index < 128 else additions).update(pair)
    require(retained <= known and not (additions & known), "retained/additional registry membership differs")
    require(len(final_projection) == 256, "consumed final projection count differs")
    final_ids = {row[key] for row in final_projection
                 for key in ("original_identity_sha256", "wrong_identity_sha256")}
    require(len(final_ids) == 128 and all(is_digest(value) for value in final_ids)
            and final_ids <= known and not (final_ids & (retained | additions)),
            "consumed final identity coverage differs")
    union = sorted(known | retained | additions | final_ids)
    require(len(union) == 2196, "complete exclusion union differs")
    return union, {"registry_identities": 1428, "historical_identities": 1004,
                   "current_train_dev_test_warmup_identities": 424,
                   "expanded_training_identities": 1024, "registry_training_overlap": 256,
                   "consumed_final_identities": 128, "consumed_final_covered_by_registry": True,
                   "excluded_identities": len(union), "excluded_identities_sha256": hash_json(union),
                   "all_prior_identity_sources_covered": True}


def load_exclusions(root: Path) -> tuple[list[str], dict[str, Any], dict[str, Any]]:
    registry_done = read(root / "training-identity-registry-v1/DONE.json")
    config = read(root / "expanded-facts-v1/config.json")
    prepared = read(root / "expanded-facts-v1/prepare/DONE.json")
    audited = read(root / "expanded-facts-v1/prepare/independent-audit.json")
    trained = read(root / "expanded-facts-v1/train/DONE.json")
    final = read(root / "expanded-facts-fresh-final-v1/audits-v1/final-cpu-audit.json")
    require(registry_done.get("validation_passed") is True
            and registry_done.get("final_identities_covered_by_test_superset") is True
            and registry_done.get("registry_sha256") == INPUT_SHA256["training-identity-registry-v1/registry.json"],
            "registry proof differs")
    for proof in (config, prepared, audited, trained):
        require(proof.get("schedule_sha256") == INPUT_SHA256["expanded-facts-v1/prepare/schedule.json"],
                "training schedule proof differs")
    for proof in (prepared, audited, trained):
        require(proof.get("config_sha256") == INPUT_SHA256["expanded-facts-v1/config.json"],
                "training config proof differs")
    require(audited.get("validation_passed") is True and prepared.get("validation_passed") is True
            and trained.get("updates") == 512
            and trained.get("checkpoint_sha256", {}).get("step-00512.pt") == CHECKPOINT_SHA256,
            "completed training evidence differs")
    require(final.get("validation_passed") is True and final.get("all_final_identities_owned_by_test_split") is True
            and final.get("historical_exclusion_overlap") == 0
            and final.get("train_dev_warmup_identity_overlap") == 0
            and final.get("checkpoint_sha256") == CHECKPOINT_SHA256,
            "consumed final identity proof differs")
    require(final.get("case_projection_sha256") == hash_json(final["case_projection"]),
            "consumed final projection digest differs")
    union, audit = exclusion_union(read(root / "training-identity-registry-v1/registry.json"),
                                  read(root / "expanded-facts-v1/prepare/schedule.json"),
                                  final["case_projection"])
    audit.update({"prior_registry_development_file_bytes_read_for_exclusion":
                  registry_done["held_out_development_file_bytes_read_for_exclusion"],
                  "prior_registry_test_file_bytes_read_for_exclusion":
                  registry_done["held_out_test_file_bytes_read_for_exclusion"],
                  "prior_registry_text_materialized_by_json_parser": True,
                  "old_held_out_example_files_opened_this_run": False,
                  "old_final_file_bytes_read_this_run": 0,
                  "private_training_schedule_read_for_identity_exclusion": True})
    return union, audit, config


def production(root: Path) -> Any:
    sys.dont_write_bytecode = True
    folder = root / "src-v10"
    manifest = read(folder / "deployment-manifest.json")
    require(sha(folder / "deployment-manifest.json") == INPUT_SHA256["src-v10/deployment-manifest.json"],
            "production manifest differs")
    for relative, digest in manifest["files"].items():
        if relative.startswith("research/") and relative.endswith(".py"):
            require(sha(safe(folder, relative)) == digest, "production source differs")
    for name, module in tuple(sys.modules.items()):
        if name == "router" or name.startswith("router."):
            path = getattr(module, "__file__", None)
            require(path is not None and Path(path).resolve().is_relative_to(folder / "research"),
                    "cached production module origin differs")
    sys.path.insert(0, str(folder / "research"))
    try:
        module = importlib.import_module("router.research.real_kv_transfer.cross_family_scale_data")
    finally:
        sys.path.pop(0)
    for name, loaded in tuple(sys.modules.items()):
        if name == "router" or name.startswith("router."):
            path = getattr(loaded, "__file__", None)
            require(path is not None and Path(path).resolve().is_relative_to(folder), "import origin differs")
            assert path is not None
            relative = str(Path(path).resolve().relative_to(folder))
            require(manifest["files"].get(relative) == sha(Path(path)), "imported module digest differs")
    return module


def load_tokenizers(root: Path, config: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    public = read(root / "public-model-manifest.json")
    bindings: dict[str, Any] = {}
    for which, maximum in (("source", 131072), ("target", 32768)):
        metadata = public[which]
        model = Path(metadata["path"])
        require(model == Path(config[which]) and model.is_relative_to(root / "models"), "model snapshot path differs")
        required = ({"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"}
                    | ({"special_tokens_map.json"} if which == "source" else {"merges.txt", "vocab.json"}))
        files = {entry["file"]: entry["sha256"] for entry in metadata["files"] if entry["file"] in required}
        require(set(files) == required, "tokenizer manifest incomplete")
        require(all(sha(model / filename) == digest for filename, digest in files.items()), "tokenizer bytes differ")
        model_config = read(model / "config.json")
        require(type(model_config.get("max_position_embeddings")) is int
                and model_config["max_position_embeddings"] == maximum, "configured context capacity differs")
        if which == "target":
            require(model_config.get("rope_scaling") is None, "target RoPE configuration changed")
        bindings[which] = {"path": str(model), "repository": metadata["repository"],
                           "revision": metadata["revision"], "files_sha256": files,
                           "max_position_embeddings": maximum}
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    source = AutoTokenizer.from_pretrained(config["source"], local_files_only=True, use_fast=True)
    target = AutoTokenizer.from_pretrained(config["target"], local_files_only=True, use_fast=True)
    return source, target, bindings


def encode(tokenizer: Any, text: str) -> list[int]:
    result = tokenizer.encode(text, add_special_tokens=False)
    require(isinstance(result, list) and all(type(value) is int and value >= 0 for value in result),
            "tokenizer IDs differ")
    return result


def token_hash(ids: list[int]) -> str:
    # Preserve the frozen production token-hash format (default JSON separators).
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def select_question(base: dict[str, Any], index: int) -> dict[str, Any]:
    """Balance the queried slot without selecting on any model output."""
    facts = list(FACT.finditer(base["prefix"]))
    require(len(facts) == 8 and type(index) is int and 0 <= index < 8, "query slot differs")
    colors = [match.group(2) for match in facts]
    require(len(set(colors)) > 1, "no counterfactual color available")
    other = next(slot for slot, color in enumerate(colors) if color != colors[index])
    wrong_colors = colors.copy()
    wrong_colors[index], wrong_colors[other] = wrong_colors[other], wrong_colors[index]
    wrong, cursor = "", 0
    for match, color in zip(facts, wrong_colors, strict=True):
        wrong += base["prefix"][cursor:match.start()] + f"The {match.group(1)} box is {color}."
        cursor = match.end()
    wrong += base["prefix"][cursor:]
    question = f"What color is the {facts[index].group(1)} box?"
    replacements = {}
    for field in ("suffix", "empty"):
        replacements[field], count = re.subn(r"What color is the \w+ box\?", question, base[field])
        require(count == 1, "query rendering changed")
    return {**base, **replacements, "wrong_prefix": wrong, "answer": colors[index],
            "wrong_answer": wrong_colors[index], "original_identity": identity(base["prefix"]),
            "wrong_identity": identity(wrong), "question_index": index,
            "generator_original_counterfactual_identity": base["wrong_identity"]}


def extend_case(base: dict[str, Any], bucket: int, placement: int, split: str,
                source_tokenizer: Any, target_tokenizer: Any, add_filler: Any) -> dict[str, Any]:
    require(bucket in BUCKETS and type(bucket) is int and placement in (0, 1, 2), "budget/placement differs")
    suffix = encode(target_tokenizer, base["suffix"])
    capacity = bucket - len(suffix) - MAX_NEW_TOKENS
    require(capacity > 0 and len(encode(target_tokenizer, base["prefix"])) <= capacity, "base does not fit budget")
    low, high = 0, bucket
    require(len(encode(target_tokenizer, add_filler(base["prefix"], high, placement))) > capacity,
            "padding search has no infeasible upper bound")
    while low < high:
        middle = (low + high + 1) // 2
        if len(encode(target_tokenizer, add_filler(base["prefix"], middle, placement))) <= capacity:
            low = middle
        else:
            high = middle - 1
    prefix = add_filler(base["prefix"], low, placement)
    wrong = add_filler(base["wrong_prefix"], low, placement)
    target, wrong_target = encode(target_tokenizer, prefix), encode(target_tokenizer, wrong)
    source, wrong_source = encode(source_tokenizer, prefix), encode(source_tokenizer, wrong)
    next_tokens = len(encode(target_tokenizer, add_filler(base["prefix"], low + 1, placement)))
    slack = capacity - len(target)
    require(0 <= slack < next_tokens - len(target) and next_tokens > capacity, "padding is not maximal")
    require(0 < len(target) == len(wrong_target) and 0 < len(source) == len(wrong_source)
            and len(source) <= 131072 and len(target) + len(suffix) + MAX_NEW_TOKENS <= bucket <= 32768,
            "counterfactual/model token geometry differs")
    require(target + suffix == encode(target_tokenizer, prefix + base["suffix"])
            and wrong_target + suffix == encode(target_tokenizer, wrong + base["suffix"]),
            "prefix/suffix boundary changed")
    gold, counterfactual = encode(target_tokenizer, base["answer"]), encode(target_tokenizer, base["wrong_answer"])
    require(len(gold) == len(counterfactual) == 1 and gold != counterfactual
            and base["answer"] != base["wrong_answer"], "answer token collision or unchanged counterfactual")
    for answer, ids in ((base["answer"], gold), (base["wrong_answer"], counterfactual)):
        require(suffix + ids == encode(target_tokenizer, base["suffix"] + answer), "suffix/answer boundary changed")
    require(identity(prefix) == base["original_identity"] and identity(wrong) == base["wrong_identity"],
            "padding changed factual identity")
    question = re.findall(r"What color is the (\w+) box\?", base["suffix"])
    require(len(question) == 1 and dict(FACT.findall(prefix))[question[0]] == base["answer"]
            and dict(FACT.findall(wrong))[question[0]] == base["wrong_answer"], "active question labels differ")
    empty = encode(target_tokenizer, base["empty"])
    require(0 < len(empty) + MAX_NEW_TOKENS <= bucket, "no-context input exceeds budget")
    return {**base, "id": f"{base['base_id']}-context-extension-t{bucket}", "bucket": bucket,
            "prefix": prefix, "wrong_prefix": wrong, "source_tokens": len(source),
            "target_prefix_tokens": len(target), "wrong_source_tokens": len(wrong_source),
            "wrong_target_prefix_tokens": len(wrong_target), "suffix_tokens": len(suffix),
            "empty_tokens": len(empty), "source_token_hash": token_hash(source),
            "target_token_hash": token_hash(target), "wrong_source_token_hash": token_hash(wrong_source),
            "wrong_target_token_hash": token_hash(wrong_target), "filler_placement": placement,
            "added_filler_count": low, "next_padding_unit_tokens": next_tokens - len(target),
            "unused_budget_tokens": slack, "max_new_tokens": MAX_NEW_TOKENS,
            "total_token_budget": bucket, "preparation_split": split, "generation_seed": SEED,
            "context_extrapolation_beyond_trained_8k": bucket > 8192}


def project_case(case: dict[str, Any]) -> dict[str, Any]:
    keys = ("bucket", "source_tokens", "target_prefix_tokens", "wrong_source_tokens",
            "wrong_target_prefix_tokens", "suffix_tokens", "empty_tokens", "unused_budget_tokens",
            "next_padding_unit_tokens", "filler_placement", "question_index", "source_token_hash", "target_token_hash",
            "wrong_source_token_hash", "wrong_target_token_hash")
    return {"case_id": case["id"], "split": case["preparation_split"],
            "base_id_sha256": text_sha(case["base_id"]),
            "original_identity_sha256": case["original_identity"], "wrong_identity_sha256": case["wrong_identity"],
            "original_answer_sha256": text_sha(case["answer"]),
            "wrong_answer_sha256": text_sha(case["wrong_answer"]), "suffix_sha256": text_sha(case["suffix"]),
            **{key: case[key] for key in keys}}


def generate_cases(data: Any, source_tokenizer: Any, target_tokenizer: Any,
                   exclusions: list[str]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    generated = data.generate_splits(source_tokenizer, target_tokenizer, seed=SEED,
                                    train_count=0, dev_count=0, test_count=MEASURED_BASES,
                                    warmup_count=SMOKE_BASES, buckets=(128,), excluded_identities=exclusions)
    require({key: len(value) for key, value in generated.items()} ==
            {"train": 0, "dev": 0, "test": MEASURED_BASES, "warmup": SMOKE_BASES}, "generator split counts differ")
    seen = set(exclusions)
    result: dict[str, list[dict[str, Any]]] = {}
    for split, key in (("measured", "test"), ("smoke", "warmup")):
        bases = [select_question(base, index % 8) for index, base in enumerate(generated[key])]
        for base in bases:
            pair = (identity(base["prefix"]), identity(base["wrong_prefix"]))
            require(list(pair) == [base["original_identity"], base["wrong_identity"]]
                    and pair[0] != pair[1] and not (set(pair) & seen), "fresh identity collision")
            seen.update(pair)
        require(len({base["base_id"] for base in bases}) == len(bases), "duplicate fresh base")
        result[split] = [extend_case(base, bucket, index % 3, split, source_tokenizer, target_tokenizer, data.add_filler)
                         for bucket in BUCKETS for index, base in enumerate(bases)]
    require(not ({case["base_id"] for case in result["smoke"]} &
                 {case["base_id"] for case in result["measured"]}), "smoke and measurement base overlap")
    projection = [project_case(case) for split in ("smoke", "measured") for case in result[split]]
    ranges = {}
    for split, cases in result.items():
        ranges[split] = {}
        for bucket in BUCKETS:
            group = [case for case in cases if case["bucket"] == bucket]
            fields = ("source_tokens", "target_prefix_tokens", "suffix_tokens", "empty_tokens", "unused_budget_tokens")
            ranges[split][str(bucket)] = {key: {"min": min(case[key] for case in group),
                                                "max": max(case[key] for case in group)} for key in fields}
    metadata = {"seed": SEED, "buckets": list(BUCKETS), "max_new_tokens": MAX_NEW_TOKENS,
                "smoke_cases": 3, "measured_cases": 192, "smoke_bases": 1, "measured_bases": 64,
                "fresh_factual_identities": 130, "total_budget_policy": TOTAL_BUDGET_POLICY,
                "fresh_generation": True, "no_outcome_based_retries": True,
                "geometry_failure_after_base_selection": "refuse without replacement",
                "short_base_generator": "src-v10 cross_family_scale_data.generate_splits; test64/warmup1; buckets128",
                "same_bases_queries_and_placements_across_lengths": True,
                "question_selection": "base_index % 8; fixed across all lengths",
                "measured_question_index_counts_per_bucket": {str(index): 8 for index in range(8)},
                "counterfactual_answers_changed": 195, "exclusion_nonoverlap": True,
                "smoke_measurement_disjoint": True, "token_boundaries_checked": True,
                "padding_maximal": True, "actual_token_ranges": ranges,
                "smoke_guarantees_worst_case_measured_source_length": False,
                "measured_filler_placement_counts_per_bucket":
                    dict(Counter(str(index % 3) for index in range(MEASURED_BASES))),
                "case_projection": projection, "case_projection_sha256": hash_json(projection)}
    return result, metadata


def prepare(root: Path, output: Path) -> dict[str, Any]:
    sys.dont_write_bytecode = True
    fd = verify_host(root)
    require(output == safe(root, f"{CAMPAIGN}/prepare"), "preparation output path differs")
    source_hash = verify_sources(root)
    inputs = verify_inputs(root)
    require(not output.exists(), "preparation already attempted")
    require(not any((output.parent / stage).exists() for stage in ("smoke", "measured", "audit", "audits-v1")),
            "outcome stage exists before data reservation")
    output.mkdir()
    reservation = {"schema_version": SCHEMA, "status": "reserved", "campaign": CAMPAIGN,
                   "started_at": time.time(), "seed": SEED, "buckets": list(BUCKETS),
                   "max_new_tokens": MAX_NEW_TOKENS, "source_manifest_sha256": source_hash,
                   "preparer_sha256": sha(Path(__file__)), "input_sha256": inputs,
                   "lock_inode": os.fstat(fd).st_ino, "cpu_only": True}
    write_new(output / "RESERVED.json", reservation)
    try:
        exclusions, exclusion_audit, config = load_exclusions(root)
        data = production(root)
        source_tokenizer, target_tokenizer, tokenizer_binding = load_tokenizers(root, config)
        cases, metadata = generate_cases(data, source_tokenizer, target_tokenizer, exclusions)
        import torch

        require(not torch.cuda.is_initialized(), "CUDA initialized during preparation")
        require(verify_sources(root) == source_hash and verify_inputs(root) == inputs,
                "source or historical inputs changed during preparation")
        for model in tokenizer_binding.values():
            require(all(sha(Path(model["path"]) / name) == digest for name, digest in model["files_sha256"].items()),
                    "tokenizer changed during preparation")
        for split in ("smoke", "measured"):
            write_new(output / f"{split}-cases.json", cases[split])
        files = {f"{split}-cases.json": sha(output / f"{split}-cases.json") for split in ("smoke", "measured")}
        audit = {**metadata, "schema_version": SCHEMA, "status": "complete", "validation_passed": True,
                 "campaign": CAMPAIGN, "source_manifest_sha256": source_hash,
                 "preparer_sha256": reservation["preparer_sha256"], "reservation_sha256": sha(output / "RESERVED.json"),
                 "input_sha256": inputs, "exclusions": exclusion_audit, "tokenizer_bindings": tokenizer_binding,
                 "files": files, "cpu_only": True, "cuda_initialized": False,
                 "model_inference_performed": False, "checkpoint_payloads_loaded": False,
                 "model_parameters_loaded": False, "private_cases_exported": False,
                 "private_token_arrays_exported": False, "prior_model_outcomes_used_for_generation": False,
                 "old_final_data_bytes_read": False, "finished_at": time.time()}
        write_new(output / "generation-audit.json", audit)
        files = {**files, "generation-audit.json": sha(output / "generation-audit.json")}
        done = {key: value for key, value in audit.items() if key != "case_projection"}
        done.update(files=files, smoke_cases_sha256=files["smoke-cases.json"],
                    measured_cases_sha256=files["measured-cases.json"], generation_audit_sha256=files["generation-audit.json"])
        write_new(output / "DONE.json", done)
        return done
    except Exception as error:
        write_new(output / "FAILED.json", {**reservation, "status": "failed", "finished_at": time.time(),
                   "error_type": type(error).__name__, "error_sha256": text_sha(str(error)),
                   "reservation_sha256": sha(output / "RESERVED.json")})
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.root, args.output)
    print(json.dumps({"status": result["status"], "done_sha256": sha(args.output / "DONE.json"),
                      "smoke_cases": result["smoke_cases"], "measured_cases": result["measured_cases"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
