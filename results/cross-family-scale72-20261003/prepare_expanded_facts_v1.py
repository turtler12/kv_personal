"""CPU preparation for one frozen 512-base expansion; no model or final reads."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import fcntl
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
CAMPAIGN = "expanded-facts-v1"
SOURCE = "expanded-facts-src-v1"
SCHEMA = "scale72-expanded-facts/v1"
POLICY_SCHEMA = "scale72-expanded-facts-policy/v1"
AUDIT_SCHEMA = "scale72-expanded-facts-preparation-audit/v1"
LOCK_ENV = "EXPANDED_FACTS_LOCK_FD"
MACHINE_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
PLAN_SHA256 = "f0ed226167b5effac6bc6849b0e72dbc137c9528842f58f9a7b29f1a645eaa29"
LEGACY_SOURCE = "hardest-record-color-src-v1"
LEGACY_CAMPAIGN = "hardest-record-color-v1"
LEGACY_TRAINER_SHA256 = "97e577a13588abad28771913c56467cf5e462b779a9961ec1e315d20d99aa1d0"
LENGTHS = (1024, 2048, 4096, 8192)
CONTEXT_ORDER = ("original", "counterfactual", "permuted", "permuted_counterfactual")
UPDATES = 512
CHECKPOINT_STEPS = (0, 128, 256, 384, 512)
GENERATION = {"seed": 202610061, "train_count": 384, "dev_count": 0, "test_count": 0,
              "warmup_count": 0, "buckets": [128], "maximum_attempts": 38500,
              "assignment_seed": 202610062, "order_seed": 202610063,
              "retained_schedule_rows": 128, "retained_schedule_is_exact_prefix": True,
              "post_assignment_geometry_failure": "refuse without replacement"}
SOURCE_FILES = (
    "prepare_expanded_facts_v1.py", "build_expanded_facts_policy_v1.py",
    "build_training_identity_registry_v1.py", "audit_expanded_facts_preparation_v1.py",
    "train_expanded_facts_v1.py", "supervise_expanded_facts_v1.py", "policy.json",
    "dev-next-iteration-analysis-v15.md", "independent-early-layer-validation.json",
)
INPUT_SHA256 = {
    "src-v10/deployment-manifest.json": "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6",
    "hardest-record-color-src-v1/deployment-manifest.json": "06565608728663d20a3c27aa3e07f6a679faa989eeee91b79dfa0d8e5b761184",
    "hardest-record-color-src-v1/policy.json": "427e252b2e1d77527b44b1e056800de646cada4a5066ced80ae1cfb943542bb8",
    "hardest-record-color-v1/config.json": "b9e3a6afe77b6700e1ba3627502c22f1368e0c53cf67ee748c14f2205efae2e3",
    "hardest-record-color-v1/train/DONE.json": "aa1aac1c521f9eb0143d35d2b21115c95ce3c202b9dcd8faaa729408297b0c3c",
    "hardest-record-color-v1/prepare/DONE.json": "40763ca1d2342ed6f2687ebca9ca4d35261f46424cda55d3badd9935d48bac7b",
    "hardest-record-color-v1/prepare/independent-audit.json": "41922cc90501adc34a6ed42b385867c69479d94b72ff4ae1fdd177fb1817eee1",
    "hardest-record-color-v1/prepare/schedule.json": "6ff8a0d44ef26c7d5c3c03e7607948c5fee641d2bd1487bb02786af48baca4fb",
    "hardest-record-color-v1/prepare/record-order-augmentations.json": "a9959ae7f7c1184fd45390baaff61b8157bfe27485369048671954cd0496dc9c",
    "hardest-record-color-v1/prepare/record-order-augmentation-audit.json": "e49954852dc45d2242f9dae4fd0af61c3d7fd65fe9ff3803ec0d6d527db744f9",
    "hardest-record-color-v1/prepare/hardest-color-negatives.json": "f16674dfe4489bb7a9131aaee959cf536a4747f3f311e565a9a24d3ff30ef8c4",
    "hardest-record-color-v1/prepare/hardest-color-negative-audit.json": "80ae93674148f48fdbd64cf3074382561254b5e67dede20d32c9322abcd3f2a9",
    "hardest-record-color-evaluation-v1/independent-development-validation.json": "47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da",
    "expanded-facts-src-v1/independent-early-layer-validation.json": "a86be4c7551b1fc1720ddeea10394ebecf304bbfc063af542ba6560915acfc11",
    "early-layer-paired-v1/rows.jsonl": "c68bd005502a8426f98d844399fa4a144c093b5c979964476fe5bbc0a757ca33",
    "early-layer-paired-v1/DONE.json": "4c4c1050e07f2e74bcb55984597b179298a0335ebbf0654091b0a4a75e223829",
    "early-layer-paired-v1/provenance.json": "3d612f7beff544acf3b566b12e055edcb995feeb6bcff93397584e51762e4e08",
    "early-layer-paired-v1-supervisor.json": "a486b4b1de3618bdc0fcf09e1c0056f37b4872dbacb68f86ddfce6da5c5ca88b",
    "early-layer-paired-v1-exit.json": "dfa08888aaf7ea5837de59f794e46f6e6bdbd0c4b30ba963931aeebe030cf346",
}
ARTIFACTS = {
    "schedule_sha256": "schedule.json", "additions_sha256": "additions.json",
    "record_order_augmentations_sha256": "record-order-augmentations.json",
    "record_order_augmentation_audit_sha256": "record-order-augmentation-audit.json",
    "hardest_color_negatives_sha256": "hardest-color-negatives.json",
    "hardest_color_negative_audit_sha256": "hardest-color-negative-audit.json",
}
COUNTS = {"schedule_rows": 512, "unique_base_ids": 512, "unique_factual_identities": 1024,
          "retained_bases": 128, "added_bases": 384, "contexts_per_update": 4,
          "questions_per_update": 32, "supervised_tokens_per_update": 64,
          "total_contexts": 2048, "total_questions": 16384, "total_supervised_tokens": 32768,
          "assigned_length_counts": {str(length): 128 for length in LENGTHS}}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def exact(actual: Any, expected: Any, message: str) -> None:
    require(canonical(actual) == canonical(expected), message)


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write_exclusive(path: Path, value: Any) -> None:
    with path.open("xb") as stream:
        stream.write(canonical(value))
    path.chmod(0o444)


def safe(root: Path, relative: str) -> Path:
    path = root / relative
    require(not Path(relative).is_absolute() and ".." not in Path(relative).parts
            and path.resolve() == path, "path is not canonical")
    return path


def require_host_lock(root: Path, *, cpu: bool) -> None:
    require(root == ROOT and root.resolve() == root, "canonical original host root required")
    require(Path(sys.executable).absolute() == ROOT / "runtime-v2/bin/python", "pinned interpreter required")
    require(hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest() == MACHINE_SHA256,
            "original host identity differs")
    if cpu:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only environment required")
        torch = sys.modules.get("torch")
        require(torch is None or not torch.cuda.is_initialized(), "CUDA initialized during CPU phase")
    value = os.environ.get(LOCK_ENV, "")
    require(value.isdecimal(), "inherited campaign lock required")
    descriptor = int(value)
    actual, expected = os.fstat(descriptor), safe(root, "h100-campaign.lock").stat()
    require((actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino), "lock inode differs")
    with safe(root, "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise ValueError("campaign lock is not held")
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)


def final_firewall(root: Path) -> None:
    for campaign in ("campaign-v13", LEGACY_CAMPAIGN, "hardest-record-color-evaluation-v1",
                     "early-layer-paired-v1", CAMPAIGN, "expanded-facts-evaluation-v1"):
        require(not (root / campaign / "final").exists(), "final output exists")
        require(not list(root.glob(f"{campaign}-final-*")), "final attempt exists")


def load_bound_module(path: Path, expected: str, name: str) -> Any:
    require(path.resolve() == path and sha(path) == expected, "module source hash/origin differs")
    cached = sys.modules.get(name)
    if cached is not None:
        require(Path(getattr(cached, "__file__", "")).resolve() == path
                and Path(getattr(getattr(cached, "__spec__", None), "origin", "") or "").resolve() == path,
                "cached module origin differs")
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "module loader unavailable")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(sha(path) == expected, "module changed while importing")
    return module


def verify_manifest(root: Path, version: str, expected: str) -> dict[str, Any]:
    directory = safe(root, version)
    path = directory / "deployment-manifest.json"
    require(sha(path) == expected, "dependency manifest differs")
    manifest = read(path)
    require(manifest.get("version") == version and isinstance(manifest.get("files"), dict),
            "dependency manifest schema differs")
    for relative, digest in manifest["files"].items():
        require(sha(safe(directory, relative)) == digest, "dependency source changed: " + relative)
    return manifest


def load_legacy(root: Path) -> Any:
    verify_manifest(root, LEGACY_SOURCE, INPUT_SHA256[f"{LEGACY_SOURCE}/deployment-manifest.json"])
    return load_bound_module(safe(root, f"{LEGACY_SOURCE}/train_hardest_record_color_v1.py"),
                             LEGACY_TRAINER_SHA256, "_expanded_facts_frozen_hardest")


def policy_contract(source_hashes: dict[str, str], predecessor: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": POLICY_SCHEMA, "candidate": CAMPAIGN, "source_version": SOURCE,
            "scientific_change": "128 retained plus 384 new unique training bases; 512 single-visit updates",
            "plan_sha256": PLAN_SHA256, "source_files_sha256": source_hashes,
            "input_sha256": INPUT_SHA256, "generation": GENERATION,
            "updates": UPDATES, "checkpoint_steps": list(CHECKPOINT_STEPS), "counts": COUNTS,
            "training": {key: predecessor[key] for key in (
                "source", "target", "rank", "ridge", "lr", "mse_weight", "seed",
                "mapper_training_policy", "optimizer_policy", "objective_policy", "augmentation",
                "parent_campaign", "parent_checkpoint_sha256")},
            "adaptive_candidate": True, "matched_compute_control": False,
            "final_evaluation_authorized": False, "private_payload_transfer": False}


def validate_policy(root: Path, policy_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    require(policy_path == safe(root, f"{SOURCE}/policy.json"), "policy path differs")
    final_firewall(root)
    policy = read(policy_path)
    predecessor = read(safe(root, f"{LEGACY_CAMPAIGN}/config.json"))
    sources = policy.get("source_files_sha256", {})
    require(isinstance(sources, dict) and set(sources) == {name for name in SOURCE_FILES if name != "policy.json"}
            and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in sources.values()),
            "prospective source inventory differs")
    exact(policy, policy_contract(sources, predecessor), "policy contract differs")
    require(sources["dev-next-iteration-analysis-v15.md"] == PLAN_SHA256
            and sources["independent-early-layer-validation.json"] == INPUT_SHA256[
                "expanded-facts-src-v1/independent-early-layer-validation.json"], "plan/diagnostic binding differs")
    source = safe(root, SOURCE)
    manifest = read(source / "deployment-manifest.json")
    exact(manifest, {"version": SOURCE, "files": {**sources, "policy.json": sha(policy_path)}},
          "source manifest differs")
    for name, digest in sources.items():
        require(sha(safe(source, name)) == digest, "candidate source changed: " + name)
    require(Path(__file__).resolve() == source / "prepare_expanded_facts_v1.py", "preparer origin differs")
    for relative, digest in INPUT_SHA256.items():
        require(sha(safe(root, relative)) == digest, "bound predecessor evidence changed: " + relative)
    hard = read(root / "hardest-record-color-evaluation-v1/independent-development-validation.json")
    early = read(source / "independent-early-layer-validation.json")
    require(hard.get("protocol_valid") is True and hard.get("scientific_acceptance_passed") is False
            and hard.get("candidate_train_done_sha256") == INPUT_SHA256[f"{LEGACY_CAMPAIGN}/train/DONE.json"]
            and early.get("protocol_valid") is True and early.get("rows_checked") == 2816
            and early.get("scientific_acceptance_evaluated") is False
            and early.get("reference_audit_sha256") == INPUT_SHA256[
                "hardest-record-color-evaluation-v1/independent-development-validation.json"],
            "completed predecessor admission differs")
    return policy, predecessor


def verify_registry(root: Path, policy: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    module = load_bound_module(safe(root, f"{SOURCE}/build_training_identity_registry_v1.py"),
                              policy["source_files_sha256"]["build_training_identity_registry_v1.py"],
                              "_expanded_facts_identity_registry")
    directory = safe(root, "training-identity-registry-v1")
    require(not (directory / "FAILED.json").exists(), "identity registry failed")
    done, reserved = read(directory / "DONE.json"), read(directory / "RESERVED.json")
    registry = read(directory / "registry.json")
    expected = {"schema_version": module.SCHEMA, "status": "complete", "validation_passed": True,
                "script_sha256": policy["source_files_sha256"]["build_training_identity_registry_v1.py"],
                "reservation_sha256": sha(directory / "RESERVED.json"), "registry_sha256": sha(directory / "registry.json"),
                "registry_identities": 1428, "current_identities": 424, "historical_identities": 1004,
                "historical_current_overlap": 0, "cpu_only": True, "cuda_initialized": False,
                "stored_identity_fields_only": True, "final_identities_covered_by_test_superset": True,
                "final_data_bytes_read": False, "final_file_bytes_read": 0,
                "held_out_text_fields_inspected": False, "held_out_identities_used_only_for_exclusion": True,
                "held_out_based_ranking": False, "training_on_held_out_examples": False,
                "model_inference_performed": False, "model_outcomes_accessed": False,
                "private_payloads_exported": False, "prefixes_answers_tokens_or_raw_ids_emitted": False}
    exact({key: done.get(key) for key in expected}, expected, "identity registry proof differs")
    exact(reserved.get("input_sha256"), module.INPUT_HASHES, "registry input pins differ")
    exact(reserved.get("script_sha256"), expected["script_sha256"], "registry reservation source differs")
    exact({key: value.get("sha256") for key, value in done.get("input_artifacts", {}).items()},
          module.INPUT_HASHES, "registry input receipt differs")
    require(isinstance(registry, list) and len(registry) == 1428 and registry == sorted(set(registry))
            and all(module.is_sha(value) for value in registry), "private identity registry differs")
    return registry, {"registry_sha256": expected["registry_sha256"], "registry_done_sha256": sha(directory / "DONE.json")}


def artifact_hashes(output: Path) -> dict[str, str]:
    return {key: sha(safe(output, "prepare/" + name)) for key, name in ARTIFACTS.items()}


def schedule_bindings(schedule: list[dict[str, Any]]) -> dict[str, Any]:
    order = [[item["base_id"], item["assigned_length"]] for item in schedule]
    return {"assignment_seed": 202610062, "order_seed": 202610063,
            "base_to_length_assignment_sha256": hash_json(sorted(order, key=lambda row: row[0])),
            "update_order_sha256": hash_json(order)}


def build_schedule(retained: list[dict[str, Any]], additions: list[dict[str, Any]],
                   tokenizer: Any, build_length: Any) -> list[dict[str, Any]]:
    require(len(retained) == 128 and len(additions) == 384, "training base counts differ")
    bases = sorted(copy.deepcopy(additions), key=lambda case: case["base_id"])
    require(len({case["base_id"] for case in bases}) == 384, "duplicate addition base")
    rng = random.Random(202610062)
    rng.shuffle(bases)
    lengths = [length for length in LENGTHS for _ in range(96)]
    rng.shuffle(lengths)
    pairs = list(zip(bases, lengths, strict=True))
    random.Random(202610063).shuffle(pairs)
    schedule = copy.deepcopy(retained)
    for update, (base, length) in enumerate(pairs, start=129):
        derived = build_length([base], tokenizer, lengths=(length,), count_per_length=1)
        require(len(derived) == 1, "length builder changed count")
        schedule.append({"update": update, "assigned_length": length,
                         "base_id": base["base_id"], "case": derived[0]})
    check_schedule(schedule, retained)
    return schedule


def check_schedule(schedule: list[dict[str, Any]], retained: list[dict[str, Any]]) -> None:
    exact(schedule[:128], retained, "retained schedule prefix changed")
    require(len(schedule) == UPDATES and [row["update"] for row in schedule] == list(range(1, 513))
            and all(type(row["update"]) is int and type(row["assigned_length"]) is int for row in schedule)
            and len({row["base_id"] for row in schedule}) == UPDATES, "schedule product differs")
    exact(dict(Counter(str(row["assigned_length"]) for row in schedule)),
          COUNTS["assigned_length_counts"], "length balance differs")


def validate_additions(additions: list[dict[str, Any]], registry: list[str], identity: Any) -> None:
    require(len(additions) == 384, "addition count differs")
    seen = set(registry)
    for case in additions:
        pair = (identity(case["prefix"]), identity(case["wrong_prefix"]))
        exact(list(pair), [case["original_identity"], case["wrong_identity"]], "addition identity differs")
        require(pair[0] != pair[1] and not (set(pair) & seen), "addition identity collision")
        seen.update(pair)


def negative_audit(records: list[dict[str, Any]], digest: str) -> dict[str, Any]:
    exact([(row["update"], row["context"]) for row in records],
          [(update, context) for update in range(1, 513) for context in CONTEXT_ORDER], "negative product differs")
    for row in records:
        require(type(row.get("eligible_count")) is int and row["eligible_count"] == 8
                and type(row.get("min_negatives")) is int and 1 <= row["min_negatives"] <= 7
                and type(row.get("max_negatives")) is int and row["max_negatives"] == row["min_negatives"]
                and type(row.get("total_negatives")) is int and row["total_negatives"] == 8 * row["min_negatives"],
                "negative count differs")
    return {"schema_version": "scale72-hardest-record-color-negative-audit/v1", "cpu_only": True,
            "total_contexts": 2048, "updates": 512, "context_counts": {name: 512 for name in CONTEXT_ORDER},
            "eligible_questions": 16384, "total_negatives": sum(row["total_negatives"] for row in records),
            "min_negatives": min(row["min_negatives"] for row in records),
            "max_negatives": max(row["max_negatives"] for row in records),
            "min_eligible_per_context": 8, "max_eligible_per_context": 8,
            "contexts_without_eligible_questions": 0, "distinct_string_token_collisions": 0,
            "negative_records_sha256": hash_json(records), "hardest_color_negatives_sha256": digest,
            "development_or_final_text_used": False}


def config_for(predecessor: dict[str, Any], policy_path: Path, schedule: list[dict[str, Any]],
               artifacts: dict[str, str], registry: dict[str, str]) -> dict[str, Any]:
    config = copy.deepcopy(predecessor)
    config.update({"schema_version": SCHEMA, "candidate": CAMPAIGN, "updates": UPDATES,
                   "checkpoint_steps": list(CHECKPOINT_STEPS), "policy_path": str(policy_path),
                   "policy_sha256": sha(policy_path), "generation_seed": 202610061,
                   **schedule_bindings(schedule), **artifacts, **registry,
                   **{key: COUNTS[key] for key in ("retained_bases", "added_bases", "unique_base_ids",
                                                  "unique_factual_identities", "assigned_length_counts")},
                   "predecessor_config_sha256": INPUT_SHA256[f"{LEGACY_CAMPAIGN}/config.json"],
                   "predecessor_train_done_sha256": INPUT_SHA256[f"{LEGACY_CAMPAIGN}/train/DONE.json"],
                   "retained_schedule_sha256": INPUT_SHA256[f"{LEGACY_CAMPAIGN}/prepare/schedule.json"],
                   "retained_augmentations_sha256": INPUT_SHA256[f"{LEGACY_CAMPAIGN}/prepare/record-order-augmentations.json"],
                   "retained_negatives_sha256": INPUT_SHA256[f"{LEGACY_CAMPAIGN}/prepare/hardest-color-negatives.json"]})
    return config


def production(root: Path, legacy: Any) -> tuple[Any, Any, Any, Any]:
    manifest = verify_manifest(root, "src-v10", INPUT_SHA256["src-v10/deployment-manifest.json"])
    scale72, scale, speed = legacy.production(root)
    data = importlib.import_module("router.research.real_kv_transfer.cross_family_scale_data")
    for name, module in tuple(sys.modules.items()):
        if name == "router" or name.startswith("router.research"):
            filename = getattr(module, "__file__", None)
            require(filename is not None, "production namespace origin missing")
            assert filename is not None
            path = Path(filename).resolve()
            require(path.is_relative_to(root / "src-v10"), "production module origin differs")
            relative = str(path.relative_to(root / "src-v10"))
            require(manifest["files"].get(relative) == sha(path), "production import source differs")
    return scale72, scale, speed, data


def prepare(root: Path, output: Path, policy_path: Path) -> dict[str, Any]:
    require_host_lock(root, cpu=True)
    require(output == safe(root, CAMPAIGN), "output path differs")
    policy, predecessor = validate_policy(root, policy_path)
    registry, registry_hashes = verify_registry(root, policy)
    require(not output.exists(), "preparation output already reserved")
    output.mkdir()
    folder = output / "prepare"
    folder.mkdir()
    reservation = {"schema_version": SCHEMA, "phase": "prepare", "status": "reserved",
                   "started_at": time.time(), "policy_sha256": sha(policy_path),
                   "source_manifest_sha256": sha(root / SOURCE / "deployment-manifest.json"),
                   "preparer_sha256": sha(Path(__file__)), **registry_hashes, "cpu_only": True}
    write_exclusive(folder / "RESERVED.json", reservation)
    try:
        legacy = load_legacy(root)
        scale72, scale, speed, data = production(root, legacy)
        objective = legacy.objective_module()
        from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
        import torch
        require(not torch.cuda.is_initialized(), "CUDA initialized")
        proof = read(root / LEGACY_CAMPAIGN / "prepare/independent-audit.json")
        for which in ("source", "target"):
            model = Path(predecessor[which])
            for filename, digest in proof["tokenizer_files_sha256"][which].items():
                require(sha(model / filename) == digest, "public tokenizer file differs")
        source_tokenizer = AutoTokenizer.from_pretrained(predecessor["source"], local_files_only=True, use_fast=True)
        tokenizer = AutoTokenizer.from_pretrained(predecessor["target"], local_files_only=True, use_fast=True)
        additions = data.generate_splits(source_tokenizer, tokenizer, seed=202610061, train_count=384,
                                        dev_count=0, test_count=0, warmup_count=0, buckets=(128,),
                                        excluded_identities=registry)
        exact({key: len(value) for key, value in additions.items()},
              {"train": 384, "dev": 0, "test": 0, "warmup": 0}, "generator split coverage differs")
        additions = additions["train"]
        validate_additions(additions, registry, data.identity)
        retained = read(root / LEGACY_CAMPAIGN / "prepare/schedule.json")
        schedule = build_schedule(retained, additions, tokenizer, speed.build_length_diagnostics)
        augmentations, negatives = [], []
        eos = tokenizer.eos_token_id
        eos = eos[0] if isinstance(eos, list) else eos
        require(type(eos) is int and eos >= 0, "target EOS differs")
        for item in schedule:
            before = copy.deepcopy(item)
            scale72._refresh_length_case_metadata([item["case"]], source_tokenizer, tokenizer)
            contexts = legacy.build_contexts(item, source_tokenizer, tokenizer, scale72)
            item.update(counterfactual=contexts[1], actual_target_tokens=contexts[0]["target_prefix_tokens"],
                        counterfactual_target_tokens=contexts[1]["target_prefix_tokens"])
            if item["update"] <= 128:
                exact(item, before, "retained schedule changed during context refresh")
            for context_name, context in zip(CONTEXT_ORDER, contexts, strict=True):
                require(legacy.validate_context_supervision(context, tokenizer, eos, scale72, scale) == 16,
                        "supervision count differs")
                negatives.append(legacy._negative_context_record(
                    update=item["update"], base_id=item["base_id"], context_name=context_name, context=context,
                    tokenizer=tokenizer, eos=eos, objective=objective, expand_questions=scale72.expand_questions))
            permutation, draws = objective.deterministic_permutation_record(item["case"]["original_identity"])
            augmentations.append(legacy.prepare_augmentation_record(item, contexts, permutation, draws))
        check_schedule(schedule, retained)
        exact(augmentations[:128], read(root / LEGACY_CAMPAIGN / "prepare/record-order-augmentations.json"),
              "retained augmentations changed")
        exact(negatives[:512], read(root / LEGACY_CAMPAIGN / "prepare/hardest-color-negatives.json"),
              "retained negative candidates changed")
        require(len({row["case"][key] for row in schedule for key in ("original_identity", "wrong_identity")}) == 1024,
                "expanded factual identity count differs")
        for name, value in (("schedule.json", schedule), ("additions.json", additions),
                            ("record-order-augmentations.json", augmentations), ("hardest-color-negatives.json", negatives)):
            write_exclusive(folder / name, value)
        write_exclusive(folder / "record-order-augmentation-audit.json", legacy._augmentation_audit(
            augmentations, sha(folder / "record-order-augmentations.json")))
        write_exclusive(folder / "hardest-color-negative-audit.json", negative_audit(
            negatives, sha(folder / "hardest-color-negatives.json")))
        artifacts = artifact_hashes(output)
        write_exclusive(output / "config.json", config_for(predecessor, policy_path, schedule, artifacts, registry_hashes))
        validate_policy(root, policy_path)
        require_host_lock(root, cpu=True)
        result = {"schema_version": SCHEMA, "phase": "prepare", "status": "complete",
                  "validation_passed": True, "cpu_only": True, "cuda_initialized": False,
                  "finished_at": time.time(), **COUNTS, **artifacts, **registry_hashes,
                  **schedule_bindings(schedule), "config_sha256": sha(output / "config.json"),
                  "policy_sha256": sha(policy_path), "preparer_sha256": sha(Path(__file__)),
                  "source_manifest_sha256": sha(root / SOURCE / "deployment-manifest.json"),
                  "reservation_sha256": sha(folder / "RESERVED.json"), "generation": GENERATION,
                  "retained_prefix_unchanged": True, "final_data_bytes_read": False,
                  "held_out_example_files_read_by_preparer": False, "captures_persisted": False,
                  "private_payloads_exported": False, "model_parameters_loaded": False,
                  "actual_target_token_ranges": {str(length): [min(row["actual_target_tokens"] for row in schedule
                      if row["assigned_length"] == length), max(row["actual_target_tokens"] for row in schedule
                      if row["assigned_length"] == length)] for length in LENGTHS}}
        write_exclusive(folder / "DONE.json", result)
        return result
    except BaseException as error:
        write_exclusive(folder / "FAILED.json", {"schema_version": SCHEMA, "phase": "prepare", "status": "failed",
            "finished_at": time.time(), "error_type": type(error).__name__,
            "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "reservation_sha256": sha(folder / "RESERVED.json")})
        raise


def verify_prepared(root: Path, output: Path, policy_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    require(output == safe(root, CAMPAIGN), "prepared output path differs")
    policy, predecessor = validate_policy(root, policy_path)
    _, registry = verify_registry(root, policy)
    folder = output / "prepare"
    require(not (folder / "FAILED.json").exists(), "preparation failed")
    artifacts = artifact_hashes(output)
    schedule = read(folder / "schedule.json")
    check_schedule(schedule, read(root / LEGACY_CAMPAIGN / "prepare/schedule.json"))
    config, done = read(output / "config.json"), read(folder / "DONE.json")
    exact(config, config_for(predecessor, policy_path, schedule, artifacts, registry), "prepared config differs")
    expected = {"schema_version": SCHEMA, "phase": "prepare", "status": "complete",
                "validation_passed": True, "cpu_only": True, "cuda_initialized": False,
                **COUNTS, **artifacts, **registry, **schedule_bindings(schedule),
                "config_sha256": sha(output / "config.json"), "policy_sha256": sha(policy_path),
                "preparer_sha256": sha(Path(__file__)), "source_manifest_sha256": sha(root / SOURCE / "deployment-manifest.json"),
                "reservation_sha256": sha(folder / "RESERVED.json"), "generation": GENERATION,
                "retained_prefix_unchanged": True, "final_data_bytes_read": False,
                "held_out_example_files_read_by_preparer": False, "captures_persisted": False,
                "private_payloads_exported": False, "model_parameters_loaded": False}
    exact({key: done.get(key) for key in expected}, expected, "preparation terminal proof differs")
    return config, done


def load_prepared(root: Path, output: Path, policy_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    require_host_lock(root, cpu=False)
    config, _ = verify_prepared(root, output, policy_path)
    folder = output / "prepare"
    require(not (folder / "audit-FAILED.json").exists(), "independent preparation audit failed")
    proof = read(folder / "independent-audit.json")
    policy = read(policy_path)
    expected = {"schema_version": AUDIT_SCHEMA, "candidate": CAMPAIGN, "validation_passed": True,
                "cpu_only": True, "cuda_initialized": False, **COUNTS, **artifact_hashes(output),
                "registry_sha256": config["registry_sha256"], "registry_done_sha256": config["registry_done_sha256"],
                "config_sha256": sha(output / "config.json"), "policy_sha256": sha(policy_path),
                "prepare_done_sha256": sha(folder / "DONE.json"),
                "source_manifest_sha256": sha(root / SOURCE / "deployment-manifest.json"),
                "auditor_sha256": policy["source_files_sha256"]["audit_expanded_facts_preparation_v1.py"],
                "reservation_sha256": sha(folder / "audit-RESERVED.json"),
                "retained_prefix_unchanged": True, "final_data_bytes_read": False,
                "private_payloads_exported": False, "model_parameters_loaded": False}
    exact({key: proof.get(key) for key in expected}, expected, "independent preparation proof differs")
    return config, proof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "audit"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / CAMPAIGN)
    parser.add_argument("--policy", type=Path, default=ROOT / SOURCE / "policy.json")
    args = parser.parse_args()
    if args.phase == "prepare":
        result = prepare(args.root, args.output, args.policy)
    else:
        require_host_lock(args.root, cpu=True)
        policy, _ = validate_policy(args.root, args.policy)
        module = load_bound_module(args.root / SOURCE / "audit_expanded_facts_preparation_v1.py",
            policy["source_files_sha256"]["audit_expanded_facts_preparation_v1.py"], "_expanded_facts_independent_auditor")
        result = module.audit(args.root, args.output, args.policy)
    print(json.dumps({key: result[key] for key in ("schema_version", "validation_passed", "config_sha256")}))


if __name__ == "__main__":
    main()
