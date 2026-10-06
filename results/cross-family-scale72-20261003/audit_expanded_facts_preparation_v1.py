"""Independent original-host CPU reconstruction of the frozen 512-base preparation.

Only aggregate hashes/counts leave this audit. Private registry, examples,
permutations and candidate arrays are read and checked in place; final.json is
never opened. No candidate preparation or objective helper is executed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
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
from typing import Any, Iterator, cast

ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
CAMPAIGN = "expanded-facts-v1"
SOURCE = "expanded-facts-src-v1"
PLAN_SHA256 = "f0ed226167b5effac6bc6849b0e72dbc137c9528842f58f9a7b29f1a645eaa29"
LENGTHS = (1024, 2048, 4096, 8192)
CONTEXT_ORDER = ("original", "counterfactual", "permuted", "permuted_counterfactual")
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

SCHEMA = "scale72-expanded-facts-preparation-audit/v1"
PREP_SCHEMA = "scale72-expanded-facts/v1"
LEGACY = "hardest-record-color-v1"
LEGACY_SOURCE = "hardest-record-color-src-v1"
LEGACY_AUDITOR_SHA256 = "323d7c75e05366813bbf58b4d63bb72e476fde12516a0e16808ebd2f85de9253"
REGISTRY_HELPER_SHA256 = "a468f072cf4a66bbf6c7a4ef5c06bf4c41af64a22c9586ef3cc7fd926483200e"
MACHINE_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
FACT = re.compile(r"The (\w+) box is (\w+)\.")
TRAINING_KEYS = ("source", "target", "rank", "ridge", "lr", "mse_weight", "seed",
                 "mapper_training_policy", "optimizer_policy", "objective_policy", "augmentation",
                 "parent_campaign", "parent_checkpoint_sha256")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def exact(actual: Any, expected: Any, message: str) -> None:
    require(canonical(actual) == canonical(expected), message)


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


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


def host_lock(root: Path) -> int:
    require(root == ROOT and root.resolve() == root, "canonical original host root required")
    require(Path(sys.executable).absolute() == ROOT / "runtime-v2/bin/python", "pinned interpreter required")
    require(hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest() == MACHINE_SHA256,
            "original host identity differs")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only environment required")
    torch = sys.modules.get("torch")
    require(torch is None or not torch.cuda.is_initialized(), "CUDA initialized")
    descriptor = os.environ.get("EXPANDED_FACTS_LOCK_FD", "")
    require(descriptor.isdecimal(), "inherited campaign lock required")
    value = int(descriptor)
    actual, wanted = os.fstat(value), safe(root, "h100-campaign.lock").stat()
    require((actual.st_dev, actual.st_ino) == (wanted.st_dev, wanted.st_ino), "campaign lock inode differs")
    with safe(root, "h100-campaign.lock").open("a+") as probe:
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            raise ValueError("campaign lock is not held")
    fcntl.flock(value, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return actual.st_ino


def final_firewall(root: Path) -> None:
    for name in ("campaign-v13", LEGACY, "hardest-record-color-evaluation-v1",
                 "early-layer-paired-v1", CAMPAIGN, "expanded-facts-evaluation-v1"):
        require(not (root / name / "final").exists() and not list(root.glob(name + "-final-*")),
                "final output or attempt exists")


@contextmanager
def import_scope() -> Iterator[None]:
    previous, paths = sys.dont_write_bytecode, list(sys.path)
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.path[:] = paths
        sys.dont_write_bytecode = previous


def load_bound(path: Path, digest: str, name: str) -> Any:
    require(path.resolve() == path and sha(path) == digest, "helper source hash/origin differs")
    cached = sys.modules.get(name)
    if cached is not None:
        require(Path(getattr(cached, "__file__", "")).resolve() == path
                and Path(getattr(getattr(cached, "__spec__", None), "origin", "") or "").resolve() == path,
                "cached helper origin differs")
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "helper loader unavailable")
    assert spec is not None and spec.loader is not None
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    require(sha(path) == digest, "helper changed during import")
    return value


def verify_source(root: Path, policy_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    require(policy_path == safe(root, SOURCE + "/policy.json"), "policy path differs")
    final_firewall(root)
    for relative, digest in INPUT_SHA256.items():
        require(sha(safe(root, relative)) == digest, "predecessor input changed: " + relative)
    predecessor = read(root / LEGACY / "config.json")
    policy = read(policy_path)
    sources = policy.get("source_files_sha256", {})
    expected_files = {name for name in SOURCE_FILES if name != "policy.json"}
    require(isinstance(sources, dict) and set(sources) == expected_files,
            "source inventory differs")
    for name, digest in sources.items():
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None
                and sha(safe(root / SOURCE, name)) == digest, "source bytes differ: " + name)
    require(sources["build_training_identity_registry_v1.py"] == REGISTRY_HELPER_SHA256
            and sources["dev-next-iteration-analysis-v15.md"] == PLAN_SHA256
            and sources["independent-early-layer-validation.json"] == INPUT_SHA256[
                SOURCE + "/independent-early-layer-validation.json"], "frozen helper/plan/audit differs")
    exact(read(root / SOURCE / "deployment-manifest.json"),
          {"version": SOURCE, "files": {**sources, "policy.json": sha(policy_path)}}, "source manifest differs")
    expected = {"schema_version": "scale72-expanded-facts-policy/v1", "candidate": CAMPAIGN,
        "source_version": SOURCE, "scientific_change": "128 retained plus 384 new unique training bases; 512 single-visit updates",
        "plan_sha256": PLAN_SHA256, "source_files_sha256": sources, "input_sha256": INPUT_SHA256,
        "generation": GENERATION, "updates": 512, "checkpoint_steps": [0, 128, 256, 384, 512],
        "counts": COUNTS, "training": {key: predecessor[key] for key in TRAINING_KEYS},
        "adaptive_candidate": True, "matched_compute_control": False,
        "final_evaluation_authorized": False, "private_payload_transfer": False}
    exact(policy, expected, "independent policy contract differs")
    require(Path(__file__).resolve() == root / SOURCE / "audit_expanded_facts_preparation_v1.py",
            "auditor origin differs")
    for version in (LEGACY_SOURCE, "src-v10"):
        manifest = read(root / version / "deployment-manifest.json")
        require(manifest.get("version") == version and isinstance(manifest.get("files"), dict),
                "predecessor source inventory differs")
        for relative, digest in manifest["files"].items():
            require(sha(safe(root / version, relative)) == digest, "predecessor source bytes differ")
    hard = read(root / "hardest-record-color-evaluation-v1/independent-development-validation.json")
    early = read(root / SOURCE / "independent-early-layer-validation.json")
    require(hard.get("protocol_valid") is True and hard.get("scientific_acceptance_passed") is False
            and hard.get("candidate_train_done_sha256") == INPUT_SHA256[LEGACY + "/train/DONE.json"]
            and early.get("protocol_valid") is True and early.get("scientific_acceptance_evaluated") is False
            and early.get("rows_checked") == 2816 and early.get("rows_sha256") == INPUT_SHA256[
                "early-layer-paired-v1/rows.jsonl"], "completed predecessor proof differs")
    return policy, predecessor


def project_stored_identities(splits: dict[str, Any], historical: list[str]) -> list[str]:
    """Independently reproduce the registry using structural/identity fields only."""
    counts = {"train": 128, "dev": 16, "test": 64, "warmup": 4}
    require(set(splits) == set(counts) and len(historical) == len(set(historical)) == 1004,
            "registry projection inventory differs")
    all_ids: set[str] = set()
    for name, bases in counts.items():
        rows = splits[name]
        require(isinstance(rows, list) and len(rows) == bases * 4, "projection row count differs")
        groups: dict[str, list[dict[str, Any]]] = {}
        seen: set[str] = set()
        for row in rows:
            require(isinstance(row, dict) and isinstance(row.get("base_id"), str)
                    and bool(row["base_id"]) and isinstance(row.get("id"), str)
                    and bool(row["id"]) and row["id"] not in seen, "projection structural fields differ")
            seen.add(row["id"])
            groups.setdefault(row["base_id"], []).append(row)
        require(len(groups) == bases, "projection base count differs")
        for group in groups.values():
            require(all(type(row.get("bucket")) is int for row in group)
                    and sorted(row["bucket"] for row in group) == [128, 256, 512, 1024],
                    "projection bucket coverage differs")
            pairs = {(row.get("original_identity"), row.get("wrong_identity")) for row in group}
            require(len(pairs) == 1, "stored identities vary across buckets")
            pair = next(iter(pairs))
            require(pair[0] != pair[1] and not set(pair) & all_ids, "projection identity overlap")
            require(all(isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) for x in pair),
                    "invalid stored identity")
            all_ids.update(cast(tuple[str, str], pair))
    require(len(all_ids) == 424 and not all_ids & set(historical), "historical/current identity overlap")
    require(all(isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) for x in historical),
            "invalid historical identity")
    return sorted(all_ids | set(historical))


def verify_registry(root: Path) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    helper = load_bound(root / SOURCE / "build_training_identity_registry_v1.py",
                        REGISTRY_HELPER_SHA256, "_expanded_audit_registry_metadata")
    directory = safe(root, "training-identity-registry-v1")
    require(not (directory / "FAILED.json").exists(), "identity projection failed")
    inputs, metadata, splits = {}, {}, {}
    historical: list[str] = []
    for relative, digest in helper.INPUT_HASHES.items():
        raw = safe(root, relative).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, "registry input hash differs")
        inputs[relative] = {"sha256": digest, "file_bytes": len(raw), "read_passes": 1, "bytes_read": len(raw)}
        if relative in helper.METADATA_HASHES:
            if relative.endswith(".json"):
                metadata[relative] = json.loads(raw)
        elif relative == helper.HISTORICAL:
            historical = json.loads(raw)
        else:
            splits[Path(relative).stem] = json.loads(raw)
    helper.verify_metadata(metadata)
    registry = project_stored_identities(splits, historical)
    exact(read(directory / "registry.json"), registry, "private registry projection differs")
    done, reserved = read(directory / "DONE.json"), read(directory / "RESERVED.json")
    hashes = {"registry_sha256": sha(directory / "registry.json"), "registry_done_sha256": sha(directory / "DONE.json")}
    expected = {"schema_version": helper.SCHEMA, "status": "complete", "validation_passed": True,
        "script_sha256": REGISTRY_HELPER_SHA256, "registry_sha256": hashes["registry_sha256"],
        "reservation_sha256": sha(directory / "RESERVED.json"), "registry_identities": 1428,
        "current_identities": 424, "historical_identities": 1004, "historical_current_overlap": 0,
        "cpu_only": True, "cuda_initialized": False, "stored_identity_fields_only": True,
        "final_identities_covered_by_test_superset": True, "final_data_bytes_read": False,
        "final_file_bytes_read": 0, "final_file_rehashed": False,
        "held_out_text_fields_inspected": False, "held_out_identities_used_only_for_exclusion": True,
        "held_out_text_materialized_by_json_parser": True, "held_out_based_ranking": False,
        "training_on_held_out_examples": False, "private_payloads_exported": False,
        "model_inference_performed": False, "model_outcomes_accessed": False,
        "prefixes_answers_tokens_or_raw_ids_emitted": False, "registry_must_remain_on_original_host": True,
        "final_file_hash_from_metadata_only": helper.DATA_HASHES["final.json"]}
    exact({key: done.get(key) for key in expected}, expected, "registry completed proof differs")
    exact(reserved.get("input_sha256"), helper.INPUT_HASHES, "registry reservation inputs differ")
    require(reserved.get("status") == "reserved" and reserved.get("script_sha256") == REGISTRY_HELPER_SHA256
            and reserved.get("machine_id_sha256") == MACHINE_SHA256, "registry reservation differs")
    expected_ledger = {name: {**row, "read_passes": 2, "bytes_read": row["file_bytes"] * 2}
                       for name, row in inputs.items()}
    exact(done.get("input_artifacts"), expected_ledger, "registry input byte ledger differs")
    for field, split in (("held_out_development_file_bytes_read_for_exclusion", "dev"),
                         ("held_out_test_file_bytes_read_for_exclusion", "test")):
        exact(done.get(field), expected_ledger[f"campaign-v10/data/{split}.json"]["bytes_read"],
              "registry held-out byte disclosure differs")
    return registry, hashes, inputs


def assignment(additions: list[dict[str, Any]]) -> list[tuple[dict[str, Any], int]]:
    require(len(additions) == 384 and len({row["base_id"] for row in additions}) == 384,
            "new base inventory differs")
    bases = sorted(copy.deepcopy(additions), key=lambda row: row["base_id"])
    rng = random.Random(202610062)
    rng.shuffle(bases)
    lengths = [length for length in LENGTHS for _ in range(96)]
    rng.shuffle(lengths)
    paired = list(zip(bases, lengths, strict=True))
    random.Random(202610063).shuffle(paired)
    return paired


def check_additions(additions: list[dict[str, Any]], registry: list[str]) -> None:
    seen = set(registry)
    require(len(additions) == 384, "new base count differs")
    for case in additions:
        identities = []
        for prefix, key in (("prefix", "original_identity"), ("wrong_prefix", "wrong_identity")):
            facts = FACT.findall(case[prefix])
            require(len(facts) == 8 and len({name for name, _ in facts}) == 8, "new base fact geometry differs")
            identity = hashlib.sha256(json.dumps(sorted(facts)).encode()).hexdigest()
            require(case.get(key) == identity and identity not in seen, "new base factual identity collision")
            seen.add(identity)
            identities.append(identity)
        require(identities[0] != identities[1], "new counterfactual identity equals original")


def schedule_bindings(schedule: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = [[row["base_id"], row["assigned_length"]] for row in schedule]
    return {"assignment_seed": 202610062, "order_seed": 202610063,
            "base_to_length_assignment_sha256": hash_json(sorted(pairs, key=lambda row: row[0])),
            "update_order_sha256": hash_json(pairs)}


def expected_config(predecessor: dict[str, Any], policy_path: Path, schedule: list[dict[str, Any]],
                    artifacts: dict[str, str], registry: dict[str, str]) -> dict[str, Any]:
    """Complete JSON comparison leaves no allowance for unrelated config changes."""
    expected = copy.deepcopy(predecessor)
    expected.update(schema_version=PREP_SCHEMA, candidate=CAMPAIGN, updates=512,
        checkpoint_steps=[0, 128, 256, 384, 512], policy_path=str(policy_path), policy_sha256=sha(policy_path),
        generation_seed=202610061, **schedule_bindings(schedule), **artifacts, **registry,
        **{key: COUNTS[key] for key in ("retained_bases", "added_bases", "unique_base_ids",
                                      "unique_factual_identities", "assigned_length_counts")},
        predecessor_config_sha256=INPUT_SHA256[LEGACY + "/config.json"],
        predecessor_train_done_sha256=INPUT_SHA256[LEGACY + "/train/DONE.json"],
        retained_schedule_sha256=INPUT_SHA256[LEGACY + "/prepare/schedule.json"],
        retained_augmentations_sha256=INPUT_SHA256[LEGACY + "/prepare/record-order-augmentations.json"],
        retained_negatives_sha256=INPUT_SHA256[LEGACY + "/prepare/hardest-color-negatives.json"])
    return expected


def augmentation_audit(records: list[dict[str, Any]], digest: str) -> dict[str, Any]:
    return {"schema_version": "scale72-record-order-augmentation-audit/v1", "cpu_only": True,
        "augmentation_seed": 202610052, "updates": 512, "total_contexts": 2048,
        "questions": 16384, "supervised_tokens": 32768, "unique_base_ids": 512,
        "unique_factual_identities": 1024, "records_per_context": 8, "fixed_positions": 0,
        "preserved_directed_adjacencies": 0, "non_fact_bytes_preserved": True, "qa_mapping_preserved": True,
        "source_target_token_geometry_preserved": True,
        "permutation_draws": {"min": min(row["permutation_draws"] for row in records),
                              "max": max(row["permutation_draws"] for row in records)},
        "augmentation_records_sha256": hash_json(records), "record_order_augmentations_sha256": digest,
        "development_or_final_text_used": False, "captures_persisted": False}


def reconstruct(retained: list[dict[str, Any]], additions: list[dict[str, Any]], registry: list[str],
                source: Any, target: Any, old: Any, scale72: Any, scale: Any, data: Any, speed: Any,
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    generated = data.generate_splits(source, target, seed=202610061, train_count=384, dev_count=0,
        test_count=0, warmup_count=0, buckets=(128,), excluded_identities=registry)
    exact({name: len(rows) for name, rows in generated.items()},
          {"train": 384, "dev": 0, "test": 0, "warmup": 0}, "regenerated split coverage differs")
    exact(additions, generated["train"], "new examples differ from fixed generation sequence")
    check_additions(additions, registry)
    require(len(retained) == 128, "retained schedule count differs")
    schedule = copy.deepcopy(retained)
    for update, (base, length) in enumerate(assignment(additions), start=129):
        long = speed.build_length_diagnostics([base], target, lengths=(length,), count_per_length=1)
        require(len(long) == 1, "long-context derivation count differs")
        case = long[0]
        scale72._refresh_length_case_metadata([case], source, target)
        counterfactual = scale72._counterfactual_training_case(case, source, target)
        schedule.append({"update": update, "assigned_length": length, "base_id": base["base_id"],
            "case": case, "counterfactual": counterfactual, "actual_target_tokens": case["target_prefix_tokens"],
            "counterfactual_target_tokens": counterfactual["target_prefix_tokens"]})
    require([row["update"] for row in schedule] == list(range(1, 513))
            and all(type(row["update"]) is type(row["assigned_length"]) is int for row in schedule)
            and len({row["base_id"] for row in schedule}) == 512, "complete schedule product differs")
    exact(dict(Counter(str(row["assigned_length"]) for row in schedule)), COUNTS["assigned_length_counts"],
          "assigned length counts differ")
    require(len({row["case"][key] for row in schedule for key in ("original_identity", "wrong_identity")}) == 1024,
            "factual identity count differs")
    eos = target.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    require(type(eos) is int and eos >= 0, "EOS identifier differs")
    augmentations, negatives = [], []
    for row in schedule:
        permutation, draws = old._permutation_record(row["case"]["original_identity"])
        contexts = old._rebuild_contexts(row, permutation, source, target, scale72, data)
        geometry = []
        for name, context in zip(CONTEXT_ORDER, contexts, strict=True):
            source_tokens, target_tokens, labels = old._check_context(context, source, target, data, scale, eos)
            require(len(labels) == 8 and all(len(pair) == 2 and pair[1] == eos for pair in labels),
                    "answer/EOS supervision count differs")
            require(row["assigned_length"] <= target_tokens < row["assigned_length"] + 12,
                    "long-context token length differs")
            geometry.append((source_tokens, target_tokens))
            record, collisions = old._hardest_context_record(update=row["update"], base_id=row["base_id"],
                context_name=name, context=context, tokenizer=target, eos=eos, data=data, scale=scale)
            require(collisions == 0 and record["eligible_count"] == 8, "candidate eligibility/collision differs")
            negatives.append(record)
        require(len(set(geometry)) == 1 and row["actual_target_tokens"] == geometry[0][1]
                and row["counterfactual_target_tokens"] == geometry[1][1], "four-context token geometry differs")
        augmentations.append(old._augmentation_record(row, contexts, permutation, draws))
    return schedule, augmentations, negatives


def production(root: Path, old: Any) -> tuple[Any, Any, Any, Any]:
    scale72, scale, data = old._production(root)
    speed = importlib.import_module("router.research.real_kv_transfer.cross_family_speed_experiments")
    manifest = read(root / "src-v10/deployment-manifest.json")["files"]
    for name, module in tuple(sys.modules.items()):
        if name == "router" or name.startswith("router.research"):
            filename = getattr(module, "__file__", None)
            require(filename is not None, "production module origin missing")
            path = Path(cast(str, filename)).resolve()
            require(path.is_relative_to(root / "src-v10"), "production module origin differs")
            require(manifest.get(str(path.relative_to(root / "src-v10"))) == sha(path),
                    "production import hash differs")
    return scale72, scale, data, speed


def audit(root: Path, output: Path, policy_path: Path) -> dict[str, Any]:
    lock_inode = host_lock(root)
    require(output == safe(root, CAMPAIGN), "audit output path differs")
    require(not (output / "smoke").exists() and not (output / "train").exists(),
            "audit must precede smoke and training")
    folder = safe(output, "prepare")
    require(not any((folder / name).exists() for name in
            ("audit-RESERVED.json", "audit-FAILED.json", "independent-audit.json", "FAILED.json")),
            "audit already attempted or preparation failed")
    with import_scope():
        policy, predecessor = verify_source(root, policy_path)
        source_hash = sha(root / SOURCE / "deployment-manifest.json")
        artifacts = {key: sha(safe(folder, name)) for key, name in ARTIFACTS.items()}
        bindings = {"config_sha256": sha(output / "config.json"), "policy_sha256": sha(policy_path),
            "prepare_done_sha256": sha(folder / "DONE.json"), "source_manifest_sha256": source_hash,
            "auditor_sha256": sha(Path(__file__))}
        preparation_reservation_sha = sha(folder / "RESERVED.json")
        registry_reservation_sha = sha(root / "training-identity-registry-v1/RESERVED.json")
        reservation = {"schema_version": SCHEMA, "candidate": CAMPAIGN, "status": "reserved",
            "started_at": time.time(), "lock_inode": lock_inode, "cpu_only": True,
            "machine_id_sha256": MACHINE_SHA256, **bindings, **artifacts}
        write_new(folder / "audit-RESERVED.json", reservation)
        try:
            registry, registry_hashes, registry_inputs = verify_registry(root)
            old = load_bound(root / LEGACY_SOURCE / "audit_hardest_record_color_preparation_v1.py",
                             LEGACY_AUDITOR_SHA256, "_expanded_audit_frozen_geometry")
            scale72, scale, data, speed = production(root, old)
            prior_proof = read(root / LEGACY / "prepare/independent-audit.json")
            tokenizer_hashes = {name: old._tokenizer_hashes(Path(predecessor[name])) for name in ("source", "target")}
            exact(tokenizer_hashes, prior_proof["tokenizer_files_sha256"], "frozen public tokenizer differs")
            from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
            source = AutoTokenizer.from_pretrained(predecessor["source"], local_files_only=True, use_fast=True)
            target = AutoTokenizer.from_pretrained(predecessor["target"], local_files_only=True, use_fast=True)
            retained = read(root / LEGACY / "prepare/schedule.json")
            schedule, augmentations, negatives = reconstruct(retained, read(folder / "additions.json"), registry,
                source, target, old, scale72, scale, data, speed)
            exact(read(folder / "schedule.json"), schedule, "independent complete schedule differs")
            exact(read(folder / "record-order-augmentations.json"), augmentations, "independent augmentation records differ")
            exact(read(folder / "hardest-color-negatives.json"), negatives, "independent candidate records differ")
            exact(augmentations[:128], read(root / LEGACY / "prepare/record-order-augmentations.json"),
                  "retained augmentation prefix differs")
            exact(negatives[:512], read(root / LEGACY / "prepare/hardest-color-negatives.json"),
                  "retained candidate prefix differs")
            exact(read(folder / "record-order-augmentation-audit.json"), augmentation_audit(
                augmentations, artifacts["record_order_augmentations_sha256"]), "augmentation aggregate differs")
            negative = old._negative_audit(negatives, artifacts["hardest_color_negatives_sha256"])
            exact(read(folder / "hardest-color-negative-audit.json"), negative, "candidate aggregate differs")
            exact(read(output / "config.json"), expected_config(predecessor, policy_path, schedule, artifacts, registry_hashes),
                  "complete normalized config differs")
            ranges = {str(length): [min(row["actual_target_tokens"] for row in schedule if row["assigned_length"] == length),
                                   max(row["actual_target_tokens"] for row in schedule if row["assigned_length"] == length)]
                      for length in LENGTHS}
            done = read(folder / "DONE.json")
            expected = {"schema_version": PREP_SCHEMA, "phase": "prepare", "status": "complete",
                "validation_passed": True, "cpu_only": True, "cuda_initialized": False, **COUNTS, **artifacts,
                **registry_hashes, **schedule_bindings(schedule), "config_sha256": bindings["config_sha256"],
                "policy_sha256": bindings["policy_sha256"], "source_manifest_sha256": source_hash,
                "preparer_sha256": policy["source_files_sha256"]["prepare_expanded_facts_v1.py"],
                "reservation_sha256": preparation_reservation_sha, "generation": GENERATION,
                "retained_prefix_unchanged": True, "final_data_bytes_read": False,
                "held_out_example_files_read_by_preparer": False, "captures_persisted": False,
                "private_payloads_exported": False, "model_parameters_loaded": False,
                "actual_target_token_ranges": ranges}
            exact({key: done.get(key) for key in expected}, expected, "preparation DONE differs")
            prep_reservation = read(folder / "RESERVED.json")
            expected_reservation = {"schema_version": PREP_SCHEMA, "phase": "prepare", "status": "reserved",
                "policy_sha256": bindings["policy_sha256"], "source_manifest_sha256": source_hash,
                "preparer_sha256": expected["preparer_sha256"], **registry_hashes, "cpu_only": True}
            exact({key: prep_reservation.get(key) for key in expected_reservation}, expected_reservation,
                  "preparation reservation differs")
            # Rehash every input before publishing; never execute an old audit or read final.json.
            verify_source(root, policy_path)
            for relative, entry in registry_inputs.items():
                require(sha(safe(root, relative)) == entry["sha256"], "registry input changed during audit")
                entry["read_passes"] += 1
                entry["bytes_read"] += entry["file_bytes"]
            exact({key: sha(safe(folder, name)) for key, name in ARTIFACTS.items()}, artifacts, "private artifact changed during audit")
            for key, path in (("config_sha256", output / "config.json"), ("prepare_done_sha256", folder / "DONE.json"),
                              ("source_manifest_sha256", root / SOURCE / "deployment-manifest.json"),
                              ("policy_sha256", policy_path), ("auditor_sha256", Path(__file__))):
                require(sha(path) == bindings[key], "audit input changed during reconstruction")
            for key, name in (("registry_sha256", "registry.json"), ("registry_done_sha256", "DONE.json")):
                require(sha(root / "training-identity-registry-v1" / name) == registry_hashes[key], "private registry changed")
            require(sha(folder / "RESERVED.json") == preparation_reservation_sha
                    and sha(root / "training-identity-registry-v1/RESERVED.json") == registry_reservation_sha,
                    "preparation or registry reservation changed")
            exact({name: old._tokenizer_hashes(Path(predecessor[name])) for name in ("source", "target")},
                  tokenizer_hashes, "public tokenizer changed during audit")
            require(host_lock(root) == lock_inode, "host/lock changed during audit")
            final_firewall(root)
            result = {"schema_version": SCHEMA, "candidate": CAMPAIGN, "validation_passed": True,
                "cpu_only": True, "cuda_initialized": False, "finished_at": time.time(), **COUNTS, **artifacts,
                **bindings, **registry_hashes, **schedule_bindings(schedule),
                "reservation_sha256": sha(folder / "audit-RESERVED.json"),
                "retained_prefix_unchanged": True, "final_data_bytes_read": False, "final_file_bytes_read": 0,
                "private_payloads_exported": False, "model_parameters_loaded": False, "captures_persisted": False,
                "checkpoint_payloads_loaded": False, "model_inference_performed": False, "model_outcomes_accessed": False,
                "held_out_based_ranking": False, "training_on_held_out_examples": False,
                "held_out_identities_used_only_for_exclusion": True, "held_out_text_fields_inspected": False,
                "held_out_text_materialized_by_json_parser": True,
                "held_out_development_file_bytes_read_for_exclusion": registry_inputs["campaign-v10/data/dev.json"]["bytes_read"],
                "held_out_test_file_bytes_read_for_exclusion": registry_inputs["campaign-v10/data/test.json"]["bytes_read"],
                "registry_input_artifacts": registry_inputs, "registry_identities": len(registry),
                "registry_projection_independently_reconstructed": True, "final_identities_covered_by_test_superset": True,
                "additions_independently_regenerated": True, "schedule_independently_reconstructed": True,
                "all_context_boundaries_checked": True, "production_answer_eos_packing_checked": True,
                "nongold_candidate_sets_independently_reconstructed": True, "distinct_string_token_collisions": 0,
                "eligible_questions": negative["eligible_questions"], "total_negatives": negative["total_negatives"],
                "minimum_negatives": negative["min_negatives"], "maximum_negatives": negative["max_negatives"],
                "permutation_draws": augmentation_audit(augmentations, artifacts["record_order_augmentations_sha256"])["permutation_draws"],
                "actual_target_token_ranges": ranges, "tokenizer_files_sha256": tokenizer_hashes,
                "immutable_geometry_auditor_sha256": LEGACY_AUDITOR_SHA256,
                "predecessor_input_sha256": INPUT_SHA256, "normalized_config_comparison_passed": True}
            write_new(folder / "independent-audit.json", result)
            return result
        except BaseException as error:
            write_new(folder / "audit-FAILED.json", {"schema_version": SCHEMA, "candidate": CAMPAIGN,
                "status": "failed", "finished_at": time.time(), "error_type": type(error).__name__,
                "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(), **bindings,
                "reservation_sha256": sha(folder / "audit-RESERVED.json")})
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = audit(args.root, args.root / CAMPAIGN, args.root / SOURCE / "policy.json")
    print(json.dumps({key: result[key] for key in ("schema_version", "validation_passed", "config_sha256")}))


if __name__ == "__main__":
    main()
