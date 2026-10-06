"""Evaluate the hardest-record-color candidate using the unchanged frozen V10 protocol."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Sequence


SCHEMA = "scale72-length-adaptation-evaluation/v1"
TRAIN_SCHEMA = "scale72-hardest-record-color/v1"
POLICY_SCHEMA = "scale72-hardest-record-color-policy/v1"
STEPS = (0, 32, 64, 96, 128)
LENGTHS = (1024, 2048, 4096, 8192)
ACCEPTANCE_GATE_COUNT = 79
PARENT = "campaign-v13"
PRODUCTION_PACKAGE = Path("research/router/research/real_kv_transfer")
TRAINING_SOURCE_SHA256 = "06565608728663d20a3c27aa3e07f6a679faa989eeee91b79dfa0d8e5b761184"
TRAINING_CONFIG_SHA256: str | None = "b9e3a6afe77b6700e1ba3627502c22f1368e0c53cf67ee748c14f2205efae2e3"
TRAINING_DONE_SHA256 = 'aa1aac1c521f9eb0143d35d2b21115c95ce3c202b9dcd8faaa729408297b0c3c'
TRAINING_CHECKPOINT_SHA256 = {
    "step-00000.pt": "00c606e5e845bc4a0260da5638284516e1fcea3f8d97881db5019c84cf0f3db8",
    "step-00032.pt": "5bd31666f1cbcbb6ca0f635ed164ea1a0a27e95a08c29e866b543c1fbd12097c",
    "step-00064.pt": "2a1f949badf237775434b429f11fc62b1799dd7f5e3c5e77737ad8b89d1669d7",
    "step-00096.pt": "e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425",
    "step-00128.pt": "5495bc4eacd2028bc75fca568210846bc7c0490305d29308bdd2b123b582f266"
}
PREDECESSOR_CONFIG_SHA256 = "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5"
TRAINER_SHA256 = "97e577a13588abad28771913c56467cf5e462b779a9961ec1e315d20d99aa1d0"
OBJECTIVE_SHA256 = "7cf537fddec68c75c2d48d9552636bbf7f5e886864a634de60abf9a4ec1f0def"
PRODUCTION_MANIFEST_SHA256 = "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
TRAINING_SOURCE_FILES = {
    "train_hardest_record_color_v1.py", "hardest_record_color_objective_v1.py",
    "neighbor_margin_objective_v1.py", "supervise_hardest_record_color_v1.py",
    "audit_hardest_record_color_preparation_v1.py", "policy.json",
    "independent-development-validation-lower-lr-v2.json", "dev-next-iteration-analysis-v13.md",
}
OBJECTIVE_POLICY = {'function': 'hardest_record_color_objective_v1.train_update', 'ce_questions_per_update': 32, 'supervised_tokens_per_update': 64, 'contexts_per_update': 4, 'mse_weight': 0.05, 'hardest_color_margin_weight': 0.1, 'hardest_color_margin': 1.0, 'negative_candidates': 'all distinct nongold active-record colors', 'negative_reduction': 'maximum current first-answer logit; sorted-token-ID tie break', 'eligible_questions_per_context': 8, 'target_forwards_per_update': 32, 'equal_context_weight': 0.25, 'gradient_clip_norm': 1.0, 'sequential_capture_backward': True, 'optimizer_steps_per_update': 1}
AUGMENTATION_POLICY = {
    "seed": 202610052, "records_per_context": 8,
    "permutations_per_base": 1, "identity_key": "original_identity",
    "seed_derivation": "int.from_bytes(sha256(f'record-order-v1:{seed}:{original_identity}'.encode('ascii')).digest(), 'big')",
    "generator": "random.Random; fresh range(8) shuffled per draw; first valid draw",
    "maximum_draws": 100000, "fixed_positions_allowed": 0,
    "original_directed_adjacent_pairs_allowed": 0,
    "permuted_content": "FACT spans only; all other bytes unchanged",
    "same_permutation_for_counterfactual": True,
    "context_order": ["original", "counterfactual", "permuted", "permuted_counterfactual"], "equal_context_weight": 0.25,
    "token_geometry_failure": "refuse; no resampling or repadding",
    "token_or_outcome_based_retries": False,
}
SCIENTIFIC_CHANGE = 'replace the preceding-record negative with the highest-logit distinct nongold active-record color; preserve the four-context training recipe'


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _verify_training_hash_pins(root: Path) -> None:
    names = {f"step-{step:05d}.pt" for step in STEPS}
    checkpoints = TRAINING_CHECKPOINT_SHA256
    if (not isinstance(checkpoints, dict) or set(checkpoints) != names
            or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                   for value in (TRAINING_CONFIG_SHA256, TRAINING_DONE_SHA256, *checkpoints.values()))):
        raise ValueError("hardest-record-color completed training pins are unresolved")
    candidate = root / "hardest-record-color-v1"
    if (sha(candidate / "config.json") != TRAINING_CONFIG_SHA256
            or sha(candidate / "train/DONE.json") != TRAINING_DONE_SHA256
            or read(candidate / "train/DONE.json").get("checkpoint_sha256") != checkpoints):
        raise ValueError("hardest-record-color completed training hash pins differ")


def _record_order_config_comparison(root: Path, config: dict[str, Any], policy_path: Path) -> dict[str, Any]:
    prior_path = root / "record-order-v1/config.json"
    if sha(prior_path) != PREDECESSOR_CONFIG_SHA256:
        raise ValueError("record-order predecessor config pin differs")
    prior = read(prior_path)
    changed = {"schema_version": TRAIN_SCHEMA, "candidate": "hardest-record-color-v1",
               "objective_policy": OBJECTIVE_POLICY, "policy_path": str(policy_path),
               "policy_sha256": sha(policy_path)}
    added = {"hardest_color_negatives_sha256": sha(root / "hardest-record-color-v1/prepare/hardest-color-negatives.json"),
             "hardest_color_negative_audit_sha256": sha(root / "hardest-record-color-v1/prepare/hardest-color-negative-audit.json")}
    removed = {"neighbor_negatives_sha256", "neighbor_negative_audit_sha256"}
    if (not isinstance(prior, dict) or not (set(changed) | removed) <= set(prior)
            or set(added) & set(prior) or set(config) != (set(prior) - removed) | set(added)):
        raise ValueError("candidate changes non-objective config keys")
    expected = {**prior, **changed, **added}
    for key in removed:
        del expected[key]
    if any(json.dumps(config[key], sort_keys=True, allow_nan=False) != json.dumps(value, sort_keys=True, allow_nan=False)
           for key, value in expected.items()):
        raise ValueError("candidate changes non-objective config values")
    unchanged = {key: value for key, value in prior.items() if key not in set(changed) | removed}
    return {"prior_config_sha256": PREDECESSOR_CONFIG_SHA256,
            "changed_keys": sorted(changed), "added_keys": sorted(added), "removed_keys": sorted(removed),
            "unchanged_config_sha256": hash_json(unchanged), "all_other_keys_and_values_identical": True}


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, default=str)
        stream.write("\n")


def tensor_hash(tensor: Any) -> str:
    import torch
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def event(output: Path, stage: str, **values: Any) -> None:
    record = {"time": time.time(), "stage": stage, **values}
    print(json.dumps(record, sort_keys=True, default=str), flush=True)
    with (output / "progress.jsonl").open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def production(root: Path) -> tuple[Any, Any, Any]:
    source_root = (root / "src-v10/research").resolve()
    expected = (root / "src-v10" / PRODUCTION_PACKAGE).resolve()
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    prefix = "router.research.real_kv_transfer"
    scale72 = importlib.import_module(f"{prefix}.cross_family_scale72")
    scale = importlib.import_module(f"{prefix}.cross_family_scale")
    sparse = importlib.import_module(f"{prefix}.cross_family_sparse_experiment")
    source_file = getattr(scale72, "__file__", None)
    if source_file is None or Path(source_file).resolve() != expected / "cross_family_scale72.py":
        raise ValueError("evaluator did not import immutable src-v10")
    return scale72, scale, sparse


def _configure(torch: Any, seed: int) -> dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
        raise ValueError("evaluation requires exactly CUDA devices 0,1,2,3")
    for name in ("CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE"):
        if os.environ.get(name) is not None:
            raise ValueError(f"numerical override must be unset: {name}")
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    return {
        "torch_num_threads": torch.get_num_threads(), "seed": seed,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
    }


def _paths(root: Path) -> dict[str, Path]:
    parent = root / PARENT
    candidate = root / "hardest-record-color-v1"
    return {
        "parent": parent, "candidate": candidate,
        "audit": root / "independent-development-validation-v13.json",
        "adoption": parent / "adoption.json", "public": root / "public-model-manifest.json",
        "staging": root / "staging-DONE.json", "config": candidate / "config.json",
        "prepare_done": candidate / "prepare/DONE.json",
        "schedule": candidate / "prepare/schedule.json",
        "train_done": candidate / "train/DONE.json",
        "state_proof": candidate / "train/state-proof.json",
        "events": candidate / "train/events.jsonl",
        "coverage": candidate / "train/coverage.json",
        "models": candidate / "train/models.json",
        "training_policy": candidate / "train/training-policy.json",
        "smoke_done": candidate / "smoke/DONE.json",
        "smoke_result": candidate / "smoke/result.json",
        "parent_selection": parent / "development/selection.json",
        "predecessor_evaluation": root / "length-adaptation-evaluation-v1",
        "predecessor_candidate": root / "length-adaptation-v1",
        "predecessor_config": root / "record-order-v1/config.json",
        "predecessor_audit": root / "length-adaptation-evaluation-v1"
        / "independent-development-validation.json",
    }



def _verify_preparation_audit(root: Path, config: dict[str, Any], policy: dict[str, Any],
                              evidence: dict[str, str]) -> None:
    source = root / "hardest-record-color-src-v1"
    candidate = root / "hardest-record-color-v1"
    audit = read(candidate / "prepare/independent-audit.json")
    negative = read(candidate / "prepare/hardest-color-negative-audit.json")
    expected = {
        "schema_version": "scale72-hardest-record-color-preparation-audit/v1",
        "validation_passed": True, "cpu_only": True, "cuda_initialized": False,
        "candidate": candidate.name, "source_version": source.name,
        "script_sha256": sha(source / "audit_hardest_record_color_preparation_v1.py"),
        "policy_sha256": sha(source / "policy.json"),
        "config_sha256": sha(candidate / "config.json"),
        "prepare_done_sha256": sha(candidate / "prepare/DONE.json"),
        "schedule_sha256": sha(candidate / "prepare/schedule.json"),
        "predecessor_schedule_sha256": policy["lower_lr_schedule_sha256"],
        "predecessor_rejection_sha256": {
            field: digest for field, digest in policy.items()
            if field.startswith("lower_lr_") and field != "lower_lr_schedule_sha256"
        },
        "completed_predecessor_evidence_sha256": evidence,
        "trainer_sha256": TRAINER_SHA256, "objective_sha256": OBJECTIVE_SHA256,
        "plan_sha256": policy["plan_sha256"], "rationale_sha256": policy["rationale_sha256"],
        "hardest_color_negatives_sha256": sha(candidate / "prepare/hardest-color-negatives.json"),
        "hardest_color_negative_audit_sha256": sha(candidate / "prepare/hardest-color-negative-audit.json"),
        "negative_records_sha256": negative["negative_records_sha256"],
        "total_contexts": 512, "contexts_without_eligible_questions": 0,
        "distinct_string_token_collisions": 0,
        "production_source_sha256": policy["production_source_sha256"],
        "production_manifest_sha256": PRODUCTION_MANIFEST_SHA256,
        "frozen_train_sha256": sha(root / "campaign-v10/data/train.json"),
        "schedule_rows": 128, "unique_base_ids": 128, "unique_factual_identities": 256,
        "length_counts": {str(length): 32 for length in LENGTHS},
        "assignment_seed": config["assignment_seed"], "order_seed": config["order_seed"],
        "base_to_length_assignment_sha256": config["base_to_length_assignment_sha256"],
        "update_order_sha256": config["update_order_sha256"],
        "questions_per_update": 32, "supervised_tokens_per_update": 64,
        "total_questions": 4096, "total_supervised_tokens": 8192,
        "record_order_augmentations_sha256": sha(candidate / "prepare/record-order-augmentations.json"),
        "record_order_augmentation_audit_sha256": sha(candidate / "prepare/record-order-augmentation-audit.json"),
        "augmentation_records_sha256": hash_json(read(candidate / "prepare/record-order-augmentations.json")),
        "augmentation_policy_sha256": hash_json(AUGMENTATION_POLICY),
        "augmentation_seed": 202610052, "permutations_checked": 128,
        "fixed_positions": 0, "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True, "qa_mapping_preserved": True,
        "source_target_token_geometry_preserved": True,
        "production_teacher_forcing_supervision_checked": True,
        "contexts_per_update": 4, "equal_context_weight": 0.25,
        "context_order": AUGMENTATION_POLICY["context_order"],
        "development_or_final_text_used": False, "captures_or_tensors_written": False,
        **{field: negative[field] for field in ("eligible_questions", "total_negatives", "min_negatives", "max_negatives")},
        "minimum_eligible_per_context": negative["min_eligible_per_context"],
        "maximum_eligible_per_context": negative["max_eligible_per_context"],
        "record_order_config_comparison": _record_order_config_comparison(root, config, source / "policy.json"),
        "prior_record_order_preparation_sha256": {field: evidence[field] for field in (
            "record_order_schedule_sha256", "record_order_augmentations_sha256", "record_order_augmentation_audit_sha256")},
        "prior_schedule_and_augmentation_byte_identity": True,
        "all_record_colors_checked_per_suffix": True, "gold_excluded_from_candidates": True,
        "candidate_token_ids_sorted_unique": True,
    }
    if len(evidence) != 53 or any(
            audit.get(field) != value or type(audit.get(field)) is not type(value)
            for field, value in expected.items()):
        raise ValueError("independent record-order preparation audit differs")


def _verify_terminal_receipts(root: Path, policy: dict[str, Any],
                              evidence: dict[str, str]) -> dict[str, str]:
    source = root / "hardest-record-color-src-v1"
    candidate = root / "hardest-record-color-v1"
    bindings = {
        field: digest for field, digest in policy.items() if field.startswith("lower_lr_")
    } | evidence
    previous_finished = 0.0
    digests = {}
    for prefix, phase, status, stages, field in (
        ("prepare-hardest-record-color-v1", "prepare", "complete", ("prepare",),
         "preparation_supervisor_sha256"),
        ("audit-hardest-record-color-v1", "audit", "complete", ("independent_preparation",),
         "independent_preparation_supervisor_sha256"),
        ("hardest-record-color-v1", "gpu", "training_complete_evaluation_pending", ("smoke", "train"),
         "training_supervisor_sha256"),
    ):
        path = root / f"{prefix}-supervisor.json"
        receipt = read(path)
        completed = receipt.get("completed")
        started, finished = receipt.get("started"), receipt.get("finished")
        if (receipt.get("status") != status or receipt.get("phase") != phase
                or receipt.get("candidate") != candidate.name
                or receipt.get("source_version") != source.name
                or receipt.get("source_manifest_sha256") != TRAINING_SOURCE_SHA256
                or receipt.get("production_source_version") != "src-v10"
                or receipt.get("production_manifest_sha256") != PRODUCTION_MANIFEST_SHA256
                or receipt.get("policy_sha256") != sha(source / "policy.json")
                or receipt.get("predecessor_rejection_sha256") != bindings
                or receipt.get("development_or_final_evaluated") is not False
                or type(receipt.get("pid")) is not int or receipt["pid"] <= 0
                or type(receipt.get("lock_inode")) is not int or receipt["lock_inode"] <= 0
                or type(started) not in (int, float) or type(finished) not in (int, float)
                or not math.isfinite(started) or not math.isfinite(finished)
                or not previous_finished <= started < finished
                or not isinstance(completed, list) or len(completed) != len(stages)
                or (root / f"{prefix}-FAILED.json").exists()):
            raise ValueError(f"record-order terminal supervisor differs: {phase}")
        previous_stage_finished = started
        for record, stage in zip(completed, stages, strict=True):
            record_finished = record.get("finished")
            if (record.get("stage") != stage or type(record.get("exit_code")) is not int
                    or record["exit_code"] != 0
                    or type(record_finished) not in (int, float)
                    or not math.isfinite(record_finished)
                    or not previous_stage_finished < record_finished <= finished):
                raise ValueError(f"record-order terminal stage differs: {stage}")
            if stage == "independent_preparation":
                if record.get("audit_sha256") != sha(candidate / "prepare/independent-audit.json"):
                    raise ValueError("independent preparation terminal audit binding differs")
            else:
                exit_path = root / f"hardest-record-color-v1-{stage}-exit.json"
                record_started = record.get("started")
                if (record != read(exit_path)
                        or record.get("done_sha256") != sha(candidate / stage / "DONE.json")
                        or type(record.get("worker_pid")) is not int or record["worker_pid"] <= 0
                        or type(record_started) not in (int, float)
                        or not math.isfinite(record_started)
                        or not previous_stage_finished <= record_started < record_finished):
                    raise ValueError(f"record-order terminal exit binding differs: {stage}")
                digests[f"training_{stage}_exit_sha256" if stage != "train"
                        else "training_exit_sha256"] = sha(exit_path)
            previous_stage_finished = record_finished
        if phase != "audit":
            command = [str(root / "runtime-v2/bin/python"), "-u",
                       str(source / "train_hardest_record_color_v1.py"), "--root", str(root),
                       "--output", str(candidate), "--policy", str(source / "policy.json"),
                       "--stage", stages[-1]]
            if (receipt.get("command") != command or receipt.get("stage") != stages[-1]
                    or receipt.get("worker_pid") != completed[-1]["worker_pid"]):
                raise ValueError("record-order terminal command binding differs")
        digests[field] = sha(path)
        previous_finished = finished
    return digests


def _require_module_origin(module: Any, name: str, expected: Path) -> None:
    origin = getattr(getattr(module, "__spec__", None), "origin", None)
    filename = getattr(module, "__file__", None)
    if (not isinstance(filename, str) or not isinstance(origin, str)
            or Path(filename).resolve() != expected.resolve()
            or Path(origin).resolve() != expected.resolve()):
        raise ValueError("verified training module has an unrelated origin: " + name)


@contextmanager
def _verified_training_siblings(source: Path, hashes: dict[str, str]) -> Iterator[None]:
    """Bind the trainer's two sibling imports to verified files for this CPU check."""
    names = ("neighbor_margin_objective_v1", "hardest_record_color_objective_v1")
    prior = {name: sys.modules[name] for name in names if name in sys.modules}
    for name, module in prior.items():
        _require_module_origin(module, name, source / f"{name}.py")
    loaded = {}
    try:
        for name in names:
            path = source / f"{name}.py"
            if sha(path) != hashes[path.name]:
                raise ValueError("verified training sibling hash differs: " + name)
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise RuntimeError("cannot import verified training sibling: " + name)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            _require_module_origin(module, name, path)
            loaded[name] = module
        yield
        for name, module in loaded.items():
            path = source / f"{name}.py"
            _require_module_origin(module, name, path)
            if sys.modules.get(name) is not module or sha(path) != hashes[path.name]:
                raise ValueError("verified training sibling changed during admission: " + name)
    finally:
        for name in names:
            if name in prior:
                sys.modules[name] = prior[name]
            else:
                sys.modules.pop(name, None)


def verify_hardest_record_color_training(root: Path, config: dict[str, Any],
                              policy_path: Path) -> dict[str, Any]:
    """Admit only the frozen, completed record-order training attempt."""
    source = root / "hardest-record-color-src-v1"
    script = source / "train_hardest_record_color_v1.py"
    _verify_training_hash_pins(root)
    policy = read(policy_path)
    if (config.get("objective_policy") != OBJECTIVE_POLICY
            or policy.get("objective") != OBJECTIVE_POLICY):
        raise ValueError("record-order objective changed")
    if (config.get("augmentation") != AUGMENTATION_POLICY
            or policy.get("augmentation") != AUGMENTATION_POLICY):
        raise ValueError("record-order augmentation changed")
    if (sha(script) != TRAINER_SHA256 or policy.get("candidate_script_sha256") != sha(script)):
        raise ValueError("record-order trainer hash differs")
    manifest = read(source / "deployment-manifest.json")
    if (policy_path.resolve() != (source / "policy.json").resolve()
            or sha(source / "deployment-manifest.json") != TRAINING_SOURCE_SHA256
            or manifest.get("version") != source.name
            or set(manifest.get("files", {})) != TRAINING_SOURCE_FILES
            or any(sha(source / name) != digest for name, digest in manifest["files"].items())
            or sha(source / "hardest_record_color_objective_v1.py") != OBJECTIVE_SHA256
            or policy.get("objective_script_sha256") != OBJECTIVE_SHA256
            or sha(root / "hardest-record-color-v1/config.json") != TRAINING_CONFIG_SHA256):
        raise ValueError("frozen record-order source/config binding differs")
    production_manifest = root / "src-v10/deployment-manifest.json"
    if (sha(production_manifest) != PRODUCTION_MANIFEST_SHA256
            or any(sha(root / "src-v10" / name) != digest
                   for name, digest in read(production_manifest)["files"].items())):
        raise ValueError("immutable production source differs")
    with _verified_training_siblings(source, manifest["files"]):
        spec = importlib.util.spec_from_file_location("verified_hardest_record_color_trainer", script)
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot import hash-bound record-order trainer")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _require_module_origin(module, "verified_hardest_record_color_trainer", script)
        bound, _ = module._load_bound(root, root / "hardest-record-color-v1", policy_path)
    if bound != config:
        raise ValueError("record-order prepared config changed")
    evidence = {field: sha(root / relative) for field, relative in module.EVIDENCE_POLICY_PATHS.items()}
    if any(policy.get(field) != digest for field, digest in evidence.items()):
        raise ValueError("completed predecessor evidence differs")
    _verify_preparation_audit(root, config, policy, evidence)
    terminal = _verify_terminal_receipts(root, policy, evidence)
    records = jsonl(root / "hardest-record-color-v1/train/events.jsonl")
    for row in records:
        module._finite_metrics(row["metrics"])
    module._finite_metrics(read(root / "hardest-record-color-v1/smoke/result.json")["metrics"])
    _verify_augmented_training(root, config)
    return {
        "training_source_manifest_sha256": TRAINING_SOURCE_SHA256,
        "trainer_sha256": TRAINER_SHA256, "hardest_record_color_objective_sha256": OBJECTIVE_SHA256,
        "candidate_policy_sha256": sha(policy_path),
        "production_manifest_sha256": PRODUCTION_MANIFEST_SHA256,
        "independent_preparation_audit_sha256": sha(
            root / "hardest-record-color-v1/prepare/independent-audit.json"),
        "completed_predecessor_evidence_sha256": evidence, **terminal,
        "record_order_augmentations_sha256": config["record_order_augmentations_sha256"],
        "record_order_augmentation_audit_sha256": config["record_order_augmentation_audit_sha256"],
        "augmentation_policy_sha256": hash_json(AUGMENTATION_POLICY),
        "training_contexts_per_update": 4, "training_questions_per_update": 32,
        "training_supervised_tokens_per_update": 64, "equal_context_weight": 0.25,
        "training_target_forwards_per_update": 32, "training_eligible_questions_per_update": 32,
        "hardest_color_negatives_sha256": config["hardest_color_negatives_sha256"],
        "hardest_color_negative_audit_sha256": config["hardest_color_negative_audit_sha256"],
        "record_order_config_comparison": _record_order_config_comparison(root, config, policy_path),
    }


def _verify_augmented_training(root: Path, config: dict[str, Any]) -> None:
    """Bind live update geometry and losses to the independently audited four contexts."""
    candidate = root / "hardest-record-color-v1"
    paths = {"record_order_augmentations_sha256": candidate / "prepare/record-order-augmentations.json",
             "record_order_augmentation_audit_sha256": candidate / "prepare/record-order-augmentation-audit.json",
             "hardest_color_negatives_sha256": candidate / "prepare/hardest-color-negatives.json",
             "hardest_color_negative_audit_sha256": candidate / "prepare/hardest-color-negative-audit.json"}
    done = read(candidate / "train/DONE.json")
    expected = {"contexts_per_update": 4, "questions_per_update": 32,
                "supervised_tokens_per_update": 64}
    if (any(done.get(key) != value or type(done.get(key)) is not type(value)
            for key, value in expected.items())
            or any(record.get(field) != sha(path) for record in (config, done)
                   for field, path in paths.items())):
        raise ValueError("record-order training augmentation binding differs")
    schedule = read(candidate / "prepare/schedule.json")
    augmentations = read(paths["record_order_augmentations_sha256"])
    negatives = read(candidate / "prepare/hardest-color-negatives.json")
    events = jsonl(candidate / "train/events.jsonl")
    smoke = read(candidate / "smoke/result.json")
    if (len(schedule) != 128 or len(augmentations) != 128 or len(events) != 128
            or len(negatives) != 512):
        raise ValueError("record-order training context coverage differs")
    by_update = {}
    for item, augmentation in zip(schedule, augmentations, strict=True):
        step = item["update"]
        eligible = negatives[(step - 1) * 4:step * 4]
        base_hash = hashlib.sha256(item["base_id"].encode()).hexdigest()
        if (augmentation.get("update") != step
                or augmentation.get("base_id_sha256") != base_hash
                or augmentation.get("assigned_length") != item["assigned_length"]
                or augmentation.get("context_order") != AUGMENTATION_POLICY["context_order"]
                or [row.get("context") for row in eligible] != AUGMENTATION_POLICY["context_order"]
                or any(row.get("update") != step or row.get("base_id_sha256") != base_hash
                       or type(row.get("eligible_count")) is not int
                       or row["eligible_count"] != 8
                       or type(row.get("min_negatives")) is not int or not 1 <= row["min_negatives"] <= 7
                       or type(row.get("max_negatives")) is not int or row["max_negatives"] != row["min_negatives"]
                       or type(row.get("total_negatives")) is not int or row["total_negatives"] != 8 * row["min_negatives"]
                       for row in eligible)):
            raise ValueError("record-order training context coverage differs")
        case_id, swapped_id = item["case"]["id"], item["counterfactual"]["id"]
        context_ids = [case_id, swapped_id, case_id + "-record-order",
                       case_id + "-record-order-counterfactual"]
        by_update[step] = (augmentation, context_ids, base_hash, eligible)
    smoke_item = next(item for item in schedule if item["assigned_length"] == 8192)
    for observed, step, is_smoke in [
            *((row, row.get("step"), False) for row in events),
            (smoke, smoke_item["update"], True)]:
        if step not in by_update:
            raise ValueError("record-order training update is outside frozen schedule")
        augmentation, context_ids, base_hash, candidate_records = by_update[step]
        eligible = sum(row["eligible_count"] for row in candidate_records)
        metric = observed.get("metrics", {})
        numbers = ("loss", "ce", "mse", "hinge", "gradient_norm", "mean_margin", "minimum_margin")
        claims = {"contexts": 4, "questions": 32, "supervised_tokens": 64,
                  "equal_context_weight": 0.25, "mse_weight": 0.05,
                  "hardest_color_margin_weight": 0.1, "hardest_color_margin": 1.0,
                  "eligible_questions": eligible, "target_forwards": 32,
                  "total_negatives": sum(row["total_negatives"] for row in candidate_records),
                  "min_negatives": min(row["min_negatives"] for row in candidate_records),
                  "max_negatives": max(row["max_negatives"] for row in candidate_records)}
        if (any(metric.get(key) != value or type(metric.get(key)) is not type(value)
                for key, value in claims.items())
                or any(type(metric.get(key)) not in (int, float)
                       or not math.isfinite(metric[key]) for key in numbers)
                or type(metric.get("active_questions")) is not int
                or not 0 <= metric["active_questions"] <= eligible
                or min(metric["ce"], metric["mse"], metric["hinge"]) < 0
                or metric["gradient_norm"] <= 0
                or metric["minimum_margin"] > metric["mean_margin"]
                or ((metric["active_questions"] == 0) != (metric["hinge"] == 0))
                or not math.isclose(metric["loss"], metric["ce"] + .05 * metric["mse"]
                                    + .1 * metric["hinge"], rel_tol=1e-6, abs_tol=1e-6)):
            raise ValueError("record-order loss/metric proof differs")
        context_hashes = [hashlib.sha256(value.encode()).hexdigest() for value in context_ids]
        if (observed.get("context_id_sha256") != context_hashes
                or observed.get("base_id_sha256") != base_hash
                or observed.get("counterfactual_case_id_sha256") != context_hashes[1]
                or any(key in observed for key in ("case_id", "base_id", "counterfactual_case_id", "context_ids"))
                or observed.get("context_source_tokens") != augmentation["source_tokens"]
                or observed.get("context_target_tokens") != augmentation["target_tokens"]
                or observed.get("assigned_length") != augmentation["assigned_length"]
                or observed.get("case_id_sha256") != context_hashes[0]):
            raise ValueError("record-order observed contexts differ from audited augmentation")
        if is_smoke:
            if (observed.get("counterfactual_case_id_sha256") != context_hashes[1]
                    or observed.get("actual_target_tokens") != augmentation["target_tokens"][0]
                    or observed.get("counterfactual_target_tokens") != augmentation["target_tokens"][1]):
                raise ValueError("record-order smoke context geometry differs")
        elif (observed.get("augmentation_record_sha256") != hash_json(augmentation)
                or observed.get("source_tokens") != augmentation["source_tokens"][0]
                or observed.get("target_tokens") != augmentation["target_tokens"][0]
                or observed.get("counterfactual_source_tokens") != augmentation["source_tokens"][1]
                or observed.get("counterfactual_target_tokens") != augmentation["target_tokens"][1]):
            raise ValueError("record-order update augmentation record differs")




def verify_training(root: Path, *, allow_final_data: bool = False
                    ) -> tuple[dict[str, Any], list[Path], dict[str, Any]]:
    _verify_training_hash_pins(root)
    import torch
    torch.set_num_threads(8)
    paths = _paths(root)
    config, done, proof = read(paths["config"]), read(paths["train_done"]), read(paths["state_proof"])
    prepared = read(paths["prepare_done"])
    models, training_policy = read(paths["models"]), read(paths["training_policy"])
    smoke_done, smoke = read(paths["smoke_done"]), read(paths["smoke_result"])
    audit, adoption = read(paths["audit"]), read(paths["adoption"])
    policy_path_value = config.get("policy_path")
    if not isinstance(policy_path_value, str) or not Path(policy_path_value).is_file():
        raise ValueError("candidate policy path differs")
    policy_path = Path(policy_path_value)
    if (config.get("schema_version") != TRAIN_SCHEMA
            or config.get("candidate") != "hardest-record-color-v1"
            or config.get("parent_campaign") != PARENT
            or config.get("adaptive_candidate") is not True
            or config.get("causal_length_claim") is not False
            or config.get("checkpoint_steps") != list(STEPS)
            or config.get("lr") != 3.75e-6
            or config.get("optimizer_policy") != {
                "name": "AdamW", "lr": 3.75e-6, "eps": 1e-6,
                "weight_decay": 0.001, "foreach": False,
            }
            or config.get("development_or_final_evaluated") is not False
            or config.get("policy_sha256") != sha(policy_path)
            or prepared.get("config_sha256") != sha(paths["config"])
            or prepared.get("schedule_sha256") != sha(paths["schedule"])
            or prepared.get("development_or_final_text_used") is not False
            or prepared.get("captures_persisted") is not False
            or audit.get("protocol_valid") is not True
            or audit.get("scientific_acceptance_passed") is not False
            or audit.get("verdict") != "REJECTED.json"):
        raise ValueError("candidate/parent provenance differs")
    trainer = root / "hardest-record-color-src-v1/train_hardest_record_color_v1.py"
    policy = read(policy_path)
    predecessor_artifacts = {
        "parent_length_adaptation_audit_sha256": sha(paths["predecessor_audit"]),
        "parent_length_adaptation_selection_sha256": sha(
            paths["predecessor_evaluation"] / "development/selection.json"),
        "parent_length_adaptation_rows_sha256": sha(
            paths["predecessor_evaluation"] / "development/paired-rows.jsonl"),
        "parent_length_adaptation_train_done_sha256": sha(
            paths["predecessor_candidate"] / "train/DONE.json"),
        "parent_length_adaptation_prepare_done_sha256": sha(
            paths["predecessor_candidate"] / "prepare/DONE.json"),
        "parent_length_adaptation_schedule_sha256": sha(
            paths["predecessor_candidate"] / "prepare/schedule.json"),
    }
    predecessor_audit = read(paths["predecessor_audit"])
    if (policy.get("schema_version") != POLICY_SCHEMA
            or policy.get("scientific_change")
            != SCIENTIFIC_CHANGE
            or policy.get("updates") != 128 or policy.get("checkpoint_steps") != list(STEPS)
            or policy.get("lengths") != list(LENGTHS) or policy.get("cases_per_length") != 32
            or policy.get("candidate_script_sha256") != sha(trainer)
            or policy.get("optimizer") != config.get("optimizer_policy")
            or policy.get("selected_checkpoint_sha256") != config.get("parent_checkpoint_sha256")
            or policy.get("parent_audit_sha256") != sha(paths["audit"])
            or policy.get("parent_adoption_sha256") != sha(paths["adoption"])
            or policy.get("parent_config_sha256") != sha(paths["parent"] / "config.json")
            or any(policy.get(name) != digest for name, digest in predecessor_artifacts.items())
            or predecessor_audit.get("schema_version")
            != "independent-scale72-length-adaptation-development-validation/v1"
            or predecessor_audit.get("campaign") != "length-adaptation-evaluation-v1"
            or predecessor_audit.get("protocol_valid") is not True
            or predecessor_audit.get("scientific_acceptance_passed") is not False
            or predecessor_audit.get("verdict") != "REJECTED.json"):
        raise ValueError("candidate source/policy binding differs")
    predecessor_schedule = paths["predecessor_candidate"] / "prepare/schedule.json"
    if (config.get("predecessor_schedule_sha256") != sha(predecessor_schedule)
            or prepared.get("predecessor_schedule_sha256") != sha(predecessor_schedule)
            or sha(paths["schedule"]) != sha(predecessor_schedule)
            or read(paths["schedule"]) != read(predecessor_schedule)):
        raise ValueError("lower-LR predecessor schedule differs")
    _record_order_config_comparison(root, config, policy_path)
    inherited = adoption.get("inherited_artifacts", {})
    for name in ("data/dev.json", "data/warmup.json"):
        if inherited.get(name) != sha(paths["parent"] / name):
            raise ValueError(f"frozen parent data binding differs: {name}")
    if not isinstance(inherited.get("data/final.json"), str):
        raise ValueError("frozen parent final-data declaration is missing")
    if allow_final_data and inherited["data/final.json"] != sha(paths["parent"] / "data/final.json"):
        raise ValueError("frozen parent final-data binding differs")
    parent_cases = paths["parent"] / "development/paired-cases.json"
    if audit.get("artifact_sha256", {}).get("paired_cases") != sha(parent_cases):
        raise ValueError("frozen parent paired-cases audit binding differs")
    public, staging = read(paths["public"]), read(paths["staging"])
    if (staging.get("models") != public
            or public.get("source", {}).get("path") != config.get("source")
            or public.get("target", {}).get("path") != config.get("target")):
        raise ValueError("pinned public-model placement inputs differ")
    if (done.get("schema_version") != TRAIN_SCHEMA or done.get("updates") != 128
            or done.get("development_or_final_evaluated") is not False
            or done.get("captures_persisted") is not False
            or done.get("state_proof_sha256") != sha(paths["state_proof"])
            or done.get("smoke_done_sha256") != sha(paths["smoke_done"])
            or done.get("models_sha256") != sha(paths["models"])
            or done.get("training_policy_sha256") != sha(paths["training_policy"])
            or models.get("source_frozen") is not True or models.get("target_frozen") is not True
            or not isinstance(models.get("placement"), dict)
            or training_policy.get("schema_version") != "scale72-mapper-training-policy/v1"
            or training_policy.get("mode") != "residual-only"
            or training_policy.get("stage") != "train"
            or training_policy.get("config_sha256") != sha(paths["config"])
            or smoke_done.get("hard_gate_passed") is not True
            or smoke_done.get("result_sha256") != sha(paths["smoke_result"])
            or smoke.get("hard_gate_passed") is not True
            or smoke.get("state_before", {}).get("all_floating_state_finite") is not True
            or smoke.get("state_after", {}).get("all_floating_state_finite") is not True
            or smoke.get("state_after", {}).get("frozen_state_bit_identical") is not True
            or smoke.get("residual_state_changed") is not True
            or smoke.get("parent_checkpoint_sha256") != config.get("parent_checkpoint_sha256")
            or smoke.get("state_reused_by_train") is not False):
        raise ValueError("training/smoke completion evidence differs")
    recorded = done.get("checkpoint_sha256")
    expected_names = [f"step-{step:05d}.pt" for step in STEPS]
    checkpoints = [paths["candidate"] / "train/checkpoints" / name for name in expected_names]
    if not isinstance(recorded, dict) or list(recorded) != expected_names:
        raise ValueError("candidate checkpoint manifest differs")
    schedule, events, coverage = read(paths["schedule"]), jsonl(paths["events"]), read(paths["coverage"])
    if (done.get("events_sha256") != sha(paths["events"])
            or done.get("coverage_sha256") != sha(paths["coverage"])
            or done.get("fresh_parent_checkpoint_loaded_after_smoke") is not True
            or len(schedule) != 128 or len(events) != 128 or len(coverage) != 128
            or [item.get("update") for item in schedule] != list(range(1, 129))
            or [item.get("step") for item in events] != list(range(1, 129))
            or [item.get("step") for item in coverage] != list(range(1, 129))):
        raise ValueError("candidate schedule/event/coverage binding differs")
    if (len({item.get("base_id") for item in schedule}) != 128
            or {length: sum(item.get("assigned_length") == length for item in schedule)
                for length in LENGTHS} != {length: 32 for length in LENGTHS}):
        raise ValueError("candidate training identity/length coverage differs")
    for scheduled, observed, covered in zip(schedule, events, coverage, strict=True):
        metrics = observed.get("metrics", {})
        peaks = observed.get("cuda_peak_memory", {})
        if (observed.get("base_id_sha256") != hashlib.sha256(scheduled["base_id"].encode()).hexdigest()
                or observed.get("case_id_sha256") != hashlib.sha256(scheduled["case"]["id"].encode()).hexdigest()
                or observed.get("assigned_length") != scheduled.get("assigned_length")
                or covered.get("base_id_sha256") != hashlib.sha256(scheduled["base_id"].encode()).hexdigest()
                or "base_id" in covered
                or covered.get("assigned_length") != scheduled.get("assigned_length")
                or covered.get("contexts") != 4
                or covered.get("questions") != 32 or covered.get("supervised_tokens") != 64
                or metrics.get("contexts") != 4
                or metrics.get("questions") != 32 or metrics.get("supervised_tokens") != 64
                or any(not math.isfinite(float(metrics.get(name, math.nan)))
                       for name in ("loss", "ce", "mse", "gradient_norm"))
                or set(peaks) != {"0", "1", "2", "3"}
                or any(int(item.get("allocated_bytes", 0)) <= 0
                       or int(item.get("reserved_bytes", 0)) <= 0 for item in peaks.values())):
            raise ValueError("candidate training event differs from frozen schedule")
    hardest_color_provenance = verify_hardest_record_color_training(root, config, policy_path)
    for path, step in zip(checkpoints, STEPS, strict=True):
        if not path.is_file() or recorded[path.name] != sha(path):
            raise ValueError(f"candidate checkpoint hash differs: {path.name}")
    reports = proof.get("reports")
    if (proof.get("schema_version") != TRAIN_SCHEMA
            or proof.get("checkpoint_steps") != list(STEPS)
            or proof.get("all_floating_state_finite") is not True
            or proof.get("frozen_state_bit_identical_all_checkpoints") is not True
            or proof.get("cross_run_bit_identity_required") is not False
            or not isinstance(reports, list)
            or [item.get("step") for item in reports] != list(STEPS)
            or any(item.get("all_floating_state_finite") is not True
                   or item.get("frozen_state_bit_identical") is not True for item in reports)):
        raise ValueError("candidate finite/frozen state proof differs")
    frozen_names = proof.get("frozen_fields")
    if frozen_names != ["weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale"]:
        raise ValueError("candidate frozen-state field set differs")
    parent_selection = read(paths["parent_selection"])
    parent_checkpoint = Path(parent_selection.get("checkpoint", ""))
    if (parent_selection.get("step") != 1024
            or parent_selection.get("checkpoint_sha256") != config.get("parent_checkpoint_sha256")
            or not parent_checkpoint.is_file()
            or sha(parent_checkpoint) != config.get("parent_checkpoint_sha256")):
        raise ValueError("parent selected checkpoint binding differs")
    parent_payload = torch.load(parent_checkpoint, map_location="cpu", weights_only=True, mmap=True)
    parent_state = parent_payload.get("state_dict")
    if not isinstance(parent_state, dict):
        raise ValueError("parent selected checkpoint state is missing")
    parent_hashes = {name: tensor_hash(tensor) for name, tensor in parent_state.items()}
    baseline_frozen = None
    for path, step, report in zip(checkpoints, STEPS, reports, strict=True):
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        state = payload.get("state_dict")
        if (payload.get("step") != step or payload.get("source") != config["source"]
                or payload.get("target") != config["target"] or payload.get("rank") != config["rank"]
                or payload.get("config") != config
                or not isinstance(state, dict)
                or any(not bool(torch.isfinite(tensor).all().item())
                       for tensor in state.values() if tensor.is_floating_point())):
            raise ValueError(f"candidate checkpoint state differs: {path.name}")
        frozen_hashes = {name: tensor_hash(state[name]) for name in frozen_names}
        trainable_hashes = {name: tensor_hash(state[name]) for name in ("down", "up")}
        if baseline_frozen is None:
            baseline_frozen = frozen_hashes
        if (frozen_hashes != baseline_frozen
                or report.get("frozen_state_sha256") != frozen_hashes
                or report.get("trainable_state_sha256") != trainable_hashes):
            raise ValueError(f"candidate checkpoint proof hashes differ: {path.name}")
        if step == 0:
            actual_hashes = {name: tensor_hash(tensor) for name, tensor in state.items()}
            if actual_hashes != parent_hashes:
                raise ValueError("candidate step-0 mapper state differs from selected parent")
            if (smoke.get("state_before", {}).get("frozen_state_sha256") != {
                    name: parent_hashes[name] for name in frozen_names}
                    or smoke.get("state_before", {}).get("trainable_state_sha256") != {
                        name: parent_hashes[name] for name in ("down", "up")}):
                raise ValueError("smoke did not start from the selected parent mapper state")
        del payload, state
    del parent_payload, parent_state
    return config, checkpoints, {
        "config_sha256": sha(paths["config"]), "train_done_sha256": sha(paths["train_done"]),
        "state_proof_sha256": sha(paths["state_proof"]),
        "smoke_done_sha256": sha(paths["smoke_done"]),
        "parent_audit_sha256": sha(paths["audit"]), "parent_adoption_sha256": sha(paths["adoption"]),
        "public_model_manifest_sha256": sha(paths["public"]),
        "staging_done_sha256": sha(paths["staging"]),
        "predecessor_rejection_sha256": sha(paths["predecessor_audit"]),
        "predecessor_schedule_sha256": sha(paths["predecessor_candidate"] / "prepare/schedule.json"),
        "cpu_tensor_proof_threads": torch.get_num_threads(),
        **hardest_color_provenance,
    }


def select_candidate(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [record for record in records if record.get("validation_errors") == []]
    if not valid:
        raise RuntimeError("no valid length-adaptation checkpoint")
    return max(valid, key=lambda record: (
        float(record["accuracy"]), -float(record["mean_gold_first_token_nll"]),
        -int(record["step"]),
    ))


def _args(config: dict[str, Any], parent: Path) -> argparse.Namespace:
    return argparse.Namespace(
        source=Path(config["source"]), target=Path(config["target"]),
        rank=int(config["rank"]), output=parent,
    )


def _load_checkpoint(torch: Any, path: Path, step: int, config: dict[str, Any]) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (state.get("step") != step or state.get("source") != config["source"]
            or state.get("target") != config["target"] or state.get("rank") != config["rank"]
            or not isinstance(state.get("state_dict"), dict)):
        raise ValueError(f"candidate checkpoint payload differs: {path.name}")
    return state


def _paired_cases(scale72: Any, parent: Path, runtime: Any) -> list[dict[str, Any]]:
    bases = scale72.build_length_diagnostics(
        scale72._load_cases(parent / "data/dev.json"), runtime.target_tokenizer,
        lengths=LENGTHS, count_per_length=scale72.DEVELOPMENT_BASES_PER_LENGTH,
    )
    return scale72.expand_questions(bases)


def _require_acceptance_gates(gates: dict[str, bool]) -> None:
    if (not isinstance(gates, dict) or len(gates) != ACCEPTANCE_GATE_COUNT
            or any(type(passed) is not bool for passed in gates.values())):
        raise ValueError("development requires all 79 boolean acceptance gates")


def development(root: Path, output: Path) -> int:
    if output.exists():
        raise FileExistsError("length-adaptation evaluation output already exists")
    config, checkpoints, provenance = verify_training(root)
    output.mkdir()
    stage = output / "development"
    stage.mkdir()
    scale72, scale, sparse_module = production(root)
    import torch
    numerical = _configure(torch, int(config["seed"]))
    args = _args(config, root / PARENT)
    runtime = scale72._load_runtime(args)
    placement = scale72._runtime_placement(runtime)
    if any(str(device).casefold() in {"cpu", "disk"}
           for device in placement.get("hf_device_map", {}).values()):
        raise ValueError("receiver placement contains CPU/disk offload")
    dev_questions = scale72.expand_questions(scale72._load_cases(args.output / "data/dev.json"))
    if len(dev_questions) != 512:
        raise ValueError("frozen short-context selection must contain 512 questions")
    records = []
    for path, step in zip(checkpoints, STEPS, strict=True):
        state = _load_checkpoint(torch, path, step, config)
        runtime.mapper.load_state_dict(state["state_dict"], strict=True)
        rows_path = stage / f"selection-step-{step:05d}.jsonl"
        summary = scale.evaluate(runtime, dev_questions, rows_path, arms=("mapped",), instrument=False)
        record = {
            "checkpoint": str(path), "checkpoint_sha256": sha(path), "step": step,
            "accuracy": scale.metric(summary, "accuracy"),
            "mean_gold_first_token_nll": scale.metric(summary, "mean_gold_first_token_nll"),
            "validation_errors": summary.get("validation_errors", []),
        }
        records.append(record)
        summary_path = stage / f"selection-step-{step:05d}.summary.json"
        if not summary_path.is_file() or read(summary_path) != summary:
            raise ValueError("production selection summary artifact differs")
        event(output, "selection", step=step, completed=len(records), total=len(STEPS))
        del state
    selected_record = select_candidate(records)
    selected_path = Path(selected_record["checkpoint"])
    selected = _load_checkpoint(torch, selected_path, int(selected_record["step"]), config)
    runtime.mapper.load_state_dict(selected["state_dict"], strict=True)
    selection = {
        "rule": "highest development exact-answer accuracy, then lower first-token NLL, then earliest step",
        **selected_record, "candidates": records,
    }
    write_exclusive(stage / "selection.json", selection)
    scale72._run_unrecorded_8k_warmup(runtime, args, stage / "warmup-8k.json")
    paired_cases = _paired_cases(scale72, args.output, runtime)
    scale72._write_json(stage / "paired-cases.json", paired_cases)
    parent_cases = args.output / "development/paired-cases.json"
    if ((stage / "paired-cases.json").read_bytes() != parent_cases.read_bytes()
            or sha(stage / "paired-cases.json") != sha(parent_cases)):
        raise ValueError("serialized paired development cases differ from frozen parent")
    dense, sparse, dense_runtime, sparse_runtime = scale72._optimized_pair(runtime, args)
    try:
        summary = sparse_module.run_paired_rows(
            dense, sparse, paired_cases, stage / "paired-rows.jsonl", stage="development",
            checkpoint_sha256=selection["checkpoint_sha256"], repeats=3,
            include_controls=True, allow_unchanged_counterfactual=True,
            progress=lambda completed, total: event(
                output, "development_paired", completed=completed, total=total),
        )
    finally:
        dense_runtime.close()
        sparse_runtime.close()
    write_exclusive(stage / "paired-summary.json", summary)
    rows = jsonl(stage / "paired-rows.jsonl")
    if len(rows) != 3840:
        raise ValueError("development paired-row count differs")
    gates = scale72._development_acceptance(summary, rows)
    _require_acceptance_gates(gates)
    accepted = bool(gates) and all(gates.values())
    verdict = {
        "schema_version": SCHEMA, "accepted": accepted, "selection": selection,
        "paired_gates": summary["gates"], "acceptance_gates": gates,
        "failed_gates": sorted(name for name, passed in gates.items() if not passed),
        "final_has_not_run": True, "checkpoint_quality_and_timing_identical": True,
        "adaptive_candidate": True, "causal_length_claim": False,
    }
    verdict_name = "ACCEPTED.json" if accepted else "REJECTED.json"
    write_exclusive(stage / verdict_name, verdict)
    write_exclusive(output / "provenance.json", {
        "schema_version": SCHEMA, **provenance, "numerical_policy": numerical,
        "placement": placement, "parent_paired_cases_sha256": sha(parent_cases),
        "selected_checkpoint_sha256": selection["checkpoint_sha256"],
        "development_or_final_data_used_for_training": False,
        "measurement_policy": {
            "fresh_source_prefill": True, "cold_metadata": True,
            "native_receiver_h100s": 3, "transfer_total_h100s": 4,
            "latency_endpoint": "first-logit",
        },
    })
    exit_code = 0 if accepted else 2
    write_exclusive(stage / "DONE.json", {
        "schema_version": SCHEMA, "exit_code": exit_code, "accepted": accepted,
        "selection_sha256": sha(stage / "selection.json"),
        "paired_cases_sha256": sha(stage / "paired-cases.json"),
        "paired_rows_sha256": sha(stage / "paired-rows.jsonl"),
        "paired_summary_sha256": sha(stage / "paired-summary.json"),
        "verdict": verdict_name, "verdict_sha256": sha(stage / verdict_name),
        "raw_rows": len(rows), "acceptance_gates_nonempty": bool(gates),
    })
    del runtime, selected
    gc.collect()
    torch.cuda.empty_cache()
    return exit_code


def require_independent_audit(root: Path, output: Path, accepted: dict[str, Any],
                              recomputed: dict[str, bool]) -> dict[str, Any]:
    _require_acceptance_gates(recomputed)
    stage = output / "development"
    independent_path = output / "independent-development-validation.json"
    independent = read(independent_path)
    _require_acceptance_gates(independent.get("acceptance_gates"))
    expected = {
        "selection_sha256": sha(stage / "selection.json"),
        "paired_cases_sha256": sha(stage / "paired-cases.json"),
        "paired_rows_sha256": sha(stage / "paired-rows.jsonl"),
        "paired_summary_sha256": sha(stage / "paired-summary.json"),
        "selected_checkpoint_sha256": accepted["selection"]["checkpoint_sha256"],
        "verdict_sha256": sha(stage / "ACCEPTED.json"),
        "provenance_sha256": sha(output / "provenance.json"),
        "candidate_train_done_sha256": sha(root / "hardest-record-color-v1/train/DONE.json"),
    }
    if (independent.get("schema_version")
            != "independent-scale72-length-adaptation-development-validation/v1"
            or independent.get("campaign") != "hardest-record-color-evaluation-v1"
            or independent.get("protocol_valid") is not True
            or independent.get("scientific_acceptance_passed") is not True
            or independent.get("acceptance_gates") != recomputed
            or any(independent.get(name) != expected_value
                   for name, expected_value in expected.items())):
        raise ValueError("fresh final independent development audit differs")
    return independent


def verify_final_admission(root: Path, output: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    stage = output / "development"
    done, accepted = read(stage / "DONE.json"), read(stage / "ACCEPTED.json")
    selection_path = stage / "selection.json"
    summary_path = stage / "paired-summary.json"
    rows_path = stage / "paired-rows.jsonl"
    if ((stage / "REJECTED.json").exists()
            or done.get("exit_code") != 0 or done.get("accepted") is not True
            or done.get("acceptance_gates_nonempty") is not True
            or done.get("raw_rows") != 3840
            or done.get("verdict") != "ACCEPTED.json"
            or done.get("verdict_sha256") != sha(stage / "ACCEPTED.json")
            or done.get("selection_sha256") != sha(selection_path)
            or done.get("paired_cases_sha256") != sha(stage / "paired-cases.json")
            or done.get("paired_summary_sha256") != sha(summary_path)
            or done.get("paired_rows_sha256") != sha(rows_path)
            or accepted.get("accepted") is not True
            or not accepted.get("acceptance_gates")
            or not all(accepted["acceptance_gates"].values())
            or accepted.get("selection") != read(selection_path)):
        raise ValueError("fresh final requires an intact accepted development stage")
    _require_acceptance_gates(accepted["acceptance_gates"])
    parent_cases = root / PARENT / "development/paired-cases.json"
    if ((stage / "paired-cases.json").read_bytes() != parent_cases.read_bytes()
            or sha(stage / "paired-cases.json") != sha(parent_cases)):
        raise ValueError("fresh final paired cases differ from frozen parent")
    rows, summary = jsonl(rows_path), read(summary_path)
    scale72, _, _ = production(root)
    recomputed = scale72._development_acceptance(summary, rows)
    _require_acceptance_gates(recomputed)
    if (len(rows) != 3840 or not recomputed or not all(recomputed.values())
            or recomputed != accepted["acceptance_gates"]
            or accepted.get("paired_gates") != summary.get("gates")):
        raise ValueError("fresh final development gates do not independently recompute")
    require_independent_audit(root, output, accepted, recomputed)
    selection = accepted["selection"]
    checkpoint = Path(selection["checkpoint"])
    if not checkpoint.is_file() or sha(checkpoint) != selection.get("checkpoint_sha256"):
        raise ValueError("selected checkpoint changed after development")
    _, checkpoints, _ = verify_training(root)
    if checkpoint not in checkpoints:
        raise ValueError("selected checkpoint is outside the verified candidate manifest")
    return accepted, selection


def final(root: Path, output: Path) -> int:
    final_dir = output / "final"
    if final_dir.exists():
        raise FileExistsError("fresh-final output already exists")
    accepted, selection = verify_final_admission(root, output)
    config, _, _ = verify_training(root, allow_final_data=True)
    scale72, _, sparse_module = production(root)
    import torch
    numerical = _configure(torch, int(config["seed"]))
    state = _load_checkpoint(torch, Path(selection["checkpoint"]), int(selection["step"]), config)
    args = _args(config, root / PARENT)
    runtime = scale72._load_runtime(args, state)
    final_dir.mkdir()
    cases = scale72._load_cases(args.output / "data/final.json")
    scale72._run_unrecorded_8k_warmup(runtime, args, final_dir / "warmup-8k.json")
    dense, sparse, dense_runtime, sparse_runtime = scale72._optimized_pair(runtime, args)
    try:
        summary = sparse_module.run_paired_rows(
            dense, sparse, cases, final_dir / "rows.jsonl", stage="fresh_final",
            checkpoint_sha256=selection["checkpoint_sha256"], repeats=3,
            include_controls=True,
            progress=lambda completed, total: event(
                output, "fresh_final", completed=completed, total=total),
        )
    finally:
        dense_runtime.close()
        sparse_runtime.close()
    write_exclusive(final_dir / "summary.json", summary)
    rows = jsonl(final_dir / "rows.jsonl")
    gates = scale72._development_acceptance(summary, rows)
    done = {
        "schema_version": SCHEMA, "evaluation_completed": True,
        "quality_passed": bool(gates) and all(gates.values()),
        "selection": selection, "checkpoint_sha256": selection["checkpoint_sha256"],
        "runtime_gates": summary["gates"], "quality_gates": gates,
        "failed_quality_gates": sorted(name for name, passed in gates.items() if not passed),
        "artifact_sha256": {
            "rows": sha(final_dir / "rows.jsonl"), "summary": sha(final_dir / "summary.json"),
            "cases": sha(args.output / "data/final.json"),
        },
        "numerical_policy": numerical, "development_acceptance_sha256": sha(
            output / "development/ACCEPTED.json"),
        "quality_scope": (
            "synthetic eight-record recall with 1K-8K represented in adaptation; "
            "no general-language capability claim"
        ),
    }
    write_exclusive(final_dir / "DONE.json", done)
    del runtime, state, accepted
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--root", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--stage", choices=("development", "final"), required=True)
    return value


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    root, output = args.root.resolve(), args.output.resolve()
    if output != root / "hardest-record-color-evaluation-v1":
        raise ValueError("unexpected length-adaptation evaluation output")
    return development(root, output) if args.stage == "development" else final(root, output)


if __name__ == "__main__":
    raise SystemExit(main())
