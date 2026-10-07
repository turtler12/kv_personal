"""Draft expanded-facts admission with unchanged frozen V10 scientific evaluation."""
from __future__ import annotations

import argparse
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
from typing import Any, Sequence

sys.dont_write_bytecode = True
SCHEMA = "scale72-length-adaptation-evaluation/v1"
TRAIN_SCHEMA = "scale72-expanded-facts/v1"
POLICY_SCHEMA = "scale72-expanded-facts-policy/v1"
CANDIDATE = "expanded-facts-v1"
SOURCE = "expanded-facts-src-v1"
EVALUATION = "expanded-facts-evaluation-v1"
STEPS = (0, 128, 256, 384, 512)
LENGTHS = (1024, 2048, 4096, 8192)
ACCEPTANCE_GATE_COUNT = 79
PARENT = "campaign-v13"
PRODUCTION_PACKAGE = Path("research/router/research/real_kv_transfer")
TRAINING_SOURCE_SHA256 = "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d"
TRAINING_POLICY_SHA256 = "88a831a77866a538a1b5e6a242cf7ad0016e8c0984e44669773478a23a99ff03"
TRAINER_SHA256 = "68e960ad8b5b2772d8b161fc5d2373c7846142f22bf4f352ea1145a3fd70de35"
PREPARER_SHA256 = "526936d386d01ef6175d7aa78d07c9fb34d55e08208dc56070e7703f8ad32c7d"
PREPARATION_AUDITOR_SHA256 = "f17508eeb65d3d6c99a9c55afcae1e5c8a0e16758dc08ff8bd227d8fdea79b2c"
OBJECTIVE_SHA256 = "7cf537fddec68c75c2d48d9552636bbf7f5e886864a634de60abf9a4ec1f0def"
PRODUCTION_MANIFEST_SHA256 = "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"
PARENT_CHECKPOINT_SHA256 = "3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5"
TRAINING_CONFIG_SHA256: str | None = '8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd'
TRAINING_DONE_SHA256: str | None = '67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524'
TRAINING_CHECKPOINT_SHA256: dict[str, str | None] = {
    "step-00000.pt": "98c81b9346a094b091bb262bd2dbfbd2eb8d124d13dfe983893945f1a1b4e21c",
    "step-00128.pt": "9027ed70c790ab3ac624c08c50b1fe8e39f3ab7c1af7e66c8cf6d2aaa77f52fe",
    "step-00256.pt": "315091c912b3af01d31628e1baa330a04890409d7b91c47758c3f2c3c53f3fd3",
    "step-00384.pt": "d6f03bba085f611f434e4fabfee25946bb2c44c0934d564bfca98c3b195922f8",
    "step-00512.pt": "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
}
TRAINING_PROOF_SHA256: dict[str, str | None] = {
    "training-identity-registry-v1/DONE.json": "8be4c834cb8673314864dc25d866c0c4dfb070545639c28b2825ce2d158318bf",
    "expanded-facts-v1/prepare/DONE.json": "74b0b54341003c9663d697bbd6b5e2526aa9edf6b7baef784f49873557c89581",
    "expanded-facts-v1/prepare/independent-audit.json": "732dc13731405c1d97351c24e56ca963d6c430505f8f3c70be9ea4b526d26195",
    "expanded-facts-v1/smoke/DONE.json": "224674027ccabeb652101604354b8e64623667eb8d234dcbd0583b3f53638722",
    "expanded-facts-v1-supervisor.json": "71c3edabebf98ef0cdebcf97f7fec282112796717ff9be578063df1836fa5845",
    "expanded-facts-v1-registry-exit.json": "ecfb6d2f37ab91269f2f3a20cd445b4f2abefc8b2ba635b40072e6a4b3c129d0",
    "expanded-facts-v1-prepare-exit.json": "b0def0fde10ef3665572d107c4bdd6982cf0def66755f6f8d34a9b8173dd34c7",
    "expanded-facts-v1-audit-exit.json": "07df5f42d0bd12bc01aec9106caf6f2359a1a6fed8b23e706a5dc33e81f48589",
    "expanded-facts-v1-smoke-exit.json": "80b4bfa2095234f930cba4f6696f789d67d3b5c5d7a546cecd072bb87c435893",
    "expanded-facts-v1-train-exit.json": "edfce4c8cb4482c4dbe7c5f94934ed3416bdf6269d856a1db358cc51cf83cd22"
}
TRAINING_SOURCE_FILES = {
    "prepare_expanded_facts_v1.py", "build_expanded_facts_policy_v1.py",
    "build_training_identity_registry_v1.py", "audit_expanded_facts_preparation_v1.py",
    "train_expanded_facts_v1.py", "supervise_expanded_facts_v1.py", "policy.json",
    "dev-next-iteration-analysis-v15.md", "independent-early-layer-validation.json",
}
CONTEXT_ORDER = ["original", "counterfactual", "permuted", "permuted_counterfactual"]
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
    candidate = root / CANDIDATE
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




# Expanded training admission is defined below.

def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def exact(actual: Any, expected: Any, message: str) -> None:
    require(json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False), message)


def unresolved_pins() -> list[str]:
    values = {"training_config": TRAINING_CONFIG_SHA256, "training_done": TRAINING_DONE_SHA256,
              **{f"checkpoint:{key}": value for key, value in TRAINING_CHECKPOINT_SHA256.items()},
              **TRAINING_PROOF_SHA256}
    missing = [name for name, value in values.items()
               if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None]
    if set(TRAINING_CHECKPOINT_SHA256) != {f"step-{step:05d}.pt" for step in STEPS}:
        missing.append("checkpoint_inventory")
    expected = {"training-identity-registry-v1/DONE.json", "expanded-facts-v1/prepare/DONE.json",
                "expanded-facts-v1/prepare/independent-audit.json", "expanded-facts-v1/smoke/DONE.json",
                "expanded-facts-v1-supervisor.json", *{f"expanded-facts-v1-{stage}-exit.json"
                    for stage in ("registry", "prepare", "audit", "smoke", "train")}}
    if set(TRAINING_PROOF_SHA256) != expected:
        missing.append("terminal_proof_inventory")
    return sorted(missing)


def _verify_training_hash_pins(root: Path) -> None:
    missing = unresolved_pins()
    require(not missing, "expanded-facts completed training pins are unresolved: " + ", ".join(missing))
    paths = {f"{CANDIDATE}/config.json": TRAINING_CONFIG_SHA256,
             f"{CANDIDATE}/train/DONE.json": TRAINING_DONE_SHA256, **TRAINING_PROOF_SHA256,
             **{f"{CANDIDATE}/train/checkpoints/{name}": value for name, value in TRAINING_CHECKPOINT_SHA256.items()}}
    for relative, digest in paths.items():
        path = root / relative
        require(path.resolve() == path and sha(path) == digest, "completed training pin differs: " + relative)
    exact(read(root / CANDIDATE / "train/DONE.json").get("checkpoint_sha256"),
          TRAINING_CHECKPOINT_SHA256, "completed checkpoint map differs")


def _require_module_origin(module: Any, path: Path) -> None:
    require(Path(getattr(module, "__file__", "")).resolve() == path
            and Path(getattr(getattr(module, "__spec__", None), "origin", "") or "").resolve() == path,
            "bound helper import origin differs")


def _load_preparer(root: Path) -> Any:
    directory = root / SOURCE
    manifest_path = directory / "deployment-manifest.json"
    require(sha(manifest_path) == TRAINING_SOURCE_SHA256, "training source manifest pin differs")
    manifest = read(manifest_path)
    require(manifest.get("version") == SOURCE and set(manifest.get("files", {})) == TRAINING_SOURCE_FILES
            and set(path.name for path in directory.iterdir()) == TRAINING_SOURCE_FILES | {"deployment-manifest.json"},
            "training source inventory differs")
    for name, digest in manifest["files"].items():
        path = directory / name
        require(path.resolve() == path and sha(path) == digest, "training source file differs")
    require(manifest["files"].get("prepare_expanded_facts_v1.py") == PREPARER_SHA256
            and manifest["files"].get("train_expanded_facts_v1.py") == TRAINER_SHA256
            and manifest["files"].get("audit_expanded_facts_preparation_v1.py") == PREPARATION_AUDITOR_SHA256
            and manifest["files"].get("policy.json") == TRAINING_POLICY_SHA256,
            "training component pins differ")
    path = directory / "prepare_expanded_facts_v1.py"
    name = "_verified_expanded_facts_preparer"
    cached = sys.modules.get(name)
    if cached is not None:
        _require_module_origin(cached, path)
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "preparer loader unavailable")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _require_module_origin(module, path)
    require(sha(path) == PREPARER_SHA256, "preparer changed during import")
    return module


def _verify_terminal_receipts(root: Path) -> dict[str, Any]:
    path = root / f"{CANDIDATE}-supervisor.json"
    receipt = read(path)
    expected = {"candidate": CANDIDATE, "source_version": SOURCE,
                "status": "training_complete_evaluation_pending", "stage": "complete",
                "source_manifest_sha256": TRAINING_SOURCE_SHA256, "policy_sha256": TRAINING_POLICY_SHA256,
                "development_or_final_evaluated": False}
    exact({key: receipt.get(key) for key in expected}, expected, "training supervisor is not complete")
    require(type(receipt.get("pid")) is int and receipt["pid"] > 0
            and type(receipt.get("lock_inode")) is int and receipt["lock_inode"] > 0
            and all(type(receipt.get(key)) in (int, float) and math.isfinite(receipt[key])
                    for key in ("started", "finished"))
            and receipt["finished"] >= receipt["started"], "supervisor terminal geometry differs")
    stages = ("registry", "prepare", "audit", "smoke", "train")
    completed = receipt.get("completed")
    require(isinstance(completed, list) and [row.get("stage") for row in completed] == list(stages)
            and receipt.get("has_failure", False) is False, "five-stage completion product differs")
    terminals = {"registry": root / "training-identity-registry-v1/DONE.json",
                 "prepare": root / CANDIDATE / "prepare/DONE.json",
                 "audit": root / CANDIDATE / "prepare/independent-audit.json",
                 "smoke": root / CANDIDATE / "smoke/DONE.json", "train": root / CANDIDATE / "train/DONE.json"}
    failures = [root / f"{CANDIDATE}-FAILED.json", root / "training-identity-registry-v1/FAILED.json",
                root / CANDIDATE / "prepare/FAILED.json", root / CANDIDATE / "prepare/audit-FAILED.json",
                root / CANDIDATE / "smoke/FAILED.json", root / CANDIDATE / "train/FAILED.json"]
    failures.extend(root / f"{CANDIDATE}-{stage}-FAILED.json" for stage in stages)
    require(not any(failure.exists() for failure in failures), "conflicting training failure artifact")
    hashes = {}
    previous_finished = receipt["started"]
    for stage, row in zip(stages, completed, strict=True):
        exit_path = root / f"{CANDIDATE}-{stage}-exit.json"
        exit_row = read(exit_path)
        exact(row, exit_row, "supervisor/exit receipt differs")
        require(type(row.get("exit_code")) is int and row["exit_code"] == 0
                and row.get("terminal_sha256") == sha(terminals[stage])
                and type(row.get("worker_pid")) is int and row["worker_pid"] > 0
                and all(type(row.get(key)) in (int, float) and math.isfinite(row[key]) for key in ("started", "finished"))
                and previous_finished <= row["started"] <= row["finished"] <= receipt["finished"],
                "stage terminal linkage differs")
        previous_finished = row["finished"]
        if stage in ("registry", "prepare", "audit"):
            exact(row.get("admission"), {"cpu_only": True}, "CPU phase admission differs")
        else:
            require(isinstance(row.get("admission"), dict)
                    and set(row["admission"]) == {"time", "gpus", "compute_processes"}, "GPU admission record differs")
            admission = row["admission"]
            require(type(admission["time"]) in (int, float) and math.isfinite(admission["time"])
                    and receipt["started"] <= admission["time"] <= row["started"]
                    and isinstance(admission["gpus"], list)
                    and all(isinstance(gpu, list) and len(gpu) == 3
                            and all(isinstance(field, str) for field in gpu) for gpu in admission["gpus"]),
                    "GPU admission timing/shape differs")
            devices = {int(gpu[0]): gpu for gpu in admission["gpus"]}
            require(len(devices) == len(admission["gpus"]) and set(range(4)) <= devices.keys(),
                    "GPU admission indices differ")
            selected = {devices[index][1] for index in range(4)}
            require(len(selected) == 4 and all(int(devices[index][2]) >= 74000 for index in range(4))
                    and isinstance(admission["compute_processes"], str)
                    and not any(len(fields := line.split(", ")) >= 2 and fields[1] in selected
                                for line in admission["compute_processes"].strip().splitlines()),
                    "selected GPUs were not exclusively idle with required memory")
        hashes[f"training_{stage}_exit_sha256"] = sha(exit_path)
    prepared = {"prepare_done_sha256": sha(terminals["prepare"]),
                "independent_audit_sha256": sha(terminals["audit"]),
                "config_sha256": sha(root / CANDIDATE / "config.json")}
    exact(receipt.get("preparation"), prepared, "supervisor preparation binding differs")
    return {"training_supervisor_sha256": sha(path), **hashes}


def _verify_augmented_training(root: Path, config: dict[str, Any], legacy: Any) -> dict[str, Any]:
    candidate = root / CANDIDATE
    schedule = read(candidate / "prepare/schedule.json")
    augmentations = read(candidate / "prepare/record-order-augmentations.json")
    negatives = read(candidate / "prepare/hardest-color-negatives.json")
    events, coverage = jsonl(candidate / "train/events.jsonl"), read(candidate / "train/coverage.json")
    require(len(schedule) == len(augmentations) == len(events) == len(coverage) == 512
            and len(negatives) == 2048, "complete training context coverage differs")
    for values, key in ((schedule, "update"), (augmentations, "update"), (events, "step"), (coverage, "step")):
        exact([row.get(key) for row in values], list(range(1, 513)), "training update order differs")
    require(len({row["base_id"] for row in schedule}) == 512, "training base count differs")
    exact({str(length): sum(row["assigned_length"] == length for row in schedule) for length in LENGTHS},
          {str(length): 128 for length in LENGTHS}, "training length assignment differs")
    for field, name in (("schedule_sha256", "schedule.json"),
                        ("record_order_augmentations_sha256", "record-order-augmentations.json"),
                        ("record_order_augmentation_audit_sha256", "record-order-augmentation-audit.json"),
                        ("hardest_color_negatives_sha256", "hardest-color-negatives.json"),
                        ("hardest_color_negative_audit_sha256", "hardest-color-negative-audit.json")):
        require(config.get(field) == sha(candidate / "prepare" / name), "private preparation hash differs")
    smoke = read(candidate / "smoke/result.json")
    winner = max((row for row in schedule if row["assigned_length"] == 8192),
                 key=lambda row: max(augmentations[row["update"] - 1]["target_tokens"]))
    require(type(smoke.get("selected_update")) is int and smoke["selected_update"] == winner["update"]
            and smoke.get("selection_rule") == "largest_8k_max_target_tokens_then_earliest_update",
            "largest-context smoke selection differs")
    for observed, item, is_smoke in [*((row, item, False) for row, item in zip(events, schedule, strict=True)),
                                     (smoke, winner, True)]:
        step = item["update"]
        augmentation = augmentations[step - 1]
        eligible = negatives[(step - 1) * 4:step * 4]
        base_hash = hashlib.sha256(item["base_id"].encode()).hexdigest()
        exact([row.get("context") for row in eligible], CONTEXT_ORDER, "negative context order differs")
        require(augmentation.get("base_id_sha256") == base_hash
                and augmentation.get("assigned_length") == item["assigned_length"]
                and augmentation.get("context_order") == CONTEXT_ORDER
                and all(type(row.get("update")) is int and row["update"] == step
                        and row.get("base_id_sha256") == base_hash for row in eligible), "context identity differs")
        for row in eligible:
            require(type(row.get("eligible_count")) is int and row["eligible_count"] == 8
                    and type(row.get("min_negatives")) is int and 1 <= row["min_negatives"] <= 7
                    and type(row.get("max_negatives")) is int and row["max_negatives"] == row["min_negatives"]
                    and type(row.get("total_negatives")) is int and row["total_negatives"] == 8 * row["min_negatives"],
                    "candidate count differs")
        legacy._finite_metrics(observed.get("metrics", {}))
        for key, expected in {"eligible_questions": 32, "total_negatives": sum(row["total_negatives"] for row in eligible),
                              "min_negatives": min(row["min_negatives"] for row in eligible),
                              "max_negatives": max(row["max_negatives"] for row in eligible)}.items():
            exact(observed["metrics"].get(key), expected, "observed negative metrics differ")
        ids = [item["case"]["id"], item["counterfactual"]["id"], item["case"]["id"] + "-record-order",
               item["case"]["id"] + "-record-order-counterfactual"]
        hashed = [hashlib.sha256(value.encode()).hexdigest() for value in ids]
        expected = {"base_id_sha256": base_hash, "case_id_sha256": hashed[0], "counterfactual_case_id_sha256": hashed[1],
                    "context_id_sha256": hashed, "assigned_length": item["assigned_length"],
                    "context_source_tokens": augmentation["source_tokens"], "context_target_tokens": augmentation["target_tokens"],
                    "source_tokens": augmentation["source_tokens"][0], "target_tokens": augmentation["target_tokens"][0],
                    "counterfactual_source_tokens": augmentation["source_tokens"][1],
                    "counterfactual_target_tokens": augmentation["target_tokens"][1],
                    "augmentation_record_sha256": hash_json(augmentation)}
        exact({key: observed.get(key) for key in expected}, expected, "live training context metadata differs")
        require(not any(key in observed for key in ("base_id", "case_id", "counterfactual_case_id", "context_ids")),
                "raw training identifier exposed")
        peaks = observed.get("cuda_peak_memory", {})
        require(set(peaks) == {"0", "1", "2", "3"}
                and all(type(value.get(key)) is int and value[key] > 0
                        for value in peaks.values() for key in ("allocated_bytes", "reserved_bytes")), "training placement peaks differ")
        if not is_smoke:
            exact(coverage[step - 1], {"step": step, "base_id_sha256": base_hash,
                "assigned_length": item["assigned_length"], "contexts": 4, "questions": 32, "supervised_tokens": 64},
                "training coverage row differs")
    negative_summary = read(candidate / "prepare/hardest-color-negative-audit.json")
    require(sum(row["metrics"]["eligible_questions"] for row in events) == negative_summary.get("eligible_questions") == 16384
            and sum(row["metrics"]["total_negatives"] for row in events) == negative_summary.get("total_negatives"),
            "full training negative coverage differs")
    return {"smoke_selected_update": winner["update"], "smoke_selection_rule": smoke["selection_rule"],
            "training_updates": 512, "training_unique_bases": 512, "training_factual_identities": 1024,
            "training_total_contexts": 2048, "training_total_questions": 16384,
            "training_total_supervised_tokens": 32768, "training_contexts_per_update": 4,
            "training_questions_per_update": 32, "training_supervised_tokens_per_update": 64,
            "training_target_forwards_per_update": 32, "training_eligible_questions_per_update": 32,
            "equal_context_weight": 0.25}


def verify_expanded_facts_training(root: Path, config: dict[str, Any], policy_path: Path) -> dict[str, Any]:
    _verify_training_hash_pins(root)
    preparer = _load_preparer(root)
    bound, preparation_audit = preparer.load_prepared(root, root / CANDIDATE, policy_path)
    exact(bound, config, "expanded prepared config differs")
    legacy = preparer.load_legacy(root)
    preparer.production(root, legacy)
    objective = legacy.objective_module()
    require(sha(Path(objective.__file__)) == OBJECTIVE_SHA256, "immutable objective source differs")
    exact(config.get("objective_policy"), OBJECTIVE_POLICY, "training objective changed")
    exact(config.get("augmentation"), AUGMENTATION_POLICY, "training augmentation changed")
    terminal = _verify_terminal_receipts(root)
    geometry = _verify_augmented_training(root, config, legacy)
    policy = read(policy_path)
    return {"training_source_manifest_sha256": TRAINING_SOURCE_SHA256,
            "trainer_sha256": TRAINER_SHA256, "preparer_sha256": PREPARER_SHA256,
            "preparation_auditor_sha256": PREPARATION_AUDITOR_SHA256,
            "hardest_record_color_objective_sha256": OBJECTIVE_SHA256,
            "immutable_hardest_source_manifest_sha256": policy["input_sha256"]["hardest-record-color-src-v1/deployment-manifest.json"],
            "candidate_policy_sha256": TRAINING_POLICY_SHA256, "production_manifest_sha256": PRODUCTION_MANIFEST_SHA256,
            "independent_preparation_audit_sha256": sha(root / CANDIDATE / "prepare/independent-audit.json"),
            "expanded_training_input_sha256": policy["input_sha256"],
            "preparation_artifact_sha256": preparer.artifact_hashes(root / CANDIDATE),
            "registry_sha256": config["registry_sha256"], "registry_done_sha256": config["registry_done_sha256"],
            "retained_schedule_sha256": config["retained_schedule_sha256"],
            "retained_augmentations_sha256": config["retained_augmentations_sha256"],
            "retained_negatives_sha256": config["retained_negatives_sha256"],
            "record_order_augmentations_sha256": config["record_order_augmentations_sha256"],
            "record_order_augmentation_audit_sha256": config["record_order_augmentation_audit_sha256"],
            "augmentation_policy_sha256": hash_json(AUGMENTATION_POLICY),
            "hardest_color_negatives_sha256": config["hardest_color_negatives_sha256"],
            "hardest_color_negative_audit_sha256": config["hardest_color_negative_audit_sha256"],
            "normalized_config_comparison_passed": preparation_audit["normalized_config_comparison_passed"],
            **terminal, **geometry}


def _verify_checkpoint_states(root: Path, config: dict[str, Any], proof: dict[str, Any],
                              smoke: dict[str, Any]) -> list[Path]:
    """CPU-only, in-place tensor checks; no model or optimizer construction."""
    import torch
    torch.set_num_threads(8)
    reports = proof.get("reports")
    frozen_names = ["weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale"]
    expected = {"schema_version": TRAIN_SCHEMA, "checkpoint_steps": list(STEPS),
                "all_floating_state_finite": True, "frozen_state_bit_identical_all_checkpoints": True,
                "cross_run_bit_identity_required": False, "frozen_fields": frozen_names}
    exact({key: proof.get(key) for key in expected}, expected, "candidate state proof differs")
    require(isinstance(reports, list) and len(reports) == len(STEPS), "checkpoint report count differs")
    assert isinstance(reports, list)
    exact([item.get("step") for item in reports], list(STEPS), "checkpoint report steps differ")
    require(all(item.get("all_floating_state_finite") is True
                and item.get("frozen_state_bit_identical") is True for item in reports),
            "candidate finite/frozen state proof differs")
    selection = read(root / PARENT / "development/selection.json")
    parent = Path(selection.get("checkpoint", ""))
    require(type(selection.get("step")) is int and selection["step"] == 1024
            and selection.get("checkpoint_sha256") == config.get("parent_checkpoint_sha256") == PARENT_CHECKPOINT_SHA256
            and parent.is_file() and sha(parent) == PARENT_CHECKPOINT_SHA256, "parent selected checkpoint binding differs")
    parent_payload = torch.load(parent, map_location="cpu", weights_only=True, mmap=True)
    parent_state = parent_payload.get("state_dict")
    require(isinstance(parent_state, dict) and all(torch.is_tensor(tensor) for tensor in parent_state.values()),
            "parent selected checkpoint state is missing")
    parent_hashes = {name: tensor_hash(tensor) for name, tensor in parent_state.items()}
    checkpoints = [root / CANDIDATE / "train/checkpoints" / f"step-{step:05d}.pt" for step in STEPS]
    for path, step, report in zip(checkpoints, STEPS, reports, strict=True):
        require(sha(path) == TRAINING_CHECKPOINT_SHA256[path.name], "checkpoint tensor file pin differs")
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        state = payload.get("state_dict")
        expected_payload = {"step": step, "source": config["source"], "target": config["target"],
                            "rank": config["rank"], "alignment": "overlap", "config": config}
        exact({key: payload.get(key) for key in expected_payload}, expected_payload, "checkpoint payload differs")
        require(isinstance(state, dict) and set(state) == set(parent_state)
                and all(torch.is_tensor(tensor) for tensor in state.values())
                and all(tensor.shape == parent_state[name].shape and tensor.dtype == parent_state[name].dtype
                        for name, tensor in state.items())
                and all(bool(torch.isfinite(tensor).all().item())
                        for tensor in state.values() if tensor.is_floating_point()), "candidate checkpoint state differs")
        hashes = {name: tensor_hash(tensor) for name, tensor in state.items()}
        frozen_hashes = {name: hashes[name] for name in frozen_names}
        trainable_hashes = {name: hashes[name] for name in ("down", "up")}
        exact(frozen_hashes, {name: parent_hashes[name] for name in frozen_names}, "candidate frozen state changed")
        exact(report.get("frozen_state_sha256"), frozen_hashes, "checkpoint frozen proof hashes differ")
        exact(report.get("trainable_state_sha256"), trainable_hashes, "checkpoint residual proof hashes differ")
        if step == 0:
            exact(hashes, parent_hashes, "candidate step-0 mapper state differs from selected parent")
            exact(smoke.get("state_before", {}).get("frozen_state_sha256"), frozen_hashes,
                  "smoke frozen state did not start from selected parent")
            exact(smoke.get("state_before", {}).get("trainable_state_sha256"), trainable_hashes,
                  "smoke residual state did not start from selected parent")
        else:
            require(trainable_hashes != {name: parent_hashes[name] for name in ("down", "up")},
                    "checkpoint residual state did not update")
        del payload, state
    del parent_payload, parent_state
    return checkpoints


def verify_training(root: Path, *, allow_final_data: bool = False
                    ) -> tuple[dict[str, Any], list[Path], dict[str, Any]]:
    require(not allow_final_data, "draft expanded-facts final admission is disabled")
    _verify_training_hash_pins(root)
    paths = _paths(root)
    config, done, proof = read(paths["config"]), read(paths["train_done"]), read(paths["state_proof"])
    policy_path = root / SOURCE / "policy.json"
    require(config.get("policy_path") == str(policy_path), "candidate policy path differs")
    expanded = verify_expanded_facts_training(root, config, policy_path)
    policy = read(policy_path)
    expected_config = {"schema_version": TRAIN_SCHEMA, "candidate": CANDIDATE, "parent_campaign": PARENT,
                       "updates": 512, "checkpoint_steps": list(STEPS), "adaptive_candidate": True,
                       "causal_length_claim": False, "development_or_final_evaluated": False,
                       "policy_sha256": TRAINING_POLICY_SHA256, **policy["training"]}
    exact({key: config.get(key) for key in expected_config}, expected_config, "candidate training config differs")
    # Reuse the already audited predecessor's public-data lineage, never its mutable globals.
    prior_directory = root / "hardest-record-color-evaluation-v1"
    prior_audit = read(prior_directory / "independent-development-validation.json")
    prior_provenance = read(prior_directory / "provenance.json")
    require(prior_audit.get("protocol_valid") is True and prior_audit.get("scientific_acceptance_passed") is False
            and prior_audit.get("provenance_sha256") == sha(prior_directory / "provenance.json"),
            "completed predecessor provenance differs")
    lineage_paths = {"parent_audit_sha256": paths["audit"], "parent_adoption_sha256": paths["adoption"],
                     "public_model_manifest_sha256": paths["public"], "staging_done_sha256": paths["staging"],
                     "predecessor_rejection_sha256": paths["predecessor_audit"],
                     "predecessor_schedule_sha256": paths["predecessor_candidate"] / "prepare/schedule.json"}
    lineage = {key: sha(path) for key, path in lineage_paths.items()}
    exact({key: prior_provenance.get(key) for key in lineage}, lineage, "frozen development lineage differs")
    audit, adoption = read(paths["audit"]), read(paths["adoption"])
    require(audit.get("protocol_valid") is True and audit.get("scientific_acceptance_passed") is False
            and audit.get("verdict") == "REJECTED.json", "parent audit differs")
    inherited = adoption.get("inherited_artifacts", {})
    for name in ("data/dev.json", "data/warmup.json"):
        require(inherited.get(name) == sha(paths["parent"] / name), "frozen parent data binding differs")
    require(isinstance(inherited.get("data/final.json"), str), "parent final-data hash declaration is missing")
    require(audit.get("artifact_sha256", {}).get("paired_cases") == sha(paths["parent"] / "development/paired-cases.json"),
            "frozen parent paired-cases audit binding differs")
    public, staging = read(paths["public"]), read(paths["staging"])
    exact(staging.get("models"), public, "pinned public-model manifest differs")
    require(public.get("source", {}).get("path") == config["source"]
            and public.get("target", {}).get("path") == config["target"], "public-model paths differ")
    models, training_policy = read(paths["models"]), read(paths["training_policy"])
    smoke_done, smoke = read(paths["smoke_done"]), read(paths["smoke_result"])
    expected_done = {"schema_version": TRAIN_SCHEMA, "updates": 512, "contexts_per_update": 4,
                     "questions_per_update": 32, "supervised_tokens_per_update": 64,
                     "unique_training_bases": 512, "total_contexts": 2048, "total_questions": 16384,
                     "total_supervised_tokens": 32768, "development_or_final_evaluated": False,
                     "captures_persisted": False, "adaptive_candidate": True, "causal_diversity_claim": False,
                     "fresh_parent_checkpoint_loaded_after_smoke": True,
                     "preparation_audit_sha256": expanded["independent_preparation_audit_sha256"],
                     "config_sha256": sha(paths["config"]), "policy_sha256": TRAINING_POLICY_SHA256,
                     **{f"{key}_sha256": sha(paths[key]) for key in (
                         "events", "coverage", "state_proof", "models", "training_policy", "smoke_done")},
                     **{key: config[key] for key in ("schedule_sha256", "record_order_augmentations_sha256",
                        "record_order_augmentation_audit_sha256", "hardest_color_negatives_sha256",
                        "hardest_color_negative_audit_sha256")}}
    exact({key: done.get(key) for key in expected_done}, expected_done, "training completion metadata differs")
    require(models.get("source_frozen") is True and models.get("target_frozen") is True
            and isinstance(models.get("placement"), dict), "training model freeze proof differs")
    expected_policy = {"schema_version": "scale72-mapper-training-policy/v1", "stage": "train",
                       "config_sha256": sha(paths["config"]), **config["mapper_training_policy"]}
    exact({key: training_policy.get(key) for key in expected_policy}, expected_policy, "training mapper policy differs")
    exact(smoke_done, {"hard_gate_passed": True, "result_sha256": sha(paths["smoke_result"]),
                       "fresh_checkpoint_load_required_for_train": True}, "smoke terminal proof differs")
    expected_smoke = {"schema_version": TRAIN_SCHEMA, "phase": "smoke", "hard_gate_passed": True,
                      "scratch_runtime_only": True, "state_reused_by_train": False, "residual_state_changed": True,
                      "parent_checkpoint_sha256": PARENT_CHECKPOINT_SHA256,
                      "config_sha256": sha(paths["config"]), "policy_sha256": TRAINING_POLICY_SHA256,
                      "preparation_audit_sha256": expanded["independent_preparation_audit_sha256"],
                      "no_capture_files_written": True, "development_or_final_evaluated": False}
    exact({key: smoke.get(key) for key in expected_smoke}, expected_smoke, "smoke completion metadata differs")
    require(smoke.get("state_before", {}).get("all_floating_state_finite") is True
            and smoke.get("state_after", {}).get("all_floating_state_finite") is True
            and smoke.get("state_after", {}).get("frozen_state_bit_identical") is True, "smoke state proof differs")
    checkpoints = _verify_checkpoint_states(root, config, proof, smoke)
    import torch
    return config, checkpoints, {"config_sha256": sha(paths["config"]), "train_done_sha256": sha(paths["train_done"]),
        "state_proof_sha256": sha(paths["state_proof"]), "smoke_done_sha256": sha(paths["smoke_done"]),
        "immediate_predecessor_rejection_sha256": sha(prior_directory / "independent-development-validation.json"),
        "immediate_predecessor_provenance_sha256": sha(prior_directory / "provenance.json"),
        "cpu_tensor_proof_threads": torch.get_num_threads(), **lineage, **expanded}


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
        "candidate_train_done_sha256": sha(root / "expanded-facts-v1/train/DONE.json"),
    }
    if (independent.get("schema_version")
            != "independent-scale72-length-adaptation-development-validation/v1"
            or independent.get("campaign") != "expanded-facts-evaluation-v1"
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
    raise ValueError("draft expanded-facts final admission is disabled")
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
    if args.stage == "final":
        raise ValueError("draft expanded-facts final admission is disabled")
    root, output = args.root.resolve(), args.output.resolve()
    if output != root / "expanded-facts-evaluation-v1":
        raise ValueError("unexpected length-adaptation evaluation output")
    return development(root, output) if args.stage == "development" else final(root, output)



if __name__ == "__main__":
    raise SystemExit(main())
