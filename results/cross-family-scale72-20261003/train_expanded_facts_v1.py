"""One fixed 512-base adaptation using the frozen hardest-color GPU implementation.

Preparation and its independent CPU audit must finish first. This driver adds no
serving operation and never selects checkpoints or evaluates held-out questions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
SOURCE = "expanded-facts-src-v1"
CANDIDATE = "expanded-facts-v1"
SCHEMA = "scale72-expanded-facts/v1"
MACHINE_SHA256 = "02e63247dd0a532eb1774786341c0e480ebcd2e6afa38b85acdc9eb57c70e251"
PARENT_CHECKPOINT_SHA256 = "3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5"
UPDATES = 512
CHECKPOINT_STEPS = (0, 128, 256, 384, 512)
LENGTHS = (1024, 2048, 4096, 8192)
FROZEN_FIELDS = ("weight", "bias", "selected", "x_mean", "x_scale", "y_mean", "y_scale")
SOURCE_FILES = {
    "prepare_expanded_facts_v1.py", "build_expanded_facts_policy_v1.py",
    "build_training_identity_registry_v1.py", "audit_expanded_facts_preparation_v1.py",
    "train_expanded_facts_v1.py", "supervise_expanded_facts_v1.py", "policy.json",
    "dev-next-iteration-analysis-v15.md", "independent-early-layer-validation.json",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def require_gpu_host_lock(root: Path, output: Path, policy: Path) -> None:
    if (root != ROOT or root.resolve() != root or output != root / CANDIDATE
            or output.resolve() != output or policy != root / SOURCE / "policy.json"
            or policy.resolve() != policy or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3"
            or sha(Path("/etc/machine-id")) != MACHINE_SHA256):
        raise RuntimeError("GPU phase requires the original host, canonical paths and GPUs 0–3")
    value = os.environ.get("EXPANDED_FACTS_LOCK_FD", "")
    if not value.isdecimal():
        raise RuntimeError("inherited campaign lock is required")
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


def load_preparer(root: Path) -> Any:
    directory = root / SOURCE
    manifest = read(directory / "deployment-manifest.json")
    if (manifest.get("version") != SOURCE or set(manifest.get("files", {})) != SOURCE_FILES
            or Path(__file__).resolve() != directory / "train_expanded_facts_v1.py"
            or set(p.name for p in directory.iterdir()) != SOURCE_FILES | {"deployment-manifest.json"}):
        raise ValueError("GPU source origin/inventory differs")
    for name, digest in manifest["files"].items():
        path = directory / name
        if path.resolve() != path or sha(path) != digest:
            raise ValueError("GPU source content differs")
    path = directory / "prepare_expanded_facts_v1.py"
    spec = importlib.util.spec_from_file_location("_expanded_facts_preparation", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import the bound preparer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    origin = getattr(module, "__file__", None)
    if origin is None or Path(origin).resolve() != path:
        raise ValueError("preparer import origin differs")
    return module


def verify_inputs(output: Path, config: dict[str, Any]) -> tuple[list, list, list]:
    if (config.get("schema_version") != SCHEMA or config.get("candidate") != CANDIDATE
            or config.get("updates") != UPDATES or config.get("checkpoint_steps") != list(CHECKPOINT_STEPS)
            or config.get("rank") != 64 or config.get("seed") != 202610041):
        raise ValueError("expanded training configuration differs")
    directory = output / "prepare"
    files = {"schedule.json": "schedule_sha256",
             "record-order-augmentations.json": "record_order_augmentations_sha256",
             "hardest-color-negatives.json": "hardest_color_negatives_sha256"}
    if any(sha(directory / name) != config.get(key) for name, key in files.items()):
        raise ValueError("prepared schedule/augmentation/candidate bytes differ")
    schedule, augmentations, negatives = (read(directory / name) for name in files)
    if (len(schedule) != UPDATES or len(augmentations) != UPDATES or len(negatives) != UPDATES * 4
            or [item.get("update") for item in schedule] != list(range(1, UPDATES + 1))
            or any(type(item.get("update")) is not int for item in schedule)
            or len({item["base_id"] for item in schedule}) != UPDATES
            or Counter(item["assigned_length"] for item in schedule) != Counter({n: 128 for n in LENGTHS})
            or [item.get("update") for item in augmentations] != list(range(1, UPDATES + 1))):
        raise ValueError("complete 512-base prepared product differs")
    return schedule, augmentations, negatives


def choose_smoke(schedule: list, augmentations: list) -> dict[str, Any]:
    eligible = [item for item in schedule if item["assigned_length"] == 8192]
    if not eligible:
        raise ValueError("largest-context smoke requires an 8K case")
    # max() retains the first item on a tie; schedule order is frozen update order.
    return max(eligible, key=lambda item: max(augmentations[item["update"] - 1]["target_tokens"]))


def verify_state(before: dict, after: dict, *, require_update: bool) -> None:
    if (not before.get("all_floating_state_finite") or not before.get("frozen_state_bit_identical")
            or not after.get("all_floating_state_finite") or not after.get("frozen_state_bit_identical")
            or (require_update and before.get("trainable_state_sha256") == after.get("trainable_state_sha256"))):
        raise RuntimeError("mapper finite/frozen/residual invariant failed")


def run_update(runtime: Any, item: dict, augmentations: list, negatives: list,
               optimizer: Any, torch: Any, legacy: Any, scale72: Any, objective: Any) -> tuple[dict, dict]:
    for index in range(4):
        torch.cuda.reset_peak_memory_stats(index)
    start = (item["update"] - 1) * 4
    contexts = legacy._runtime_contexts(runtime, item, scale72, augmentations[item["update"] - 1])
    legacy._runtime_negative_records(runtime, item, contexts, scale72, negatives[start:start + 4])
    metrics = objective.train_update(runtime, contexts, optimizer, 0.05,
        capture_training_case=scale72._capture_training_case, margin_weight=0.1, margin=1.0)
    scale72._assert_mapper_training_gradients(runtime.mapper, "residual-only")
    legacy._finite_metrics(metrics)
    metadata = {
        **legacy._training_identity_hashes(item, contexts),
        "assigned_length": item["assigned_length"],
        "source_tokens": contexts[0]["source_tokens"], "target_tokens": contexts[0]["target_prefix_tokens"],
        "counterfactual_source_tokens": contexts[1]["source_tokens"],
        "counterfactual_target_tokens": contexts[1]["target_prefix_tokens"],
        "context_source_tokens": [context["source_tokens"] for context in contexts],
        "context_target_tokens": [context["target_prefix_tokens"] for context in contexts],
        "augmentation_record_sha256": legacy.hash_json(augmentations[item["update"] - 1]),
        "cuda_peak_memory": legacy._cuda_peaks(torch),
    }
    del contexts
    return metrics, metadata


def execute(phase: str, root: Path, output: Path, policy_path: Path) -> None:
    if phase not in {"smoke", "train"}:
        raise ValueError("only smoke and train are implemented")
    require_gpu_host_lock(root, output, policy_path)
    stage = output / phase
    if stage.exists():
        raise FileExistsError("GPU phase was already attempted")
    preparer = load_preparer(root)
    config, proof = preparer.load_prepared(root, output, policy_path)
    schedule, augmentations, negatives = verify_inputs(output, config)
    if phase == "train":
        if (output / "smoke/FAILED.json").exists():
            raise ValueError("8K smoke has a failure marker")
        done = read(output / "smoke/DONE.json")
        if (done.get("hard_gate_passed") is not True
                or done.get("result_sha256") != sha(output / "smoke/result.json")
                or done.get("fresh_checkpoint_load_required_for_train") is not True):
            raise ValueError("independent 8K smoke gate did not pass")
    legacy = preparer.load_legacy(root)
    if (legacy.PARENT_CHECKPOINT_SHA256 != PARENT_CHECKPOINT_SHA256
            or legacy.OPTIMIZER_POLICY != {"name": "AdamW", "lr": 3.75e-6, "eps": 1e-6,
                "weight_decay": 0.001, "foreach": False}):
        raise ValueError("frozen GPU optimizer/parent contract differs")
    scale72, _, _, _ = preparer.production(root, legacy)
    objective = legacy.objective_module()
    import torch
    stage.mkdir()
    write_new(stage / "RESERVED.json", {"schema_version": SCHEMA, "phase": phase, "started": time.time(),
        "config_sha256": sha(output / "config.json"), "policy_sha256": sha(policy_path),
        "preparation_audit_sha256": sha(output / "prepare/independent-audit.json"),
        "source_manifest_sha256": sha(root / SOURCE / "deployment-manifest.json"),
        "trainer_sha256": sha(Path(__file__)), "parent_checkpoint_sha256": PARENT_CHECKPOINT_SHA256})
    try:
        numerics = legacy._configure_gpu_numerics(torch, int(config["seed"]))
        checkpoint = legacy._checkpoint(root, read(root / "campaign-v13/development/selection.json"))
        runtime = scale72._load_runtime(legacy._args(config), checkpoint)
        del checkpoint
        parameters = scale72._mapper_optimizer_parameters(runtime.mapper, "residual-only")
        optimizer = torch.optim.AdamW(parameters, **{key: legacy.OPTIMIZER_POLICY[key]
            for key in ("lr", "eps", "weight_decay", "foreach")})
        state = runtime.mapper.state_dict()
        frozen = {name: legacy._tensor_hash(state[name]) for name in FROZEN_FIELDS}
        before = legacy._state_report(runtime.mapper, frozen)
        verify_state(before, before, require_update=False)
        if (any(p.requires_grad for p in runtime.source.parameters())
                or any(p.requires_grad for p in runtime.target.parameters())):
            raise RuntimeError("source and target parameters must remain frozen")
        if phase == "smoke":
            item = choose_smoke(schedule, augmentations)
            metrics, metadata = run_update(runtime, item, augmentations, negatives,
                                           optimizer, torch, legacy, scale72, objective)
            after = legacy._state_report(runtime.mapper, frozen)
            verify_state(before, after, require_update=True)
            if any(p["allocated_bytes"] <= 0 or p["reserved_bytes"] <= 0
                   for p in metadata["cuda_peak_memory"].values()):
                raise RuntimeError("8K smoke did not exercise all four GPUs")
            result = {"schema_version": SCHEMA, "phase": phase, "hard_gate_passed": True,
                "scratch_runtime_only": True, "state_reused_by_train": False,
                "selected_update": item["update"], "selection_rule": "largest_8k_max_target_tokens_then_earliest_update",
                **metadata, "metrics": metrics, "placement": scale72._runtime_placement(runtime),
                "numerical_policy": numerics, "state_before": before, "state_after": after,
                "residual_state_changed": True, "parent_checkpoint_sha256": PARENT_CHECKPOINT_SHA256,
                "config_sha256": sha(output / "config.json"), "policy_sha256": sha(policy_path),
                "preparation_audit_sha256": sha(output / "prepare/independent-audit.json"),
                "no_capture_files_written": True, "development_or_final_evaluated": False}
            write_new(stage / "result.json", result)
            write_new(stage / "DONE.json", {"hard_gate_passed": True, "result_sha256": sha(stage / "result.json"),
                "fresh_checkpoint_load_required_for_train": True})
        else:
            write_new(stage / "models.json", {"source": runtime.source.config.to_dict(),
                "target": runtime.target.config.to_dict(),
                "source_frozen": all(not p.requires_grad for p in runtime.source.parameters()),
                "target_frozen": all(not p.requires_grad for p in runtime.target.parameters()),
                "placement": scale72._runtime_placement(runtime), "numerical_policy": numerics})
            write_new(stage / "training-policy.json", scale72._mapper_training_policy_record(
                runtime.mapper, "residual-only", stage="train", config_sha256=sha(output / "config.json")))
            checkpoints = stage / "checkpoints"
            checkpoints.mkdir()
            legacy._save_checkpoint(checkpoints / "step-00000.pt", runtime.mapper, 0, config)
            reports = [{"step": 0, **before}]
            coverage = []
            for item in schedule:
                metrics, metadata = run_update(runtime, item, augmentations, negatives,
                                               optimizer, torch, legacy, scale72, objective)
                step = item["update"]
                legacy.append_event(stage / "events.jsonl", {"step": step, **metadata, "metrics": metrics})
                coverage.append({"step": step, "base_id_sha256": metadata["base_id_sha256"],
                    "assigned_length": item["assigned_length"], "contexts": 4, "questions": 32,
                    "supervised_tokens": 64})
                if step in CHECKPOINT_STEPS[1:]:
                    report = legacy._state_report(runtime.mapper, frozen)
                    verify_state(before, report, require_update=True)
                    legacy._save_checkpoint(checkpoints / f"step-{step:05d}.pt", runtime.mapper, step, config)
                    reports.append({"step": step, **report})
            write_new(stage / "coverage.json", coverage)
            write_new(stage / "state-proof.json", {"schema_version": SCHEMA,
                "checkpoint_steps": list(CHECKPOINT_STEPS), "frozen_fields": list(FROZEN_FIELDS),
                "reports": reports, "all_floating_state_finite": True,
                "frozen_state_bit_identical_all_checkpoints": True, "cross_run_bit_identity_required": False})
            write_new(stage / "DONE.json", {"schema_version": SCHEMA, "updates": UPDATES,
                "checkpoint_sha256": {p.name: sha(p) for p in sorted(checkpoints.glob("*.pt"))},
                **{f"{key}_sha256": sha(stage / name) for key, name in {
                    "events": "events.jsonl", "coverage": "coverage.json", "state_proof": "state-proof.json",
                    "models": "models.json", "training_policy": "training-policy.json"}.items()},
                "smoke_done_sha256": sha(output / "smoke/DONE.json"),
                "fresh_parent_checkpoint_loaded_after_smoke": True,
                "contexts_per_update": 4, "questions_per_update": 32, "supervised_tokens_per_update": 64,
                "unique_training_bases": 512, "total_contexts": 2048, "total_questions": 16384,
                "total_supervised_tokens": 32768, "preparation_audit_sha256": sha(output / "prepare/independent-audit.json"),
                "config_sha256": sha(output / "config.json"), "policy_sha256": sha(policy_path),
                "schedule_sha256": config["schedule_sha256"],
                "record_order_augmentations_sha256": config["record_order_augmentations_sha256"],
                "record_order_augmentation_audit_sha256": config["record_order_augmentation_audit_sha256"],
                "hardest_color_negatives_sha256": config["hardest_color_negatives_sha256"],
                "hardest_color_negative_audit_sha256": config["hardest_color_negative_audit_sha256"],
                "development_or_final_evaluated": False, "captures_persisted": False,
                "adaptive_candidate": True, "causal_diversity_claim": False})
        del runtime, optimizer, parameters, state, proof
        gc.collect()
        torch.cuda.empty_cache()
    except BaseException as error:
        write_new(stage / "FAILED.json", {"schema_version": SCHEMA, "phase": phase,
            "error_type": type(error).__name__, "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "finished": time.time()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "train"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()
    execute(args.phase, args.root, args.output, args.policy)
    print(json.dumps({"phase": args.phase, "status": "complete", "development_or_final_evaluated": False}))


if __name__ == "__main__":
    main()
