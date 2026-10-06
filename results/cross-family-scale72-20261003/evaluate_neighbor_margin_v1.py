"""Evaluate the neighbor-margin candidate using the unchanged frozen V10 protocol."""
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
import sys
import time
from pathlib import Path
from typing import Any, Sequence


SCHEMA = "scale72-length-adaptation-evaluation/v1"
TRAIN_SCHEMA = "scale72-neighbor-margin/v1"
POLICY_SCHEMA = "scale72-neighbor-margin-policy/v1"
STEPS = (0, 32, 64, 96, 128)
LENGTHS = (1024, 2048, 4096, 8192)
PARENT = "campaign-v13"
PRODUCTION_PACKAGE = Path("research/router/research/real_kv_transfer")


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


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
    candidate = root / "neighbor-margin-v1"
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
        "predecessor_config": root / "length-adaptation-v2/config.json",
        "predecessor_audit": root / "length-adaptation-evaluation-v1"
        / "independent-development-validation.json",
    }



def verify_neighbor_training(root: Path, config: dict[str, Any], policy_path: Path) -> None:
    """Bind the new training objective while leaving all evaluation paths intact."""
    script = root / "neighbor-margin-src-v1/train_neighbor_margin_v1.py"
    spec = importlib.util.spec_from_file_location("verified_neighbor_margin_trainer", script)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import hash-bound neighbor-margin trainer")
    if read(policy_path).get("candidate_script_sha256") != sha(script):
        raise ValueError("neighbor-margin trainer hash differs")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected_objective = {
        "function": "neighbor_margin_objective_v1.train_update", "ce_questions_per_update": 16,
        "supervised_tokens_per_update": 32, "mse_weight": 0.05,
        "neighbor_margin_weight": 0.1, "neighbor_margin": 1.0,
        "equal_context_weight": 0.5, "gradient_clip_norm": 1.0,
    }
    if (config.get("objective_policy") != expected_objective
            or read(policy_path).get("objective") != expected_objective):
        raise ValueError("neighbor-margin objective changed")
    bound, _ = module._load_bound(root, root / "neighbor-margin-v1", policy_path)
    if bound != config:
        raise ValueError("neighbor-margin prepared config changed")
    records = jsonl(root / "neighbor-margin-v1/train/events.jsonl")
    for row in records:
        module._finite_metrics(row["metrics"])
    module._finite_metrics(read(root / "neighbor-margin-v1/smoke/result.json")["metrics"])


def verify_training(root: Path, *, allow_final_data: bool = False
                    ) -> tuple[dict[str, Any], list[Path], dict[str, Any]]:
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
            or config.get("candidate") != "neighbor-margin-v1"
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
    trainer = root / "neighbor-margin-src-v1/train_neighbor_margin_v1.py"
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
            != "add fixed train-only preceding-record answer margin; all other protocol fields unchanged"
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
    predecessor_config = read(paths["predecessor_config"])
    common_exclusions = {
        "schema_version", "candidate", "policy_path", "policy_sha256", "objective_policy",
    }
    predecessor_normalized = {
        key: value for key, value in predecessor_config.items() if key not in common_exclusions
    }
    candidate_normalized = {
        key: value for key, value in config.items() if key not in common_exclusions | {
            "lower_lr_schedule_sha256", "neighbor_negatives_sha256",
            "neighbor_negative_audit_sha256",
        }
    }
    if candidate_normalized != predecessor_normalized:
        raise ValueError("neighbor-margin candidate changes non-objective config")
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
        if (observed.get("base_id") != scheduled.get("base_id")
                or observed.get("case_id") != scheduled.get("case", {}).get("id")
                or observed.get("assigned_length") != scheduled.get("assigned_length")
                or covered.get("base_id") != scheduled.get("base_id")
                or covered.get("assigned_length") != scheduled.get("assigned_length")
                or covered.get("questions") != 16 or covered.get("supervised_tokens") != 32
                or metrics.get("questions") != 16 or metrics.get("supervised_tokens") != 32
                or any(not math.isfinite(float(metrics.get(name, math.nan)))
                       for name in ("loss", "ce", "mse", "gradient_norm"))
                or set(peaks) != {"0", "1", "2", "3"}
                or any(int(item.get("allocated_bytes", 0)) <= 0
                       or int(item.get("reserved_bytes", 0)) <= 0 for item in peaks.values())):
            raise ValueError("candidate training event differs from frozen schedule")
    verify_neighbor_training(root, config, policy_path)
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
    stage = output / "development"
    independent_path = output / "independent-development-validation.json"
    independent = read(independent_path)
    expected = {
        "selection_sha256": sha(stage / "selection.json"),
        "paired_cases_sha256": sha(stage / "paired-cases.json"),
        "paired_rows_sha256": sha(stage / "paired-rows.jsonl"),
        "paired_summary_sha256": sha(stage / "paired-summary.json"),
        "selected_checkpoint_sha256": accepted["selection"]["checkpoint_sha256"],
        "verdict_sha256": sha(stage / "ACCEPTED.json"),
        "provenance_sha256": sha(output / "provenance.json"),
        "candidate_train_done_sha256": sha(root / "neighbor-margin-v1/train/DONE.json"),
    }
    if (independent.get("schema_version")
            != "independent-scale72-length-adaptation-development-validation/v1"
            or independent.get("campaign") != "neighbor-margin-evaluation-v1"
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
    parent_cases = root / PARENT / "development/paired-cases.json"
    if ((stage / "paired-cases.json").read_bytes() != parent_cases.read_bytes()
            or sha(stage / "paired-cases.json") != sha(parent_cases)):
        raise ValueError("fresh final paired cases differ from frozen parent")
    rows, summary = jsonl(rows_path), read(summary_path)
    scale72, _, _ = production(root)
    recomputed = scale72._development_acceptance(summary, rows)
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
    if output != root / "neighbor-margin-evaluation-v1":
        raise ValueError("unexpected length-adaptation evaluation output")
    return development(root, output) if args.stage == "development" else final(root, output)


if __name__ == "__main__":
    raise SystemExit(main())
