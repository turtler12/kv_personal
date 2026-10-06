"""Independent CPU audit for the frozen attention-response preparation.

This script runs on the original model host after ``prepare`` and before any
GPU stage.  It emits hashes, counts, and token-length ranges only; no training
text or token sequence is copied into the result.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


SCHEMA = "scale72-attention-response-preparation-audit/v1"
CAMPAIGN = "attention-response-v1"
SOURCE = "attention-response-src-v1"
LENGTHS = (1024, 2048, 4096, 8192)
ROWS_PER_LENGTH = 32
ROWS = 128
PRODUCTION_PACKAGE = Path("research/router/research/real_kv_transfer")
PRODUCTION_FILES = (
    "cross_family_scale72.py",
    "cross_family_scale.py",
    "cross_family_speed_experiments.py",
    "cross_family_multigpu.py",
)
FACT = re.compile(r"The (\w+) box is (\w+)\.")
QUESTION = re.compile(r"What color is the (\w+) box\?")
OBJECTIVE_POLICY = {
    "function": "attention_response_objective_v1.train_update",
    "ce_questions_per_update": 16,
    "supervised_tokens_per_update": 32,
    "mse_weight": 0.05,
    "neighbor_margin_weight": 0.1,
    "neighbor_margin": 1.0,
    "equal_context_weight": 0.5,
    "gradient_clip_norm": 1.0,
    "attention_response_weight": 0.05,
    "attention_response_metric": "cosine",
    "attention_response_positions": ["answer", "eos"],
    "attention_response_layers": list(range(80)),
    "attention_response_epsilon": 1e-8,
    "attention_response_teacher_precision": "bf16",
    "attention_response_compare_precision": "float32",
}

EVIDENCE_POLICY_PATHS = {'neighbor_margin_audit_sha256': 'neighbor-margin-evaluation-v1/independent-development-validation.json',
 'neighbor_margin_selection_sha256': 'neighbor-margin-evaluation-v1/development/selection.json',
 'neighbor_margin_rows_sha256': 'neighbor-margin-evaluation-v1/development/paired-rows.jsonl',
 'neighbor_margin_development_done_sha256': 'neighbor-margin-evaluation-v1/development/DONE.json',
 'neighbor_margin_train_done_sha256': 'neighbor-margin-v1/train/DONE.json',
 'neighbor_margin_prepare_done_sha256': 'neighbor-margin-v1/prepare/DONE.json',
 'neighbor_margin_prepare_audit_sha256': 'neighbor-margin-v1/prepare/independent-audit.json',
 'neighbor_margin_negatives_sha256': 'neighbor-margin-v1/prepare/neighbor-negatives.json',
 'neighbor_margin_negative_audit_sha256': 'neighbor-margin-v1/prepare/neighbor-negative-audit.json',
 'neighbor_margin_schedule_sha256': 'neighbor-margin-v1/prepare/schedule.json',
 'neighbor_margin_supervisor_sha256': 'neighbor-margin-evaluation-v1-development-supervisor.json',
 'neighbor_margin_exit_sha256': 'neighbor-margin-evaluation-v1-development-exit.json',
 'neighbor_margin_training_supervisor_sha256': 'neighbor-margin-v1-supervisor.json',
 'neighbor_margin_training_exit_sha256': 'neighbor-margin-v1-train-exit.json',
 'hybrid_audit_sha256': 'neighbor-kv-hybrid-v1/independent-validation.json',
 'hybrid_done_sha256': 'neighbor-kv-hybrid-v1/DONE.json',
 'hybrid_rows_sha256': 'neighbor-kv-hybrid-v1/rows.jsonl',
 'hybrid_provenance_sha256': 'neighbor-kv-hybrid-v1/provenance.json',
 'hybrid_cpu_audit_sha256': 'neighbor-kv-hybrid-v1/audits-v2/cpu-decode-audit.json',
 'hybrid_supervisor_sha256': 'neighbor-kv-hybrid-v1-supervisor.json',
 'hybrid_exit_sha256': 'neighbor-kv-hybrid-v1-exit.json',
 'hybrid_cpu_exit_sha256': 'neighbor-kv-hybrid-v1-cpu-audit-v2-exit.json',
 'hybrid_source_manifest_sha256': 'kv-hybrid-src-v1/deployment-manifest.json',
 'hybrid_cpu_source_manifest_sha256': 'kv-hybrid-cpu-audit-src-v2/deployment-manifest.json'}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _tokenizer_hashes(model: Path) -> dict[str, str]:
    required = ("config.json", "tokenizer_config.json", "tokenizer.json")
    optional = ("special_tokens_map.json", "tokenizer.model", "merges.txt", "vocab.json")
    missing = [name for name in required if not (model / name).is_file()]
    if missing:
        raise FileNotFoundError(f"required tokenizer files missing: {missing}")
    return {
        name: sha(model / name)
        for name in (*required, *optional)
        if (model / name).is_file()
    }


def _production(root: Path) -> tuple[Any, Any, Any]:
    source_root = (root / "src-v10/research").resolve()
    package = (root / "src-v10" / PRODUCTION_PACKAGE).resolve()
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    prefix = "router.research.real_kv_transfer"
    scale72 = importlib.import_module(f"{prefix}.cross_family_scale72")
    scale = importlib.import_module(f"{prefix}.cross_family_scale")
    data = importlib.import_module(f"{prefix}.cross_family_scale_data")
    module_path = Path(scale72.__file__ or "").resolve()
    if module_path != package / "cross_family_scale72.py":
        raise ValueError("production helper was not imported from immutable src-v10")
    return scale72, scale, data


def _base_cases(cases: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, Any]]:
    shortest: dict[str, dict[str, Any]] = {}
    for case in cases:
        base_id = str(case.get("base_id", case.get("id", "")))
        if not base_id:
            raise ValueError("training row has no base identity")
        current = shortest.get(base_id)
        size = len(tokenizer.encode(case["prefix"], add_special_tokens=False))
        if current is None or size < len(
            tokenizer.encode(current["prefix"], add_special_tokens=False)
        ):
            shortest[base_id] = case
    if len(shortest) != ROWS:
        raise ValueError("frozen training data does not contain 128 bases")
    return [shortest[name] for name in sorted(shortest)]


def _expected_order(
    cases: list[dict[str, Any]], tokenizer: Any, assignment_seed: int, order_seed: int
) -> list[list[Any]]:
    bases = _base_cases(cases, tokenizer)
    assignment_rng = random.Random(assignment_seed)
    assignment_rng.shuffle(bases)
    lengths = [length for length in LENGTHS for _ in range(ROWS_PER_LENGTH)]
    assignment_rng.shuffle(lengths)
    pairs = [(str(case["base_id"]), length) for case, length in zip(bases, lengths, strict=True)]
    random.Random(order_seed).shuffle(pairs)
    return [[base_id, length] for base_id, length in pairs]


def _check_context(
    context: dict[str, Any], source: Any, target: Any, data: Any, scale: Any, eos: int
) -> tuple[int, int, list[list[int]]]:
    source_ids = list(source.encode(context["prefix"], add_special_tokens=False))
    wrong_source_ids = list(source.encode(context["wrong_prefix"], add_special_tokens=False))
    target_ids = list(target.encode(context["prefix"], add_special_tokens=False))
    wrong_target_ids = list(target.encode(context["wrong_prefix"], add_special_tokens=False))
    if len(source_ids) != len(wrong_source_ids) or len(target_ids) != len(wrong_target_ids):
        raise ValueError("original/counterfactual token geometry differs")
    expected = {
        "source_tokens": len(source_ids),
        "target_prefix_tokens": len(target_ids),
        "source_token_hash": data.token_hash(source_ids),
        "target_token_hash": data.token_hash(target_ids),
        "wrong_source_token_hash": data.token_hash(wrong_source_ids),
        "wrong_target_token_hash": data.token_hash(wrong_target_ids),
    }
    if any(context.get(name) != value for name, value in expected.items()):
        raise ValueError("prepared token metadata differs from CPU tokenization")
    questions = data.expand_questions([context])
    if len(questions) != 8:
        raise ValueError("prepared context does not expand to eight questions")
    labels: list[list[int]] = []
    for question in questions:
        suffix_ids = list(target.encode(question["suffix"], add_special_tokens=False))
        answer_ids = list(target.encode(question["answer"], add_special_tokens=False))
        if len(answer_ids) != 1:
            raise ValueError("answer is not exactly one target token")
        if target_ids + suffix_ids != list(target.encode(
            context["prefix"] + question["suffix"], add_special_tokens=False
        )):
            raise ValueError("prefix/suffix target-token boundary differs")
        if suffix_ids + answer_ids != list(target.encode(
            question["suffix"] + question["answer"], add_special_tokens=False
        )):
            raise ValueError("suffix/answer target-token boundary differs")
        packed = scale.pack_teacher_forcing(target, [question], "cpu", eos)
        supervised = packed["labels"][packed["labels"] != -100].tolist()
        if supervised != [answer_ids[0], eos]:
            raise ValueError("answer/EOS supervision differs")
        labels.append(supervised)
    return len(source_ids), len(target_ids), labels


def _single_answer_token(
    tokenizer: Any, scale: Any, suffix: str, answer: str, eos: int
) -> int:
    batch = scale.pack_teacher_forcing(
        tokenizer, [{"suffix": suffix, "answer": answer}], "cpu", eos
    )
    labels = batch["labels"][batch["labels"] != -100].tolist()
    if len(labels) != 2 or labels[-1] != eos:
        raise ValueError("neighbor answer is not one token followed by EOS")
    return int(labels[0])


def _neighbor_context_record(
    *,
    update: int,
    base_id: str,
    context_name: str,
    context: dict[str, Any],
    tokenizer: Any,
    eos: int,
    data: Any,
    scale: Any,
) -> tuple[dict[str, Any], int]:
    """Independently reconstruct the producer's hash-only negative record."""
    facts = FACT.findall(context["prefix"])
    questions = data.expand_questions([context])
    if len(facts) != 8 or len(questions) != 8:
        raise ValueError("neighbor facts/questions differ")
    ordered: list[list[Any]] = []
    token_by_color: dict[str, int] = {}
    color_by_token: dict[int, str] = {}
    skipped_same = 0
    collisions = 0
    for index, ((name, gold), question) in enumerate(
        zip(facts, questions, strict=True)
    ):
        suffix = question.get("suffix")
        match = QUESTION.search(str(suffix))
        if (
            not isinstance(suffix, str)
            or match is None
            or match.group(1) != name
            or question.get("answer") != gold
        ):
            raise ValueError("active fact order differs from question order")
        gold_token = _single_answer_token(tokenizer, scale, suffix, gold, eos)
        prior = token_by_color.get(gold)
        if prior is not None and prior != gold_token:
            raise ValueError("one color produced inconsistent answer tokens")
        previous_color = color_by_token.get(gold_token)
        if previous_color is not None and previous_color != gold:
            collisions += 1
            raise ValueError("distinct neighbor colors share an answer token")
        token_by_color[gold] = gold_token
        color_by_token[gold_token] = gold
        if index == 0:
            continue
        negative = facts[index - 1][1]
        if negative == gold:
            skipped_same += 1
            continue
        negative_token = _single_answer_token(
            tokenizer, scale, suffix, negative, eos
        )
        prior_negative = token_by_color.get(negative)
        if prior_negative is not None and prior_negative != negative_token:
            raise ValueError("one color produced inconsistent negative tokens")
        previous_color = color_by_token.get(negative_token)
        if previous_color is not None and previous_color != negative:
            collisions += 1
            raise ValueError("distinct neighbor colors share an answer token")
        token_by_color[negative] = negative_token
        color_by_token[negative_token] = negative
        if gold_token == negative_token:
            collisions += 1
            raise ValueError("distinct neighbor colors share an answer token")
        suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
        ordered.append(
            [
                update,
                base_id,
                context_name,
                index,
                gold_token,
                negative_token,
                hash_json(suffix_ids),
            ]
        )
    if not ordered:
        raise ValueError("neighbor context has no eligible adjacent-color pair")
    return (
        {
            "update": update,
            "base_id_sha256": hashlib.sha256(base_id.encode()).hexdigest(),
            "context": context_name,
            "eligible_count": len(ordered),
            "skipped_first_count": 1,
            "skipped_same_color_count": skipped_same,
            "ordered_pairs_sha256": hash_json(ordered),
        },
        collisions,
    )


def check_completed_evidence(root: Path, policy: dict[str, Any]) -> dict[str, str]:
    """Independently bind completed evidence, without importing the trainer."""
    paths = {key: root / relative for key, relative in EVIDENCE_POLICY_PATHS.items()}
    hashes = {key: sha(path) for key, path in paths.items()}
    if any(policy.get(key) != value for key, value in hashes.items()):
        raise ValueError("completed neighbor/hybrid evidence hash differs")
    if (hashes["neighbor_margin_audit_sha256"] !=
            "790cb6fea51e93659af0c2a06940b5ab8692ca725f982f4804a876cd516c45e7"
            or hashes["hybrid_audit_sha256"] !=
            "2700a4c730e037079c3405f6b99e354b7f12ff56d9f57b658fcfa63b95d2d185"):
        raise ValueError("canonical completed audit differs")
    neighbor = read(paths["neighbor_margin_audit_sha256"])
    hybrid = read(paths["hybrid_audit_sha256"])
    selected = read(paths["neighbor_margin_selection_sha256"])
    for key, expected in {
        "protocol_valid": True, "scientific_acceptance_passed": False,
        "raw_rows": 3840, "verdict": "REJECTED.json",
        "paired_rows_sha256": hashes["neighbor_margin_rows_sha256"],
        "selection_sha256": hashes["neighbor_margin_selection_sha256"],
        "candidate_train_done_sha256": hashes["neighbor_margin_train_done_sha256"],
    }.items():
        if neighbor.get(key) != expected:
            raise ValueError("neighbor rejection lineage differs: " + key)
    checkpoint = "430e54a5990af6fefc442e055ff4df9edb6cd4f5a3e66e4151dda93fc2c58ec2"
    if selected.get("step") != 64 or selected.get("checkpoint_sha256") != checkpoint:
        raise ValueError("diagnostic source selection differs")
    for key, expected in {
        "protocol_valid": True, "diagnostic_only": True, "rows": 2048,
        "unmixed_anchor_rows": 1024, "final_data_used": False,
        "checkpoint_sha256": checkpoint,
    }.items():
        if hybrid.get(key) != expected:
            raise ValueError("hybrid completed audit differs: " + key)
    for audit_key, policy_key in {
        "rows": "hybrid_rows_sha256", "done": "hybrid_done_sha256",
        "provenance": "hybrid_provenance_sha256", "supervisor": "hybrid_supervisor_sha256",
        "exit": "hybrid_exit_sha256", "cpu_audit": "hybrid_cpu_audit_sha256",
        "cpu_exit": "hybrid_cpu_exit_sha256", "cpu_manifest": "hybrid_cpu_source_manifest_sha256",
        "source_manifest": "hybrid_source_manifest_sha256", "reference_audit": "neighbor_margin_audit_sha256",
    }.items():
        if hybrid.get("artifact_sha256", {}).get(audit_key) != hashes[policy_key]:
            raise ValueError("hybrid artifact lineage differs")
    for supervisor, exit_key, status, code in (
        ("neighbor_margin_supervisor_sha256", "neighbor_margin_exit_sha256", "development_rejected", 2),
        ("neighbor_margin_training_supervisor_sha256", "neighbor_margin_training_exit_sha256",
         "training_complete_evaluation_pending", 0),
        ("hybrid_supervisor_sha256", "hybrid_exit_sha256", "complete", 0),
    ):
        if read(paths[supervisor]).get("status") != status or read(paths[exit_key]).get("exit_code") != code:
            raise ValueError("completed predecessor terminal receipt differs")
    cpu = read(paths["hybrid_cpu_audit_sha256"])
    cpu_exit = read(paths["hybrid_cpu_exit_sha256"])
    if (cpu.get("status") != "passed" or cpu.get("cpu_only") is not True
            or cpu.get("cuda_initialized") is not False
            or cpu_exit.get("exit_code") != 0
            or cpu_exit.get("audit_sha256") != hashes["hybrid_cpu_audit_sha256"]
            or read(paths["neighbor_margin_prepare_done_sha256"]).get("schedule_sha256")
            != hashes["neighbor_margin_schedule_sha256"]
            or hashes["neighbor_margin_schedule_sha256"] != policy.get("lower_lr_schedule_sha256")):
        raise ValueError("completed CPU audit/schedule differs")
    for path in (root / "neighbor-margin-evaluation-v1/final", root / "neighbor-kv-hybrid-v1/final"):
        if path.exists():
            raise ValueError("unexpected final artifacts")
    return hashes


def audit(root: Path) -> dict[str, Any]:
    campaign = root / CAMPAIGN
    source_dir = root / SOURCE
    config_path = campaign / "config.json"
    schedule_path = campaign / "prepare/schedule.json"
    done_path = campaign / "prepare/DONE.json"
    policy_path = source_dir / "policy.json"
    trainer_path = source_dir / "train_attention_response_v1.py"
    objective_path = source_dir / "attention_response_objective_v1.py"
    plan_path = source_dir / "dev-next-iteration-analysis-v11.md"
    rationale_path = source_dir / "dev-next-iteration-analysis-v11.md"
    negatives_path = campaign / "prepare/neighbor-negatives.json"
    negative_audit_path = campaign / "prepare/neighbor-negative-audit.json"
    for path in (
        config_path,
        schedule_path,
        done_path,
        policy_path,
        trainer_path,
        objective_path,
        plan_path,
        rationale_path,
        negatives_path,
        negative_audit_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if (campaign / "development").exists() or (campaign / "final").exists():
        raise ValueError("preparation audit cannot follow development or final evaluation")
    config, schedule, done, policy = map(read, (config_path, schedule_path, done_path, policy_path))
    completed_evidence = check_completed_evidence(root, policy)
    if (
        config.get("schema_version") != "scale72-attention-response/v1"
        or done.get("phase") != "prepare"
        or done.get("cpu_only") is not True
        or done.get("cuda_initialized") is not False
        or done.get("development_or_final_text_used") is not False
        or done.get("captures_persisted") is not False
        or done.get("schedule_sha256") != sha(schedule_path)
        or done.get("config_sha256") != sha(config_path)
        or done.get("policy_sha256") != sha(policy_path)
        or config.get("policy_sha256") != sha(policy_path)
        or policy.get("candidate_script_sha256") != sha(trainer_path)
        or policy.get("objective_script_sha256") != sha(objective_path)
        or policy.get("neighbor_margin_objective_script_sha256")
        != sha(source_dir / "neighbor_margin_objective_v1.py")
        or policy.get("plan_sha256") != sha(plan_path)
        or policy.get("rationale_sha256") != sha(rationale_path)
        or policy.get("schema_version") != "scale72-attention-response-policy/v1"
        or policy.get("candidate") != CAMPAIGN
        or policy.get("source_version") != SOURCE
        or config.get("lr") != 3.75e-6
        or config.get("optimizer_policy") != {
            "name": "AdamW", "lr": 3.75e-6, "eps": 1e-6,
            "weight_decay": 0.001, "foreach": False,
        }
        or config.get("objective_policy") != OBJECTIVE_POLICY
        or config.get("neighbor_negatives_sha256") != sha(negatives_path)
        or config.get("neighbor_negative_audit_sha256") != sha(negative_audit_path)
        or done.get("neighbor_negatives_sha256") != sha(negatives_path)
        or done.get("neighbor_negative_audit_sha256") != sha(negative_audit_path)
    ):
        raise ValueError("preparation provenance differs")
    assignment_seed = config.get("assignment_seed")
    order_seed = config.get("order_seed")
    if (
        type(assignment_seed) is not int
        or type(order_seed) is not int
        or assignment_seed == order_seed
        or assignment_seed != policy.get("seed")
        or order_seed != assignment_seed + 1
    ):
        raise ValueError("independent schedule seeds differ")
    source_hashes = policy.get("production_source_sha256")
    production = root / "src-v10" / PRODUCTION_PACKAGE
    production_manifest = root / "src-v10/deployment-manifest.json"
    lower_lr_training = read(root / "length-adaptation-v2-supervisor.json")
    if (
        not isinstance(source_hashes, dict)
        or set(source_hashes) != set(PRODUCTION_FILES)
        or any(source_hashes[name] != sha(production / name) for name in PRODUCTION_FILES)
        or lower_lr_training.get("status") != "training_complete_evaluation_pending"
        or lower_lr_training.get("production_source_version") != "src-v10"
        or lower_lr_training.get("production_manifest_sha256") != sha(production_manifest)
    ):
        raise ValueError("production source hashes differ")

    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU audit initialized CUDA before tokenization")
    source_model, target_model = Path(config["source"]), Path(config["target"])
    source = AutoTokenizer.from_pretrained(source_model, use_fast=True, local_files_only=True)
    target = AutoTokenizer.from_pretrained(target_model, use_fast=True, local_files_only=True)
    eos = target.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    if isinstance(eos, bool) or not isinstance(eos, int) or eos < 0:
        raise ValueError("target EOS token differs")
    generation = read(target_model / "generation_config.json")
    generation_eos = generation.get("eos_token_id")
    generation_eos = generation_eos[0] if isinstance(generation_eos, list) else generation_eos
    if generation_eos != eos:
        raise ValueError("target tokenizer and generation EOS differ")
    scale72, scale, data = _production(root)
    train_path = root / "campaign-v10/data/train.json"
    parent_train = root / "campaign-v13/data/train.json"
    if sha(train_path) != sha(parent_train):
        raise ValueError("frozen V10/V13 training data differs")
    cases = read(train_path)
    scale72._validate_frozen_train_cases(cases, 128)
    expected_order = _expected_order(cases, target, assignment_seed, order_seed)
    actual_order = [[item.get("base_id"), item.get("assigned_length")] for item in schedule]
    if actual_order != expected_order:
        raise ValueError("prepared update order differs from independent reconstruction")
    if [item.get("update") for item in schedule] != list(range(1, ROWS + 1)):
        raise ValueError("prepared update indices differ")
    if Counter(length for _, length in actual_order) != Counter(
        {length: ROWS_PER_LENGTH for length in LENGTHS}
    ):
        raise ValueError("prepared length counts differ")
    predecessor_schedule = root / "length-adaptation-v2/prepare/schedule.json"
    predecessor_done = root / "length-adaptation-v2/prepare/DONE.json"
    if (
        policy.get("lower_lr_schedule_sha256") != sha(predecessor_schedule)
        or config.get("lower_lr_schedule_sha256") != sha(predecessor_schedule)
        or done.get("lower_lr_schedule_sha256") != sha(predecessor_schedule)
        or read(predecessor_done).get("schedule_sha256") != sha(predecessor_schedule)
        or sha(schedule_path) != sha(predecessor_schedule)
        or schedule != read(predecessor_schedule)
    ):
        raise ValueError("prepared schedule differs from lower-LR predecessor")

    rejection_paths = {
        "lower_lr_audit_sha256":
            root / "length-adaptation-evaluation-v3/independent-development-validation.json",
        "lower_lr_selection_sha256":
            root / "length-adaptation-evaluation-v3/development/selection.json",
        "lower_lr_rows_sha256":
            root / "length-adaptation-evaluation-v3/development/paired-rows.jsonl",
        "lower_lr_train_done_sha256": root / "length-adaptation-v2/train/DONE.json",
        "lower_lr_prepare_done_sha256": predecessor_done,
    }
    if any(policy.get(field) != sha(path) for field, path in rejection_paths.items()):
        raise ValueError("rejected predecessor evidence binding differs")
    rejection = read(rejection_paths["lower_lr_audit_sha256"])
    predecessor_supervisor = read(
        root / "length-adaptation-evaluation-v3-development-supervisor.json"
    )
    predecessor_exit = read(root / "length-adaptation-evaluation-v3-development-exit.json")
    if (
        rejection.get("protocol_valid") is not True
        or rejection.get("scientific_acceptance_passed") is not False
        or rejection.get("verdict") != "REJECTED.json"
        or rejection.get("raw_rows") != 3840
        or rejection.get("selected_adaptation_step") != 64
        or rejection.get("paired_rows_sha256")
        != sha(rejection_paths["lower_lr_rows_sha256"])
        or rejection.get("selection_sha256")
        != sha(rejection_paths["lower_lr_selection_sha256"])
        or rejection.get("candidate_train_done_sha256")
        != sha(rejection_paths["lower_lr_train_done_sha256"])
        or predecessor_supervisor.get("status") != "development_rejected"
        or predecessor_exit.get("exit_code") != 2
        or (root / "length-adaptation-evaluation-v3/final").exists()
    ):
        raise ValueError("rejected predecessor state differs")
    copied_rejection = source_dir / "independent-development-validation-lower-lr-v2.json"
    if sha(copied_rejection) != sha(rejection_paths["lower_lr_audit_sha256"]):
        raise ValueError("copied lower-LR audit differs")

    bases = {str(case["base_id"]): case for case in _base_cases(cases, target)}
    identity_pairs: list[list[str]] = []
    source_ranges: dict[int, list[int]] = {length: [] for length in LENGTHS}
    target_ranges: dict[int, list[int]] = {length: [] for length in LENGTHS}
    label_hash_rows: list[Any] = []
    negative_contexts: list[dict[str, Any]] = []
    distinct_string_token_collisions = 0
    for item in schedule:
        base_id, length = str(item["base_id"]), int(item["assigned_length"])
        case, swapped, base = item["case"], item["counterfactual"], bases[base_id]
        identities = [data.identity(base["prefix"]), data.identity(base["wrong_prefix"])]
        if identities != [base["original_identity"], base["wrong_identity"]]:
            raise ValueError("frozen base identity fields differ")
        if [data.identity(case["prefix"]), data.identity(case["wrong_prefix"])] != identities:
            raise ValueError("length-expanded identities differ")
        if [data.identity(swapped["prefix"]), data.identity(swapped["wrong_prefix"])] != identities[::-1]:
            raise ValueError("swapped length-expanded identities differ")
        original_source, original_target, original_labels = _check_context(
            case, source, target, data, scale, eos
        )
        swapped_source, swapped_target, swapped_labels = _check_context(
            swapped, source, target, data, scale, eos
        )
        if (original_source, original_target) != (swapped_source, swapped_target):
            raise ValueError("original/swapped context lengths differ")
        if item.get("actual_target_tokens") != original_target or item.get(
            "counterfactual_target_tokens"
        ) != swapped_target:
            raise ValueError("schedule token counts differ")
        identity_pairs.append(identities)
        source_ranges[length].append(original_source)
        target_ranges[length].append(original_target)
        label_hash_rows.append([base_id, original_labels, swapped_labels])
        for context_name, context in (("original", case), ("counterfactual", swapped)):
            record, collisions = _neighbor_context_record(
                update=int(item["update"]),
                base_id=base_id,
                context_name=context_name,
                context=context,
                tokenizer=target,
                eos=eos,
                data=data,
                scale=scale,
            )
            negative_contexts.append(record)
            distinct_string_token_collisions += collisions
    if len({value for pair in identity_pairs for value in pair}) != ROWS * 2:
        raise ValueError("training factual identities are not unique")
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU audit initialized CUDA")
    if negative_contexts != read(negatives_path):
        raise ValueError("prepared neighbor-negative records differ")
    expected_negative_audit = {
        # The unchanged negative-record contract stays byte-identical to its producer.
        "schema_version": "scale72-neighbor-margin-negative-audit/v1",
        "cpu_only": True,
        "total_contexts": len(negative_contexts),
        "updates": len({row["update"] for row in negative_contexts}),
        "context_counts": dict(
            sorted(Counter(row["context"] for row in negative_contexts).items())
        ),
        "eligible_pairs": sum(row["eligible_count"] for row in negative_contexts),
        "skipped_first": sum(row["skipped_first_count"] for row in negative_contexts),
        "skipped_same_color": sum(
            row["skipped_same_color_count"] for row in negative_contexts
        ),
        "min_eligible_per_context": min(
            row["eligible_count"] for row in negative_contexts
        ),
        "max_eligible_per_context": max(
            row["eligible_count"] for row in negative_contexts
        ),
        "contexts_without_eligible_pairs": sum(
            row["eligible_count"] == 0 for row in negative_contexts
        ),
        "distinct_string_token_collisions": distinct_string_token_collisions,
        "negative_records_sha256": hash_json(negative_contexts),
        "neighbor_negatives_sha256": sha(negatives_path),
        "development_or_final_text_used": False,
    }
    if read(negative_audit_path) != expected_negative_audit:
        raise ValueError("prepared neighbor-negative aggregate differs")

    assignment = sorted(actual_order, key=lambda row: row[0])
    result = {
        "schema_version": SCHEMA,
        "validation_passed": True,
        "cpu_only": True,
        "cuda_initialized": False,
        "candidate": CAMPAIGN,
        "source_version": SOURCE,
        "script_sha256": sha(Path(__file__)),
        "policy_sha256": sha(policy_path),
        "config_sha256": sha(config_path),
        "prepare_done_sha256": sha(done_path),
        "schedule_sha256": sha(schedule_path),
        "predecessor_schedule_sha256": sha(predecessor_schedule),
        "predecessor_rejection_sha256": {
            field: sha(path) for field, path in rejection_paths.items()
        },
        "completed_neighbor_hybrid_evidence_sha256": completed_evidence,
        "trainer_sha256": sha(trainer_path),
        "objective_sha256": sha(objective_path),
        "plan_sha256": sha(plan_path),
        "rationale_sha256": sha(rationale_path),
        "neighbor_negatives_sha256": sha(negatives_path),
        "neighbor_negative_audit_sha256": sha(negative_audit_path),
        "negative_records_sha256": hash_json(negative_contexts),
        "total_contexts": len(negative_contexts),
        "eligible_pairs": expected_negative_audit["eligible_pairs"],
        "skipped_first": expected_negative_audit["skipped_first"],
        "skipped_same_color": expected_negative_audit["skipped_same_color"],
        "minimum_eligible_per_context": expected_negative_audit[
            "min_eligible_per_context"
        ],
        "maximum_eligible_per_context": expected_negative_audit[
            "max_eligible_per_context"
        ],
        "contexts_without_eligible_pairs": expected_negative_audit[
            "contexts_without_eligible_pairs"
        ],
        "distinct_string_token_collisions": expected_negative_audit[
            "distinct_string_token_collisions"
        ],
        "production_source_sha256": source_hashes,
        "production_manifest_sha256": sha(production_manifest),
        "frozen_train_sha256": sha(train_path),
        "schedule_rows": len(schedule),
        "unique_base_ids": len({row[0] for row in actual_order}),
        "unique_factual_identities": len({value for pair in identity_pairs for value in pair}),
        "length_counts": {str(key): value for key, value in sorted(Counter(
            length for _, length in actual_order
        ).items())},
        "assignment_seed": assignment_seed,
        "order_seed": order_seed,
        "base_to_length_assignment_sha256": hash_json(assignment),
        "update_order_sha256": hash_json(actual_order),
        "identity_pairs_sha256": hash_json(sorted(identity_pairs)),
        "supervision_sha256": hash_json(label_hash_rows),
        "questions_per_update": 16,
        "supervised_tokens_per_update": 32,
        "total_questions": ROWS * 16,
        "total_supervised_tokens": ROWS * 32,
        "source_token_ranges": {
            str(length): [min(values), max(values)] for length, values in source_ranges.items()
        },
        "target_token_ranges": {
            str(length): [min(values), max(values)] for length, values in target_ranges.items()
        },
        "tokenizer_files_sha256": {
            "source": _tokenizer_hashes(source_model),
            "target": _tokenizer_hashes(target_model),
        },
        "generation_config_sha256": sha(target_model / "generation_config.json"),
        "eos_token_id_sha256": hash_json(eos),
        "development_or_final_text_used": False,
        "captures_or_tensors_written": False,
    }
    if (
        done.get("base_to_length_assignment_sha256")
        != result["base_to_length_assignment_sha256"]
        or done.get("update_order_sha256") != result["update_order_sha256"]
        or done.get("assignment_seed") != assignment_seed
        or done.get("order_seed") != order_seed
        or done.get("neighbor_negatives_sha256") != result["neighbor_negatives_sha256"]
        or done.get("neighbor_negative_audit_sha256")
        != result["neighbor_negative_audit_sha256"]
    ):
        raise ValueError("prepare receipt schedule metadata differs")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    expected_root = Path("/home/ubuntu/cross-family-scale72-20261003")
    if args.root.resolve() != expected_root:
        raise ValueError("unexpected campaign root")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU audit requires CUDA_VISIBLE_DEVICES empty")
    for name in ("CUBLAS_WORKSPACE_CONFIG", "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE"):
        if os.environ.get(name) is not None:
            raise ValueError(f"unexpected numerical override: {name}")
    lock_path = args.root / "h100-campaign.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = args.root / CAMPAIGN / "prepare/independent-audit.json"
        if output.exists():
            raise FileExistsError(output)
        write_exclusive(output, audit(args.root))


if __name__ == "__main__":
    main()
