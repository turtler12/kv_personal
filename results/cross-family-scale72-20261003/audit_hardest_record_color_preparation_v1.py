"""Independent CPU audit for the frozen hardest-record-color preparation.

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


SCHEMA = "scale72-hardest-record-color-preparation-audit/v1"
CAMPAIGN = "hardest-record-color-v1"
SOURCE = "hardest-record-color-src-v1"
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
OBJECTIVE_POLICY = {'function': 'hardest_record_color_objective_v1.train_update', 'ce_questions_per_update': 32, 'supervised_tokens_per_update': 64, 'contexts_per_update': 4, 'mse_weight': 0.05, 'hardest_color_margin_weight': 0.1, 'hardest_color_margin': 1.0, 'negative_candidates': 'all distinct nongold active-record colors', 'negative_reduction': 'maximum current first-answer logit; sorted-token-ID tie break', 'eligible_questions_per_context': 8, 'target_forwards_per_update': 32, 'equal_context_weight': 0.25, 'gradient_clip_norm': 1.0, 'sequential_capture_backward': True, 'optimizer_steps_per_update': 1}
AUGMENTATION_POLICY = {'seed': 202610052,
 'records_per_context': 8,
 'permutations_per_base': 1,
 'identity_key': 'original_identity',
 'seed_derivation': "int.from_bytes(sha256(f'record-order-v1:{seed}:{original_identity}'.encode('ascii')).digest(), 'big')",
 'generator': 'random.Random; fresh range(8) shuffled per draw; first valid draw',
 'maximum_draws': 100000,
 'fixed_positions_allowed': 0,
 'original_directed_adjacent_pairs_allowed': 0,
 'permuted_content': 'FACT spans only; all other bytes unchanged',
 'same_permutation_for_counterfactual': True,
 'context_order': ['original', 'counterfactual', 'permuted', 'permuted_counterfactual'],
 'equal_context_weight': 0.25,
 'token_geometry_failure': 'refuse; no resampling or repadding',
 'token_or_outcome_based_retries': False}
TRAINING_DATA_POLICY = {'identity_source': 'campaign-v10/data/train.json', 'unique_frozen_train_identities': 128, 'unique_factual_identities': 256, 'original_and_counterfactual_in_both_arrangements': True, 'length_builder': 'cross_family_speed_experiments.build_length_diagnostics', 'counterfactual_builder': 'cross_family_scale72._counterfactual_training_case', 'schedule_byte_identical_to_neighbor': True, 'schedule_and_augmentations_byte_identical_to_record_order': True, 'development_or_final_text_used': False, 'captures_persisted': False}
AUGMENTATION_SEED = 202610052
CONTEXTS = ("original", "counterfactual", "permuted", "permuted_counterfactual")
PARENT_CHECKPOINT_SHA256 = "3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5"
PRODUCTION_MANIFEST_SHA256 = "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6"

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
 'hybrid_cpu_source_manifest_sha256': 'kv-hybrid-cpu-audit-src-v2/deployment-manifest.json',
 'attention_audit_sha256': 'attention-response-evaluation-v1/independent-development-validation.json',
 'attention_selection_sha256': 'attention-response-evaluation-v1/development/selection.json',
 'attention_rows_sha256': 'attention-response-evaluation-v1/development/paired-rows.jsonl',
 'attention_development_done_sha256': 'attention-response-evaluation-v1/development/DONE.json',
 'attention_train_done_sha256': 'attention-response-v1/train/DONE.json',
 'attention_prepare_done_sha256': 'attention-response-v1/prepare/DONE.json',
 'attention_prepare_audit_sha256': 'attention-response-v1/prepare/independent-audit.json',
 'attention_supervisor_sha256': 'attention-response-evaluation-v1-development-supervisor.json',
 'attention_exit_sha256': 'attention-response-evaluation-v1-development-exit.json',
 'attention_training_supervisor_sha256': 'attention-response-v1-supervisor.json',
 'attention_training_exit_sha256': 'attention-response-v1-train-exit.json',
 'attention_tokenizer_audit_sha256': 'attention-response-evaluation-v1/audits-v1/development-tokenizer-audit.json',
 'attention_checkpoint_audit_sha256': 'attention-response-evaluation-v1/audits-v1/checkpoint-hash-validation.json',
 'attention_completed_audits_sha256': 'attention-response-evaluation-v1/audits-v1/completed-cpu-audits.json',
 'attention_decode_audit_sha256': 'attention-response-evaluation-v1/audits-v1/generated-token-decode-audit.json',
 'attention_source_manifest_sha256': 'attention-response-src-v1/deployment-manifest.json',
 'attention_evaluation_source_manifest_sha256': 'attention-response-evaluation-src-v1/deployment-manifest.json',
 'attention_cpu_source_manifest_sha256': 'completed-attention-response-audit-src-v1/deployment-manifest.json',
 'attention_cpu_wrapper_done_sha256': 'completed-attention-response-cpu-audit-run-v1/DONE.json',
 'attention_cpu_tokenizer_exit_sha256': 'completed-attention-response-cpu-audit-run-v1/tokenizer-checkpoints-exit.json',
 'attention_cpu_decode_exit_sha256': 'completed-attention-response-cpu-audit-run-v1/decode-exit.json'}

EVIDENCE_POLICY_PATHS.update({'record_order_audit_sha256': 'record-order-evaluation-v2/independent-development-validation.json', 'record_order_train_done_sha256': 'record-order-v1/train/DONE.json', 'record_order_config_sha256': 'record-order-v1/config.json', 'record_order_schedule_sha256': 'record-order-v1/prepare/schedule.json', 'record_order_augmentations_sha256': 'record-order-v1/prepare/record-order-augmentations.json', 'record_order_augmentation_audit_sha256': 'record-order-v1/prepare/record-order-augmentation-audit.json', 'alignment_identifiability_result_sha256': 'alignment-identifiability-v1/RESULT.json', 'alignment_identifiability_done_sha256': 'alignment-identifiability-v1/DONE.json'})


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
    for module, filename in ((scale72, "cross_family_scale72.py"),
                             (scale, "cross_family_scale.py"),
                             (data, "cross_family_scale_data.py")):
        if Path(module.__file__ or "").resolve() != package / filename:
            raise ValueError("production helper was not imported from immutable src-v10")
    return scale72, scale, data


def _check_parent_initialization(root: Path, policy: dict[str, Any], config: dict[str, Any]) -> None:
    parent = root / "campaign-v13"
    paths = {
        "parent_audit_sha256": root / "independent-development-validation-v13.json",
        "parent_selection_sha256": parent / "development/selection.json",
        "parent_config_sha256": parent / "config.json",
        "parent_adoption_sha256": parent / "adoption.json",
        "parent_adoption_proof_sha256": parent / "adoption-proof.json",
    }
    if any(policy.get(field) != sha(path) for field, path in paths.items()):
        raise ValueError("original V13 parent evidence differs")
    selected = read(paths["parent_selection_sha256"])
    parent_config = read(paths["parent_config_sha256"])
    if (policy.get("parent_campaign") != "campaign-v13"
            or policy.get("selected_step") != 1024
            or policy.get("selected_checkpoint_sha256") != PARENT_CHECKPOINT_SHA256
            or selected.get("step") != 1024
            or selected.get("checkpoint_sha256") != PARENT_CHECKPOINT_SHA256
            or config.get("parent_campaign") != "campaign-v13"
            or config.get("parent_checkpoint_sha256") != PARENT_CHECKPOINT_SHA256
            or config.get("rank") != 64
            or any(config.get(key) != parent_config.get(key) for key in ("source", "target", "ridge"))
            or config.get("updates") != 128
            or config.get("seed") != 202610041
            or config.get("checkpoint_steps") != [0, 32, 64, 96, 128]
            or config.get("mapper_training_policy") != {
                "mode": "residual-only", "trainable_parameters": ["down", "up"],
                "frozen_parameters": ["weight", "bias"],
                "immutable_buffers_after_ridge": ["selected", "x_mean", "x_scale", "y_mean", "y_scale"],
            }):
        raise ValueError("fresh original V13 step1024 initialization differs")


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
        source_suffix = list(source.encode(question["suffix"], add_special_tokens=False))
        if (source_ids + source_suffix != list(source.encode(
                context["prefix"] + question["suffix"], add_special_tokens=False))
                or wrong_source_ids + source_suffix != list(source.encode(
                    context["wrong_prefix"] + question["suffix"], add_special_tokens=False))):
            raise ValueError("source prefix/suffix token boundary differs")
        suffix_ids = list(target.encode(question["suffix"], add_special_tokens=False))
        answer_ids = list(target.encode(question["answer"], add_special_tokens=False))
        wrong_answer_ids = list(target.encode(question["wrong_answer"], add_special_tokens=False))
        if not suffix_ids or len(answer_ids) != 1 or len(wrong_answer_ids) != 1:
            raise ValueError("answer is not exactly one target token")
        if target_ids + suffix_ids != list(target.encode(
            context["prefix"] + question["suffix"], add_special_tokens=False
        )):
            raise ValueError("prefix/suffix target-token boundary differs")
        if wrong_target_ids + suffix_ids != list(target.encode(
            context["wrong_prefix"] + question["suffix"], add_special_tokens=False
        )):
            raise ValueError("counterfactual prefix/suffix target-token boundary differs")
        if suffix_ids + answer_ids != list(target.encode(
            question["suffix"] + question["answer"], add_special_tokens=False
        )):
            raise ValueError("suffix/answer target-token boundary differs")
        if suffix_ids + wrong_answer_ids != list(target.encode(
            question["suffix"] + question["wrong_answer"], add_special_tokens=False
        )):
            raise ValueError("suffix/wrong-answer target-token boundary differs")
        _check_packed_pair(scale, target, question, suffix_ids, answer_ids, wrong_answer_ids, eos)
        labels.append([answer_ids[0], eos])
    return len(source_ids), len(target_ids), labels


def _check_packed_pair(
    scale: Any, tokenizer: Any, question: dict[str, Any], suffix: list[int],
    answer: list[int], wrong_answer: list[int], eos: int,
) -> None:
    import torch
    packed = scale.pack_teacher_forcing(
        tokenizer, [question, {**question, "answer": question["wrong_answer"]}], "cpu", eos
    )
    expected = {
        "input_ids": torch.tensor([suffix + answer, suffix + wrong_answer], dtype=torch.long),
        "attention_mask": torch.ones((2, len(suffix) + 1), dtype=torch.long),
        "labels": torch.tensor([
            [-100] * (len(suffix) - 1) + answer + [eos],
            [-100] * (len(suffix) - 1) + wrong_answer + [eos],
        ], dtype=torch.long),
    }
    if not isinstance(packed, dict) or set(packed) != set(expected):
        raise ValueError("answer/EOS packed fields differ")
    for name, wanted in expected.items():
        actual = packed[name]
        if (not isinstance(actual, torch.Tensor) or actual.device.type != "cpu"
                or actual.dtype != torch.long or not torch.equal(actual, wanted)):
            raise ValueError("answer/EOS supervision differs: " + name)


def _check_permutation(permutation: Any) -> tuple[int, ...]:
    if (not isinstance(permutation, (list, tuple)) or len(permutation) != 8
            or any(type(index) is not int for index in permutation)
            or sorted(permutation) != list(range(8))
            or any(index == original for index, original in enumerate(permutation))
            or any(right == left + 1 for left, right in zip(permutation, permutation[1:]))):
        raise ValueError("record permutation must be a derangement without retained directed adjacency")
    return tuple(permutation)


def _permuted_prefix(prefix: str, permutation: tuple[int, ...]) -> str:
    _check_permutation(permutation)
    spans = list(FACT.finditer(prefix))
    if len(spans) != 8 or len({match.group(1) for match in spans}) != 8:
        raise ValueError("record permutation requires eight distinct names")
    parts = []
    end = 0
    for slot, match in enumerate(spans):
        parts.extend((prefix[end:match.start()], spans[permutation[slot]].group()))
        end = match.end()
    parts.append(prefix[end:])
    return "".join(parts)


def _permutation_record(original_identity: str) -> tuple[tuple[int, ...], int]:
    if (not isinstance(original_identity, str) or len(original_identity) != 64
            or any(char not in "0123456789abcdef" for char in original_identity)):
        raise ValueError("permutation requires a frozen factual identity hash")
    seed = int.from_bytes(hashlib.sha256(
        f"record-order-v1:{AUGMENTATION_SEED}:{original_identity}".encode("ascii")
    ).digest(), "big")
    rng = random.Random(seed)
    for draw in range(1, 100001):
        indices = list(range(8))
        rng.shuffle(indices)
        try:
            return _check_permutation(indices), draw
        except ValueError:
            pass
    raise ValueError("no feasible permutation found in the fixed draw bound")


def _question_map(context: dict[str, Any], data: Any) -> dict[str, tuple[str, str, str]]:
    result = {}
    for question in data.expand_questions([context]):
        match = QUESTION.search(question["suffix"])
        if match is None or match.group(1) in result:
            raise ValueError("record-order question names differ")
        result[match.group(1)] = (
            question["suffix"], question["answer"], question["wrong_answer"]
        )
    if len(result) != 8:
        raise ValueError("record-order question count differs")
    return result


def _rebuild_contexts(
    item: dict[str, Any], permutation: tuple[int, ...],
    source: Any, target: Any, scale72: Any, data: Any,
) -> list[dict[str, Any]]:
    case = item["case"]
    counterfactual = scale72._counterfactual_training_case(case, source, target)
    if counterfactual != item["counterfactual"]:
        raise ValueError("frozen counterfactual reconstruction differs")
    permuted = {
        **case,
        "id": f"{case['id']}-record-order",
        "prefix": _permuted_prefix(case["prefix"], permutation),
        "wrong_prefix": _permuted_prefix(case["wrong_prefix"], permutation),
    }
    scale72._refresh_length_case_metadata([permuted], source, target)
    permuted_counterfactual = scale72._counterfactual_training_case(permuted, source, target)
    if (_question_map(permuted, data) != _question_map(case, data)
            or _question_map(permuted_counterfactual, data) != _question_map(counterfactual, data)):
        raise ValueError("permutation changed question/answer mappings")
    return [case, counterfactual, permuted, permuted_counterfactual]


def _augmentation_record(
    item: dict[str, Any], contexts: list[dict[str, Any]],
    permutation: tuple[int, ...], draws: int,
) -> dict[str, Any]:
    return {
        "update": item["update"],
        "base_id_sha256": hashlib.sha256(item["base_id"].encode()).hexdigest(),
        "original_identity": item["case"]["original_identity"],
        "wrong_identity": item["case"]["wrong_identity"],
        "assigned_length": item["assigned_length"],
        "permutation": list(permutation), "permutation_draws": draws,
        "permutation_sha256": hashlib.sha256(json.dumps(
            list(permutation), separators=(",", ":")
        ).encode("ascii")).hexdigest(),
        "context_order": list(CONTEXTS),
        "source_tokens": [context["source_tokens"] for context in contexts],
        "target_tokens": [context["target_prefix_tokens"] for context in contexts],
        "context_prefix_sha256": [hashlib.sha256(context["prefix"].encode()).hexdigest()
                                  for context in contexts],
        "context_wrong_prefix_sha256": [hashlib.sha256(context["wrong_prefix"].encode()).hexdigest()
                                        for context in contexts],
        "questions_per_context": 8, "supervised_tokens_per_context": 16,
    }


def _single_answer_token(
    tokenizer: Any, scale: Any, suffix: str, answer: str, eos: int
) -> int:
    """Independently check every color's exact suffix boundary and production batch."""
    import torch
    suffix_ids = list(tokenizer.encode(suffix, add_special_tokens=False))
    answer_ids = list(tokenizer.encode(answer, add_special_tokens=False))
    if (not suffix_ids or len(answer_ids) != 1
            or type(answer_ids[0]) is not int or answer_ids[0] < 0 or answer_ids[0] == eos
            or suffix_ids + answer_ids != list(tokenizer.encode(suffix + answer, add_special_tokens=False))):
        raise ValueError("record color is not one token with an unchanged suffix boundary")
    batch = scale.pack_teacher_forcing(
        tokenizer, [{"suffix": suffix, "answer": answer}], "cpu", eos
    )
    expected = {
        "input_ids": torch.tensor([suffix_ids + answer_ids], dtype=torch.long),
        "attention_mask": torch.ones((1, len(suffix_ids) + 1), dtype=torch.long),
        "labels": torch.tensor([[-100] * (len(suffix_ids) - 1) + answer_ids + [eos]], dtype=torch.long),
    }
    if not isinstance(batch, dict) or set(batch) != set(expected):
        raise ValueError("hardest-color production packing fields differ")
    for key, wanted in expected.items():
        observed = batch[key]
        if (not isinstance(observed, torch.Tensor) or observed.device.type != "cpu"
                or observed.dtype != torch.long or not torch.equal(observed, wanted)):
            raise ValueError("hardest-color answer/EOS production packing differs: " + key)
    return answer_ids[0]


def _hardest_context_record(
    *, update: int, base_id: str, context_name: str, context: dict[str, Any],
    tokenizer: Any, eos: int, data: Any, scale: Any,
) -> tuple[dict[str, Any], int]:
    """Reconstruct all distinct nongold record-color candidates without the objective."""
    facts = FACT.findall(context["prefix"])
    questions = data.expand_questions([context])
    if len(facts) != 8 or len({name for name, _ in facts}) != 8 or len(questions) != 8:
        raise ValueError("hardest-color facts/questions differ")
    colors = sorted({color for _, color in facts})
    if len(colors) < 2:
        raise ValueError("hardest-color context has no nongold candidates")
    token_by_color: dict[str, int] = {}
    color_by_token: dict[int, str] = {}
    ordered: list[list[Any]] = []
    for index, ((name, gold), question) in enumerate(zip(facts, questions, strict=True)):
        suffix = question.get("suffix")
        match = QUESTION.search(str(suffix))
        if (not isinstance(suffix, str) or match is None or match.group(1) != name
                or question.get("answer") != gold):
            raise ValueError("active fact order differs from question order")
        tokens = {}
        for color in colors:
            token = _single_answer_token(tokenizer, scale, suffix, color, eos)
            if color in token_by_color and token_by_color[color] != token:
                raise ValueError("one record color produced inconsistent answer tokens")
            if token in color_by_token and color_by_token[token] != color:
                raise ValueError("distinct record colors share an answer token")
            token_by_color[color], color_by_token[token], tokens[color] = token, color, token
        gold_token = tokens[gold]
        negatives = sorted({token for color, token in tokens.items() if color != gold})
        if not negatives or gold_token in negatives or len(negatives) != len(colors) - 1:
            raise ValueError("hardest-color nongold candidate set differs")
        ordered.append([update, base_id, context_name, index, gold_token, negatives,
                        hash_json(list(tokenizer.encode(suffix, add_special_tokens=False)))])
    sizes = [len(record[5]) for record in ordered]
    return {
        "update": update, "base_id_sha256": hashlib.sha256(base_id.encode()).hexdigest(),
        "context": context_name, "eligible_count": 8, "total_negatives": sum(sizes),
        "min_negatives": min(sizes), "max_negatives": max(sizes),
        "ordered_candidates_sha256": hash_json(ordered),
    }, 0


def _negative_audit(records: list[dict[str, Any]], file_sha256: str) -> dict[str, Any]:
    return {
        "schema_version": "scale72-hardest-record-color-negative-audit/v1", "cpu_only": True,
        "total_contexts": len(records), "updates": len({row["update"] for row in records}),
        "context_counts": dict(sorted(Counter(row["context"] for row in records).items())),
        "eligible_questions": sum(row["eligible_count"] for row in records),
        "total_negatives": sum(row["total_negatives"] for row in records),
        "min_negatives": min(row["min_negatives"] for row in records),
        "max_negatives": max(row["max_negatives"] for row in records),
        "min_eligible_per_context": min(row["eligible_count"] for row in records),
        "max_eligible_per_context": max(row["eligible_count"] for row in records),
        "contexts_without_eligible_questions": sum(row["eligible_count"] == 0 for row in records),
        "distinct_string_token_collisions": 0, "negative_records_sha256": hash_json(records),
        "hardest_color_negatives_sha256": file_sha256, "development_or_final_text_used": False,
    }


def check_completed_evidence(root: Path, policy: dict[str, Any]) -> dict[str, str]:
    """Independently bind completed evidence, without importing the trainer."""
    paths = {key: root / relative for key, relative in EVIDENCE_POLICY_PATHS.items()}
    hashes = {key: sha(path) for key, path in paths.items()}
    if any(policy.get(key) != value for key, value in hashes.items()):
        raise ValueError("completed predecessor evidence hash differs")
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
    _check_attention_evidence(root, paths, hashes)
    _check_record_order_alignment_evidence(root, paths, hashes)
    return hashes


def _check_attention_evidence(
    root: Path, paths: dict[str, Path], hashes: dict[str, str]
) -> None:
    audit = read(paths["attention_audit_sha256"])
    selected = read(paths["attention_selection_sha256"])
    expected = {
        "protocol_valid": True, "scientific_acceptance_passed": False,
        "verdict": "REJECTED.json", "raw_rows": 3840, "cases": 256,
        "selected_adaptation_step": 32,
        "paired_rows_sha256": hashes["attention_rows_sha256"],
        "selection_sha256": hashes["attention_selection_sha256"],
        "candidate_train_done_sha256": hashes["attention_train_done_sha256"],
    }
    if (hashes["attention_audit_sha256"] !=
            "265f577b8abe9b749af3d4b6e2f50083d0993d012c0fbe9497685a4cb56b0aa4"
            or any(audit.get(key) != value or type(audit.get(key)) is not type(value)
                   for key, value in expected.items())
            or selected.get("step") != 32
            or selected.get("checkpoint_sha256") != audit.get("selected_checkpoint_sha256")):
        raise ValueError("completed attention rejection differs")
    for audit_key, evidence_key in {
        "tokenizer_audit": "attention_tokenizer_audit_sha256",
        "checkpoint_audit": "attention_checkpoint_audit_sha256",
        "completed_audits": "attention_completed_audits_sha256",
        "decode_audit": "attention_decode_audit_sha256",
        "audit_source_manifest": "attention_cpu_source_manifest_sha256",
    }.items():
        if audit.get("completed_cpu_audit_sha256", {}).get(audit_key) != hashes[evidence_key]:
            raise ValueError("completed attention CPU audit binding differs")
    for supervisor_key, exit_key, status, stage, code in (
        ("attention_supervisor_sha256", "attention_exit_sha256", "development_rejected", "development", 2),
        ("attention_training_supervisor_sha256", "attention_training_exit_sha256",
         "training_complete_evaluation_pending", "train", 0),
    ):
        supervisor, terminal = read(paths[supervisor_key]), read(paths[exit_key])
        if (supervisor.get("status") != status
                or type(terminal.get("exit_code")) is not int or terminal["exit_code"] != code
                or terminal.get("stage") != stage
                or terminal not in supervisor.get("completed", [])):
            raise ValueError("completed attention terminal receipt differs")
    done = read(paths["attention_development_done_sha256"])
    train = read(paths["attention_train_done_sha256"])
    if (done.get("accepted") is not False or done.get("exit_code") != 2
            or done.get("paired_rows_sha256") != hashes["attention_rows_sha256"]
            or done.get("selection_sha256") != hashes["attention_selection_sha256"]
            or train.get("updates") != 128
            or read(paths["attention_exit_sha256"]).get("done_sha256") != hashes["attention_development_done_sha256"]
            or read(paths["attention_training_exit_sha256"]).get("done_sha256") != hashes["attention_train_done_sha256"]):
        raise ValueError("completed attention DONE binding differs")
    cpu = read(paths["attention_completed_audits_sha256"])
    if (cpu.get("validation_passed") is not True or cpu.get("cpu_only") is not True
            or cpu.get("final_data_bytes_read") is not False
            or cpu.get("evaluation_source_manifest_sha256") != hashes["attention_evaluation_source_manifest_sha256"]
            or cpu.get("training_source_manifest_sha256") != hashes["attention_source_manifest_sha256"]
            or cpu.get("source_manifest_sha256") != hashes["attention_cpu_source_manifest_sha256"]
            or cpu.get("development_supervisor_sha256") != hashes["attention_supervisor_sha256"]
            or cpu.get("development_exit_sha256") != hashes["attention_exit_sha256"]
            or cpu.get("train_done_sha256") != hashes["attention_train_done_sha256"]
            or cpu.get("preparation_audit_sha256") != hashes["attention_prepare_audit_sha256"]):
        raise ValueError("completed attention CPU/source lineage differs")
    wrapper = read(paths["attention_cpu_wrapper_done_sha256"])
    if (wrapper.get("tasks") != ["tokenizer-checkpoints", "decode"]
            or any(type(read(paths[key]).get("exit_code")) is not int
                   or read(paths[key])["exit_code"] != 0 for key in (
                       "attention_cpu_wrapper_done_sha256", "attention_cpu_tokenizer_exit_sha256",
                       "attention_cpu_decode_exit_sha256"))):
        raise ValueError("completed attention CPU terminal exits differ")
    if (root / "attention-response-evaluation-v1/final").exists():
        raise ValueError("unexpected attention final artifacts")


def _check_record_order_alignment_evidence(
    root: Path, paths: dict[str, Path], hashes: dict[str, str]
) -> None:
    audit = read(paths["record_order_audit_sha256"])
    config = read(paths["record_order_config_sha256"])
    trained = read(paths["record_order_train_done_sha256"])
    prepared = read(root / "record-order-v1/prepare/DONE.json")
    expected = {
        "campaign": "record-order-evaluation-v2", "protocol_valid": True,
        "scientific_acceptance_passed": False, "verdict": "REJECTED.json",
        "raw_rows": 3840, "cases": 256, "selected_adaptation_step": 96,
        "candidate_train_done_sha256": hashes["record_order_train_done_sha256"],
        "record_order_augmentations_sha256": hashes["record_order_augmentations_sha256"],
        "record_order_augmentation_audit_sha256": hashes["record_order_augmentation_audit_sha256"],
    }
    if (hashes["record_order_audit_sha256"] != "1ef88650fffb6849da27e15b02c78a8de4386e4be36278ada97f6cb1035e3f88"
            or hashes["record_order_config_sha256"] != "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5"
            or any(audit.get(key) != value or type(audit.get(key)) is not type(value) for key, value in expected.items())
            or trained.get("updates") != 128
            or trained.get("checkpoint_sha256", {}).get("step-00096.pt") != audit.get("selected_checkpoint_sha256")
            or prepared.get("schedule_sha256") != hashes["record_order_schedule_sha256"]
            or hashes["record_order_schedule_sha256"] != hashes["neighbor_margin_schedule_sha256"]
            or any(record.get(field) != hashes[field] for record in (config, prepared) for field in
                   ("record_order_augmentations_sha256", "record_order_augmentation_audit_sha256"))):
        raise ValueError("completed record-order rejection/preparation differs")
    supervisor_path = root / "record-order-evaluation-v2-development-supervisor.json"
    supervisor = read(supervisor_path)
    terminal = read(root / "record-order-evaluation-v2-development-exit.json")
    development_done = root / "record-order-evaluation-v2/development/DONE.json"
    wrapper = root / "completed-record-order-cpu-audit-run-v2/DONE.json"
    if (sha(supervisor_path) != "53e86dfddb750858e64b082d52e0e0d5ee37a729d67442553fb3630aa3e54cf5"
            or supervisor.get("status") != "development_rejected"
            or supervisor.get("completed") != [terminal]
            or type(terminal.get("exit_code")) is not int or terminal["exit_code"] != 2
            or terminal.get("done_sha256") != sha(development_done)
            or sha(wrapper) != "314a69f6c539c87ba7ef17343570b2448fbab95727c6d69d7c8f7ffd06aeb676"
            or read(wrapper).get("exit_code") != 0):
        raise ValueError("record-order terminal development/CPU completion differs")
    result = read(paths["alignment_identifiability_result_sha256"])
    done = read(paths["alignment_identifiability_done_sha256"])
    if (hashes["alignment_identifiability_result_sha256"] != "97c2d22d1da8d0b40ac7b974ab5e25ecca18a9cf8c4a2c445a361a60fc5025ec"
            or hashes["alignment_identifiability_done_sha256"] != "b71f290c62260421e837e573f17201b12da4c773b660efc0ce0368c4afb694bf"
            or done.get("status") != "complete"
            or done.get("result_sha256") != hashes["alignment_identifiability_result_sha256"]
            or result.get("prefix_counts") != {"train": 512, "development": 64}
            or result.get("query_counts") != {"train": 4096, "development": 512}
            or any(result.get(field) is not False for field in ("cuda_initialized", "model_parameters_loaded",
                   "checkpoint_payloads_loaded", "final_data_bytes_read", "private_payloads_emitted"))
            or any(record.get("schema_version") != "scale72-alignment-identifiability/v1"
                   or record.get("validation_passed") is not True or record.get("cpu_only") is not True
                   or record.get("source_manifest_sha256") != "6d927b86f7e86afdd12080d6f6bec604e965cb49fa878b6694fe0848f419aeac"
                   for record in (result, done))
            or result.get("bindings", {}).get("artifact_sha256", {}).get(
                "record-order-evaluation-v2/independent-development-validation.json") != hashes["record_order_audit_sha256"]):
        raise ValueError("completed alignment diagnostic lineage differs")
    for campaign in ("record-order-evaluation-v2", CAMPAIGN):
        forbidden = [root / campaign / "final"] + [root / f"{campaign}-final{suffix}" for suffix in
                     ("-supervisor.json", "-exit.json", "-FAILED.json", ".log", "-supervisor.log",
                      "-launch.json", "-launch-reserved.json", "-launch-FAILED.json")]
        if any(path.exists() for path in forbidden):
            raise ValueError("unexpected record-order/candidate final artifact")


def _check_prior_preparation_bytes(
    root: Path, schedule: Path, augmentations: Path, aggregate: Path,
) -> dict[str, str]:
    paths = {
        "record_order_schedule_sha256": (schedule, root / "record-order-v1/prepare/schedule.json"),
        "record_order_augmentations_sha256": (augmentations, root / "record-order-v1/prepare/record-order-augmentations.json"),
        "record_order_augmentation_audit_sha256": (aggregate, root / "record-order-v1/prepare/record-order-augmentation-audit.json"),
    }
    if any(current.read_bytes() != previous.read_bytes() for current, previous in paths.values()):
        raise ValueError("prior record-order schedule/augmentation bytes changed")
    return {field: sha(previous) for field, (_, previous) in paths.items()}


def _check_config_delta(
    root: Path, config: dict[str, Any], policy_path: Path,
    negatives_path: Path, negative_audit_path: Path,
) -> dict[str, Any]:
    """Permit only the exact config delta from the immutable record-order run."""
    prior_path = root / "record-order-v1/config.json"
    prior_sha = sha(prior_path)
    if prior_sha != "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5":
        raise ValueError("normalized comparison predecessor config hash differs")
    prior = read(prior_path)
    changed = {
        "schema_version": "scale72-hardest-record-color/v1",
        "candidate": CAMPAIGN,
        "objective_policy": OBJECTIVE_POLICY,
        "policy_path": str(policy_path),
        "policy_sha256": sha(policy_path),
    }
    added = {
        "hardest_color_negatives_sha256": sha(negatives_path),
        "hardest_color_negative_audit_sha256": sha(negative_audit_path),
    }
    removed = {"neighbor_negatives_sha256", "neighbor_negative_audit_sha256"}
    if (not isinstance(prior, dict) or not isinstance(config, dict)
            or not (set(changed) | removed) <= set(prior) or set(added) & set(prior)
            or set(config) != (set(prior) - removed) | set(added)):
        raise ValueError("normalized comparison config keys differ")
    expected = {**prior, **changed, **added}
    for key in removed:
        del expected[key]
    # JSON serialization also distinguishes nested booleans, integers and floats.
    for key, value in expected.items():
        if json.dumps(config[key], sort_keys=True, allow_nan=False) != json.dumps(
            value, sort_keys=True, allow_nan=False
        ):
            raise ValueError("normalized comparison config value differs: " + key)
    unchanged = {key: value for key, value in prior.items() if key not in set(changed) | removed}
    return {
        "prior_config_sha256": prior_sha,
        "changed_keys": sorted(changed),
        "added_keys": sorted(added),
        "removed_keys": sorted(removed),
        "unchanged_config_sha256": hash_json(unchanged),
        "all_other_keys_and_values_identical": True,
    }


def audit(root: Path) -> dict[str, Any]:
    campaign = root / CAMPAIGN
    source_dir = root / SOURCE
    config_path = campaign / "config.json"
    schedule_path = campaign / "prepare/schedule.json"
    done_path = campaign / "prepare/DONE.json"
    policy_path = source_dir / "policy.json"
    trainer_path = source_dir / "train_hardest_record_color_v1.py"
    objective_path = source_dir / "hardest_record_color_objective_v1.py"
    plan_path = source_dir / "dev-next-iteration-analysis-v13.md"
    rationale_path = source_dir / "dev-next-iteration-analysis-v13.md"
    negatives_path = campaign / "prepare/hardest-color-negatives.json"
    negative_audit_path = campaign / "prepare/hardest-color-negative-audit.json"
    augmentations_path = campaign / "prepare/record-order-augmentations.json"
    augmentation_audit_path = campaign / "prepare/record-order-augmentation-audit.json"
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
        augmentations_path,
        augmentation_audit_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if (campaign / "development").exists() or (campaign / "final").exists():
        raise ValueError("preparation audit cannot follow development or final evaluation")
    config, schedule, done, policy = map(read, (config_path, schedule_path, done_path, policy_path))
    completed_evidence = check_completed_evidence(root, policy)
    config_comparison = _check_config_delta(root, config, policy_path, negatives_path, negative_audit_path)
    _check_parent_initialization(root, policy, config)
    if (
        config.get("schema_version") != "scale72-hardest-record-color/v1"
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
        or policy.get("schema_version") != "scale72-hardest-record-color-policy/v1"
        or policy.get("candidate") != CAMPAIGN
        or policy.get("source_version") != SOURCE
        or config.get("lr") != 3.75e-6
        or config.get("optimizer_policy") != {
            "name": "AdamW", "lr": 3.75e-6, "eps": 1e-6,
            "weight_decay": 0.001, "foreach": False,
        }
        or config.get("objective_policy") != OBJECTIVE_POLICY
        or config.get("candidate") != CAMPAIGN
        or config.get("adaptive_candidate") is not True
        or config.get("causal_length_claim") is not False
        or config.get("development_or_final_evaluated") is not False
        or policy.get("objective") != OBJECTIVE_POLICY
        or policy.get("augmentation") != AUGMENTATION_POLICY
        or policy.get("training_data_policy") != TRAINING_DATA_POLICY
        or config.get("augmentation") != AUGMENTATION_POLICY
        or done.get("augmentation") != AUGMENTATION_POLICY
        or any(done.get(key) != value or type(done.get(key)) is not type(value)
               for key, value in {
                   "unique_factual_identities": 256, "contexts_per_update": 4,
                   "questions_per_update": 32, "supervised_tokens_per_update": 64,
                   "total_contexts": 512, "total_questions": 4096, "total_supervised_tokens": 8192,
               }.items())
        or config.get("hardest_color_negatives_sha256") != sha(negatives_path)
        or config.get("hardest_color_negative_audit_sha256") != sha(negative_audit_path)
        or done.get("hardest_color_negatives_sha256") != sha(negatives_path)
        or done.get("hardest_color_negative_audit_sha256") != sha(negative_audit_path)
        or any(record.get(field) != sha(path) for record in (config, done)
               for field, path in (
                   ("record_order_augmentations_sha256", augmentations_path),
                   ("record_order_augmentation_audit_sha256", augmentation_audit_path),
               ))
    ):
        raise ValueError("preparation provenance differs")
    prior_preparation = _check_prior_preparation_bytes(root, schedule_path, augmentations_path, augmentation_audit_path)
    assignment_seed = config.get("assignment_seed")
    order_seed = config.get("order_seed")
    if (
        type(assignment_seed) is not int
        or type(order_seed) is not int
        or assignment_seed == order_seed
        or assignment_seed != 202610041
        or order_seed != 202610042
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
        or sha(production_manifest) != PRODUCTION_MANIFEST_SHA256
        or any(sha(root / "src-v10" / name) != digest
               for name, digest in read(production_manifest)["files"].items())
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
    augmentation_records: list[dict[str, Any]] = []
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
        permutation, draws = _permutation_record(identities[0])
        contexts = _rebuild_contexts(item, permutation, source, target, scale72, data)
        measurements = [_check_context(context, source, target, data, scale, eos)
                        for context in contexts]
        if len({(src, tgt) for src, tgt, _ in measurements}) != 1:
            raise ValueError("original/permuted/counterfactual context lengths differ")
        for index, context in enumerate(contexts):
            expected_identities = identities if index % 2 == 0 else identities[::-1]
            if [data.identity(context["prefix"]), data.identity(context["wrong_prefix"])] != expected_identities:
                raise ValueError("permuted factual identity differs")
        original_source, original_target, _ = measurements[0]
        swapped_target = measurements[1][1]
        if not length <= original_target < length + 16:
            raise ValueError("record-order assigned length bucket differs")
        if item.get("actual_target_tokens") != original_target or item.get(
            "counterfactual_target_tokens"
        ) != swapped_target:
            raise ValueError("schedule token counts differ")
        identity_pairs.append(identities)
        source_ranges[length].append(original_source)
        target_ranges[length].append(original_target)
        label_hash_rows.append([base_id, *[labels for _, _, labels in measurements]])
        augmentation_records.append(_augmentation_record(item, contexts, permutation, draws))
        for context_name, context in zip(CONTEXTS, contexts, strict=True):
            record, collisions = _hardest_context_record(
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
    if read(augmentations_path) != augmentation_records:
        raise ValueError("prepared record-order augmentation records differ")
    expected_augmentation_audit = {
        "schema_version": "scale72-record-order-augmentation-audit/v1",
        "cpu_only": True, "augmentation_seed": AUGMENTATION_SEED,
        "updates": ROWS, "total_contexts": ROWS * 4,
        "questions": ROWS * 32, "supervised_tokens": ROWS * 64,
        "unique_base_ids": ROWS, "unique_factual_identities": ROWS * 2,
        "records_per_context": 8, "fixed_positions": 0,
        "preserved_directed_adjacencies": 0, "non_fact_bytes_preserved": True,
        "qa_mapping_preserved": True, "source_target_token_geometry_preserved": True,
        "permutation_draws": {
            "min": min(record["permutation_draws"] for record in augmentation_records),
            "max": max(record["permutation_draws"] for record in augmentation_records),
        },
        "augmentation_records_sha256": hash_json(augmentation_records),
        "record_order_augmentations_sha256": sha(augmentations_path),
        "development_or_final_text_used": False, "captures_persisted": False,
    }
    if read(augmentation_audit_path) != expected_augmentation_audit:
        raise ValueError("prepared record-order augmentation aggregate differs")
    if negative_contexts != read(negatives_path):
        raise ValueError("prepared hardest-color-negative records differ")
    expected_negative_audit = _negative_audit(negative_contexts, sha(negatives_path))
    if read(negative_audit_path) != expected_negative_audit:
        raise ValueError("prepared hardest-color-negative aggregate differs")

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
        "completed_predecessor_evidence_sha256": completed_evidence,
        "record_order_config_comparison": config_comparison,
        "prior_record_order_preparation_sha256": prior_preparation,
        "prior_schedule_and_augmentation_byte_identity": True,
        "all_record_colors_checked_per_suffix": True,
        "gold_excluded_from_candidates": True,
        "candidate_token_ids_sorted_unique": True,
        "trainer_sha256": sha(trainer_path),
        "objective_sha256": sha(objective_path),
        "plan_sha256": sha(plan_path),
        "rationale_sha256": sha(rationale_path),
        "hardest_color_negatives_sha256": sha(negatives_path),
        "hardest_color_negative_audit_sha256": sha(negative_audit_path),
        "record_order_augmentations_sha256": sha(augmentations_path),
        "record_order_augmentation_audit_sha256": sha(augmentation_audit_path),
        "augmentation_records_sha256": hash_json(augmentation_records),
        "augmentation_policy_sha256": hash_json(AUGMENTATION_POLICY),
        "augmentation_seed": AUGMENTATION_SEED,
        "permutations_checked": ROWS,
        "fixed_positions": 0, "preserved_directed_adjacencies": 0,
        "non_fact_bytes_preserved": True, "qa_mapping_preserved": True,
        "source_target_token_geometry_preserved": True,
        "context_order": list(CONTEXTS), "contexts_per_update": 4,
        "equal_context_weight": 0.25,
        "negative_records_sha256": hash_json(negative_contexts),
        "total_contexts": len(negative_contexts),
        "eligible_questions": expected_negative_audit["eligible_questions"],
        "total_negatives": expected_negative_audit["total_negatives"],
        "min_negatives": expected_negative_audit["min_negatives"],
        "max_negatives": expected_negative_audit["max_negatives"],
        "minimum_eligible_per_context": expected_negative_audit[
            "min_eligible_per_context"
        ],
        "maximum_eligible_per_context": expected_negative_audit[
            "max_eligible_per_context"
        ],
        "contexts_without_eligible_questions": expected_negative_audit[
            "contexts_without_eligible_questions"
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
        "questions_per_update": 32,
        "supervised_tokens_per_update": 64,
        "total_questions": ROWS * 32,
        "total_supervised_tokens": ROWS * 64,
        "production_teacher_forcing_supervision_checked": True,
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
        or done.get("hardest_color_negatives_sha256") != result["hardest_color_negatives_sha256"]
        or done.get("hardest_color_negative_audit_sha256")
        != result["hardest_color_negative_audit_sha256"]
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
