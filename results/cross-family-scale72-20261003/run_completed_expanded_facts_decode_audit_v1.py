"""CPU-only generated-token decode audit for expanded-facts evaluation."""

from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
import sys
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
TRAIN = "expanded-facts-v1"
EVALUATION = "expanded-facts-evaluation-v1"
AUDIT_SOURCE = "completed-expanded-facts-audit-src-v1"
AUDIT_FILES = {
    "run_completed_expanded_facts_audits_v1.py",
    "run_completed_expanded_facts_decode_audit_v1.py",
}
STEPS = (0, 128, 256, 384, 512)
TIMING_ARMS = ("native", "dense", "sparse")
CONTROL_ARMS = (
    "split_native",
    "wrong_source",
    "wrong_native",
    "source_zero",
    "target_zero",
    "no_context",
)
PRIMARY_ARMS = {"native", "dense", "sparse"}
EXPECTED_ARM_COUNTS = Counter(
    {
        "native": 3,
        "dense": 3,
        "sparse": 3,
        "split_native": 1,
        "wrong_source": 1,
        "wrong_native": 1,
        "source_zero": 1,
        "target_zero": 1,
        "no_context": 1,
    }
)


def rotated_order(repeat: int, case_index: int) -> tuple[str, ...]:
    offset = (repeat + case_index) % len(TIMING_ARMS)
    return TIMING_ARMS[offset:] + TIMING_ARMS[:offset]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def normalized(value: str) -> str:
    return value.casefold().strip().strip(". !\n")


def eos_ids(generation_config: dict[str, Any]) -> set[int]:
    value = generation_config.get("eos_token_id")
    values = (
        [value] if isinstance(value, int) and (not isinstance(value, bool)) else value
    )
    if (
        not isinstance(values, list)
        or not values
        or any(
            (
                isinstance(item, bool) or not isinstance(item, int) or item < 0
                for item in values
            )
        )
    ):
        raise ValueError("target terminal EOS IDs differ")
    return set(values)


def _audit_helper(root: Path) -> Any:
    helper = Path(__file__).with_name("run_completed_expanded_facts_audits_v1.py")
    directory = helper.resolve().parent
    manifest = read(directory / "deployment-manifest.json")
    if (
        helper.resolve() != helper
        or directory != root / AUDIT_SOURCE
        or set(path.name for path in directory.iterdir())
        != AUDIT_FILES | {"deployment-manifest.json"}
        or manifest.get("version") != AUDIT_SOURCE
        or set(manifest.get("files", {})) != AUDIT_FILES
        or any(
            (
                (directory / name).resolve() != directory / name
                or digest(directory / name) != expected
                for name, expected in manifest["files"].items()
            )
        )
    ):
        raise ValueError("completed expanded audit source differs")
    spec = importlib.util.spec_from_file_location(
        "length_adaptation_completed_audits", helper
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import completed-audit admission helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _terminal_evaluation(root: Path) -> dict[str, Any]:
    return _audit_helper(root).terminal_evaluation(root)


def audit_rows(
    tokenizer: Any,
    *,
    rows_path: Path,
    cases_path: Path,
    expected_stage: str,
    checkpoint_sha256: str,
    terminal_ids: set[int],
    expected_cases: int = 256,
) -> dict[str, Any]:
    rows, cases = (jsonl(rows_path), read(cases_path))
    if (
        len(rows) != expected_cases * 15
        or not isinstance(cases, list)
        or len(cases) != expected_cases
    ):
        raise ValueError("paired generated-row geometry differs")
    case_by_id = {case["id"]: case for case in cases}
    if len(case_by_id) != expected_cases:
        raise ValueError("paired case IDs differ")
    grouped: dict[str, list[dict[str, Any]]] = {case_id: [] for case_id in case_by_id}
    terminated_count = correct_count = counterfactual_count = 0
    sequence = hashlib.sha256()
    expected_product: list[tuple[str, int, int, str, str]] = []
    for case_index, case in enumerate(cases):
        for repeat in range(3):
            expected_product.extend(
                (
                    (
                        case["id"],
                        repeat,
                        order_index,
                        arm,
                        "outer_boundary_cold_source_first_logit",
                    )
                    for order_index, arm in enumerate(rotated_order(repeat, case_index))
                )
            )
        expected_product.extend(
            (
                (
                    case["id"],
                    0,
                    len(TIMING_ARMS) + index,
                    arm,
                    "quality_control_instrumented",
                )
                for index, arm in enumerate(CONTROL_ARMS)
            )
        )
    actual_product = [
        (
            row.get("case"),
            row.get("repeat"),
            row.get("order_index"),
            row.get("arm"),
            row.get("measurement"),
        )
        for row in rows
    ]
    if actual_product != expected_product:
        raise ValueError("paired arm/repeat/order product differs")
    for index, row in enumerate(rows):
        case_id = row.get("case")
        if not isinstance(case_id, str) or case_id not in case_by_id:
            raise ValueError(f"generated row has unknown case: {index}")
        case = case_by_id[case_id]
        grouped[case_id].append(row)
        ids = row.get("generated_ids")
        if (
            row.get("experiment_stage") != expected_stage
            or row.get("checkpoint_sha256") != checkpoint_sha256
            or row.get("gold") != case["answer"]
            or (row.get("counterfactual_gold") != case["wrong_answer"])
            or (not isinstance(ids, list))
            or any(
                (
                    isinstance(token, bool) or not isinstance(token, int) or token < 0
                    for token in ids
                )
            )
            or (row.get("generated_tokens") != ids)
            or terminal_ids.intersection(ids)
        ):
            raise ValueError("generated row provenance/token IDs differ")
        terminated = row.get("terminated")
        if not isinstance(terminated, bool):
            raise ValueError("generated termination flag differs")
        if terminated:
            if len(ids) >= 8:
                raise ValueError("terminated row retained too many IDs")
            decode_forwards = len(ids)
            terminated_count += 1
        else:
            if len(ids) != 8:
                raise ValueError("unterminated row token count differs")
            decode_forwards = 7
        arm = row.get("arm")
        forwards = row.get("target_forward_lengths")
        base_forwards = 2 if arm == "split_native" else 1
        if (
            not isinstance(forwards, list)
            or len(forwards) != base_forwards + decode_forwards
            or any(
                (
                    isinstance(length, bool)
                    or not isinstance(length, int)
                    or length <= 0
                    for length in forwards
                )
            )
            or any((length != 1 for length in forwards[base_forwards:]))
            or isinstance(row.get("first_result_cache_tokens"), bool)
            or (not isinstance(row.get("first_result_cache_tokens"), int))
            or isinstance(row.get("final_cache_tokens"), bool)
            or (not isinstance(row.get("final_cache_tokens"), int))
            or (
                row["final_cache_tokens"]
                != row["first_result_cache_tokens"] + decode_forwards
            )
        ):
            raise ValueError("generated forward/cache trace differs")
        decoded = tokenizer.decode(ids, skip_special_tokens=True).strip()
        expected_correct = terminated and normalized(decoded) == normalized(
            case["answer"]
        )
        expected_counterfactual = terminated and normalized(decoded) == normalized(
            case["wrong_answer"]
        )
        if (
            row.get("answer") != decoded
            or row.get("correct") is not expected_correct
            or row.get("counterfactual_correct") is not expected_counterfactual
        ):
            raise ValueError("decoded answer/correctness differs")
        correct_count += int(expected_correct)
        counterfactual_count += int(expected_counterfactual)
        sequence.update(
            json.dumps(
                [case_id, arm, row.get("repeat"), ids, decoded, terminated],
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode()
        )
    for case_id, case_rows in grouped.items():
        if (
            len(case_rows) != 15
            or Counter((row["arm"] for row in case_rows)) != EXPECTED_ARM_COUNTS
        ):
            raise ValueError(f"paired arm product differs: {case_id}")
        for row in case_rows:
            repeat = row.get("repeat")
            expected_repeats = {0, 1, 2} if row["arm"] in PRIMARY_ARMS else {0}
            if type(repeat) is not int or repeat not in expected_repeats:
                raise ValueError("paired repeat product differs")
    return {
        "rows": len(rows),
        "cases": len(cases),
        "rows_per_case": 15,
        "terminated_rows": terminated_count,
        "correct_rows": correct_count,
        "counterfactual_correct_rows": counterfactual_count,
        "decoded_row_sequence_sha256": sequence.hexdigest(),
        "rows_sha256": digest(rows_path),
        "cases_sha256": digest(cases_path),
        "all_answers_redecoded_exactly": True,
        "all_correctness_recomputed": True,
        "no_terminal_eos_ids_retained": True,
        "termination_trace_geometry_valid": True,
    }


def audit_selection_products(
    tokenizer: Any,
    *,
    development: Path,
    selection: dict[str, Any],
    terminal_ids: set[int],
    checkpoint_dir: Path,
    checkpoint_sha256: dict[str, str],
    terminal_products: dict[str, dict[str, str]],
) -> dict[str, Any]:
    candidates = selection.get("candidates")
    if not isinstance(candidates, list) or [
        item.get("step") for item in candidates
    ] != list(STEPS):
        raise ValueError("selection candidate schedule differs")
    if not isinstance(terminal_products, dict) or set(terminal_products) != {
        str(step) for step in STEPS
    }:
        raise ValueError("terminal selection product map differs")
    artifacts, decoded = ({}, 0)
    sequence = hashlib.sha256()
    for candidate in candidates:
        step = int(candidate["step"])
        expected_name = f"step-{step:05d}.pt"
        checkpoint = Path(candidate.get("checkpoint", ""))
        if (
            checkpoint != checkpoint_dir / expected_name
            or candidate.get("checkpoint_sha256")
            != checkpoint_sha256.get(expected_name)
            or (not checkpoint.is_file())
            or (digest(checkpoint) != candidate.get("checkpoint_sha256"))
        ):
            raise ValueError("selection candidate checkpoint binding differs")
        stem = f"selection-step-{step:05d}"
        rows_path = development / f"{stem}.jsonl"
        summary_path = development / f"{stem}.summary.json"
        if terminal_products[str(step)] != {
            "rows": digest(rows_path),
            "summary": digest(summary_path),
        }:
            raise ValueError(
                "selection products differ from terminal supervisor: " + str(step)
            )
        rows = jsonl(rows_path)
        if len(rows) != 512 or len({row.get("case") for row in rows}) != 512:
            raise ValueError("selection generated-row count differs")
        for row in rows:
            ids = row.get("generated_ids")
            terminated = row.get("terminated")
            if (
                row.get("arm") != "mapped"
                or not isinstance(ids, list)
                or any(
                    (
                        isinstance(token, bool)
                        or not isinstance(token, int)
                        or token < 0
                        for token in ids
                    )
                )
                or (row.get("generated_tokens") != ids)
                or terminal_ids.intersection(ids)
                or (not isinstance(terminated, bool))
                or (
                    "experiment_stage" in row
                    and row["experiment_stage"] != "development"
                )
                or (
                    "checkpoint_sha256" in row
                    and row["checkpoint_sha256"] != candidate["checkpoint_sha256"]
                )
            ):
                raise ValueError("selection generated IDs differ")
            decode_forwards = len(ids) if terminated else 7
            if len(ids) >= 8 if terminated else len(ids) != 8:
                raise ValueError("selection termination length differs")
            forwards = row.get("target_forward_lengths")
            if (
                not isinstance(forwards, list)
                or len(forwards) != 1 + decode_forwards
                or any((type(length) is not int or length <= 0 for length in forwards))
                or any((length != 1 for length in forwards[1:]))
                or (type(row.get("first_result_cache_tokens")) is not int)
                or (type(row.get("final_cache_tokens")) is not int)
                or (
                    row["final_cache_tokens"]
                    != row["first_result_cache_tokens"] + decode_forwards
                )
            ):
                raise ValueError("selection forward/cache trace differs")
            decoded_answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            if (
                row.get("answer") != decoded_answer
                or row.get("correct")
                is not (
                    terminated and normalized(decoded_answer) == normalized(row["gold"])
                )
                or row.get("counterfactual_correct")
                is not (
                    terminated
                    and normalized(decoded_answer)
                    == normalized(row["counterfactual_gold"])
                )
            ):
                raise ValueError("selection decoded answer differs")
            sequence.update(
                json.dumps(
                    [step, row["case"], ids, decoded_answer, terminated],
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode()
            )
            decoded += 1
        artifacts[rows_path.name] = digest(rows_path)
        artifacts[summary_path.name] = digest(summary_path)
    return {
        "checkpoints": len(candidates),
        "rows_per_checkpoint": 512,
        "total_rows": decoded,
        "artifact_sha256": artifacts,
        "decoded_row_sequence_sha256": sequence.hexdigest(),
        "all_answers_redecoded_exactly": True,
        "all_correctness_recomputed": True,
        "no_terminal_eos_ids_retained": True,
        "termination_trace_geometry_valid": True,
        "terminal_selection_products_sha256": terminal_products,
        "selector_provenance_caveat": "The frozen selector producer omits per-row experiment_stage and checkpoint_sha256. All five raw-row/summary products are hash-bound to the terminal development supervisor and verified candidate checkpoints; this is product-level provenance. Optional row provenance fields are checked for contradictions when present.",
    }


def model_bindings(
    root: Path, config: dict[str, Any]
) -> tuple[Path, dict[str, Any], set[int]]:
    public_path, staging_path = (
        root / "public-model-manifest.json",
        root / "staging-DONE.json",
    )
    public = read(public_path)
    if read(staging_path).get("models") != public:
        raise ValueError("staged public models differ")
    target = Path(config["target"])
    if public["target"]["path"] != str(target):
        raise ValueError("target model path differs")
    public_files = {item["file"]: item["sha256"] for item in public["target"]["files"]}
    bindings = {}
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
    ):
        actual = digest(target / name)
        if actual != public_files[name]:
            raise ValueError("target model/tokenizer file differs: " + name)
        bindings[name] = actual
    if "special_tokens_map.json" in public_files:
        actual = digest(target / "special_tokens_map.json")
        if actual != public_files["special_tokens_map.json"]:
            raise ValueError("target special-token map differs")
        bindings["special_tokens_map.json"] = actual
    return (
        target,
        {
            "public_model_manifest_sha256": digest(public_path),
            "staging_done_sha256": digest(staging_path),
            "target_path": str(target),
            "target_files_sha256": bindings,
        },
        eos_ids(read(target / "generation_config.json")),
    )


def audit_completed(root: Path, tokenizer: Any) -> dict[str, Any]:
    helper = _audit_helper(root)
    helper.require_evaluation_pin()
    helper.require_cpu_admission(root)
    admission = helper.terminal_evaluation(root)
    source_binding = helper.verify_audit_source(root)
    evaluation, train = (admission["evaluation"], root / TRAIN)
    config_path, done_path = (train / "config.json", train / "train/DONE.json")
    config, train_done = (read(config_path), read(done_path))
    augmentation_validation = helper.verify_expanded_preparation(root, config)
    completed_path = evaluation / "audits-v1/completed-cpu-audits.json"
    tokenizer_audit_path = evaluation / "audits-v1/development-tokenizer-audit.json"
    completed_cpu = read(completed_path)
    tokenizer_audit = read(tokenizer_audit_path)
    checkpoint_audit_path = evaluation / "audits-v1/checkpoint-hash-validation.json"
    checkpoint_audit = read(checkpoint_audit_path)
    cpu_reservation = evaluation / "audits-v1/completed-cpu-audits-RESERVED.json"
    if (evaluation / "audits-v1/completed-cpu-audits-FAILED.json").exists():
        raise ValueError("completed CPU audit has a failed attempt")
    for artifact in (completed_cpu, tokenizer_audit, checkpoint_audit):
        helper.exact(
            artifact.get("expanded_training_preparation_validation"),
            augmentation_validation,
            "completed CPU expanded preparation proof differs",
        )
        if any(
            (artifact.get(name) != value for name, value in source_binding.items())
        ) or artifact.get("attempt_reservation_sha256") != digest(cpu_reservation):
            raise ValueError("completed CPU audit source/reservation binding differs")
    training_preparation = completed_cpu.get("expanded_facts_training_preparation")
    if (
        completed_cpu.get("schema_version")
        != "scale72-expanded-facts-completed-cpu-audits/v1"
        or completed_cpu.get("validation_passed") is not True
        or completed_cpu.get("cpu_only") is not True
        or (completed_cpu.get("finite_frozen_checkpoint_state_verified") is not True)
        or (completed_cpu.get("final_completed") is not False)
        or (completed_cpu.get("final_supervisor_sha256") is not None)
        or (completed_cpu.get("final_data_bytes_read") is not False)
        or (
            completed_cpu.get("development_supervisor_sha256")
            != admission["development_receipt_sha256"]
        )
        or (
            completed_cpu.get("development_exit_sha256")
            != admission["development_exit_sha256"]
        )
        or (
            completed_cpu.get("checkpoint_hash_audit_sha256")
            != digest(checkpoint_audit_path)
        )
        or (completed_cpu.get("tokenizer_audit_sha256") != digest(tokenizer_audit_path))
        or (
            tokenizer_audit.get("schema_version")
            != "scale72-expanded-facts-development-tokenizer-audit/v1"
        )
        or (tokenizer_audit.get("validation_passed") is not True)
        or (
            tokenizer_audit.get("paired_rows_sha256")
            != digest(evaluation / "development/paired-rows.jsonl")
        )
        or (
            tokenizer_audit.get("cases_sha256")
            != digest(evaluation / "development/paired-cases.json")
        )
        or (checkpoint_audit.get("validation_passed") is not True)
        or (checkpoint_audit.get("checkpoint_payloads_transferred") is not False)
        or (checkpoint_audit.get("train_done_sha256") != digest(done_path))
        or (
            training_preparation
            != tokenizer_audit.get("expanded_facts_training_preparation")
        )
        or (not isinstance(training_preparation, dict))
        or (
            completed_cpu.get("hardest_color_negatives_sha256")
            != digest(train / "prepare/hardest-color-negatives.json")
        )
        or (
            completed_cpu.get("hardest_color_negative_audit_sha256")
            != digest(train / "prepare/hardest-color-negative-audit.json")
        )
        or (
            completed_cpu.get("record_order_augmentations_sha256")
            != augmentation_validation["record_order_augmentations_sha256"]
        )
        or (
            completed_cpu.get("record_order_augmentation_audit_sha256")
            != augmentation_validation["record_order_augmentation_audit_sha256"]
        )
        or (
            completed_cpu.get("augmentation_policy_sha256")
            != augmentation_validation["augmentation_policy_sha256"]
        )
    ):
        raise ValueError("expanded completed CPU audit binding differs")
    target, bindings, terminal_ids = model_bindings(root, config)
    selection_path = evaluation / "development/selection.json"
    selection = read(selection_path)
    checkpoint_sha = selection["checkpoint_sha256"]
    checkpoint = Path(selection["checkpoint"])
    if (
        checkpoint.parent != train / "train/checkpoints"
        or train_done.get("checkpoint_sha256", {}).get(checkpoint.name)
        != checkpoint_sha
        or digest(checkpoint) != checkpoint_sha
    ):
        raise ValueError("selected checkpoint differs")
    development = evaluation / "development"
    verdict_name = (
        "REJECTED.json"
        if admission["status"] == "development_rejected"
        else "ACCEPTED.json"
    )
    verdict_path = development / verdict_name
    verdict = read(verdict_path)
    if verdict.get("selection") != selection:
        raise ValueError("development verdict selection differs")
    terminal_key = (
        "development_rejection"
        if admission["status"] == "development_rejected"
        else "development_acceptance"
    )
    terminal_validation = admission["development_receipt"].get(terminal_key)
    if not isinstance(terminal_validation, dict):
        raise ValueError("terminal supervisor lacks selection product evidence")
    terminal_products = terminal_validation.get("selection_products_sha256")
    if not isinstance(terminal_products, dict):
        raise ValueError("terminal supervisor lacks selection product hash map")
    selection_products = audit_selection_products(
        tokenizer,
        development=development,
        selection=selection,
        terminal_ids=terminal_ids,
        checkpoint_dir=train / "train/checkpoints",
        checkpoint_sha256=train_done["checkpoint_sha256"],
        terminal_products=terminal_products,
    )
    stages = {
        "development": audit_rows(
            tokenizer,
            rows_path=development / "paired-rows.jsonl",
            cases_path=development / "paired-cases.json",
            expected_stage="development",
            checkpoint_sha256=checkpoint_sha,
            terminal_ids=terminal_ids,
        )
    }
    artifacts = {
        "config": digest(config_path),
        "train_done": digest(done_path),
        "selection": digest(selection_path),
        "development_verdict": digest(verdict_path),
        "selected_checkpoint": checkpoint_sha,
        "development_rows": digest(development / "paired-rows.jsonl"),
        "development_cases": digest(development / "paired-cases.json"),
        "development_done": digest(development / "DONE.json"),
        "development_supervisor": admission["development_receipt_sha256"],
        "development_exit": admission["development_exit_sha256"],
        "completed_cpu_audits": digest(completed_path),
        "development_tokenizer_audit": digest(tokenizer_audit_path),
        "checkpoint_hash_audit": digest(
            evaluation / "audits-v1/checkpoint-hash-validation.json"
        ),
        "hardest_color_negatives": digest(
            train / "prepare/hardest-color-negatives.json"
        ),
        "hardest_color_negative_audit": digest(
            train / "prepare/hardest-color-negative-audit.json"
        ),
        "record_order_augmentations": augmentation_validation[
            "record_order_augmentations_sha256"
        ],
        "record_order_augmentation_audit": augmentation_validation[
            "record_order_augmentation_audit_sha256"
        ],
    }
    artifacts.update(
        {
            key.removesuffix("_sha256"): augmentation_validation[key]
            for key in (
                *helper.ARTIFACTS,
                "registry_sha256",
                "registry_done_sha256",
                "prepare_done_sha256",
                "preparation_audit_sha256",
            )
        }
    )
    helper.require_cpu_admission(root)
    return {
        "schema_version": "scale72-expanded-facts-generated-token-decode-audit/v1",
        "campaign": EVALUATION,
        "supervisor_status": admission["status"],
        "validation_passed": True,
        "cpu_only": True,
        "final_completed": False,
        "final_supervisor_sha256": None,
        "final_data_bytes_read": False,
        "checkpoint_sha256": checkpoint_sha,
        "tokenizer": bindings,
        "terminal_eos_ids": sorted(terminal_ids),
        "selection_products": selection_products,
        "stages": stages,
        "artifact_sha256": artifacts,
        "target_tokenizer_loaded_local_files_only": True,
        "generated_ids_or_tensor_payloads_transferred": False,
        "eos_caveat": "The producer omits the terminal EOS ID from generated_ids. This audit verifies the recorded termination flag and exact forward/cache trace geometry; it cannot recover the omitted terminal ID from stored rows.",
        "target_path": str(target),
        "expanded_facts_training_preparation": training_preparation,
        "expanded_training_preparation_validation": augmentation_validation,
        "inherited_token_geometry_policy": {
            "schema_version": "scale72-expanded-facts-token-geometry-policy/v1",
            "source_version": "completed-expanded-facts-audit-src-v1",
            "frozen_evaluation_outputs_changed": False,
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    expected_output = root / EVALUATION / "audits-v1/generated-token-decode-audit.json"
    output = args.output.resolve() if args.output else expected_output
    if output != expected_output:
        raise ValueError(
            "decode audit output must be the canonical development audit artifact"
        )
    helper = _audit_helper(root)
    with helper.cpu_lock(root) as inode:
        admission = helper.terminal_evaluation(root)
        source_binding = helper.verify_audit_source(root)
        reservation = output.with_name("generated-token-decode-audit-RESERVED.json")
        failure = output.with_name("generated-token-decode-audit-FAILED.json")
        if any(path.exists() for path in (output, reservation, failure)):
            raise FileExistsError(
                "decode audit already attempted; preserve all evidence"
            )
        started = {
            "schema_version": "scale72-expanded-facts-decode-audit-attempt/v1",
            "status": "reserved",
            "campaign": EVALUATION,
            "cpu_only": True,
            "pid": os.getpid(),
            "started": time.time(),
            **source_binding,
            "development_supervisor_sha256": admission["development_receipt_sha256"],
            "lock_inode": inode,
        }
        write(reservation, started)
        try:
            config = read(root / TRAIN / "config.json")
            from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
            import torch

            if torch.cuda.is_initialized():
                raise RuntimeError("decode audit initialized CUDA")
            tokenizer = AutoTokenizer.from_pretrained(
                config["target"], local_files_only=True
            )
            result = audit_completed(root, tokenizer)
            helper.require_cpu_admission(root)
            if (
                helper.verify_audit_source(root) != source_binding
                or helper.terminal_evaluation(root) != admission
            ):
                raise ValueError(
                    "audit source or terminal development evidence changed during decode audit"
                )
            result.update(
                source_binding,
                attempt_reservation_sha256=digest(reservation),
                script_sha256=digest(Path(__file__)),
            )
            write(output, result)
            print(json.dumps({"validation_passed": True, "sha256": digest(output)}))
        except BaseException as error:
            write(
                failure,
                {
                    **started,
                    "status": "failed",
                    "finished": time.time(),
                    "error_type": type(error).__name__,
                    "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                },
            )
            raise


if __name__ == "__main__":
    main()
