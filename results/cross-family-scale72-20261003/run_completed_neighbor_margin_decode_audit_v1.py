"""CPU-only generated-token decode audit for neighbor-margin evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
TRAIN = "neighbor-margin-v1"
EVALUATION = "neighbor-margin-evaluation-v1"
STEPS = (0, 32, 64, 96, 128)
TIMING_ARMS = ("native", "dense", "sparse")
CONTROL_ARMS = (
    "split_native", "wrong_source", "wrong_native", "source_zero", "target_zero", "no_context",
)
PRIMARY_ARMS = {"native", "dense", "sparse"}
EXPECTED_ARM_COUNTS = Counter({
    "native": 3, "dense": 3, "sparse": 3, "split_native": 1,
    "wrong_source": 1, "wrong_native": 1, "source_zero": 1,
    "target_zero": 1, "no_context": 1,
})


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
    values = [value] if isinstance(value, int) and not isinstance(value, bool) else value
    if (
        not isinstance(values, list)
        or not values
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in values)
    ):
        raise ValueError("target terminal EOS IDs differ")
    return set(values)


def _terminal_evaluation(root: Path) -> dict[str, Any]:
    helper = Path(__file__).with_name("run_completed_neighbor_margin_audits_v1.py")
    spec = importlib.util.spec_from_file_location("length_adaptation_completed_audits", helper)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import completed-audit admission helper")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.terminal_evaluation(root)


def audit_rows(
    tokenizer: Any, *, rows_path: Path, cases_path: Path, expected_stage: str,
    checkpoint_sha256: str, terminal_ids: set[int], expected_cases: int = 256,
) -> dict[str, Any]:
    rows, cases = jsonl(rows_path), read(cases_path)
    if len(rows) != expected_cases * 15 or not isinstance(cases, list) or len(cases) != expected_cases:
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
                (case["id"], repeat, order_index, arm, "outer_boundary_cold_source_first_logit")
                for order_index, arm in enumerate(rotated_order(repeat, case_index))
            )
        expected_product.extend(
            (case["id"], 0, len(TIMING_ARMS) + index, arm, "quality_control_instrumented")
            for index, arm in enumerate(CONTROL_ARMS)
        )
    actual_product = [
        (row.get("case"), row.get("repeat"), row.get("order_index"), row.get("arm"),
         row.get("measurement"))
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
            or row.get("counterfactual_gold") != case["wrong_answer"]
            or not isinstance(ids, list)
            or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in ids)
            or row.get("generated_tokens") != ids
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
            or any(isinstance(length, bool) or not isinstance(length, int) or length <= 0
                   for length in forwards)
            or any(length != 1 for length in forwards[base_forwards:])
            or isinstance(row.get("first_result_cache_tokens"), bool)
            or not isinstance(row.get("first_result_cache_tokens"), int)
            or isinstance(row.get("final_cache_tokens"), bool)
            or not isinstance(row.get("final_cache_tokens"), int)
            or row["final_cache_tokens"] != row["first_result_cache_tokens"] + decode_forwards
        ):
            raise ValueError("generated forward/cache trace differs")
        decoded = tokenizer.decode(ids, skip_special_tokens=True).strip()
        expected_correct = terminated and normalized(decoded) == normalized(case["answer"])
        expected_counterfactual = (
            terminated and normalized(decoded) == normalized(case["wrong_answer"])
        )
        if (
            row.get("answer") != decoded
            or row.get("correct") is not expected_correct
            or row.get("counterfactual_correct") is not expected_counterfactual
        ):
            raise ValueError("decoded answer/correctness differs")
        correct_count += int(expected_correct)
        counterfactual_count += int(expected_counterfactual)
        sequence.update(json.dumps(
            [case_id, arm, row.get("repeat"), ids, decoded, terminated],
            separators=(",", ":"), ensure_ascii=False,
        ).encode())
    for case_id, case_rows in grouped.items():
        if len(case_rows) != 15 or Counter(row["arm"] for row in case_rows) != EXPECTED_ARM_COUNTS:
            raise ValueError(f"paired arm product differs: {case_id}")
        for row in case_rows:
            repeat = row.get("repeat")
            expected_repeats = {0, 1, 2} if row["arm"] in PRIMARY_ARMS else {0}
            if type(repeat) is not int or repeat not in expected_repeats:
                raise ValueError("paired repeat product differs")
    return {
        "rows": len(rows), "cases": len(cases), "rows_per_case": 15,
        "terminated_rows": terminated_count, "correct_rows": correct_count,
        "counterfactual_correct_rows": counterfactual_count,
        "decoded_row_sequence_sha256": sequence.hexdigest(),
        "rows_sha256": digest(rows_path), "cases_sha256": digest(cases_path),
        "all_answers_redecoded_exactly": True, "all_correctness_recomputed": True,
        "no_terminal_eos_ids_retained": True, "termination_trace_geometry_valid": True,
    }


def audit_selection_products(
    tokenizer: Any, *, development: Path, selection: dict[str, Any], terminal_ids: set[int],
    checkpoint_dir: Path, checkpoint_sha256: dict[str, str],
) -> dict[str, Any]:
    candidates = selection.get("candidates")
    if not isinstance(candidates, list) or [item.get("step") for item in candidates] != list(STEPS):
        raise ValueError("selection candidate schedule differs")
    artifacts, decoded = {}, 0
    sequence = hashlib.sha256()
    for candidate in candidates:
        step = int(candidate["step"])
        expected_name = f"step-{step:05d}.pt"
        checkpoint = Path(candidate.get("checkpoint", ""))
        if (
            checkpoint != checkpoint_dir / expected_name
            or candidate.get("checkpoint_sha256") != checkpoint_sha256.get(expected_name)
            or not checkpoint.is_file()
            or digest(checkpoint) != candidate.get("checkpoint_sha256")
        ):
            raise ValueError("selection candidate checkpoint binding differs")
        stem = f"selection-step-{step:05d}"
        rows_path = development / f"{stem}.jsonl"
        summary_path = development / f"{stem}.summary.json"
        rows = jsonl(rows_path)
        if len(rows) != 512 or len({row.get("case") for row in rows}) != 512:
            raise ValueError("selection generated-row count differs")
        for row in rows:
            ids = row.get("generated_ids")
            terminated = row.get("terminated")
            if (
                row.get("arm") != "mapped"
                or not isinstance(ids, list)
                or any(isinstance(token, bool) or not isinstance(token, int) or token < 0
                       for token in ids)
                or row.get("generated_tokens") != ids
                or terminal_ids.intersection(ids)
                or not isinstance(terminated, bool)
            ):
                raise ValueError("selection generated IDs differ")
            decode_forwards = len(ids) if terminated else 7
            if (len(ids) >= 8 if terminated else len(ids) != 8):
                raise ValueError("selection termination length differs")
            forwards = row.get("target_forward_lengths")
            if (
                not isinstance(forwards, list)
                or len(forwards) != 1 + decode_forwards
                or any(type(length) is not int or length <= 0 for length in forwards)
                or any(length != 1 for length in forwards[1:])
                or type(row.get("first_result_cache_tokens")) is not int
                or type(row.get("final_cache_tokens")) is not int
                or row["final_cache_tokens"] != row["first_result_cache_tokens"] + decode_forwards
            ):
                raise ValueError("selection forward/cache trace differs")
            decoded_answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            if (
                row.get("answer") != decoded_answer
                or row.get("correct") is not (
                    terminated and normalized(decoded_answer) == normalized(row["gold"])
                )
                or row.get("counterfactual_correct") is not (
                    terminated and normalized(decoded_answer)
                    == normalized(row["counterfactual_gold"])
                )
            ):
                raise ValueError("selection decoded answer differs")
            sequence.update(json.dumps(
                [step, row["case"], ids, decoded_answer, terminated],
                separators=(",", ":"), ensure_ascii=False,
            ).encode())
            decoded += 1
        artifacts[rows_path.name] = digest(rows_path)
        artifacts[summary_path.name] = digest(summary_path)
    return {
        "checkpoints": len(candidates), "rows_per_checkpoint": 512,
        "total_rows": decoded, "artifact_sha256": artifacts,
        "decoded_row_sequence_sha256": sequence.hexdigest(),
        "all_answers_redecoded_exactly": True, "all_correctness_recomputed": True,
        "no_terminal_eos_ids_retained": True, "termination_trace_geometry_valid": True,
    }


def model_bindings(root: Path, config: dict[str, Any]) -> tuple[Path, dict[str, Any], set[int]]:
    public_path, staging_path = root / "public-model-manifest.json", root / "staging-DONE.json"
    public = read(public_path)
    if read(staging_path).get("models") != public:
        raise ValueError("staged public models differ")
    target = Path(config["target"])
    if public["target"]["path"] != str(target):
        raise ValueError("target model path differs")
    public_files = {item["file"]: item["sha256"] for item in public["target"]["files"]}
    bindings = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                 "generation_config.json"):
        actual = digest(target / name)
        if actual != public_files[name]:
            raise ValueError("target model/tokenizer file differs: " + name)
        bindings[name] = actual
    if "special_tokens_map.json" in public_files:
        actual = digest(target / "special_tokens_map.json")
        if actual != public_files["special_tokens_map.json"]:
            raise ValueError("target special-token map differs")
        bindings["special_tokens_map.json"] = actual
    return target, {
        "public_model_manifest_sha256": digest(public_path),
        "staging_done_sha256": digest(staging_path), "target_path": str(target),
        "target_files_sha256": bindings,
    }, eos_ids(read(target / "generation_config.json"))


def audit_completed(root: Path, tokenizer: Any) -> dict[str, Any]:
    admission = _terminal_evaluation(root)
    evaluation, train = admission["evaluation"], root / TRAIN
    config_path, done_path = train / "config.json", train / "train/DONE.json"
    config, train_done = read(config_path), read(done_path)
    completed_path = evaluation / "audits-v1/completed-cpu-audits.json"
    tokenizer_audit_path = evaluation / "audits-v1/development-tokenizer-audit.json"
    completed_cpu = read(completed_path)
    tokenizer_audit = read(tokenizer_audit_path)
    training_preparation = completed_cpu.get("neighbor_margin_training_preparation")
    if (
        completed_cpu.get("schema_version")
        != "scale72-neighbor-margin-completed-cpu-audits/v1"
        or completed_cpu.get("validation_passed") is not True
        or completed_cpu.get("cpu_only") is not True
        or completed_cpu.get("tokenizer_audit_sha256") != digest(tokenizer_audit_path)
        or tokenizer_audit.get("schema_version")
        != "scale72-neighbor-margin-development-tokenizer-audit/v1"
        or tokenizer_audit.get("validation_passed") is not True
        or training_preparation != tokenizer_audit.get("neighbor_margin_training_preparation")
        or not isinstance(training_preparation, dict)
        or completed_cpu.get("neighbor_negatives_sha256")
        != digest(train / "prepare/neighbor-negatives.json")
        or completed_cpu.get("neighbor_negative_audit_sha256")
        != digest(train / "prepare/neighbor-negative-audit.json")
    ):
        raise ValueError("neighbor-margin completed CPU audit binding differs")
    target, bindings, terminal_ids = model_bindings(root, config)
    selection_path = evaluation / "development/selection.json"
    selection = read(selection_path)
    checkpoint_sha = selection["checkpoint_sha256"]
    checkpoint = Path(selection["checkpoint"])
    if (
        checkpoint.parent != train / "train/checkpoints"
        or train_done.get("checkpoint_sha256", {}).get(checkpoint.name) != checkpoint_sha
        or digest(checkpoint) != checkpoint_sha
    ):
        raise ValueError("selected checkpoint differs")
    development = evaluation / "development"
    verdict_name = (
        "REJECTED.json" if admission["status"] == "development_rejected" else "ACCEPTED.json"
    )
    verdict_path = development / verdict_name
    verdict = read(verdict_path)
    if verdict.get("selection") != selection:
        raise ValueError("development verdict selection differs")
    selection_products = audit_selection_products(
        tokenizer, development=development, selection=selection, terminal_ids=terminal_ids,
        checkpoint_dir=train / "train/checkpoints",
        checkpoint_sha256=train_done["checkpoint_sha256"],
    )
    stages = {
        "development": audit_rows(
            tokenizer, rows_path=development / "paired-rows.jsonl",
            cases_path=development / "paired-cases.json", expected_stage="development",
            checkpoint_sha256=checkpoint_sha, terminal_ids=terminal_ids,
        )
    }
    artifacts = {
        "config": digest(config_path), "train_done": digest(done_path),
        "selection": digest(selection_path), "development_verdict": digest(verdict_path),
        "selected_checkpoint": checkpoint_sha,
        "development_rows": digest(development / "paired-rows.jsonl"),
        "development_cases": digest(development / "paired-cases.json"),
        "development_done": digest(development / "DONE.json"),
        "development_supervisor": admission["development_receipt_sha256"],
        "development_exit": admission["development_exit_sha256"],
        "completed_cpu_audits": digest(completed_path),
        "development_tokenizer_audit": digest(tokenizer_audit_path),
        "checkpoint_hash_audit": digest(
            evaluation / "audits-v1/checkpoint-hash-validation.json"),
        "neighbor_negatives": digest(train / "prepare/neighbor-negatives.json"),
        "neighbor_negative_audit": digest(
            train / "prepare/neighbor-negative-audit.json"
        ),
    }
    if admission["final_completed"]:
        final = evaluation / "final"
        final_done = read(final / "DONE.json")
        final_cases = root / "campaign-v13/data/final.json"
        if (
            final_done.get("selection") != selection
            or final_done.get("checkpoint_sha256") != checkpoint_sha
            or final_done.get("artifact_sha256") != {
                "rows": digest(final / "rows.jsonl"),
                "summary": digest(final / "summary.json"),
                "cases": digest(final_cases),
            }
        ):
            raise ValueError("final artifact bindings differ")
        stages["final"] = audit_rows(
            tokenizer, rows_path=final / "rows.jsonl", cases_path=final_cases,
            expected_stage="fresh_final", checkpoint_sha256=checkpoint_sha,
            terminal_ids=terminal_ids,
        )
        artifacts.update({
            "final_rows": digest(final / "rows.jsonl"),
            "final_cases": digest(final_cases), "final_done": digest(final / "DONE.json"),
            "final_supervisor": admission["final_receipt_sha256"],
        })
    elif (evaluation / "final").exists():
        raise ValueError("nonterminal final artifacts exist")
    return {
        "schema_version": "scale72-neighbor-margin-generated-token-decode-audit/v1",
        "campaign": EVALUATION, "supervisor_status": admission["status"],
        "validation_passed": True, "cpu_only": True,
        "checkpoint_sha256": checkpoint_sha, "tokenizer": bindings,
        "terminal_eos_ids": sorted(terminal_ids), "selection_products": selection_products,
        "stages": stages, "artifact_sha256": artifacts,
        "target_tokenizer_loaded_local_files_only": True,
        "generated_ids_or_tensor_payloads_transferred": False,
        "eos_caveat": (
            "The producer omits the terminal EOS ID from generated_ids. This audit verifies "
            "the recorded termination flag and exact forward/cache trace geometry; it cannot "
            "recover the omitted terminal ID from stored rows."
        ),
        "target_path": str(target),
        "neighbor_margin_training_preparation": training_preparation,
        "inherited_token_geometry_policy": {
            "schema_version": "scale72-neighbor-margin-token-geometry-policy/v1",
            "source_version": "completed-neighbor-margin-audit-src-v1",
            "frozen_evaluation_outputs_changed": False,
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = args.output or root / EVALUATION / "audits-v1/generated-token-decode-audit.json"
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or output.exists():
        raise RuntimeError("decode audit requires hidden CUDA and a fresh output")
    if Path(__file__).resolve().parent.name != "completed-neighbor-margin-audit-src-v1":
        raise ValueError("unexpected neighbor-margin completed-audit source directory")
    lock = (root / "h100-campaign.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    _terminal_evaluation(root)
    config = read(root / TRAIN / "config.json")
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("decode audit initialized CUDA")
    tokenizer = AutoTokenizer.from_pretrained(config["target"], local_files_only=True)
    result = audit_completed(root, tokenizer)
    if torch.cuda.is_initialized():
        raise RuntimeError("decode audit initialized CUDA")
    result["script_sha256"] = digest(Path(__file__))
    write(output, result)
    print(json.dumps({"validation_passed": True, "sha256": digest(output)}))


if __name__ == "__main__":
    main()
