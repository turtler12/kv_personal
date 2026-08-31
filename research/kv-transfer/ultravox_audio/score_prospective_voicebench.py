# pyright: reportMissingImports=false
"""Post-run scorer using a hash-pinned official VoiceBench checkout.

This program never reads VoiceBench Parquet or audio. It consumes only a
completed prospective runner output, checks the frozen manifest and promoted
candidate hashes supplied by the operator, verifies every upstream evaluator
source file, and then emits identity-bound official scores. It must run only
after candidate selection and the one-shot prospective generation are complete.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from router.research.real_kv_transfer.prospective_voicebench import (
    OFFICIAL_EVALUATOR_COMMIT,
    OFFICIAL_EVALUATOR_FILES,
    OFFICIAL_EVALUATOR_REPOSITORY,
    OFFICIAL_SCORE_SCHEMA,
    OFFICIAL_SCORING_MODES,
    ROWS_PER_SUBSET,
    SUBSETS,
    load_official_score_artifact,
    official_acceptance_summary,
    sha256_file,
)

RUN_SCHEMA = "ultravox-voicebench-prospective-run/v1"
ARMS = ("native70", "native8", "transfer70to8")
RANDOM_SEED = 20260831
EXPECTED_DATASET = {
    "id": "hlt-lab/voicebench",
    "revision": "b02edcef1330480be3a11bd6f7434ac32f05ad08",
}
EXPECTED_MODELS = {
    "source": {
        "model": "fixie-ai/ultravox-v0_5-llama-3_3-70b",
        "revision": "adbc4202680235e7d9b7666a5a6de3e666c36eec",
    },
    "target": {
        "model": "fixie-ai/ultravox-v0_5-llama-3_1-8b",
        "revision": "94aa77f70ca548e669ea61f737e159b2fddbb7f7",
    },
}
CAMPAIGNS = {
    "70b-to-8b": {
        "arms": ARMS,
        "models": EXPECTED_MODELS,
        "native_target_arm": "native8",
        "transfer_arm": "transfer70to8",
        "promotion_required": False,
    },
    "8b-to-1b": {
        "arms": ("native8", "native1", "transferred8to1"),
        "models": {
            "source": EXPECTED_MODELS["target"],
            "target": {
                "model": "fixie-ai/ultravox-v0_5-llama-3_2-1b",
                "revision": "b95bec8ab291eeb04b5cd600dd473377f6b79026",
            },
        },
        "native_target_arm": "native1",
        "transfer_arm": "transferred8to1",
        "promotion_required": True,
        "mapper_sha256": "a4450f3628b31f47aaf0209717bd14c10a40f3fee5a756293cc53e0a90282cfa",
    },
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(CAMPAIGNS), default="70b-to-8b")
    parser.add_argument("--voicebench-checkout", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--expected-mapper-sha256", required=True)
    parser.add_argument("--expected-residual-sha256")
    parser.add_argument("--expected-promotion-record-sha256")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def _require_sha(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _load_completed_run(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    profile = getattr(args, "profile", "70b-to-8b")
    campaign = CAMPAIGNS[profile]
    result_dir = args.result_dir.expanduser().resolve()
    result_path = result_dir / "RESULT.json"
    rows_path = result_dir / "rows.jsonl"
    result = json.loads(result_path.read_text())
    if result.get("schema_version") != RUN_SCHEMA or result.get("status") != "completed":
        raise ValueError("official scoring requires a completed prospective run")
    if result.get("dataset") != EXPECTED_DATASET:
        raise ValueError("completed run dataset provenance mismatch")
    models = result.get("models", {})
    for role, expected in campaign["models"].items():
        actual = models.get(role, {})
        if any(actual.get(field) != value for field, value in expected.items()):
            raise ValueError(f"completed run {role} model provenance mismatch")
    contract = result.get("contract", {})
    if contract.get("selected_identities_only") is not True:
        raise ValueError("run did not certify selected-identities-only execution")
    if contract.get("profile", "70b-to-8b") != profile:
        raise ValueError("completed run profile contract mismatch")
    if contract.get("arms") != list(campaign["arms"]):
        raise ValueError("completed run arm contract mismatch")
    if result.get("manifest", {}).get("sha256") != _require_sha(
        args.expected_manifest_sha256, "expected manifest hash"
    ):
        raise ValueError("run manifest does not match the explicitly expected manifest")
    candidate = result.get("candidate", {})
    promotion = candidate.get("promotion")
    if campaign["promotion_required"]:
        expected_promotion = _require_sha(
            args.expected_promotion_record_sha256, "expected promotion record hash"
        )
        if not isinstance(promotion, dict) or promotion.get("sha256") != expected_promotion:
            raise ValueError("run was not authorized by the explicitly expected promotion")
    elif promotion is not None or getattr(args, "expected_promotion_record_sha256", None) is not None:
        raise ValueError("70b-to-8b scorer forbids a promotion-record override")
    if candidate.get("mapper_sha256") != _require_sha(
        args.expected_mapper_sha256, "expected mapper hash"
    ):
        raise ValueError("run mapper does not match the explicitly promoted mapper")
    frozen_mapper = campaign.get("mapper_sha256")
    if frozen_mapper is not None and candidate.get("mapper_sha256") != frozen_mapper:
        raise ValueError("run mapper does not match the frozen campaign candidate")
    actual_residual = candidate.get("residual_sha256")
    if args.expected_residual_sha256 is None:
        if actual_residual is not None:
            raise ValueError("run used a residual but no expected residual hash was supplied")
    elif actual_residual != _require_sha(
        args.expected_residual_sha256, "expected residual hash"
    ):
        raise ValueError("run residual does not match the explicitly promoted residual")

    observed_rows_hash = sha256_file(rows_path)
    if result.get("rows_jsonl_sha256") != observed_rows_hash:
        raise ValueError("completed run rows JSONL hash mismatch")
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line]
    if len(rows) != ROWS_PER_SUBSET * len(SUBSETS):
        raise ValueError("completed run must contain exactly 192 generated rows")
    identities = [row.get("identity") for row in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("completed run contains duplicate identities")
    for subset in SUBSETS:
        if sum(row.get("subset") == subset for row in rows) != ROWS_PER_SUBSET:
            raise ValueError(f"completed run must contain exactly 64 {subset} rows")
    return result, rows, rows_path


def _verify_checkout(checkout: Path) -> None:
    checkout = checkout.expanduser().resolve()
    commit = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != OFFICIAL_EVALUATOR_COMMIT:
        raise ValueError(f"official VoiceBench checkout commit mismatch: {commit}")
    for relative, expected in OFFICIAL_EVALUATOR_FILES.items():
        path = checkout / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"official VoiceBench source hash mismatch: {relative}")


def _load_official_evaluators(checkout: Path) -> dict[str, Any]:
    _verify_checkout(checkout)
    checkout_text = str(checkout.expanduser().resolve())
    if checkout_text not in sys.path:
        sys.path.insert(0, checkout_text)
    try:
        from src.evaluator.bbh import BBHEvaluator
        from src.evaluator.ifeval import (
            IFEvaluator,
            read_prompt_list,
            read_prompt_to_response_dict,
            test_instruction_following_loose,
            test_instruction_following_strict,
        )
        from src.evaluator.mcq import MCQEvaluator
    except ImportError as error:
        raise RuntimeError(
            "the pinned official VoiceBench scorer dependencies are incomplete"
        ) from error
    return {
        "mmsu": MCQEvaluator(),
        "bbh": BBHEvaluator(),
        "ifeval": IFEvaluator(),
        "ifeval_read_inputs": read_prompt_list,
        "ifeval_read_responses": read_prompt_to_response_dict,
        "ifeval_strict": test_instruction_following_strict,
        "ifeval_loose": test_instruction_following_loose,
    }


def _official_input(row: Mapping[str, Any], arm: str) -> dict[str, Any]:
    metadata = row["row"]
    item = {
        "prompt": metadata["prompt"],
        "response": row["arms"][arm]["quality"]["output"],
    }
    if row["subset"] == "mmsu":
        item["reference"] = metadata["reference"]
    elif row["subset"] == "bbh":
        item.update({"reference": metadata["reference"], "id": metadata["id"]})
    else:
        item.update(
            {
                "key": metadata["key"],
                "instruction_id_list": metadata["instruction_id_list"],
                "kwargs": metadata["kwargs"],
            }
        )
    return item


def _score_mcq(
    data: Sequence[Mapping[str, Any]], evaluator: Any
) -> tuple[list[dict[str, Any]], Mapping[str, Any]]:
    random.seed(RANDOM_SEED)
    scores = []
    for item in data:
        prediction = evaluator.extract_answer(item["response"])
        fallback = prediction is None
        if fallback:
            prediction = random.choice(["A", "B", "C", "D"])
        scores.append(
            {
                "prediction": prediction,
                "random_fallback": fallback,
                "success": prediction == item["reference"],
            }
        )
    random.seed(RANDOM_SEED)
    aggregate = evaluator.evaluate(list(data))
    return scores, aggregate


def _score_bbh(
    data: Sequence[Mapping[str, Any]], evaluator: Any
) -> tuple[list[dict[str, Any]], Mapping[str, Any]]:
    mapping = {"yes": 1, "no": 0, "(a)": 0, "(b)": 1}
    random.seed(RANDOM_SEED)
    scores = []
    for item in data:
        prediction = evaluator.extract_answer(item["response"], item["id"])
        reference = mapping[item["reference"].lower()]
        scores.append({"prediction": prediction, "success": prediction == reference})
    random.seed(RANDOM_SEED)
    aggregate = evaluator.evaluate(list(data))
    return scores, aggregate


def _score_ifeval(
    data: Sequence[Mapping[str, Any]], evaluators: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], Mapping[str, Any]]:
    prompts = [item["prompt"] for item in data]
    if len(set(prompts)) != len(prompts):
        raise ValueError("official IFEval prompt dictionary would collapse duplicate prompts")
    inputs = evaluators["ifeval_read_inputs"](data)
    responses = evaluators["ifeval_read_responses"](data)
    strict = [evaluators["ifeval_strict"](item, responses) for item in inputs]
    loose = [evaluators["ifeval_loose"](item, responses) for item in inputs]
    scores = []
    for strict_row, loose_row in zip(strict, loose, strict=True):
        scores.append(
            {
                "strict_prompt": bool(strict_row.follow_all_instructions),
                "strict_instruction_list": list(strict_row.follow_instruction_list),
                "loose_prompt": bool(loose_row.follow_all_instructions),
                "loose_instruction_list": list(loose_row.follow_instruction_list),
            }
        )
    aggregate = evaluators["ifeval"].evaluate(list(data))
    return scores, aggregate


def _runtime_packages() -> dict[str, str]:
    names = ("numpy", "loguru", "absl-py", "immutabledict", "langdetect", "nltk")
    try:
        versions = {name: importlib.metadata.version(name) for name in names}
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(f"official scorer package is missing: {error.name}") from error
    return {"python": platform.python_version(), **versions}


def build_score_artifact(
    result: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    evaluators: Mapping[str, Any],
    *,
    campaign: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    campaign = campaign or CAMPAIGNS["70b-to-8b"]
    arms = tuple(campaign["arms"])
    scored_by_identity: dict[str, dict[str, Any]] = {
        row["identity"]: {
            "identity": row["identity"],
            "subset": row["subset"],
            "arms": {},
        }
        for row in rows
    }
    aggregates: dict[str, dict[str, Any]] = {}
    for subset in SUBSETS:
        subset_rows = [row for row in rows if row["subset"] == subset]
        aggregates[subset] = {}
        for arm in arms:
            data = [_official_input(row, arm) for row in subset_rows]
            if subset == "mmsu":
                scores, aggregate = _score_mcq(data, evaluators["mmsu"])
            elif subset == "bbh":
                scores, aggregate = _score_bbh(data, evaluators["bbh"])
            else:
                scores, aggregate = _score_ifeval(data, evaluators)
            aggregates[subset][arm] = dict(aggregate)
            for row, score in zip(subset_rows, scores, strict=True):
                scored_by_identity[row["identity"]]["arms"][arm] = {
                    "scoring_mode": OFFICIAL_SCORING_MODES[subset],
                    "response_sha256": sha256_file_bytes(
                        row["arms"][arm]["quality"]["output"].encode()
                    ),
                    **score,
                }
    scored_rows = [scored_by_identity[row["identity"]] for row in rows]
    for row in scored_rows:
        if row["subset"] == "ifeval":
            for arm in arms:
                row["arms"][arm]["success"] = row["arms"][arm]["strict_prompt"]
    return {
        "schema_version": OFFICIAL_SCORE_SCHEMA,
        "manifest_sha256": result["manifest"]["sha256"],
        "rows_jsonl_sha256": result["rows_jsonl_sha256"],
        "candidate": {
            "mapper_sha256": result["candidate"]["mapper_sha256"],
            "mapper_digest": result["candidate"]["mapper_digest"],
            "residual_sha256": result["candidate"]["residual_sha256"],
        },
        "evaluator": {
            "repository": OFFICIAL_EVALUATOR_REPOSITORY,
            "commit": OFFICIAL_EVALUATOR_COMMIT,
            "source_sha256": dict(OFFICIAL_EVALUATOR_FILES),
            "python_random_seed_per_arm": RANDOM_SEED,
            "runtime_packages": _runtime_packages(),
        },
        "scoring_modes": dict(OFFICIAL_SCORING_MODES),
        "rows": scored_rows,
        "aggregates": aggregates,
        "contract": {
            "arms": list(arms),
            "native_target_arm": campaign["native_target_arm"],
            "transfer_arm": campaign["transfer_arm"],
        },
        "acceptance": official_acceptance_summary(
            scored_rows,
            arms=arms,
            native_target_arm=campaign["native_target_arm"],
            transfer_arm=campaign["transfer_arm"],
        ),
    }


def sha256_file_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite official score artifact: {output}")
    result, rows, rows_path = _load_completed_run(args)
    evaluators = _load_official_evaluators(args.voicebench_checkout)
    campaign = CAMPAIGNS[args.profile]
    artifact = build_score_artifact(result, rows, evaluators, campaign=campaign)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with temporary.open("x") as handle:
            handle.write(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        artifact_sha = sha256_file(temporary)
        validated = load_official_score_artifact(
            temporary,
            expected_sha256=artifact_sha,
            manifest_sha256=result["manifest"]["sha256"],
            rows_jsonl_sha256=sha256_file(rows_path),
            generated_rows=rows,
            arms=campaign["arms"],
        )
        official_acceptance_summary(
            validated["rows"],
            arms=campaign["arms"],
            native_target_arm=campaign["native_target_arm"],
            transfer_arm=campaign["transfer_arm"],
        )
        # A hard link is an atomic, no-overwrite publication on the same filesystem.
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps({"output": str(output), "sha256": artifact_sha}, sort_keys=True))


if __name__ == "__main__":
    main()
