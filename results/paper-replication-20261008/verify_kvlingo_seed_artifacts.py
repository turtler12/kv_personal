#!/usr/bin/env python3
"""Independently verify one downloaded KV-Lingo ARC seed artifact set."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = ROOT / "research/paper_replication/benchmark_arc.py"
KVLINGO_PATH = ROOT / "research/paper_replication/kvlingo.py"
EXPECTED_CASES_SHA256 = "93aeb4002ab739c518c084f6cfe339bc2dd0d0a16706cc6ba7df32e08278041a"
EXPECTED_BENCHMARK_SHA256 = "33fd877792162df82e3c359289cae320b9cd034dd438bae94559ffa8791f79be"
EXPECTED_KVLINGO_SHA256 = "fc71d49c019f3e812fa46e89bae2792021de50eb59cc83aea88af36f65d1d163"
EXPECTED_DATASET_SHA256 = "e0d2aa8223ec6e43ca137e81336678ab7d652ade92e23ba2cc3b2823e3889779"
EXPECTED_MANIFEST_SHA256 = "0a04546accbc39abc8c40143b51ed56805101d2ac4cba74db02ca4c7183bdcc9"
EXPECTED_ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
EXPECTED_SOURCE_TREE_SHA256 = "46da97b16354744e00bbaf5a705eb3d9e5ba22d003a50420ce2a2378601178d5"
EXPECTED_TARGET_TREE_SHA256 = "7234322057d3d007cd8876d714e836e4849c56b00b5d9763f322603b05e7e8ec"
PAPER_PROTOCOL = {
    "fit_conversations": 400,
    "updates": 5_000,
    "effective_batch": 8,
    "learning_rate": 1e-4,
    "warmup_fraction": 0.05,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "prefix_cap": 16_384,
    "continuation_cap": 2_048,
    "heldout": 64,
    "pinv_rtol": 1e-8,
}
REMOTE_ROOT = Path("/home/ubuntu/kv-paper-replication-20261008")
REMOTE_CASES = REMOTE_ROOT / "data/arc-challenge-v002.jsonl"
SOURCE_MODEL = Path(
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/"
    "snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
)
TARGET_MODEL = Path(
    "/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/"
    "snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
)
EXPECTED_ROWS = 1_172


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_metadata(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"{path} must contain an object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            require(isinstance(value, dict), f"{path}:{line_number} must be an object")
            rows.append(value)
    return rows


def load_benchmark() -> Any:
    require(sha256_file(BENCHMARK_PATH) == EXPECTED_BENCHMARK_SHA256,
            "local frozen benchmark_arc.py identity changed")
    require(sha256_file(KVLINGO_PATH) == EXPECTED_KVLINGO_SHA256,
            "local frozen kvlingo.py identity changed")
    spec = importlib.util.spec_from_file_location("frozen_benchmark_arc", BENCHMARK_PATH)
    require(spec is not None and spec.loader is not None, "cannot load frozen benchmark parser")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_checkpoint(checkpoint: Path, seed: int) -> tuple[dict[str, Any], Mapping[str, Any]]:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - depends on execution environment
        raise RuntimeError("CPU PyTorch is required to inspect the final checkpoint") from error

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    require(not torch.cuda.is_initialized(), "checkpoint inspection initialized CUDA")
    require(isinstance(payload, Mapping), "checkpoint payload must be a mapping")
    metadata = payload.get("metadata")
    training = payload.get("training")
    require(isinstance(metadata, Mapping), "checkpoint metadata missing")
    require(isinstance(training, Mapping), "checkpoint training state missing")
    require(payload.get("stage") == "stage2", "checkpoint is not final stage2")
    require(training.get("update") == 5000, "checkpoint training update is not 5000")
    require(metadata.get("seed") == seed, "checkpoint training seed mismatch")
    require(metadata.get("hashes", {}).get("dataset") == EXPECTED_DATASET_SHA256,
            "checkpoint frozen dataset identity mismatch")
    validation = metadata.get("validation", {})
    require(validation.get("split") == "dev" and validation.get("examples") == 64,
            "checkpoint lacks frozen 64-example dev validation")
    require(Path(str(metadata.get("source_model"))) == SOURCE_MODEL,
            "checkpoint source-model canonical path mismatch")
    require(Path(str(metadata.get("target_model"))) == TARGET_MODEL,
            "checkpoint target-model canonical path mismatch")
    require(metadata.get("protocol") == PAPER_PROTOCOL,
            "checkpoint protocol differs from every frozen PAPER_PROTOCOL value")
    identity = file_metadata(checkpoint)
    identity.update({
        "stage": "stage2",
        "training_seed": seed,
        "training_update": 5000,
        "dataset_sha256": EXPECTED_DATASET_SHA256,
        "validation_split": "dev",
        "validation_examples": 64,
        "cuda_initialized": False,
    })
    return identity, metadata


def verify_evaluation(path: Path, seed: int, checkpoint_metadata: Mapping[str, Any]) -> dict[str, Any]:
    evaluation = read_json(path)
    require(evaluation.get("examples") == 64, "held-out evaluation must contain 64 examples")
    metadata = evaluation.get("metadata")
    require(isinstance(metadata, Mapping), "held-out evaluation metadata missing")
    require(metadata.get("seed") == seed, "held-out evaluation seed mismatch")
    checkpoint_base = dict(checkpoint_metadata)
    checkpoint_base.pop("validation", None)
    require(metadata == checkpoint_base,
            "held-out and checkpoint base metadata identities differ")
    sanity = evaluation.get("sanity", {})
    required_controls = (
        "all_native_cache_controls_passed",
        "all_suffix_calls_consumed_cache",
        "all_reconstructed_caches_exact",
        "all_reconstructed_suffix_logits_exact",
        "all_native_and_reconstructed_caches_advanced",
    )
    for key in required_controls:
        require(sanity.get(key) is True, f"held-out cache control failed: {key}")
    return {
        **file_metadata(path),
        "examples": 64,
        "cache_controls": {key: True for key in required_controls},
    }


def canonical_run(seed: int) -> Path:
    return REMOTE_ROOT / f"runs/kvlingo-paper-seed{seed}-v002"


def verify_identity(
    report: Mapping[str, Any], metadata: Mapping[str, Any], *, seed: int,
    checkpoint_sha256: str, cases: Path, predictions: Path,
) -> Mapping[str, Any]:
    identity = report.get("identity")
    require(isinstance(identity, Mapping), "ARC report identity missing")
    require(metadata.get("identity") == identity, "ARC metadata and report identities differ")
    require(report.get("schema") == "kvlingo-arc-challenge-report.v1", "ARC report schema mismatch")
    require(report.get("scope") == "full-arc-challenge-test", "ARC report is not full test scope")
    require(report.get("case_count") == EXPECTED_ROWS, "ARC report case count mismatch")
    require(report.get("checkpoint_training_seed") == seed, "ARC report seed mismatch")
    run = canonical_run(seed)
    checkpoint_identity = identity.get("checkpoint", {})
    require(checkpoint_identity.get("path") == str(run / "stage2-last.pt"),
            "ARC checkpoint canonical path mismatch")
    require(checkpoint_identity.get("sha256") == checkpoint_sha256,
            "ARC checkpoint SHA differs from downloaded final checkpoint")
    require(checkpoint_identity.get("training_seed") == seed,
            "ARC checkpoint identity seed mismatch")
    data = identity.get("data", {})
    require(data.get("cases", {}).get("path") == str(REMOTE_CASES),
            "ARC cases canonical path mismatch")
    require(data.get("cases", {}).get("sha256") == sha256_file(cases),
            "ARC cases identity SHA mismatch")
    require(data.get("cases", {}).get("bytes") == cases.stat().st_size,
            "ARC cases identity size mismatch")
    require(data.get("manifest_sha256") == EXPECTED_MANIFEST_SHA256,
            "ARC manifest identity mismatch")
    require(data.get("resolved_revision") == EXPECTED_ARC_REVISION,
            "ARC resolved source revision mismatch")
    code = identity.get("code", {})
    require(code.get("benchmark_arc_sha256") == EXPECTED_BENCHMARK_SHA256,
            "ARC benchmark code identity mismatch")
    require(code.get("kvlingo_helpers_sha256") == EXPECTED_KVLINGO_SHA256,
            "ARC KV-Lingo helper identity mismatch")
    models = identity.get("models", {})
    require(models.get("source", {}).get("resolved_path") == str(SOURCE_MODEL),
            "ARC source-model canonical path mismatch")
    require(models.get("target", {}).get("resolved_path") == str(TARGET_MODEL),
            "ARC target-model canonical path mismatch")
    require(models.get("source", {}).get("tree_sha256") == EXPECTED_SOURCE_TREE_SHA256,
            "ARC source-model tree identity mismatch")
    require(models.get("target", {}).get("tree_sha256") == EXPECTED_TARGET_TREE_SHA256,
            "ARC target-model tree identity mismatch")
    protocol = identity.get("protocol", {})
    require(protocol.get("prompt_version") == "arc-challenge-zero-shot-label-v1",
            "ARC prompt version mismatch")
    require(protocol.get("prompt_budget") == 3072, "ARC prompt budget mismatch")
    require(protocol.get("max_new_tokens") == 1024, "ARC generation cap mismatch")
    require(protocol.get("limit") is None, "ARC identity describes a smoke limit")
    require(protocol.get("decoding") == "greedy", "ARC decoding is not greedy")
    require(protocol.get("attention_backend") == "sdpa", "ARC attention backend mismatch")
    require(protocol.get("evaluation_seed") == 42, "ARC evaluation seed mismatch")
    generation = report.get("generation", {})
    require(generation.get("decoding") == "greedy", "ARC report decoding mismatch")
    require(generation.get("max_new_tokens") == 1024, "ARC report generation cap mismatch")
    require(generation.get("paper_matched") is True, "ARC report marks generation deviation")
    predictions_identity = report.get("predictions", {})
    require(predictions_identity.get("path") == str(run / "arc-predictions.jsonl"),
            "ARC predictions canonical path mismatch")
    require(predictions_identity.get("sha256") == sha256_file(predictions),
            "ARC prediction SHA mismatch")
    require(predictions_identity.get("bytes") == predictions.stat().st_size,
            "ARC prediction size mismatch")
    return identity


def verify_predictions(
    rows: list[dict[str, Any]], cases: list[dict[str, Any]], benchmark: Any,
) -> dict[str, Any]:
    require(len(cases) == EXPECTED_ROWS, "frozen ARC cases must contain 1,172 rows")
    case_by_id = {str(case.get("id")): case for case in cases}
    require(len(case_by_id) == EXPECTED_ROWS and "None" not in case_by_id,
            "frozen ARC case IDs are incomplete or duplicate")
    require(len(rows) == EXPECTED_ROWS, "prediction row count is not 1,172")
    row_ids = [str(row.get("id")) for row in rows]
    require(len(set(row_ids)) == EXPECTED_ROWS and set(row_ids) == set(case_by_id),
            "prediction IDs differ from frozen ARC cases")

    correctness = {"native": [], "mapped": []}
    parse_status: dict[str, dict[str, int]] = {"native": {}, "mapped": {}}
    for row in rows:
        case = case_by_id[str(row["id"])]
        require(row.get("case_sha256") == case.get("case_sha256"),
                f"case hash mismatch for {row['id']}")
        require(row.get("answer_label") == case.get("answer_label"),
                f"gold label mismatch for {row['id']}")
        require(isinstance(row.get("prompt_tokens"), int)
                and 1 < row["prompt_tokens"] <= 3072,
                f"prompt token budget violated for {row['id']}")
        contract = row.get("prefill_contract", {})
        require(contract.get("mapped_target_context_prefill_tokens") == 0,
                f"mapped receiver context prefill is nonzero for {row['id']}")
        require(contract.get("mapped_target_boundary_tokens") == 1,
                f"mapped receiver boundary contract mismatch for {row['id']}")
        require(contract.get("native_target_context_tokens") == row["prompt_tokens"],
                f"native prefill token count mismatch for {row['id']}")
        require(contract.get("mapped_source_context_tokens") == row["prompt_tokens"] - 1,
                f"mapped source cache length mismatch for {row['id']}")
        for arm in ("native", "mapped"):
            output = row.get("outputs", {}).get(arm)
            require(isinstance(output, str), f"missing {arm} output for {row['id']}")
            reparsed = benchmark.parse_answer_label(output, case["choice_labels"])
            require(row.get("parsed", {}).get(arm) == reparsed,
                    f"stored {arm} parse differs from frozen parser for {row['id']}")
            token_ids = row.get("generated_token_ids", {}).get(arm)
            require(isinstance(token_ids, list) and len(token_ids) <= 1024,
                    f"{arm} generated token cap violated for {row['id']}")
            observed = int(reparsed["label"] == case["answer_label"])
            require(row.get("correct", {}).get(arm) == observed,
                    f"stored {arm} correctness differs for {row['id']}")
            correctness[arm].append(observed)
            status = str(reparsed["status"])
            parse_status[arm][status] = parse_status[arm].get(status, 0) + 1
    replayed_scores = benchmark.score_predictions(
        rows, bootstrap_samples=10_000, bootstrap_seed=42
    )
    require(replayed_scores["accuracy"] == {
        arm: sum(values) / EXPECTED_ROWS for arm, values in correctness.items()
    }, "frozen scorer accuracy differs from direct gold rescore")
    require(replayed_scores["parse_status"] == {
        arm: dict(sorted(values.items())) for arm, values in parse_status.items()
    }, "frozen scorer parse counts differ from parser replay")
    return {
        **replayed_scores,
        "correct": {arm: sum(values) for arm, values in correctness.items()},
        "mapped_receiver_context_prefill_tokens": 0,
    }


def compare_report_scores(report: Mapping[str, Any], rescored: Mapping[str, Any]) -> None:
    scores = report.get("scores", {})
    replayed = dict(rescored)
    replayed.pop("correct")
    replayed.pop("mapped_receiver_context_prefill_tokens")
    require(scores.get("bootstrap") == {"samples": 10_000, "seed": 42},
            "reported bootstrap parameters differ from frozen protocol")
    require(scores == replayed,
            "full reported scores, including paired-bootstrap CI, differ from replay")


def atomic_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def verify(args: argparse.Namespace) -> dict[str, Any]:
    benchmark = load_benchmark()
    require(sha256_file(args.cases) == EXPECTED_CASES_SHA256,
            "ARC cases do not match the frozen official artifact")
    cases = read_jsonl(args.cases)
    report_path = args.run_dir / "arc-report.json"
    predictions_path = args.run_dir / "arc-predictions.jsonl"
    metadata_path = args.run_dir / "arc-predictions.jsonl.metadata.json"
    evaluation_path = args.run_dir / "evaluation.json"
    for path in (report_path, predictions_path, metadata_path, evaluation_path, args.checkpoint):
        require(path.is_file(), f"required artifact missing: {path}")
    report, metadata = read_json(report_path), read_json(metadata_path)
    checkpoint, checkpoint_metadata = verify_checkpoint(args.checkpoint, args.seed)
    evaluation = verify_evaluation(evaluation_path, args.seed, checkpoint_metadata)
    identity = verify_identity(
        report, metadata, seed=args.seed, checkpoint_sha256=checkpoint["sha256"],
        cases=args.cases, predictions=predictions_path,
    )
    rows = read_jsonl(predictions_path)
    rescored = verify_predictions(rows, cases, benchmark)
    compare_report_scores(report, rescored)
    return {
        "schema": "kvlingo-seed-artifact-verification.v1",
        "verified": True,
        "seed": args.seed,
        "scope": "full-arc-challenge-test",
        "cases": file_metadata(args.cases),
        "checkpoint": checkpoint,
        "evaluation": evaluation,
        "arc": {
            "report": file_metadata(report_path),
            "predictions": file_metadata(predictions_path),
            "metadata": file_metadata(metadata_path),
            "identity": identity,
            "rescored": rescored,
            "reported_scores_match": True,
            "frozen_parser_sha256": EXPECTED_BENCHMARK_SHA256,
        },
        "protocol_qualification": {
            "prompt_budget_tokens": 3072,
            "decoding": "greedy",
            "max_new_tokens": 1024,
            "mapped_receiver_context_prefill_tokens": 0,
            "native_accuracy_preserved_as_observed_baseline": rescored["accuracy"]["native"],
            "no_post_hoc_protocol_tuning": True,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require(args.seed in {42, 43, 44}, "seed must be one of the frozen campaign seeds 42/43/44")
    result = verify(args)
    atomic_write(args.output, result)
    print(json.dumps({"output": str(args.output), "seed": args.seed,
                      "rescored": result["arc"]["rescored"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
