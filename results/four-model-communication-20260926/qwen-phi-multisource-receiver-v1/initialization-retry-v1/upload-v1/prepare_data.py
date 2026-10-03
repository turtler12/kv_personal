"""Reserve fresh multisource receiver DEV with the frozen 2,048 TRAIN schedule."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent
SELECTION_SEED = 2026100206
RUNTIME_SEED = 2026100111
INITIALIZATION_SEED = 2026100112
INITIALIZATION_CASES = 16
ARTICLE = re.compile(rb'"article_sha256"\s*:\s*"([0-9a-f]{64})"')
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "winner_selected",
        "promotion_allowed",
    )
}


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def exclusions() -> tuple[set[str], list[dict[str, Any]]]:
    """Read all historical article identities without loading model outcomes."""
    articles: set[str] = set()
    files: list[dict[str, Any]] = []
    for path in sorted(RESULTS.rglob("*")):
        if (
            not path.is_file()
            or path.is_symlink()
            or ROOT in path.parents
            or path.suffix.lower() not in {".json", ".jsonl", ".md", ".py", ".txt"}
        ):
            continue
        raw = path.read_bytes()
        found = {value.decode("ascii") for value in ARTICLE.findall(raw)}
        if found:
            articles.update(found)
            files.append(
                {
                    "path": str(path.resolve()),
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "article_count": len(found),
                }
            )
    return articles, files


def wrong_source_evidence(
    rows: list[dict[str, Any]], donors: dict[str, str]
) -> list[dict[str, str]]:
    indexed = {row["id"]: row for row in rows}
    return [
        {
            "case_id": row["id"],
            "case_article_sha256": row["article_sha256"],
            "donor_case_id": donors[row["id"]],
            "donor_article_sha256": indexed[donors[row["id"]]]["article_sha256"],
        }
        for row in rows
    ]


def validate(
    payload: dict[str, Any], prior: dict[str, Any], excluded: set[str]
) -> None:
    if (
        payload.get("schema") != "qwen-phi-multisource-receiver-cases/v1"
        or payload.get("new_training_arms") != ["multisource"]
        or payload.get("evaluation_arms") != ["primary_monotone", "multisource"]
    ):
        raise ValueError("receiver study arm contract changed")
    if payload.get("selection_seed") != SELECTION_SEED:
        raise ValueError("prospective DEV selection seed changed")
    train = [row for row in prior["cases"] if row["study_split"] == "training"]
    if len(train) != 2048 or payload["cases"][:2048] != train:
        raise ValueError("original TRAIN rows changed")
    if payload["training_ids"] != prior["training_ids"]:
        raise ValueError("original TRAIN identities changed")
    if payload["training_order"] != prior["training_order"]:
        raise ValueError("original TRAIN order changed")
    if payload["training_schedule_sha256"] != canonical(prior["training_order"]):
        raise ValueError("TRAIN schedule digest changed")
    initialization_ids = [
        row["case_id"] for row in prior["training_order"][:INITIALIZATION_CASES]
    ]
    if payload["initialization_ids"] != initialization_ids:
        raise ValueError("new-study initialization order changed")
    if payload["initialization_ids_sha256"] != canonical(initialization_ids):
        raise ValueError("new-study initialization digest changed")
    if payload["seed"] != RUNTIME_SEED or payload["runtime_seed"] != RUNTIME_SEED:
        raise ValueError("training runtime seed changed")
    if payload["initialization_seed"] != INITIALIZATION_SEED:
        raise ValueError("new-study initialization seed changed")
    if payload["initialization_provenance"] != {
        "selection": "first_16_cases_in_frozen_training_schedule",
        "historical_initializer_replay": False,
        "outcome_blind": True,
    }:
        raise ValueError("new-study initialization provenance changed")
    rows = payload["cases"][2048:]
    if len(rows) != 64 or any(row["study_split"] != "validation" for row in rows):
        raise ValueError("fresh DEV inventory changed")
    if len({row["id"] for row in payload["cases"]}) != 2112:
        raise ValueError("case identity collision")
    if len({row["article_sha256"] for row in payload["cases"]}) != 2112:
        raise ValueError("article identity collision")
    if {row["article_sha256"] for row in rows} & excluded:
        raise ValueError("fresh DEV overlaps historical exposure")
    proof = payload["phi_prefix_quartile_matching"]
    coverage = load(
        RESULTS / "natural-pure-kl-coverage-v1/prepare_data.py",
        "selected_layer_validation_coverage",
    )
    for bucket in coverage.BUCKETS:
        group = [row for row in rows if row["prefix_bucket"] == bucket]
        if len(group) != 32:
            raise ValueError("DEV bucket balance changed")
        for label in coverage.STRATA:
            selected = [
                row for row in group if row["phi_prefix_quantile_stratum"] == label
            ]
            if len(selected) != 8:
                raise ValueError("DEV quartile balance changed")
            if any(coverage.stratum(row, proof) != label for row in selected):
                raise ValueError("persisted DEV quartile label changed")
        for index, row in enumerate(group):
            if payload["wrong_source_ids"][row["id"]] != group[(index + 1) % 32]["id"]:
                raise ValueError("wrong-source derangement changed")
    if payload["validation_ids"] != [row["id"] for row in rows]:
        raise ValueError("DEV order changed")
    if payload["wrong_source_evidence"] != wrong_source_evidence(
        rows, payload["wrong_source_ids"]
    ):
        raise ValueError("wrong-source evidence changed")
    if payload["payload_sha256"] != canonical(
        {key: value for key, value in payload.items() if key != "payload_sha256"}
    ):
        raise ValueError("payload digest changed")


def main() -> None:
    outputs = (
        "cases-v1.json",
        "exclusions-v1.json",
        "training-captures-v1.json",
        "data-readiness-v1.json",
    )
    if any((ROOT / name).exists() for name in outputs):
        raise RuntimeError("refusing to overwrite reserved data artifacts")
    prior_root = RESULTS / "natural-scale-pilot-v1"
    prior_path = prior_root / "cases-v1.json"
    prior = read(prior_path)
    coverage_root = RESULTS / "natural-pure-kl-coverage-v1"
    coverage = load(coverage_root / "prepare_data.py", "selected_layer_coverage")
    original_prepare_path = prior_root / "prepare_data.py"
    original_prepare = load(original_prepare_path, "selected_layer_original")
    rendering_path = prior_root / "mesh_rendering.py"
    rendering = load(rendering_path, "selected_layer_rendering")
    repo = RESULTS.parent.parent
    mesh_path = repo / "research/router/research/real_kv_transfer/mesh_data.py"
    mesh = load(mesh_path, "selected_layer_mesh")
    from transformers import AutoTokenizer

    tokenizers = {
        alias: AutoTokenizer.from_pretrained(
            record["path"], local_files_only=True, use_fast=True
        )
        for alias, record in prior["tokenizers"].items()
    }
    excluded, exposure_files = exclusions()
    exclusion_receipt = {
        "schema": "qwen-phi-multisource-receiver-exclusions/v1",
        "files": exposure_files,
        "article_sha256s": sorted(excluded),
        "articles": len(excluded),
        "article_list_sha256": canonical(sorted(excluded)),
        "selection_outcome_blind": True,
        **FLAGS,
    }
    proof = coverage.reference_quartiles(prior)
    coverage.SEED = SELECTION_SEED
    validation = coverage.select_matched(
        split="dev",
        study_split="validation",
        per_stratum=8,
        candidate_count=3940,
        proof=proof,
        parquet_paths=[
            Path(record["path"]) for record in prior["corpus"]["pin"]["files"]
        ],
        pin_path=RESULTS / "data-scale-v1/corpus-pin.json",
        mesh_data=mesh,
        rendering=rendering,
        tokenizers=tokenizers,
        original_prepare=original_prepare,
        unavailable=set(excluded),
    )
    train = [row for row in prior["cases"] if row["study_split"] == "training"]
    wrong: dict[str, str] = {}
    for bucket in coverage.BUCKETS:
        group = [row["id"] for row in validation if row["prefix_bucket"] == bucket]
        wrong.update(
            {case_id: group[(index + 1) % len(group)] for index, case_id in enumerate(group)}
        )
    payload: dict[str, Any] = {
        "schema": "qwen-phi-multisource-receiver-cases/v1",
        "selection_seed": SELECTION_SEED,
        "seed": RUNTIME_SEED,
        "runtime_seed": RUNTIME_SEED,
        "cases": [*train, *validation],
        "training_ids": list(prior["training_ids"]),
        "validation_ids": [row["id"] for row in validation],
        "training_order": list(prior["training_order"]),
        "training_order_sha256": prior["training_order_sha256"],
        "training_schedule": list(prior["training_order"]),
        "training_schedule_sha256": canonical(prior["training_order"]),
        "initialization_ids": [
            row["case_id"]
            for row in prior["training_order"][:INITIALIZATION_CASES]
        ],
        "initialization_seed": INITIALIZATION_SEED,
        "initialization_provenance": {
            "selection": "first_16_cases_in_frozen_training_schedule",
            "historical_initializer_replay": False,
            "outcome_blind": True,
        },
        "phi_prefix_quartile_matching": proof,
        "wrong_source_ids": wrong,
        "wrong_source_evidence": wrong_source_evidence(validation, wrong),
        "capture_reuse_ids": list(prior["training_ids"]),
        "capture_required_ids": [row["id"] for row in validation],
        "corpus": prior["corpus"],
        "tokenizers": prior["tokenizers"],
        "parent_train_data": binding(prior_path),
        "exclusion_articles_sha256": exclusion_receipt["article_list_sha256"],
        "selection_outcome_blind": True,
        "updates_per_arm": 2048,
        "new_training_arms": ["multisource"],
        "evaluation_arms": ["primary_monotone", "multisource"],
        "epochs": 1,
        "scored_tokens": 64,
        **FLAGS,
    }
    payload["initialization_ids_sha256"] = canonical(payload["initialization_ids"])
    payload["payload_sha256"] = canonical(payload)
    validate(payload, prior, excluded)
    captures_path = coverage_root / "upload-v1/training-captures.json"
    all_captures = read(captures_path)
    captures = {case_id: all_captures[case_id] for case_id in payload["training_ids"]}
    indexed = {row["id"]: row for row in train}
    if len(captures) != 2048:
        raise ValueError("reused TRAIN capture inventory changed")
    for case_id, capture in captures.items():
        if capture["article_sha256"] != indexed[case_id]["article_sha256"]:
            raise ValueError("TRAIN capture article binding changed")
        if not capture["file"]["path"].startswith(
            "/home/ubuntu/model-mesh-20260926/"
        ):
            raise ValueError("TRAIN capture escaped remote study root")
    write(ROOT / "exclusions-v1.json", exclusion_receipt)
    write(ROOT / "cases-v1.json", payload)
    write(ROOT / "training-captures-v1.json", captures)
    readiness = {
        "schema": "qwen-phi-multisource-receiver-data-readiness/v1",
        "train_cases": 2048,
        "fresh_dev_cases": 64,
        "excluded_articles": len(excluded),
        "exposure_files": len(exposure_files),
        "training_order_unchanged": True,
        "initialization_is_new_study_fit": True,
        "historical_initializer_replay": False,
        "training_capture_tensors_transferred": False,
        "selection_outcome_blind": True,
        "training_performed": False,
        "inputs": [
            binding(path)
            for path in (
                prior_path,
                captures_path,
                Path(__file__),
                coverage_root / "prepare_data.py",
                original_prepare_path,
                rendering_path,
                mesh_path,
            )
        ],
        "outputs": [
            binding(ROOT / name)
            for name in (
                "cases-v1.json",
                "exclusions-v1.json",
                "training-captures-v1.json",
            )
        ],
        **FLAGS,
    }
    write(ROOT / "data-readiness-v1.json", readiness)
    print(
        json.dumps(
            {key: value for key, value in readiness.items() if key not in {"inputs", "outputs"}},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
