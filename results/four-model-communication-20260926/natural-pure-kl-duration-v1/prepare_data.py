"""Freeze reused broad TRAIN and a fresh article-disjoint DEV cohort."""

from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

SCHEMA = "natural-pure-kl-duration-cases/v1"
SEED = 2026100112


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def canonical(v: Any) -> str:
    return hashlib.sha256(
        json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def matched_dev(
    scale: dict[str, Any], pool: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected = []
    evidence = {}
    training = [x for x in scale["cases"] if x["study_split"] == "training"]
    for bucket in ("approximately-256", "approximately-512"):
        reference = sorted(
            int(x["render_checks"]["phi3"]["prefix_tokens"])
            for x in training
            if x["prefix_bucket"] == bucket
        )
        if len(reference) != 1024:
            raise ValueError("reference bucket changed")
        cuts = [reference[255], reference[511], reference[767]]
        groups = {i: [] for i in range(1, 5)}
        for row in [x for x in pool if x["prefix_bucket"] == bucket]:
            value = int(row["render_checks"]["phi3"]["prefix_tokens"])
            stratum = 1 + sum(value > cut for cut in cuts)
            copy = dict(row)
            copy["phi_prefix_quantile_stratum"] = stratum
            groups[stratum].append(copy)
        if any(len(groups[i]) < 8 for i in groups):
            raise ValueError("insufficient quartile candidates")
        for i in range(1, 5):
            selected.extend(groups[i][:8])
        evidence[bucket] = {
            "reference_train_cases": 1024,
            "cut_prefix_tokens": cuts,
            "selected_per_stratum": {str(i): 8 for i in range(1, 5)},
        }
    return selected, evidence


def build(
    scale: dict[str, Any],
    fresh: list[dict[str, Any]],
    exposed_count: int,
    quartiles: dict[str, Any],
) -> dict[str, Any]:
    train = [dict(x) for x in scale["cases"] if x["study_split"] == "training"]
    if (
        len(train) != 2048
        or len(fresh) != 64
        or any(x["study_split"] != "validation" for x in fresh)
    ):
        raise ValueError("inventory changed")
    cases = train + fresh
    ids = [x["id"] for x in fresh]
    wrong = {}
    for bucket in ("approximately-256", "approximately-512"):
        group = [x["id"] for x in fresh if x["prefix_bucket"] == bucket]
        if len(group) != 32:
            raise ValueError("DEV bucket balance changed")
        for i, c in enumerate(group):
            wrong[c] = group[(i + 1) % len(group)]
    evidence = [
        {
            "case_id": c,
            "case_article_sha256": next(
                x["article_sha256"] for x in fresh if x["id"] == c
            ),
            "donor_case_id": wrong[c],
            "donor_article_sha256": next(
                x["article_sha256"] for x in fresh if x["id"] == wrong[c]
            ),
        }
        for c in ids
    ]
    payload = {
        "schema": SCHEMA,
        "seed": SEED,
        "cases": cases,
        "training_ids": scale["training_ids"],
        "training_order": scale["training_order"],
        "training_order_sha256": scale["training_order_sha256"],
        "validation_ids": ids,
        "wrong_source_ids": wrong,
        "wrong_source_evidence": evidence,
        "reused_training_payload_sha256": scale["payload_sha256"],
        "exposed_article_count_before_selection": exposed_count,
        "phi_prefix_quartile_matching": quartiles,
        "training_schedule": [
            {
                "step": step,
                "epoch": (step - 1) // 2048 + 1,
                "case_id": scale["training_order"][(step - 1) % 2048]["case_id"],
            }
            for step in range(1, 8193)
        ],
        "updates": 8192,
        "epochs": 4,
        "scored_tokens": 64,
        "training_only_optimization": True,
        "dev_selection_outcome_blind": True,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    payload["payload_sha256"] = canonical(
        {k: v for k, v in payload.items() if k != "payload_sha256"}
    )
    validate_payload(payload)
    return payload


def validate_payload(payload: dict[str, Any]) -> None:
    if payload.get("schema") != SCHEMA or payload.get("seed") != SEED:
        raise ValueError("data identity changed")
    cases = payload.get("cases")
    if not isinstance(cases, list) or len(cases) != 2112:
        raise ValueError("case inventory changed")
    training = [row for row in cases if row.get("study_split") == "training"]
    validation = [row for row in cases if row.get("study_split") == "validation"]
    if len(training) != 2048 or len(validation) != 64:
        raise ValueError("split inventory changed")
    matching = payload.get("phi_prefix_quartile_matching")
    for bucket in ("approximately-256", "approximately-512"):
        proof = matching.get(bucket) if isinstance(matching, dict) else None
        if not isinstance(proof, dict):
            raise ValueError("quartile reference proof changed")
        cuts = proof.get("cut_prefix_tokens")
        if (
            not isinstance(cuts, list)
            or len(cuts) != 3
            or proof.get("reference_train_cases") != 1024
            or proof.get("selected_per_stratum")
            != {str(index): 8 for index in range(1, 5)}
        ):
            raise ValueError("quartile reference proof changed")
        counts = {index: 0 for index in range(1, 5)}
        for row in validation:
            if row["prefix_bucket"] != bucket:
                continue
            prefix = int(row["render_checks"]["phi3"]["prefix_tokens"])
            expected = 1 + sum(prefix > int(cut) for cut in cuts)
            if row.get("phi_prefix_quantile_stratum") != expected:
                raise ValueError("DEV quartile label changed")
            counts[expected] += 1
        if counts != {index: 8 for index in range(1, 5)}:
            raise ValueError("DEV quartile balance changed")
    schedule = payload.get("training_schedule")
    expected = [
        {
            "step": step,
            "epoch": (step - 1) // 2048 + 1,
            "case_id": payload["training_order"][(step - 1) % 2048]["case_id"],
        }
        for step in range(1, 8193)
    ]
    if schedule != expected:
        raise ValueError("duration schedule changed")
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    if payload.get("payload_sha256") != canonical(body):
        raise ValueError("payload digest changed")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    scale_path = root / "natural-scale-pilot-v1/cases-v1.json"
    scale = json.loads(scale_path.read_text())
    sp = load(root / "natural-scale-pilot-v1/prepare_data.py", "scale_prepare")
    mesh = load(
        Path("research/router/research/real_kv_transfer/mesh_data.py").resolve(),
        "mesh_data",
    )
    rendering = load(root / "natural-scale-pilot-v1/mesh_rendering.py", "rendering")
    from transformers import AutoTokenizer

    tokpaths = {k: Path(v["path"]) for k, v in scale["tokenizers"].items()}
    toks = {
        k: AutoTokenizer.from_pretrained(v, local_files_only=True, use_fast=True)
        for k, v in tokpaths.items()
    }
    exposed = sp.exposed_article_hashes(root, exclude=a.output)
    unavailable = set(exposed)
    parquet = [Path(x["path"]) for x in scale["corpus"]["pin"]["files"]]
    pool = sp._select(
        split="dev",
        study_split="validation",
        seed=SEED,
        count_per_bucket=128,
        parquet_paths=parquet,
        pin_path=root / "data-scale-v1/corpus-pin.json",
        mesh_data=mesh,
        rendering=rendering,
        tokenizers=toks,
        unavailable=unavailable,
    )
    fresh, quartiles = matched_dev(scale, pool)
    value = build(scale, fresh, len(exposed), quartiles)
    a.output.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
