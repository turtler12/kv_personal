"""Freeze reused broad TRAIN and a fresh article-disjoint DEV cohort."""

from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "phi-granite-pure-kl-generalization-cases/v1"
SEED = 2026100111
BUCKETS = ("approximately-256", "approximately-512")
ARTICLE_RE = re.compile(r'"article_sha256"\s*:\s*"([0-9a-f]{64})"')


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


def exposed_article_hashes(results: Path, current: Path) -> set[str]:
    found: set[str] = set()
    current = current.resolve()
    for path in sorted(results.rglob("*")):
        if (
            not path.is_file()
            or path.is_symlink()
            or current in path.resolve().parents
            or path.suffix.lower() not in {".json", ".jsonl", ".md", ".py", ".txt"}
            or path.stat().st_size > 256 << 20
        ):
            continue
        try:
            found.update(ARTICLE_RE.findall(path.read_text(errors="strict")))
        except (OSError, UnicodeError):
            continue
    return found


def matched_dev(
    original: dict[str, Any], pool: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected, evidence = [], {}
    training = [x for x in original["cases"] if x["study_split"] == "training"]
    for bucket in ("approximately-256", "approximately-512"):
        reference = sorted(
            (int(x["render_checks"]["granite"]["prefix_tokens"]), x["article_sha256"])
            for x in training
            if x["prefix_bucket"] == bucket
        )
        if len(reference) != 64:
            raise ValueError("reference bucket changed")
        cuts = [reference[15], reference[31], reference[47]]
        groups = {f"q{i}": [] for i in range(1, 5)}
        for row in [x for x in pool if x["prefix_bucket"] == bucket]:
            value = (
                int(row["render_checks"]["granite"]["prefix_tokens"]),
                row["article_sha256"],
            )
            label = f"q{1 + sum(value > tuple(cut) for cut in cuts)}"
            copy = dict(row)
            copy["granite_prefix_quantile_stratum"] = label
            groups[label].append(copy)
        if any(len(groups[f"q{i}"]) < 8 for i in range(1, 5)):
            raise ValueError("insufficient quartile candidates")
        for i in range(1, 5):
            selected.extend(groups[f"q{i}"][:8])
        evidence[bucket] = {
            "reference_train_cases": 64,
            "cut_prefix_token_article_tuples": [list(x) for x in cuts],
            "reference_order_sha256": canonical(reference),
            "selected_per_stratum": {f"q{i}": 8 for i in range(1, 5)},
        }
    return selected, evidence


def build(
    original: dict[str, Any],
    fresh: list[dict[str, Any]],
    exposed_count: int,
    exposed_sha: str,
    quartiles: dict[str, Any],
    historical: list[dict[str, Any]],
) -> dict[str, Any]:
    train = [dict(x) for x in original["cases"] if x["study_split"] == "training"]
    if len(train) != 128 or len(fresh) != 64:
        raise ValueError("inventory changed")
    order = original["training_order"]
    ordered = [row["case_id"] for row in order]
    schedule = [
        {
            "step": step,
            "epoch": (step - 1) // 128 + 1,
            "case_id": ordered[(step - 1) % 128],
        }
        for step in range(1, 2049)
    ]
    ids = [x["id"] for x in fresh]
    wrong = {}
    for bucket in ("approximately-256", "approximately-512"):
        group = [x["id"] for x in fresh if x["prefix_bucket"] == bucket]
        if len(group) != 32:
            raise ValueError("DEV bucket balance changed")
        for i, c in enumerate(group):
            wrong[c] = group[(i + 1) % 32]
    indexed = {x["id"]: x for x in fresh}
    payload = {
        "schema": SCHEMA,
        "seed": SEED,
        "cases": train + fresh,
        "training_ids": original["training_ids"],
        "training_order": order,
        "training_order_sha256": original["training_order_sha256"],
        "training_schedule": schedule,
        "training_schedule_sha256": canonical(schedule),
        "validation_ids": ids,
        "wrong_source_ids": wrong,
        "wrong_source_evidence": [
            {
                "case_id": c,
                "case_article_sha256": indexed[c]["article_sha256"],
                "donor_case_id": wrong[c],
                "donor_article_sha256": indexed[wrong[c]]["article_sha256"],
            }
            for c in ids
        ],
        "reused_training_payload_sha256": original["payload_sha256"],
        "granite_prefix_quartile_matching": quartiles,
        "historical_bindings": historical,
        "exposed_article_count_before_selection": exposed_count,
        "exposed_article_hashes_sha256": exposed_sha,
        "updates": 2048,
        "epochs": 16,
        "scored_tokens": 64,
        "data_only": True,
        "outcomes_inspected": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    payload["payload_sha256"] = canonical(
        {k: v for k, v in payload.items() if k != "payload_sha256"}
    )
    validate_payload(payload, original)
    return payload


def validate_payload(
    payload: dict[str, Any], original: dict[str, Any] | None = None
) -> None:
    if payload.get("schema") != SCHEMA or payload.get("seed") != SEED:
        raise ValueError("data identity changed")
    cases = payload.get("cases", [])
    training = [x for x in cases if x.get("study_split") == "training"]
    validation = [x for x in cases if x.get("study_split") == "validation"]
    if len(training) != 128 or len(validation) != 64:
        raise ValueError("split inventory changed")
    if original is not None and (
        training != [x for x in original["cases"] if x["study_split"] == "training"]
        or payload["training_order"] != original["training_order"]
    ):
        raise ValueError("original TRAIN reuse changed")
    order = payload["training_order"]
    ids = [x["case_id"] for x in order]
    expected = [
        {"step": s, "epoch": (s - 1) // 128 + 1, "case_id": ids[(s - 1) % 128]}
        for s in range(1, 2049)
    ]
    if payload.get("training_schedule") != expected or payload.get(
        "training_schedule_sha256"
    ) != canonical(expected):
        raise ValueError("schedule changed")
    matching = payload.get("granite_prefix_quartile_matching", {})
    for bucket in ("approximately-256", "approximately-512"):
        reference = sorted(
            (int(x["render_checks"]["granite"]["prefix_tokens"]), x["article_sha256"])
            for x in training
            if x["prefix_bucket"] == bucket
        )
        cuts = [reference[15], reference[31], reference[47]]
        proof = matching.get(bucket, {})
        if (
            proof.get("cut_prefix_token_article_tuples") != [list(x) for x in cuts]
            or proof.get("reference_train_cases") != 64
            or proof.get("reference_order_sha256") != canonical(reference)
        ):
            raise ValueError("quartile proof changed")
        counts = {f"q{i}": 0 for i in range(1, 5)}
        for row in validation:
            if row["prefix_bucket"] != bucket:
                continue
            value = (
                int(row["render_checks"]["granite"]["prefix_tokens"]),
                row["article_sha256"],
            )
            label = f"q{1 + sum(value > cut for cut in cuts)}"
            if row.get("granite_prefix_quantile_stratum") != label:
                raise ValueError("quartile label changed")
            counts[label] += 1
        if counts != {f"q{i}": 8 for i in range(1, 5)}:
            raise ValueError("quartile balance changed")
    vids = [x["id"] for x in validation]
    wrong = payload.get("wrong_source_ids", {})
    indexed = {x["id"]: x for x in validation}
    if (
        payload.get("validation_ids") != vids
        or len(set(vids)) != 64
        or len({x["article_sha256"] for x in validation}) != 64
    ):
        raise ValueError("DEV identity changed")
    evidence = []
    for bucket in ("approximately-256", "approximately-512"):
        group = [x["id"] for x in validation if x["prefix_bucket"] == bucket]
        for i, c in enumerate(group):
            donor = group[(i + 1) % 32]
            if wrong.get(c) != donor:
                raise ValueError("wrong source changed")
            evidence.append(
                {
                    "case_id": c,
                    "case_article_sha256": indexed[c]["article_sha256"],
                    "donor_case_id": donor,
                    "donor_article_sha256": indexed[donor]["article_sha256"],
                }
            )
    evidence = [next(x for x in evidence if x["case_id"] == c) for c in vids]
    if payload.get("wrong_source_evidence") != evidence:
        raise ValueError("wrong evidence changed")
    body = {k: v for k, v in payload.items() if k != "payload_sha256"}
    if payload.get("payload_sha256") != canonical(body):
        raise ValueError("payload digest changed")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parent
    original_path = root / "phi-granite-natural-pilot-v1/cases-v1.json"
    gh_path = root / "natural-pure-kl-generalization-v1/cases-v1.json"
    original = json.loads(original_path.read_text())
    op = load(root / "phi-granite-natural-pilot-v1/prepare_data.py", "original_prepare")
    mesh = load(
        Path("research/router/research/real_kv_transfer/mesh_data.py").resolve(),
        "mesh_data",
    )
    rendering = load(
        root / "phi-granite-natural-pilot-v1/mesh_rendering.py", "rendering"
    )
    from transformers import AutoTokenizer

    toks = {
        k: AutoTokenizer.from_pretrained(
            Path(v["path"]), local_files_only=True, use_fast=True
        )
        for k, v in original["tokenizers"].items()
    }
    exposed = exposed_article_hashes(root, here)
    parquet = [Path(x["path"]) for x in original["corpus"]["pin"]["files"]]
    pin = root / "data-scale-v1/corpus-pin.json"
    pool = op._select(
        split="dev",
        study_split="validation",
        seed=SEED,
        count_per_bucket=128,
        parquet_paths=parquet,
        pin_path=pin,
        mesh_data=mesh,
        rendering=rendering,
        tokenizers=toks,
        unavailable=set(exposed),
    )
    fresh, quartiles = matched_dev(original, pool)
    historical = [
        {
            "path": str(x.resolve()),
            "bytes": x.stat().st_size,
            "sha256": hashlib.sha256(x.read_bytes()).hexdigest(),
        }
        for x in (original_path, gh_path)
    ]
    value = build(
        original, fresh, len(exposed), canonical(sorted(exposed)), quartiles, historical
    )
    a.output.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
