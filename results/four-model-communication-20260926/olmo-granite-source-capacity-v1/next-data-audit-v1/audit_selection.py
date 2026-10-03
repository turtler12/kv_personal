"""Outcome-blind CPU audit of another fresh matched 64-case DEV cohort."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent.parent
AUDIT_SEED = 2026100215
ARTICLE = re.compile(r'"article_sha256"\s*:\s*"([0-9a-f]{64})"')
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".py", ".txt"}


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


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def exposure_inventory() -> tuple[set[str], list[dict[str, Any]]]:
    articles: set[str] = set()
    inputs: list[dict[str, Any]] = []
    for path in sorted(RESULTS.rglob("*")):
        if (
            not path.is_file()
            or path.is_symlink()
            or HERE in path.resolve().parents
            or path.suffix.lower() not in TEXT_SUFFIXES
            or path.stat().st_size > 256 << 20
        ):
            continue
        try:
            text = path.read_text(errors="strict")
        except (OSError, UnicodeError):
            continue
        found = set(ARTICLE.findall(text))
        if found:
            articles.update(found)
            inputs.append({**binding(path), "article_count": len(found)})
    return articles, inputs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "candidate-selection-audit-v1.json",
    )
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")

    original_root = RESULTS / "phi-granite-natural-pilot-v1"
    original_path = original_root / "cases-v1.json"
    original = json.loads(original_path.read_text())
    original_prepare_path = original_root / "prepare_data.py"
    rendering_path = original_root / "mesh_rendering.py"
    selector_path = RESULTS / "phi-granite-pure-kl-coverage-v1/prepare_data.py"
    mesh_path = Path(
        "research/router/research/real_kv_transfer/mesh_data.py"
    ).resolve()
    selector = load(selector_path, "olmo_granite_next_selector")
    original_prepare = load(original_prepare_path, "olmo_granite_original_prepare")
    rendering = load(rendering_path, "olmo_granite_rendering")
    mesh = load(mesh_path, "olmo_granite_mesh")

    from transformers import AutoTokenizer

    tokenizers = {
        alias: AutoTokenizer.from_pretrained(
            record["path"], local_files_only=True, use_fast=True
        )
        for alias, record in original["tokenizers"].items()
    }
    excluded, exposure_inputs = exposure_inventory()
    excluded_before = set(excluded)
    proof = selector.reference_quartiles(original)
    selector.SEED = AUDIT_SEED
    selected = selector.select_matched(
        split="dev",
        study_split="candidate_validation",
        per_stratum=8,
        candidate_count=3940,
        proof=proof,
        parquet_paths=[
            Path(record["path"]) for record in original["corpus"]["pin"]["files"]
        ],
        pin_path=RESULTS / "data-scale-v1/corpus-pin.json",
        mesh_data=mesh,
        rendering=rendering,
        tokenizers=tokenizers,
        original_prepare=original_prepare,
        unavailable=excluded,
    )
    if len(selected) != 64:
        raise RuntimeError("candidate selector did not return 64 rows")
    articles = [str(row["article_sha256"]) for row in selected]
    if len(set(articles)) != 64 or set(articles) & excluded_before:
        raise RuntimeError("candidate cohort is not fresh and unique")
    counts = {
        bucket: {
            label: sum(
                row["prefix_bucket"] == bucket
                and row["granite_prefix_quantile_stratum"] == label
                for row in selected
            )
            for label in selector.STRATA
        }
        for bucket in selector.BUCKETS
    }
    if any(value != 8 for bucket in counts.values() for value in bucket.values()):
        raise RuntimeError("candidate cohort is not 8-per-quartile and bucket")

    payload = {
        "schema": "olmo-granite-next-dev-candidate-selection-audit/v1",
        "audit_seed": AUDIT_SEED,
        "selection_outcome_blind": True,
        "availability_only": True,
        "final_route_data_frozen": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        "historical_exposed_articles": len(excluded_before),
        "historical_exposed_articles_sha256": canonical(sorted(excluded_before)),
        "exposure_manifest_inputs": exposure_inputs,
        "candidate_cases": selected,
        "candidate_case_ids_sha256": canonical([row["id"] for row in selected]),
        "candidate_article_sha256s": articles,
        "candidate_article_list_sha256": canonical(articles),
        "counts": counts,
        "granite_prefix_quartile_matching": proof,
        "dependencies": [
            binding(path)
            for path in (
                original_path,
                Path(__file__),
                original_prepare_path,
                rendering_path,
                selector_path,
                mesh_path,
                RESULTS / "data-scale-v1/corpus-pin.json",
            )
        ],
        "tokenizer_paths": {
            alias: str(Path(record["path"]).resolve())
            for alias, record in original["tokenizers"].items()
        },
        "corpus_files": [
            binding(Path(record["path"]))
            for record in original["corpus"]["pin"]["files"]
        ],
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "winner_selected": False,
        "promotion_allowed": False,
    }
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps({"output": str(output), "cases": 64, "counts": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
