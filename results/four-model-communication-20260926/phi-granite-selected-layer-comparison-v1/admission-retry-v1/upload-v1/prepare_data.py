"""Reserve fresh DEV articles; reuse the exact completed TRAIN schedule and KV files."""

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
SELECTION_SEED = 2026100201
RUNTIME_SEED = 2026100111
ARTICLE = re.compile(rb'"article_sha256"\s*:\s*"([0-9a-f]{64})"')
FLAGS = {key: False for key in (
    "quality_certified", "qualification_allowed", "route_qualified",
    "winner_selected", "promotion_allowed",
)}


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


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


def wrong_source_evidence(rows: list[dict[str, Any]], donors: dict[str, str]) -> list[dict[str, str]]:
    indexed = {row["id"]: row for row in rows}
    return [{"case_id": row["id"], "case_article_sha256": row["article_sha256"],
             "donor_case_id": donors[row["id"]],
             "donor_article_sha256": indexed[donors[row["id"]]]["article_sha256"]}
            for row in rows]


def exclusions() -> tuple[set[str], list[dict[str, Any]]]:
    """Read identities only, recording every file which contributed an exposure."""
    articles: set[str] = set()
    files = []
    for path in sorted(RESULTS.rglob("*")):
        if (not path.is_file() or path.is_symlink() or ROOT in path.parents
                or path.suffix.lower() not in {".json", ".jsonl", ".md", ".py", ".txt"}):
            continue
        raw = path.read_bytes()
        found = {value.decode("ascii") for value in ARTICLE.findall(raw)}
        if found:
            articles.update(found)
            files.append({"path": str(path.resolve()), "bytes": len(raw),
                          "sha256": hashlib.sha256(raw).hexdigest(), "article_count": len(found)})
    return articles, files


def validate(payload: dict[str, Any], prior: dict[str, Any], excluded: set[str]) -> None:
    train = [row for row in prior["cases"] if row["study_split"] == "training"]
    assert payload["cases"][:2048] == train and len(train) == 2048
    assert payload["training_ids"] == prior["training_ids"]
    assert payload["training_order"] == prior["training_order"]
    assert payload["training_schedule_sha256"] == canonical(prior["training_order"])
    assert len(set(payload["initialization_ids"])) == 16
    assert set(payload["initialization_ids"]) <= set(payload["training_ids"])
    rows = payload["cases"][2048:]
    assert len(rows) == 64 and all(row["study_split"] == "validation" for row in rows)
    assert len({row["id"] for row in payload["cases"]}) == 2112
    assert len({row["article_sha256"] for row in payload["cases"]}) == 2112
    assert not ({row["article_sha256"] for row in rows} & excluded)
    for bucket in ("approximately-256", "approximately-512"):
        group = [row for row in rows if row["prefix_bucket"] == bucket]
        assert len(group) == 32
        for quantile in ("q1", "q2", "q3", "q4"):
            assert sum(row["granite_prefix_quantile_stratum"] == quantile for row in group) == 8
        for index, row in enumerate(group):
            assert payload["wrong_source_ids"][row["id"]] == group[(index + 1) % 32]["id"]
    assert payload["validation_ids"] == [row["id"] for row in rows]
    assert payload["wrong_source_evidence"] == wrong_source_evidence(rows, payload["wrong_source_ids"])
    assert payload["payload_sha256"] == canonical({k: v for k, v in payload.items() if k != "payload_sha256"})


def main() -> None:
    for name in ("cases-v1.json", "exclusions-v1.json", "training-captures-v1.json", "data-readiness-v1.json"):
        if (ROOT / name).exists():
            raise RuntimeError(f"refusing to overwrite reserved artifact {name}")
    prior_root = RESULTS / "phi-granite-pure-kl-coverage-v1"
    prior_path = prior_root / "cases-v1.json"
    prior = read(prior_path)
    original_path = RESULTS / "phi-granite-natural-pilot-v1/cases-v1.json"
    original = read(original_path)
    coverage = load(prior_root / "prepare_data.py", "layer_data_coverage")
    original_prepare = load(RESULTS / "phi-granite-natural-pilot-v1/prepare_data.py", "layer_data_original")
    rendering_path = RESULTS / "phi-granite-natural-pilot-v1/mesh_rendering.py"
    rendering = load(rendering_path, "layer_data_rendering")
    repo = RESULTS.parent.parent
    mesh_path = repo / "research/router/research/real_kv_transfer/mesh_data.py"
    mesh = load(mesh_path, "layer_data_mesh")
    from transformers import AutoTokenizer

    tokenizers = {
        alias: AutoTokenizer.from_pretrained(record["path"], local_files_only=True, use_fast=True)
        for alias, record in original["tokenizers"].items()
    }
    excluded, files = exclusions()
    receipt = {"schema": "selected-layer-exclusions/v1", "files": files,
               "article_sha256s": sorted(excluded), "articles": len(excluded),
               "article_list_sha256": canonical(sorted(excluded)), "selection_outcome_blind": True, **FLAGS}
    coverage.SEED = SELECTION_SEED
    proof = prior["granite_prefix_quartile_matching"]
    validation = coverage.select_matched(
        split="dev", study_split="validation", per_stratum=8, candidate_count=3940,
        proof=proof, parquet_paths=[Path(record["path"]) for record in original["corpus"]["pin"]["files"]],
        pin_path=RESULTS / "data-scale-v1/corpus-pin.json", mesh_data=mesh,
        rendering=rendering, tokenizers=tokenizers, original_prepare=original_prepare,
        unavailable=set(excluded),
    )
    train = [row for row in prior["cases"] if row["study_split"] == "training"]
    wrong = {}
    for bucket in coverage.BUCKETS:
        group = [row["id"] for row in validation if row["prefix_bucket"] == bucket]
        wrong.update({value: group[(i + 1) % len(group)] for i, value in enumerate(group)})
    payload = {
        "schema": "phi-granite-selected-layer-comparison-cases/v1",
        "selection_seed": SELECTION_SEED, "seed": RUNTIME_SEED, "runtime_seed": RUNTIME_SEED,
        "cases": [*train, *validation], "training_ids": prior["training_ids"],
        "initialization_ids": original["initialization_ids"],
        "initialization_ids_sha256": canonical(original["initialization_ids"]),
        "initialization_seed": original["seeds"]["initialization"],
        "validation_ids": [row["id"] for row in validation],
        "training_order": prior["training_order"], "training_order_sha256": prior["training_order_sha256"],
        "training_schedule": prior["training_order"], "training_schedule_sha256": canonical(prior["training_order"]),
        "granite_prefix_quartile_matching": proof, "wrong_source_ids": wrong,
        "wrong_source_evidence": wrong_source_evidence(validation, wrong),
        "capture_reuse_ids": prior["training_ids"], "capture_required_ids": [row["id"] for row in validation],
        "corpus": original["corpus"], "tokenizers": original["tokenizers"],
        "parent_train_data": binding(prior_path), "parent_initialization_data": binding(original_path),
        "exclusion_articles_sha256": receipt["article_list_sha256"],
        "selection_outcome_blind": True, "updates_per_arm": 2048, "epochs": 1, "scored_tokens": 64, **FLAGS,
    }
    payload["payload_sha256"] = canonical(payload)
    validate(payload, prior, excluded)
    reused_path = prior_root / "upload-v1/training-captures.json"
    new_path = prior_root / "retrieved-v1/h100/run-v1/source/captures.json"
    all_captures = {**read(reused_path), **read(new_path)}
    captures = {case_id: all_captures[case_id] for case_id in payload["training_ids"]}
    index = {row["id"]: row for row in train}
    assert len(captures) == 2048
    for case_id, capture in captures.items():
        assert capture["article_sha256"] == index[case_id]["article_sha256"]
        assert capture["file"]["path"].startswith("/home/ubuntu/model-mesh-20260926/")
    write(ROOT / "exclusions-v1.json", receipt)
    write(ROOT / "cases-v1.json", payload)
    write(ROOT / "training-captures-v1.json", captures)
    ready = {"schema": "selected-layer-data-readiness/v1", "train_cases": 2048, "fresh_dev_cases": 64,
             "initialization_cases": 16, "excluded_articles": len(excluded), "exposure_files": len(files),
             "training_order_unchanged": True, "training_capture_tensors_transferred": False,
             "selection_outcome_blind": True, "training_performed": False,
             "inputs": [binding(p) for p in (prior_path, original_path, reused_path, new_path,
                                                   Path(__file__), prior_root / "prepare_data.py", rendering_path, mesh_path)],
             "outputs": [binding(ROOT / name) for name in ("cases-v1.json", "exclusions-v1.json", "training-captures-v1.json")], **FLAGS}
    write(ROOT / "data-readiness-v1.json", ready)
    print(json.dumps({key: value for key, value in ready.items() if key not in {"inputs", "outputs"}}, sort_keys=True))


if __name__ == "__main__":
    main()
