"""Prepare an outcome-blind natural DEV corpus for relative transfer controls."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "native-relative-transfer-cases/v1"
SEED = 2026093004
ALIASES = ("granite", "olmo2", "phi3", "qwen3")
BUCKETS = (("approximately-256", 1200, 160, 360), ("approximately-512", 2400, 360, 720))
ARTICLE_RE = re.compile(r'"article_sha256"\s*:\s*"([0-9a-f]{64})"')


class DataError(RuntimeError):
    """The frozen natural-data contract changed."""


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise DataError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def exposed_article_hashes(results: Path, *, exclude: Path | None = None) -> set[str]:
    found: set[str] = set()
    excluded = exclude.resolve() if exclude is not None else None
    for path in sorted(results.rglob("*")):
        if not path.is_file() or path.is_symlink() or (excluded is not None and path.resolve() == excluded):
            continue
        if path.suffix.lower() not in {".json", ".jsonl", ".md", ".py", ".txt"}:
            continue
        try:
            if path.stat().st_size > 256 << 20:
                continue
            text = path.read_text(errors="strict")
        except (OSError, UnicodeError):
            continue
        found.update(ARTICLE_RE.findall(text))
    return found


def _ids_summary(ids: Sequence[int]) -> dict[str, Any]:
    values = [int(value) for value in ids]
    return {"count": len(values), "sha256": canonical_sha256(values)}


def _render_checks(
    case: Mapping[str, Any], tokenizers: Mapping[str, Any], rendering: Any,
    *, lower: int, upper: int,
) -> dict[str, Any] | None:
    checks: dict[str, Any] = {}
    for alias in ALIASES:
        rendered = rendering.render_natural(tokenizers[alias], case, scored_tokens=64)
        prefix = int(rendered["prefix_tokens"])
        continuation = len(rendered["continuation_ids"])
        if not lower <= prefix <= upper or prefix > 1024 or prefix + continuation > 1200:
            return None
        if continuation != 65 or len(rendered["target_ids"]) != 64:
            raise DataError("natural scored-token geometry changed")
        checks[alias] = {
            "prefix_ids": _ids_summary(rendered["prefix_ids"]),
            "continuation_ids": _ids_summary(rendered["continuation_ids"]),
            "target_ids": _ids_summary(rendered["target_ids"]),
            "prefix_tokens": prefix,
            "total_tokens_through_targets": prefix + continuation,
            "split_character": int(rendered["split_character"]),
            "prefix_sha256": rendered["prefix_sha256"],
            "continuation_sha256": rendered["continuation_sha256"],
        }
    return checks


def _tokenizer_bindings(paths: Mapping[str, Path]) -> dict[str, Any]:
    bindings: dict[str, Any] = {}
    ignored = (".safetensors", ".bin", ".pt", ".pth", ".index.json")
    for alias in ALIASES:
        root = paths[alias]
        files = []
        for path in sorted(root.iterdir()):
            if path.is_file() and not path.name.endswith(ignored):
                files.append({"name": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)})
        if not files:
            raise DataError(f"{alias} tokenizer file closure is empty")
        bindings[alias] = {"path": str(root.resolve()), "files": files}
    return bindings


def build_payload(
    *, parquet_paths: Sequence[Path], pin_path: Path, mesh_data: Any, rendering: Any,
    tokenizers: Mapping[str, Any], tokenizer_paths: Mapping[str, Path], exposed: set[str],
) -> dict[str, Any]:
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for bucket, prefix_chars, lower, upper in BUCKETS:
        candidates = mesh_data.load_wikitext_cases(
            parquet_paths, split="dev", count=512, seed=SEED,
            prefix_chars=prefix_chars, continuation_chars=2500, pin_path=pin_path,
        )
        bucket_rows = []
        for raw in candidates:
            article = str(raw["article_sha256"])
            if article in exposed or article in used:
                continue
            checks = _render_checks(raw, tokenizers, rendering, lower=lower, upper=upper)
            if checks is None:
                continue
            row = dict(raw)
            row["prefix_bucket"] = bucket
            row["render_checks"] = checks
            bucket_rows.append(row)
            used.add(article)
            if len(bucket_rows) == 16:
                break
        if len(bucket_rows) != 16:
            raise DataError(f"only {len(bucket_rows)} novel cases satisfy {bucket}")
        selected.extend(bucket_rows)

    wrong_source_ids: dict[str, str] = {}
    for bucket, *_ in BUCKETS:
        rows = [row for row in selected if row["prefix_bucket"] == bucket]
        for index, row in enumerate(rows):
            wrong_source_ids[row["id"]] = rows[(index + 1) % len(rows)]["id"]
    by_id = {row["id"]: row for row in selected}
    if any(
        case_id == donor_id
        or by_id[case_id]["article_sha256"] == by_id[donor_id]["article_sha256"]
        or by_id[case_id]["prefix_bucket"] != by_id[donor_id]["prefix_bucket"]
        for case_id, donor_id in wrong_source_ids.items()
    ):
        raise DataError("wrong-source derangement changed")

    pin = json.loads(pin_path.read_text())
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "seed": SEED,
        "scope": "same DEV split; no heldout or quality-certification claim",
        "scored_tokens": 64,
        "cases": selected,
        "wrong_source_ids": wrong_source_ids,
        "wrong_source_evidence": [
            {
                "case_id": row["id"],
                "case_article_sha256": row["article_sha256"],
                "case_document_sha256": row["document_sha256"],
                "donor_case_id": wrong_source_ids[row["id"]],
                "donor_article_sha256": by_id[wrong_source_ids[row["id"]]]["article_sha256"],
                "donor_document_sha256": by_id[wrong_source_ids[row["id"]]]["document_sha256"],
            }
            for row in selected
        ],
        "wrong_source_control": {
            "kind": "deterministic-corrupted-source-content/v1",
            "derangement": "rotate each 16-case prefix bucket by one in frozen case order",
            "resampling": "linearly resample donor de-RoPE source content on token axis to the correct source token count before applying the correct source-to-recipient alignment plan",
            "semantic_alignment_claimed": False,
        },
        "prefix_buckets": {bucket: 16 for bucket, *_ in BUCKETS},
        "limits": {"maximum_prefix_tokens_each_recipient": 1024, "maximum_total_tokens_each_recipient": 1200},
        "novelty": {
            "excluded_exposed_article_count": len(exposed),
            "excluded_exposed_article_hashes_sha256": canonical_sha256(sorted(exposed)),
            "selected_article_count": len(used),
            "all_selected_absent_from_exposed": not bool(used & exposed),
            "article_disjoint": len(used) == 32,
        },
        "corpus": {
            "pin": pin,
            "pin_sha256": file_sha256(pin_path),
            "parquet_files": [
                {"name": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)}
                for path in parquet_paths
            ],
        },
        "tokenizers": _tokenizer_bindings(tokenizer_paths),
        "quality_certified": False,
        "heldout_claimed": False,
        "training_authorized": False,
    }
    payload["payload_sha256"] = canonical_sha256(payload)
    validate_payload(payload)
    return payload


def validate_payload(payload: Mapping[str, Any]) -> None:
    body = dict(payload)
    observed = body.pop("payload_sha256", None)
    cases = payload.get("cases")
    wrong = payload.get("wrong_source_ids")
    evidence = payload.get("wrong_source_evidence")
    if (
        payload.get("schema") != SCHEMA
        or observed != canonical_sha256(body)
        or payload.get("scored_tokens") != 64
        or not isinstance(cases, list)
        or len(cases) != 32
        or not isinstance(wrong, Mapping)
        or set(wrong) != {row.get("id") for row in cases}
        or not isinstance(evidence, list)
        or len(evidence) != 32
        or payload.get("quality_certified") is not False
        or payload.get("heldout_claimed") is not False
        or payload.get("training_authorized") is not False
    ):
        raise DataError("payload envelope changed")
    ids = [row["id"] for row in cases]
    articles = [row["article_sha256"] for row in cases]
    if len(set(ids)) != 32 or len(set(articles)) != 32:
        raise DataError("case identity or article disjointness changed")
    if {row["prefix_bucket"] for row in cases} != {bucket for bucket, *_ in BUCKETS}:
        raise DataError("prefix bucket inventory changed")
    if any(ids.count(value) != 1 for value in wrong.values()):
        raise DataError("wrong-source mapping is not a derangement permutation")
    indexed = {row["id"]: row for row in cases}
    expected_evidence = [
        {
            "case_id": row["id"],
            "case_article_sha256": row["article_sha256"],
            "case_document_sha256": row["document_sha256"],
            "donor_case_id": wrong[row["id"]],
            "donor_article_sha256": indexed[str(wrong[row["id"]])]["article_sha256"],
            "donor_document_sha256": indexed[str(wrong[row["id"]])]["document_sha256"],
        }
        for row in cases
    ]
    if evidence != expected_evidence:
        raise DataError("wrong-source identity and hash evidence changed")
    for row in cases:
        donor = indexed.get(str(wrong[row["id"]]))
        if donor is None or donor is row or donor["prefix_bucket"] != row["prefix_bucket"]:
            raise DataError("wrong-source mapping changed")
        if set(row.get("render_checks", {})) != set(ALIASES):
            raise DataError("four-recipient render evidence changed")
        for check in row["render_checks"].values():
            if check.get("target_ids", {}).get("count") != 64 or check.get("continuation_ids", {}).get("count") != 65:
                raise DataError("scored-token count changed")
            if check.get("prefix_tokens", 0) > 1024 or check.get("total_tokens_through_targets", 0) > 1200:
                raise DataError("token limit changed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", type=Path, required=True)
    parser.add_argument("--mesh-data", type=Path, required=True)
    parser.add_argument("--rendering", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, action="append", required=True)
    parser.add_argument("--tokenizer", action="append", required=True, help="alias=local_path")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer_paths = {item.split("=", 1)[0]: Path(item.split("=", 1)[1]) for item in args.tokenizer}
    if set(tokenizer_paths) != set(ALIASES) or args.output.exists() or args.output.is_symlink():
        raise DataError("tokenizer aliases or exclusive output changed")
    os.environ.update({"USE_TF": "0", "USE_FLAX": "0", "CUDA_VISIBLE_DEVICES": ""})
    from transformers import AutoTokenizer
    tokenizers = {
        alias: AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        for alias, path in tokenizer_paths.items()
    }
    payload = build_payload(
        parquet_paths=args.parquet, pin_path=args.pin,
        mesh_data=load_module(args.mesh_data, "relative_transfer_mesh_data"),
        rendering=load_module(args.rendering, "relative_transfer_rendering"),
        tokenizers=tokenizers, tokenizer_paths=tokenizer_paths,
        exposed=exposed_article_hashes(args.results, exclude=args.output),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
