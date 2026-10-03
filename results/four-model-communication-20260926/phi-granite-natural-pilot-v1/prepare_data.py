"""Freeze outcome-blind WikiText data for an independent Phi-to-Granite pilot."""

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


SCHEMA = "phi-granite-natural-pilot-cases/v1"
INIT_SEED = 2026100103
TRAIN_SEED = 2026100108
VALIDATION_SEED = 2026100109
ORDER_SEED = 2026100110
ALIASES = ("granite", "olmo2", "phi3", "qwen3")
BUCKETS = (("approximately-256", 1200, 160, 360), ("approximately-512", 2400, 360, 720))
ARTICLE_RE = re.compile(r'"article_sha256"\s*:\s*"([0-9a-f]{64})"')


class DataError(RuntimeError):
    """The frozen distillation-data contract changed."""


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
        if not path.is_file() or path.is_symlink() or (excluded and path.resolve() == excluded):
            continue
        if path.suffix.lower() not in {".json", ".jsonl", ".md", ".py", ".txt"}:
            continue
        try:
            if path.stat().st_size > 256 << 20:
                continue
            found.update(ARTICLE_RE.findall(path.read_text(errors="strict")))
        except (OSError, UnicodeError):
            continue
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
    ignored = (".safetensors", ".bin", ".pt", ".pth", ".index.json")
    result: dict[str, Any] = {}
    for alias in ALIASES:
        files = [
            {"name": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)}
            for path in sorted(paths[alias].iterdir())
            if path.is_file() and not path.name.endswith(ignored)
        ]
        if not files:
            raise DataError(f"{alias} tokenizer file closure is empty")
        result[alias] = {"path": str(paths[alias].resolve()), "files": files}
    return result


def _select(
    *, split: str, study_split: str, seed: int, count_per_bucket: int,
    parquet_paths: Sequence[Path], pin_path: Path, mesh_data: Any, rendering: Any,
    tokenizers: Mapping[str, Any], unavailable: set[str],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for bucket, prefix_chars, lower, upper in BUCKETS:
        candidates = mesh_data.load_wikitext_cases(
            parquet_paths, split=split, count=1024, seed=seed,
            prefix_chars=prefix_chars, continuation_chars=2500, pin_path=pin_path,
        )
        rows: list[dict[str, Any]] = []
        for raw in candidates:
            article = str(raw["article_sha256"])
            if article in unavailable:
                continue
            checks = _render_checks(raw, tokenizers, rendering, lower=lower, upper=upper)
            if checks is None:
                continue
            row = dict(raw)
            row.update({"study_split": study_split, "prefix_bucket": bucket,
                        "render_checks": checks})
            rows.append(row)
            unavailable.add(article)
            if len(rows) == count_per_bucket:
                break
        if len(rows) != count_per_bucket:
            raise DataError(f"only {len(rows)} novel {study_split} cases satisfy {bucket}")
        selected.extend(rows)
    return selected


def _training_order(training_ids: Sequence[str]) -> list[dict[str, Any]]:
    ordered = sorted(training_ids, key=lambda value: (
        hashlib.sha256(f"{ORDER_SEED}:order:{value}".encode()).hexdigest(), value
    ))
    return [{"step": index + 1, "block": 1, "case_id": case_id}
            for index, case_id in enumerate(ordered)]


def _initialization_ids(training: Sequence[Mapping[str, Any]]) -> list[str]:
    selected: list[str] = []
    for bucket, *_ in BUCKETS:
        rows = sorted(
            (row for row in training if row["prefix_bucket"] == bucket),
            key=lambda row: (row["render_checks"]["granite"]["prefix_tokens"], row["id"]),
        )
        if len(rows) != 64:
            raise DataError("initialization bucket inventory changed")
        for quartile in range(4):
            cohort = rows[quartile * 16:(quartile + 1) * 16]
            chosen = sorted(cohort, key=lambda row: (
                hashlib.sha256(f"{INIT_SEED}:init:{row['id']}".encode()).hexdigest(), row["id"]
            ))[:2]
            selected.extend(str(row["id"]) for row in chosen)
    return selected


def build_payload(
    *, parquet_paths: Sequence[Path], pin_path: Path, mesh_data: Any, rendering: Any,
    tokenizers: Mapping[str, Any], tokenizer_paths: Mapping[str, Path], exposed: set[str],
) -> dict[str, Any]:
    unavailable = set(exposed)
    training = _select(
        split="train", study_split="training", seed=TRAIN_SEED, count_per_bucket=64,
        parquet_paths=parquet_paths, pin_path=pin_path, mesh_data=mesh_data,
        rendering=rendering, tokenizers=tokenizers, unavailable=unavailable,
    )
    validation = _select(
        split="dev", study_split="validation", seed=VALIDATION_SEED, count_per_bucket=16,
        parquet_paths=parquet_paths, pin_path=pin_path, mesh_data=mesh_data,
        rendering=rendering, tokenizers=tokenizers, unavailable=unavailable,
    )
    cases = [*training, *validation]
    training_ids = [row["id"] for row in training]
    validation_ids = [row["id"] for row in validation]
    wrong: dict[str, str] = {}
    for study_split in ("training", "validation"):
        for bucket, *_ in BUCKETS:
            rows = [row for row in cases if row["study_split"] == study_split
                    and row["prefix_bucket"] == bucket]
            for index, row in enumerate(rows):
                wrong[row["id"]] = rows[(index + 1) % len(rows)]["id"]
    indexed = {row["id"]: row for row in cases}
    order = _training_order(training_ids)
    initialization_ids = _initialization_ids(training)
    scratch = max(training, key=lambda row: (
        row["render_checks"]["granite"]["prefix_tokens"] + 64,
        row["render_checks"]["phi3"]["prefix_tokens"],
        hashlib.sha256(f"{INIT_SEED}:scratch:{row['id']}".encode()).hexdigest(),
    ))
    pin = json.loads(pin_path.read_text())
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "seeds": {"training": TRAIN_SEED, "validation": VALIDATION_SEED,
                  "order": ORDER_SEED, "initialization": INIT_SEED},
        "scope": "independent Phi-to-Granite TRAIN and development validation; no heldout or quality claim",
        "edge": {"source": "phi3", "target": "granite"},
        "scored_tokens": 64,
        "cases": cases,
        "training_ids": training_ids,
        "validation_ids": validation_ids,
        "training_order": order,
        "training_order_sha256": canonical_sha256(order),
        "epochs": 1,
        "updates": 128,
        "initialization_ids": initialization_ids,
        "initialization_ids_sha256": canonical_sha256(initialization_ids),
        "initialization": {"count": 16, "per_bucket": 8,
                           "per_bucket_granite_prefix_quartile": 2,
                           "selection": "hash-ranked within frozen Granite prefix-token quartiles"},
        "scratch_train_id": scratch["id"],
        "scratch_geometry": {
            "granite_prefix_tokens": scratch["render_checks"]["granite"]["prefix_tokens"],
            "granite_prefix_plus_targets": scratch["render_checks"]["granite"]["prefix_tokens"] + 64,
            "phi3_prefix_tokens": scratch["render_checks"]["phi3"]["prefix_tokens"],
        },
        "wrong_source_ids": wrong,
        "wrong_source_evidence": [
            {"case_id": row["id"], "case_article_sha256": row["article_sha256"],
             "donor_case_id": wrong[row["id"]],
             "donor_article_sha256": indexed[wrong[row["id"]]]["article_sha256"]}
            for row in cases
        ],
        "wrong_source_control": {
            "kind": "deterministic-corrupted-source-content/v1",
            "derangement": "rotate within each frozen study-split and prefix-bucket order",
            "resampling": "linear token-axis resampling before the correct alignment plan",
            "semantic_alignment_claimed": False,
        },
        "inventory": {
            "training": {"count": 128, "per_bucket": 64, "source_partition": "train"},
            "validation": {"count": 32, "per_bucket": 16, "source_partition": "dev"},
        },
        "limits": {"maximum_prefix_tokens_each_recipient": 1024,
                   "maximum_total_tokens_each_recipient": 1200},
        "novelty": {
            "excluded_exposed_article_count": len(exposed),
            "excluded_exposed_article_hashes_sha256": canonical_sha256(sorted(exposed)),
            "selected_article_count": len(cases),
            "all_selected_absent_from_exposed": not bool(
                {row["article_sha256"] for row in cases} & exposed
            ),
            "article_disjoint": len({row["article_sha256"] for row in cases}) == 160,
        },
        "corpus": {
            "pin": pin, "pin_sha256": file_sha256(pin_path),
            "parquet_files": [
                {"name": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)}
                for path in parquet_paths
            ],
        },
        "tokenizers": _tokenizer_bindings(tokenizer_paths),
        "data_only": True,
        "quality_certified": False,
        "heldout_claimed": False,
    }
    payload["payload_sha256"] = canonical_sha256(payload)
    validate_payload(payload)
    return payload


def validate_payload(payload: Mapping[str, Any]) -> None:
    body = dict(payload)
    observed = body.pop("payload_sha256", None)
    cases = payload.get("cases")
    training_ids = payload.get("training_ids")
    validation_ids = payload.get("validation_ids")
    order = payload.get("training_order")
    wrong = payload.get("wrong_source_ids")
    evidence = payload.get("wrong_source_evidence")
    if (
        payload.get("schema") != SCHEMA or observed != canonical_sha256(body)
        or payload.get("seeds") != {"training": TRAIN_SEED, "validation": VALIDATION_SEED,
                                    "order": ORDER_SEED, "initialization": INIT_SEED}
        or payload.get("edge") != {"source": "phi3", "target": "granite"}
        or payload.get("scored_tokens") != 64 or payload.get("epochs") != 1
        or payload.get("updates") != 128 or not isinstance(cases, list) or len(cases) != 160
        or not isinstance(training_ids, list) or len(training_ids) != 128
        or not isinstance(validation_ids, list) or len(validation_ids) != 32
        or not isinstance(order, list) or len(order) != 128
        or payload.get("training_order_sha256") != canonical_sha256(order)
        or not isinstance(wrong, Mapping) or not isinstance(evidence, list) or len(evidence) != 160
        or payload.get("data_only") is not True
        or payload.get("quality_certified") is not False or payload.get("heldout_claimed") is not False
    ):
        raise DataError("payload envelope changed")
    ids = [str(row.get("id")) for row in cases]
    articles = [str(row.get("article_sha256")) for row in cases]
    if (len(set(ids)) != 160 or len(set(articles)) != 160 or set(wrong) != set(ids)
            or len(set(wrong.values())) != 160):
        raise DataError("case identity, novelty, or wrong-source closure changed")
    indexed = {row["id"]: row for row in cases}
    expected_training = [row["id"] for row in cases if row.get("study_split") == "training"]
    expected_validation = [row["id"] for row in cases if row.get("study_split") == "validation"]
    if training_ids != expected_training or validation_ids != expected_validation:
        raise DataError("study split inventory or order changed")
    if any(
        row.get("split") != ("train" if row.get("study_split") == "training" else "dev")
        for row in cases
    ):
        raise DataError("public corpus partition changed")
    if ({row.get("case_id") for row in order} != set(training_ids)
            or [row.get("step") for row in order] != list(range(1, 129))
            or any(set(row) != {"step", "block", "case_id"} or row.get("block") != 1
                   for row in order)
            or order != _training_order(training_ids)):
        raise DataError("training schedule changed")
    initialization_ids = payload.get("initialization_ids")
    if (not isinstance(initialization_ids, list) or len(initialization_ids) != 16
            or len(set(initialization_ids)) != 16
            or not set(initialization_ids) <= set(training_ids)
            or payload.get("initialization_ids_sha256")
            != canonical_sha256(initialization_ids)
            or initialization_ids != _initialization_ids(
                [indexed[case_id] for case_id in training_ids]
            )):
        raise DataError("initialization selection changed")
    for bucket, *_ in BUCKETS:
        bucket_rows = sorted(
            (indexed[case_id] for case_id in training_ids
             if indexed[case_id]["prefix_bucket"] == bucket),
            key=lambda row: (row["render_checks"]["granite"]["prefix_tokens"], row["id"]),
        )
        selected = set(initialization_ids) & {row["id"] for row in bucket_rows}
        if len(selected) != 8 or any(
            len(selected & {row["id"] for row in bucket_rows[q * 16:(q + 1) * 16]}) != 2
            for q in range(4)
        ):
            raise DataError("initialization quartile balance changed")
    scratch = max((indexed[case_id] for case_id in training_ids), key=lambda row: (
        row["render_checks"]["granite"]["prefix_tokens"] + 64,
        row["render_checks"]["phi3"]["prefix_tokens"],
        hashlib.sha256(f"{INIT_SEED}:scratch:{row['id']}".encode()).hexdigest(),
    ))
    if (payload.get("scratch_train_id") != scratch["id"]
            or payload.get("scratch_geometry") != {
                "granite_prefix_tokens": scratch["render_checks"]["granite"]["prefix_tokens"],
                "granite_prefix_plus_targets": scratch["render_checks"]["granite"]["prefix_tokens"] + 64,
                "phi3_prefix_tokens": scratch["render_checks"]["phi3"]["prefix_tokens"],
            }):
        raise DataError("scratch TRAIN selection changed")
    expected_evidence = [
        {"case_id": row["id"], "case_article_sha256": row["article_sha256"],
         "donor_case_id": wrong[row["id"]],
         "donor_article_sha256": indexed[str(wrong[row["id"]])]["article_sha256"]}
        for row in cases
    ]
    if evidence != expected_evidence:
        raise DataError("wrong-source article evidence changed")
    for row in cases:
        donor = indexed.get(str(wrong[row["id"]]))
        if (donor is None or donor is row or donor["study_split"] != row["study_split"]
                or donor["prefix_bucket"] != row["prefix_bucket"]):
            raise DataError("wrong-source derangement changed")
        if set(row.get("render_checks", {})) != set(ALIASES):
            raise DataError("four-recipient render evidence changed")
        for check in row["render_checks"].values():
            if (check.get("target_ids", {}).get("count") != 64
                    or check.get("continuation_ids", {}).get("count") != 65
                    or check.get("prefix_tokens", 0) > 1024
                    or check.get("total_tokens_through_targets", 0) > 1200):
                raise DataError("token geometry changed")
    for study_split, count in (("training", 64), ("validation", 16)):
        for bucket, *_ in BUCKETS:
            if sum(row["study_split"] == study_split and row["prefix_bucket"] == bucket
                   for row in cases) != count:
                raise DataError("split/bucket balance changed")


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
    tokenizer_paths = {item.split("=", 1)[0]: Path(item.split("=", 1)[1])
                       for item in args.tokenizer}
    if set(tokenizer_paths) != set(ALIASES) or args.output.exists() or args.output.is_symlink():
        raise DataError("tokenizer aliases or exclusive output changed")
    os.environ.update({"USE_TF": "0", "USE_FLAX": "0", "CUDA_VISIBLE_DEVICES": ""})
    from transformers import AutoTokenizer
    tokenizers = {alias: AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
                  for alias, path in tokenizer_paths.items()}
    payload = build_payload(
        parquet_paths=args.parquet, pin_path=args.pin,
        mesh_data=load_module(args.mesh_data, "distillation_mesh_data"),
        rendering=load_module(args.rendering, "distillation_rendering"),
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
