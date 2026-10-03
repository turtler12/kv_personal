"""Freeze outcome-blind one-pass scaled TRAIN and fresh validation data."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "natural-scale-pilot-cases/v1"
TRAIN_SEED = 2026100106
VALIDATION_SEED = 2026100107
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


def _scale_order(
    prior_order: Sequence[Mapping[str, Any]], anchor_order: Sequence[str],
    assignments: Mapping[str, Sequence[str]],
) -> list[dict[str, Any]]:
    frozen = [dict(record) for record in prior_order]
    additions = [[assignments[case_id][block] for case_id in anchor_order]
                 for block in range(12)]
    return [*frozen, *[
        {"step": (block + 4) * 128 + index + 1, "block": block + 5, "case_id": case_id}
        for block, values in enumerate(additions) for index, case_id in enumerate(values)
    ]]


def _select_matched_extras(
    *, prior: Sequence[dict[str, Any]], prior_order: Sequence[str], parquet_paths: Sequence[Path],
    pin_path: Path, mesh_data: Any, rendering: Any, tokenizers: Mapping[str, Any],
    unavailable: set[str],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    prior_index = {row["id"]: row for row in prior}
    selected: list[dict[str, Any]] = []
    assignments: dict[str, list[str]] = {case_id: [] for case_id in prior_order}
    for bucket, prefix_chars, lower, upper in BUCKETS:
        prior_bucket = [prior_index[case_id] for case_id in prior_order
                        if prior_index[case_id]["prefix_bucket"] == bucket]
        if len(prior_bucket) != 64:
            raise DataError("prior block bucket balance changed")
        ranked = sorted(prior_bucket, key=lambda row: (
            row["render_checks"]["phi3"]["prefix_tokens"], row["id"]
        ))
        stratum = {row["id"]: index // 16 for index, row in enumerate(ranked)}
        candidates = mesh_data.load_wikitext_cases(
            parquet_paths, split="train", count=4096, seed=TRAIN_SEED,
            prefix_chars=prefix_chars, continuation_chars=2500, pin_path=pin_path,
        )
        pool: list[dict[str, Any]] = []
        for raw in candidates:
            if raw["article_sha256"] in unavailable:
                continue
            checks = _render_checks(raw, tokenizers, rendering, lower=lower, upper=upper)
            if checks is None:
                continue
            row = dict(raw)
            row.update({"study_split": "training", "prefix_bucket": bucket,
                        "render_checks": checks, "training_origin": "new_train"})
            pool.append(row)
            if len(pool) == 1024:
                break
        if len(pool) < 768:
            raise DataError(f"only {len(pool)} novel match candidates satisfy {bucket}")
        unused = {row["id"]: row for row in pool}
        for case in prior_bucket:
            wanted = int(case["render_checks"]["phi3"]["prefix_tokens"])
            choices = sorted(unused.values(), key=lambda row: (
                abs(int(row["render_checks"]["phi3"]["prefix_tokens"]) - wanted),
                hashlib.sha256(f"{TRAIN_SEED}:match:{case['id']}:{row['id']}".encode()).hexdigest(),
                row["id"],
            ))[:12]
            if len(choices) != 12:
                raise DataError("insufficient distinct matched TRAIN candidates")
            for row in choices:
                row["matched_prior_case_id"] = case["id"]
                row["phi_prefix_token_delta"] = int(
                    row["render_checks"]["phi3"]["prefix_tokens"]
                ) - wanted
                row["phi_prefix_quantile_stratum"] = stratum[case["id"]] + 1
                assignments[case["id"]].append(row["id"])
                selected.append(row)
                unavailable.add(row["article_sha256"])
                del unused[row["id"]]
        for row in prior_bucket:
            row["phi_prefix_quantile_stratum"] = stratum[row["id"]] + 1
    if len(selected) != 1536 or any(len(values) != 12 for values in assignments.values()):
        raise DataError("matched TRAIN assignment count changed")
    return selected, assignments


def build_payload(
    *, parquet_paths: Sequence[Path], pin_path: Path, mesh_data: Any, rendering: Any,
    tokenizers: Mapping[str, Any], tokenizer_paths: Mapping[str, Path], exposed: set[str],
    prior_payload: Mapping[str, Any], prior_path: Path,
) -> dict[str, Any]:
    prior_cases = prior_payload.get("cases")
    prior_ids = prior_payload.get("training_ids")
    if (prior_payload.get("schema") != "natural-coverage-pilot-cases/v1"
            or not isinstance(prior_cases, list) or not isinstance(prior_ids, list)
            or len(prior_ids) != 512):
        raise DataError("prior TRAIN payload changed")
    prior_index = {row.get("id"): row for row in prior_cases}
    reused = []
    for case_id in prior_ids:
        row = dict(prior_index[case_id])
        if row.get("study_split") != "training" or row.get("split") != "train":
            raise DataError("prior optimization case changed partition")
        row["training_origin"] = "reused_prior_coverage_train"
        reused.append(row)
    prior_order = prior_payload.get("training_order")
    anchor_order = prior_payload.get("prior_training", {}).get("prior_epoch1_order")
    if (not isinstance(prior_order, list) or len(prior_order) != 512
            or not isinstance(anchor_order, list) or len(anchor_order) != 128
            or {row["case_id"] for row in prior_order} != set(prior_ids)
            or not set(anchor_order) <= set(prior_ids)):
        raise DataError("prior coverage order or anchor changed")
    anchor_rows = [next(row for row in reused if row["id"] == case_id)
                   for case_id in anchor_order]
    unavailable = set(exposed)
    extras, assignments = _select_matched_extras(
        prior=anchor_rows, prior_order=anchor_order, parquet_paths=parquet_paths,
        pin_path=pin_path, mesh_data=mesh_data, rendering=rendering,
        tokenizers=tokenizers, unavailable=unavailable,
    )
    validation = _select(
        split="dev", study_split="validation", seed=VALIDATION_SEED, count_per_bucket=32,
        parquet_paths=parquet_paths, pin_path=pin_path, mesh_data=mesh_data,
        rendering=rendering, tokenizers=tokenizers, unavailable=unavailable,
    )
    for row in validation:
        row["training_origin"] = "not_training"
    training = [*reused, *extras]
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
    order = _scale_order(prior_order, anchor_order, assignments)
    pin = json.loads(pin_path.read_text())
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "seeds": {"training": TRAIN_SEED, "validation": VALIDATION_SEED},
        "scope": "one-pass scaled TRAIN and fresh development validation; no heldout or quality claim",
        "scored_tokens": 64,
        "cases": cases,
        "training_ids": training_ids,
        "validation_ids": validation_ids,
        "training_order": order,
        "training_order_sha256": canonical_sha256(order),
        "epochs": 1,
        "blocks": 16,
        "updates": 2048,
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
            "training": {"count": 2048, "per_bucket": 1024, "source_partition": "train",
                         "reused_prior_coverage_train": 512, "new_train": 1536},
            "validation": {"count": 64, "per_bucket": 32, "source_partition": "dev"},
        },
        "prior_training": {"file": {"path": str(prior_path.resolve()),
                                      "bytes": prior_path.stat().st_size,
                                      "sha256": file_sha256(prior_path)},
                           "payload_sha256": prior_payload["payload_sha256"],
                           "reused_case_ids": prior_ids,
                           "reused_case_ids_sha256": canonical_sha256(prior_ids),
                           "prior_training_order": prior_order,
                           "prior_training_order_sha256": canonical_sha256(prior_order),
                           "anchor_order": anchor_order,
                           "anchor_order_sha256": canonical_sha256(anchor_order)},
        "limits": {"maximum_prefix_tokens_each_recipient": 1024,
                   "maximum_total_tokens_each_recipient": 1200},
        "novelty": {
            "excluded_exposed_article_count": len(exposed),
            "excluded_exposed_article_hashes_sha256": canonical_sha256(sorted(exposed)),
            "new_selected_article_count": len(extras) + len(validation),
            "all_new_selected_absent_from_exposed": not bool(
                {row["article_sha256"] for row in [*extras, *validation]} & exposed
            ),
            "all_2112_article_disjoint": len({row["article_sha256"] for row in cases}) == 2112,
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
    prior = payload.get("prior_training")
    if (
        payload.get("schema") != SCHEMA or observed != canonical_sha256(body)
        or payload.get("seeds") != {"training": TRAIN_SEED, "validation": VALIDATION_SEED}
        or payload.get("scored_tokens") != 64 or payload.get("epochs") != 1
        or payload.get("blocks") != 16 or payload.get("updates") != 2048
        or not isinstance(cases, list) or len(cases) != 2112
        or not isinstance(training_ids, list) or len(training_ids) != 2048
        or not isinstance(validation_ids, list) or len(validation_ids) != 64
        or not isinstance(order, list) or len(order) != 2048
        or payload.get("training_order_sha256") != canonical_sha256(order)
        or not isinstance(wrong, Mapping) or not isinstance(evidence, list) or len(evidence) != 2112
        or not isinstance(prior, Mapping) or payload.get("data_only") is not True
        or payload.get("quality_certified") is not False or payload.get("heldout_claimed") is not False
    ):
        raise DataError("payload envelope changed")
    ids = [str(row.get("id")) for row in cases]
    articles = [str(row.get("article_sha256")) for row in cases]
    if (len(set(ids)) != 2112 or len(set(articles)) != 2112 or set(wrong) != set(ids)
            or len(set(wrong.values())) != 2112):
        raise DataError("case identity, novelty, or wrong-source closure changed")
    indexed = {row["id"]: row for row in cases}
    expected_training = [row["id"] for row in cases if row.get("study_split") == "training"]
    expected_validation = [row["id"] for row in cases if row.get("study_split") == "validation"]
    if training_ids != expected_training or validation_ids != expected_validation:
        raise DataError("study split inventory or order changed")
    if any(row.get("split") != ("train" if row.get("study_split") == "training" else "dev")
           for row in cases):
        raise DataError("public corpus partition changed")
    if (any(set(row) != {"step", "block", "case_id"} for row in order)
            or {row.get("case_id") for row in order} != set(training_ids)
            or [row.get("step") for row in order] != list(range(1, 2049))
            or [row.get("block") for row in order]
            != [block for block in range(1, 17) for _ in range(128)]):
        raise DataError("training schedule changed")
    prior_order = prior.get("prior_training_order")
    anchors = prior.get("anchor_order")
    if (not isinstance(prior_order, list) or len(prior_order) != 512
            or prior.get("prior_training_order_sha256") != canonical_sha256(prior_order)
            or order[:512] != prior_order
            or not isinstance(anchors, list) or len(anchors) != 128
            or prior.get("anchor_order_sha256") != canonical_sha256(anchors)):
        raise DataError("prior coverage schedule or anchor changed")
    for position, anchor_id in enumerate(anchors):
        anchor = indexed.get(str(anchor_id))
        if anchor is None or anchor.get("training_origin") != "reused_prior_coverage_train":
            raise DataError("anchor no longer names reused TRAIN")
        for block in range(4, 16):
            extra = indexed[str(order[block * 128 + position]["case_id"])]
            if (extra.get("training_origin") != "new_train"
                    or extra.get("matched_prior_case_id") != anchor_id
                    or extra.get("prefix_bucket") != anchor.get("prefix_bucket")
                    or extra.get("phi_prefix_quantile_stratum")
                    != anchor.get("phi_prefix_quantile_stratum")):
                raise DataError("matched TRAIN block assignment changed")
    for block in range(16):
        block_rows = [indexed[str(record["case_id"])]
                      for record in order[block * 128:(block + 1) * 128]]
        if len({row["id"] for row in block_rows}) != 128:
            raise DataError("TRAIN block repeats a case")
        if Counter(row["prefix_bucket"] for row in block_rows) != {
            "approximately-256": 64, "approximately-512": 64
        }:
            raise DataError("TRAIN block bucket balance changed")
        if Counter((row["prefix_bucket"], row.get("phi_prefix_quantile_stratum"))
                   for row in block_rows) != {
            (bucket, stratum): 16
            for bucket in ("approximately-256", "approximately-512")
            for stratum in range(1, 5)
        }:
            raise DataError("TRAIN block Phi quantile balance changed")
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
    for study_split, count in (("training", 1024), ("validation", 32)):
        for bucket, *_ in BUCKETS:
            if sum(row["study_split"] == study_split and row["prefix_bucket"] == bucket
                   for row in cases) != count:
                raise DataError("split/bucket balance changed")
    origins = Counter(row.get("training_origin") for row in cases)
    if origins != {"reused_prior_coverage_train": 512, "new_train": 1536,
                   "not_training": 64}:
        raise DataError("training reuse/new inventory changed")
    reused_ids = [row["id"] for row in cases
                  if row.get("training_origin") == "reused_prior_coverage_train"]
    prior_file = prior.get("file")
    if (not isinstance(prior_file, Mapping) or set(prior_file) != {"path", "bytes", "sha256"}
            or prior.get("reused_case_ids") != reused_ids
            or prior.get("reused_case_ids_sha256") != canonical_sha256(reused_ids)
            or not isinstance(prior.get("payload_sha256"), str)
            or len(prior["payload_sha256"]) != 64):
        raise DataError("prior TRAIN provenance changed")
    anchor_set = set(anchors)
    for row in cases:
        if row.get("training_origin") == "new_train":
            if (row.get("matched_prior_case_id") not in anchor_set
                    or row.get("phi_prefix_quantile_stratum") not in range(1, 5)
                    or isinstance(row.get("phi_prefix_token_delta"), bool)
                    or not isinstance(row.get("phi_prefix_token_delta"), int)):
                raise DataError("new TRAIN matching evidence changed")

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", type=Path, required=True)
    parser.add_argument("--mesh-data", type=Path, required=True)
    parser.add_argument("--rendering", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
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
        prior_payload=json.loads(args.prior.read_text()), prior_path=args.prior,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
