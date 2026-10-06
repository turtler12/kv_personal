"""Outcome-blind DEV availability auditor for the latent-capacity proposal."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RESULTS = STUDY.parent
WORKSPACE = RESULTS.parent.parent
PROPOSAL = STUDY / "PROPOSAL.md"
PROPOSAL_REVIEW = STUDY / "proposal-independent-review-v1.json"
BASE = (
    RESULTS
    / "qwen-granite-matched-fresh-coverage-v1/prepare_availability_count_contract.py"
)
BASE_TESTS = (
    RESULTS
    / "qwen-granite-matched-fresh-coverage-v1/test_prepare_availability_count_contract.py"
)
COMPARISON = (
    RESULTS / "qwen-granite-matched-fresh-coverage-v1/evaluation-v1/comparison-v1.json"
)
OUTPUT = HERE / "availability-audit-v1.json"
FAILURE = HERE / "availability-audit-failure-v1.json"

PROPOSAL_SHA256 = "ae6f8369c08fc357b8ef2da19bf04709b1e6b69cef510d0efdf16633e3e72ec2"
PROPOSAL_REVIEW_SHA256 = (
    "e3ae21d715b1a0cf2e52af7bc5a9bd0d7666c598e5042527f22df9aa8ed83816"
)
BASE_SHA256 = "0541324284463187ec32bc3acb1216ca62a87148f0440541cc0d3b0b2c8de825"
BASE_TESTS_SHA256 = "63bff6fad6062a543d4f759900e996d9d9c05aa7759710b8541263572fa4ec36"
COMPARISON_SHA256 = "257fbef608c9648cf76f48fa4b0cca6baf469dd9dd2fc2814f1d8e0d38af9623"
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
AUDIT_SCHEMA = "qwen-granite-latent-capacity-availability-audit/v1"
FAILURE_SCHEMA = "qwen-granite-latent-capacity-availability-audit-failure/v1"
FLAGS = {
    key: False
    for key in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


class AuditError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _identity(value: os.stat_result) -> tuple[int, int, int, int]:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def read_regular(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise AuditError(f"regular nonsymlink input required: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise AuditError(f"regular nonsymlink input required: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()
        if (
            _identity(before) != _identity(after)
            or _identity(after) != _identity(current)
            or len(raw) != after.st_size
        ):
            raise AuditError(f"input changed during read: {path}")
    finally:
        os.close(descriptor)
    return raw, {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _load_base() -> tuple[Any, dict[str, Any]]:
    raw, binding = read_regular(BASE)
    if binding["sha256"] != BASE_SHA256:
        raise AuditError("reviewed exposure auditor changed")
    spec = importlib.util.spec_from_loader(
        "latent_capacity_availability_base", loader=None
    )
    if spec is None:
        raise AuditError("cannot create reviewed exposure auditor module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(BASE)
    sys.modules[spec.name] = module
    exec(compile(raw, str(BASE), "exec"), module.__dict__)
    _, after = read_regular(BASE)
    if after != binding:
        raise AuditError("reviewed exposure auditor changed during import")
    return module, binding


REVIEWED, REVIEWED_BINDING = _load_base()


def validate_inputs() -> dict[str, Any]:
    proposal_raw, proposal_binding = read_regular(PROPOSAL)
    review_raw, review_binding = read_regular(PROPOSAL_REVIEW)
    _, base_tests_binding = read_regular(BASE_TESTS)
    _, comparison_binding = read_regular(COMPARISON)
    try:
        review = json.loads(review_raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditError("invalid proposal review") from error
    if (
        proposal_binding["sha256"] != PROPOSAL_SHA256
        or review_binding["sha256"] != PROPOSAL_REVIEW_SHA256
        or base_tests_binding["sha256"] != BASE_TESTS_SHA256
        or comparison_binding["sha256"] != COMPARISON_SHA256
        or set(review)
        != {
            "schema",
            "verdict",
            "approved",
            "reviewed_by",
            "proposal",
            "availability_audit_required_before_selection_implementation_or_gpu",
            "data_selection_approved",
            "implementation_approved",
            "gpu_execution_approved",
            *FLAGS,
        }
        or review.get("schema")
        != "qwen-granite-latent-capacity-proposal-independent-review/v1"
        or review.get("verdict") != "APPROVE_PROSPECTIVE_LATENT_CAPACITY_PROPOSAL_ONLY"
        or review.get("approved") is not True
        or review.get(
            "availability_audit_required_before_selection_implementation_or_gpu"
        )
        is not True
        or review.get("data_selection_approved") is not False
        or review.get("implementation_approved") is not False
        or review.get("gpu_execution_approved") is not False
        or not isinstance(review.get("proposal"), Mapping)
        or review["proposal"].get("bytes") != len(proposal_raw)
        or review["proposal"].get("sha256") != PROPOSAL_SHA256
        or Path(str(review["proposal"].get("path"))).resolve() != PROPOSAL.resolve()
        or any(review.get(key) is not False for key in FLAGS)
    ):
        raise AuditError("approved proposal contract changed")
    base_validated = REVIEWED.BASE.validate_inputs()
    return {
        "base": base_validated,
        "bindings": {
            "proposal": proposal_binding,
            "proposal_review": review_binding,
            "reviewed_exposure_auditor": REVIEWED_BINDING,
            "reviewed_exposure_auditor_tests": base_tests_binding,
            "accepted_matched_fresh_comparison": comparison_binding,
        },
    }


def validate_audit_only_envelope(value: Any) -> bool:
    if not isinstance(value, Mapping) or value.get("schema") != AUDIT_SCHEMA:
        return False
    body = {key: child for key, child in value.items() if key != "payload_sha256"}
    inventory = value.get("inventory")
    feasibility = value.get("feasibility")
    policy = value.get("inventory_policy")
    eligible = (
        inventory.get("eligible_candidates") if isinstance(inventory, Mapping) else None
    )
    if (
        set(value)
        != {
            "schema",
            "state",
            "input_bindings",
            "dependency_receipt",
            "exposure_closure",
            "inventory",
            "counts",
            "feasibility",
            "inventory_policy",
            "data_selected",
            "selection_performed",
            "tensor_values_read",
            "model_forward_performed",
            "gpu_used",
            "network_used",
            "outcome_values_used",
            "payload_sha256",
            *FLAGS,
        }
        or value.get("state") != "DEV_ELIGIBILITY_FROZEN_SELECTION_NOT_PERFORMED"
        or value.get("data_selected") is not False
        or value.get("selection_performed") is not False
        or value.get("tensor_values_read") is not False
        or value.get("model_forward_performed") is not False
        or value.get("gpu_used") is not False
        or value.get("network_used") is not False
        or value.get("outcome_values_used") is not False
        or any(value.get(key) is not False for key in FLAGS)
        or not isinstance(value.get("input_bindings"), Mapping)
        or not isinstance(value.get("dependency_receipt"), Mapping)
        or not isinstance(value.get("exposure_closure"), Mapping)
        or not isinstance(value.get("counts"), Mapping)
        or not isinstance(inventory, Mapping)
        or set(inventory)
        != {
            "split",
            "study_split",
            "eligible_candidates",
            "eligible_case_ids_sha256",
            "eligible_inventory_sha256",
            "selection_performed",
        }
        or inventory.get("split") != "dev"
        or inventory.get("study_split") != "candidate_validation"
        or inventory.get("selection_performed") is not False
        or not isinstance(eligible, list)
        or any(
            not isinstance(row, Mapping)
            or row.get("audit_only_eligible_candidate") is not True
            or "selected" in row
            or "selection_rank" in row
            for row in eligible
        )
        or not isinstance(feasibility, Mapping)
        or set(feasibility)
        != {
            "required_cases",
            "required_per_bucket",
            "required_per_bucket_quartile",
            "globally_article_disjoint_assignment_exists",
            "assignment_case_ids_persisted",
            "assignment_article_ids_persisted",
            "selection_performed",
        }
        or feasibility.get("required_cases") != 64
        or feasibility.get("required_per_bucket") != 32
        or feasibility.get("required_per_bucket_quartile") != 8
        or feasibility.get("globally_article_disjoint_assignment_exists") is not True
        or feasibility.get("assignment_case_ids_persisted") is not False
        or feasibility.get("assignment_article_ids_persisted") is not False
        or feasibility.get("selection_performed") is not False
        or not isinstance(policy, Mapping)
        or set(policy)
        != {
            "audit_only",
            "candidates_are_not_exposures",
            "split",
            "study_split",
            "required_per_bucket_quartile",
            "selection_performed",
        }
        or policy.get("audit_only") is not True
        or policy.get("candidates_are_not_exposures") is not True
        or policy.get("split") != "dev"
        or policy.get("study_split") != "candidate_validation"
        or policy.get("required_per_bucket_quartile") != 8
        or policy.get("selection_performed") is not False
        or value.get("payload_sha256") != canonical(body)
    ):
        raise AuditError("malformed or selected latent-capacity audit envelope")
    return True


def identities_from_raw(path: Path, raw: bytes) -> tuple[set[str], set[str], bool]:
    try:
        if path.suffix.lower() == ".jsonl":
            return REVIEWED.identities_from_raw(path, raw)
        value = json.loads(raw)
        if validate_audit_only_envelope(value):
            return set(), set(), True
        return REVIEWED.identities_from_raw(path, raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditError(f"invalid exposure metadata: {path}") from error


def exposure_inventory(
    *, results_root: Path = RESULTS
) -> tuple[set[str], set[str], list[dict[str, Any]], list[dict[str, Any]]]:
    articles: set[str] = set()
    cases: set[str] = set()
    exposure_inputs: list[dict[str, Any]] = []
    audit_only_inputs: list[dict[str, Any]] = []
    reviewed_empty = {
        str((results_root / relative).resolve())
        for relative in REVIEWED.BASE.REVIEWED_EMPTY_RELATIVE_PATHS
        if (results_root / relative).exists()
    }
    for path in sorted(results_root.rglob("*")):
        if path.suffix.lower() in {".json", ".jsonl"} and path.is_symlink():
            raise AuditError(f"symlink exposure metadata forbidden: {path}")
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
            continue
        raw, observed = read_regular(path)
        if not raw.strip():
            if observed["path"] not in reviewed_empty:
                raise AuditError(f"empty exposure metadata forbidden: {path}")
            exposure_inputs.append(
                {
                    **observed,
                    "article_count": 0,
                    "case_count": 0,
                    "parse_status": "reviewed_exact_zero_byte",
                }
            )
            continue
        found_articles, found_cases, audit_only = identities_from_raw(path, raw)
        if audit_only:
            audit_only_inputs.append(
                {**observed, "parse_status": "audit_only_not_exposure"}
            )
        elif found_articles or found_cases:
            articles.update(found_articles)
            cases.update(found_cases)
            exposure_inputs.append(
                {
                    **observed,
                    "article_count": len(found_articles),
                    "case_count": len(found_cases),
                }
            )
    if not articles or not cases or not exposure_inputs:
        raise AuditError("recorded exposure closure is empty")
    return articles, cases, exposure_inputs, audit_only_inputs


def _compile(
    path: Path, name: str, expected: Mapping[str, Any]
) -> tuple[Any, dict[str, Any]]:
    raw, observed = read_regular(path)
    if any(expected.get(key) != observed[key] for key in ("bytes", "sha256")):
        raise AuditError("reviewed dependency changed before import: " + name)
    spec = importlib.util.spec_from_loader(name, loader=None)
    if spec is None:
        raise AuditError("cannot create dependency module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    _, after = read_regular(path)
    if after != observed:
        raise AuditError("reviewed dependency changed during import: " + name)
    return module, observed


def enumerate_dev_candidates(
    validated: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    base = validated["base"]
    selector_record = base["inputs"]["accepted_evidence_bindings"][
        "coverage_960_selector"
    ]
    selector, selector_binding = _compile(
        WORKSPACE / str(selector_record["path"]),
        "latent_capacity_reviewed_selector",
        base["lineage"]["coverage_960_selector"],
    )
    original, dependencies, tokenizer_proof, parquet_proof, accepted_articles = (
        selector.verified_data_dependencies()
    )
    modules: dict[str, Any] = {}
    compiled: dict[str, dict[str, Any]] = {}
    for name, path in selector.dependency_paths().items():
        expected = dependencies.get(name)
        if not isinstance(expected, Mapping):
            raise AuditError("selection dependency binding missing: " + name)
        module, observed = _compile(Path(path), "latent_capacity_" + name, expected)
        modules[name] = module
        compiled[name] = observed
    coverage = modules["coverage_prepare"]
    original_prepare = modules["original_prepare"]
    mesh_data = modules["mesh_data"]
    quartiles = coverage.reference_quartiles(original)
    from transformers import AutoTokenizer

    tokenizers = {
        alias: AutoTokenizer.from_pretrained(
            Path(record["path"]), local_files_only=True, use_fast=True
        )
        for alias, record in original["tokenizers"].items()
    }
    parquet = [Path(record["path"]) for record in original["corpus"]["pin"]["files"]]
    pin_path = RESULTS / "data-scale-v1/corpus-pin.json"
    availability: dict[str, Any] = {
        "schema": "qwen-granite-latent-capacity-dev-candidate-pool-availability/v1",
        "split": "dev",
        "observed": {},
    }
    for prefix_chars, expected in REVIEWED.BASE.AVAILABLE_BY_SPLIT_PREFIX[
        "dev"
    ].items():
        try:
            mesh_data.load_wikitext_cases(
                parquet,
                split="dev",
                count=expected + 1,
                seed=0,
                prefix_chars=prefix_chars,
                continuation_chars=2500,
                pin_path=pin_path,
            )
        except ValueError as error:
            if (
                str(error)
                != f"requested {expected + 1} unique dev articles, found {expected}"
            ):
                raise AuditError("DEV candidate pool availability changed") from error
        else:
            raise AuditError("DEV candidate pool availability unexpectedly increased")
        availability["observed"][str(prefix_chars)] = expected
    candidates = {bucket: [] for bucket in BUCKETS}
    for bucket, prefix_chars, lower, upper in original_prepare.BUCKETS:
        rows = mesh_data.load_wikitext_cases(
            parquet,
            split="dev",
            count=REVIEWED.BASE.AVAILABLE_BY_SPLIT_PREFIX["dev"][prefix_chars],
            seed=0,
            prefix_chars=prefix_chars,
            continuation_chars=2500,
            pin_path=pin_path,
        )
        for raw in rows:
            checks = original_prepare._render_checks(
                raw, tokenizers, modules["rendering"], lower=lower, upper=upper
            )
            if checks is None:
                continue
            row = dict(raw)
            row.update(
                split="dev",
                study_split="candidate_validation",
                prefix_bucket=bucket,
                render_checks=checks,
            )
            row["granite_prefix_quantile_stratum"] = coverage.stratum(row, quartiles)
            candidates[bucket].append(row)
    post = selector.verified_data_dependencies()
    if post != (
        original,
        dependencies,
        tokenizer_proof,
        parquet_proof,
        accepted_articles,
    ):
        raise AuditError("selection dependency changed during DEV eligibility audit")
    return candidates, {
        "selector": selector_binding,
        "dependencies": dependencies,
        "compiled_dependency_bindings": compiled,
        "tokenizers": tokenizer_proof,
        "parquet_files": parquet_proof,
        "candidate_pool_availability": availability,
        "offline_tokenizers": True,
    }


def freeze_dev_inventory(
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    exposed_articles: set[str],
    exposed_cases: set[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    eligible: list[dict[str, Any]] = []
    counts: dict[str, Any] = {}
    seen_cases_global: set[str] = set()
    for bucket in BUCKETS:
        rows = candidates.get(bucket)
        if not isinstance(rows, Sequence):
            raise AuditError("separate DEV bucket inventory required")
        seen_articles: set[str] = set()
        bucket_rows: list[dict[str, Any]] = []
        for raw in rows:
            if not isinstance(raw, Mapping):
                raise AuditError("eligible DEV candidate row changed")
            row = dict(raw)
            case_id = row.get("id")
            article = row.get("article_sha256")
            stratum = row.get("granite_prefix_quantile_stratum")
            if (
                not isinstance(case_id, str)
                or not case_id
                or not REVIEWED.BASE._sha256(article)
                or row.get("split") != "dev"
                or row.get("study_split") != "candidate_validation"
                or row.get("prefix_bucket") != bucket
                or stratum not in STRATA
                or not isinstance(row.get("render_checks"), Mapping)
                or any(
                    key in row
                    for key in (
                        "selected",
                        "selection_rank",
                        "loss",
                        "kl",
                        "logits",
                        "correctness",
                        "tensor",
                        "tensor_path",
                    )
                )
            ):
                raise AuditError("eligible DEV candidate schema changed")
            if case_id in seen_cases_global or str(article) in seen_articles:
                raise AuditError("duplicate case/article in DEV inventory")
            seen_cases_global.add(case_id)
            seen_articles.add(str(article))
            if case_id in exposed_cases or str(article) in exposed_articles:
                continue
            row["audit_only_eligible_candidate"] = True
            bucket_rows.append(row)
        bucket_rows.sort(
            key=lambda row: (
                STRATA.index(str(row["granite_prefix_quantile_stratum"])),
                row["id"],
            )
        )
        counts[bucket] = {
            "eligible": len(bucket_rows),
            "by_quartile": {
                stratum: sum(
                    row["granite_prefix_quantile_stratum"] == stratum
                    for row in bucket_rows
                )
                for stratum in STRATA
            },
        }
        eligible.extend(bucket_rows)
    groups = [(bucket, stratum) for bucket in BUCKETS for stratum in STRATA]
    articles_by_group = {
        group: sorted(
            {
                str(row["article_sha256"])
                for row in eligible
                if (row["prefix_bucket"], row["granite_prefix_quantile_stratum"])
                == group
            }
        )
        for group in groups
    }
    slots = [group for group in groups for _ in range(8)]
    article_to_slot: dict[str, int] = {}

    def assign(slot: int, seen_articles: set[str]) -> bool:
        group = slots[slot]
        for article in articles_by_group[group]:
            if article in seen_articles:
                continue
            seen_articles.add(article)
            occupied = article_to_slot.get(article)
            if occupied is None or assign(occupied, seen_articles):
                article_to_slot[article] = slot
                return True
        return False

    assignment_exists = all(assign(slot, set()) for slot in range(len(slots)))
    if (
        any(counts[bucket]["by_quartile"][stratum] < 8 for bucket, stratum in groups)
        or not assignment_exists
    ):
        raise AuditError("insufficient globally article-disjoint DEV64 availability")
    inventory = {
        "split": "dev",
        "study_split": "candidate_validation",
        "eligible_candidates": eligible,
        "eligible_case_ids_sha256": canonical([row["id"] for row in eligible]),
        "eligible_inventory_sha256": canonical(eligible),
        "selection_performed": False,
    }
    feasibility = {
        "required_cases": 64,
        "required_per_bucket": 32,
        "required_per_bucket_quartile": 8,
        "globally_article_disjoint_assignment_exists": True,
        "assignment_case_ids_persisted": False,
        "assignment_article_ids_persisted": False,
        "selection_performed": False,
    }
    return inventory, counts, feasibility


def build_payload(
    validated: Mapping[str, Any],
    candidates: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    exposed_articles: set[str],
    exposed_cases: set[str],
    exposure_inputs: list[dict[str, Any]],
    audit_only_inputs: list[dict[str, Any]],
    dependency_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    inventory, counts, feasibility = freeze_dev_inventory(
        candidates, exposed_articles=exposed_articles, exposed_cases=exposed_cases
    )
    payload = {
        "schema": AUDIT_SCHEMA,
        "state": "DEV_ELIGIBILITY_FROZEN_SELECTION_NOT_PERFORMED",
        "input_bindings": validated["bindings"],
        "dependency_receipt": dict(dependency_receipt),
        "exposure_closure": {
            "article_count": len(exposed_articles),
            "case_count": len(exposed_cases),
            "inputs": exposure_inputs,
            "inputs_sha256": canonical(exposure_inputs),
            "audit_only_snapshots_ignored_as_exposure": audit_only_inputs,
            "identity_extraction_only": True,
            "outcome_fields_used": False,
            "complete_matched_fresh_study_required": True,
            "future_selector_requires_exact_current_closure": True,
        },
        "inventory": inventory,
        "counts": counts,
        "feasibility": feasibility,
        "inventory_policy": {
            "audit_only": True,
            "candidates_are_not_exposures": True,
            "split": "dev",
            "study_split": "candidate_validation",
            "required_per_bucket_quartile": 8,
            "selection_performed": False,
        },
        "data_selected": False,
        "selection_performed": False,
        "tensor_values_read": False,
        "model_forward_performed": False,
        "gpu_used": False,
        "network_used": False,
        "outcome_values_used": False,
        **FLAGS,
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def _exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    descriptor, temporary_raw = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.tmp-"
    )
    temporary = Path(temporary_raw)
    try:
        try:
            os.fchmod(descriptor, 0o644)
            offset = 0
            while offset < len(raw):
                written = os.write(descriptor, raw[offset:])
                if written <= 0:
                    raise AuditError("short write while publishing availability audit")
                offset += written
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def run(*, output: Path = OUTPUT, failure: Path = FAILURE) -> dict[str, Any]:
    if output.exists() or failure.exists():
        raise AuditError("availability audit is one-shot")
    try:
        validated = validate_inputs()
        before = exposure_inventory()
        candidates, dependency_receipt = enumerate_dev_candidates(validated)
        after = exposure_inventory()
        if before != after:
            raise AuditError("exposure closure changed during availability audit")
        payload = build_payload(
            validated,
            candidates,
            exposed_articles=before[0],
            exposed_cases=before[1],
            exposure_inputs=before[2],
            audit_only_inputs=before[3],
            dependency_receipt=dependency_receipt,
        )
        _exclusive_json(output, payload)
        return payload
    except BaseException as error:
        receipt = {
            "schema": FAILURE_SCHEMA,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "output_created": output.exists(),
            "selection_performed": False,
            "tensor_values_read": False,
            "model_forward_performed": False,
            "gpu_used": False,
            "network_used": False,
            "outcome_values_used": False,
            **FLAGS,
        }
        _exclusive_json(failure, receipt)
        raise


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--failure-output", type=Path, required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    run(output=args.output, failure=args.failure_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
