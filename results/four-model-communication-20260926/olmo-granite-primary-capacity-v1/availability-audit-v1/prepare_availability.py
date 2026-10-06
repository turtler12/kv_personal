"""Outcome-blind availability audit over the accepted fixed GH DEV inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RESULTS = STUDY.parent
PROPOSAL = STUDY / "PROPOSAL.md"
PROPOSAL_REVIEW = STUDY / "proposal-independent-review-v1.json"
AMENDMENT = HERE / "INVENTORY-REUSE-AMENDMENT.md"
AMENDMENT_REVIEW = HERE / "amendment-independent-review-v1.json"
GH = RESULTS / "qwen-granite-latent-capacity-v1"
GH_AUDITOR = GH / "availability-identity-contract-v1/prepare_availability.py"
GH_AUDIT = GH / "availability-identity-contract-v1/availability-audit-v1.json"
GH_AUDIT_ACCEPTANCE = (
    GH
    / "availability-identity-contract-v1/availability-audit-independent-acceptance-v1.json"
)
GH_COHORT = GH / "cohort-count-contract-v1/data-v1/cases-v1.json"
GH_COHORT_ACCEPTANCE = (
    GH / "cohort-count-contract-v1/cohort-independent-acceptance-v1.json"
)
COUNT_COMPATIBILITY = GH / "cohort-count-contract-v1/freeze_cohort_count_contract.py"
H_DEPENDENCIES = (
    RESULTS / "olmo-granite-cache-supervision-v1/data-v1/fresh-dev-cases-v1.json"
)
H_DEPENDENCIES_ACCEPTANCE = (
    RESULTS
    / "olmo-granite-cache-supervision-v1/data-v1/fresh-dev-independent-acceptance-v1.json"
)
OUTPUT = HERE / "availability-audit-v1.json"
FAILURE = HERE / "availability-audit-failure-v1.json"
CLAIM = HERE / "availability-audit-v1.claim"

FIXED = {
    "proposal": (
        PROPOSAL,
        18700,
        "eb3b9cd85842b8c4334ac2163952356b661fac5049d9dac0d407787e7d8a798c",
    ),
    "proposal_review": (
        PROPOSAL_REVIEW,
        1169,
        "80c7b838fc50711186ef5782c58b90444be9bbaaf372aff365150e36ed43e012",
    ),
    "amendment": (
        AMENDMENT,
        3202,
        "417b2469ae891051d8848364fd5fdbecb451e5114641c45d63d7256ca03f8cf8",
    ),
    "amendment_review": (
        AMENDMENT_REVIEW,
        920,
        "714ed48e464f9f56d5840432fca91b1b1a446789d84cc563b06fc96300230c3a",
    ),
    "gh_auditor": (
        GH_AUDITOR,
        34968,
        "dc07c388055ce3462a20ccc9f3d486147ca16397239b5219a478b69983754d3c",
    ),
    "gh_audit": (
        GH_AUDIT,
        34562516,
        "c9d01cc284d3006dfe4bd1ac804d1cb752d9b3645b8be3d7cdd6a2288da65fec",
    ),
    "gh_audit_acceptance": (
        GH_AUDIT_ACCEPTANCE,
        6396,
        "bd7f0a755207b5935f629e43cac38fe651c5e1d075dc37e76eff85d373b7261f",
    ),
    "gh_cohort": (
        GH_COHORT,
        601643,
        "d6d93e30288ad2cd2bc86824ad3de86203b15a9cbd97f929de346b646203f25a",
    ),
    "gh_cohort_acceptance": (
        GH_COHORT_ACCEPTANCE,
        3505,
        "f4e46cd524328e2d7fc8f6ada6ecd7dccf1dc5e412ebb53569bfe366cb0aff79",
    ),
    "count_compatibility": (
        COUNT_COMPATIBILITY,
        9265,
        "c569cdbae71458917c6461e31721fe74b940f9162a918709a7d46ad6dd7d5d2d",
    ),
    "h_dependencies": (
        H_DEPENDENCIES,
        2317927,
        "9fc8c6912cf8edf1d826ed16b8139f58198237a5c349feeeacd967677f2f122d",
    ),
    "h_dependencies_acceptance": (
        H_DEPENDENCIES_ACCEPTANCE,
        723,
        "23cacc18222bb5d7cab2c0d07f610b7726c20e2952192ce284cd9b2d77f1b7d9",
    ),
}
BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
ALIASES = {"qwen3", "olmo2", "phi3", "granite"}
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
SCHEMA = "olmo-granite-primary-capacity-availability-audit/v1"
FAILURE_SCHEMA = "olmo-granite-primary-capacity-availability-audit-failure/v1"


class AuditError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _sha(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def read_regular(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise AuditError(f"regular nonsymlink input required: {path}") from error
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise AuditError(f"regular nonsymlink input required: {path}")
        chunks: list[bytes] = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    current = path.lstat()

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

    raw = b"".join(chunks)
    if (
        identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
    ):
        raise AuditError(f"input changed during read: {path}")
    return raw, {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def snapshot_fixed() -> tuple[dict[str, bytes], dict[str, dict[str, Any]]]:
    raws: dict[str, bytes] = {}
    bindings: dict[str, dict[str, Any]] = {}
    for name, (path, size, digest) in FIXED.items():
        raw, observed = read_regular(path)
        if observed["bytes"] != size or observed["sha256"] != digest:
            raise AuditError(f"fixed input changed: {name}")
        raws[name], bindings[name] = raw, observed
    return raws, bindings


def compile_verified(name: str, path: Path, raw: bytes) -> Any:
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _render_shape(value: Any, document_sha: str, continuation_sha: str) -> bool:
    expected = {
        "prefix_ids",
        "continuation_ids",
        "target_ids",
        "prefix_tokens",
        "split_character",
        "total_tokens_through_targets",
        "prefix_sha256",
        "continuation_sha256",
    }
    if (
        not isinstance(value, Mapping)
        or set(value) != expected
        or value.get("prefix_sha256") != document_sha
        or value.get("continuation_sha256") != continuation_sha
    ):
        return False
    for name, count in (
        ("prefix_ids", value.get("prefix_tokens")),
        ("continuation_ids", 65),
        ("target_ids", 64),
    ):
        item = value.get(name)
        if (
            not isinstance(item, Mapping)
            or set(item) != {"count", "sha256"}
            or item.get("count") != count
            or not _sha(item.get("sha256"))
        ):
            return False
    return (
        all(
            type(value.get(key)) is int and value[key] >= 0
            for key in (
                "prefix_tokens",
                "split_character",
                "total_tokens_through_targets",
            )
        )
        and value["total_tokens_through_targets"] == value["prefix_tokens"] + 65
    )


def validate_pool_rows(rows: Any) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(rows, list) or len(rows) != 3753:
        raise AuditError("accepted candidate inventory count changed")
    expected = {
        "id",
        "article_sha256",
        "document",
        "document_sha256",
        "continuation",
        "continuation_sha256",
        "corpus_revision",
        "source_file_sha256",
        "split",
        "study_split",
        "prefix_bucket",
        "granite_prefix_quantile_stratum",
        "render_checks",
        "audit_only_eligible_candidate",
    }
    grouped = {bucket: [] for bucket in BUCKETS}
    by_case: dict[str, tuple[str, str, str, str, str]] = {}
    article_case: dict[str, str] = {}
    local: dict[str, tuple[set[str], set[str]]] = {
        bucket: (set(), set()) for bucket in BUCKETS
    }
    for item in rows:
        if not isinstance(item, Mapping) or set(item) != expected:
            raise AuditError("candidate row schema changed")
        row = dict(item)
        case_id, article, bucket = (
            row["id"],
            row["article_sha256"],
            row["prefix_bucket"],
        )
        if (
            not isinstance(case_id, str)
            or not case_id
            or not _sha(article)
            or not isinstance(row["document"], str)
            or not isinstance(row["continuation"], str)
            or not isinstance(row["corpus_revision"], str)
            or not row["corpus_revision"]
            or bucket not in BUCKETS
            or row["granite_prefix_quantile_stratum"] not in STRATA
            or row["split"] != "dev"
            or row["study_split"] != "candidate_validation"
            or row["audit_only_eligible_candidate"] is not True
        ):
            raise AuditError("candidate identity changed")
        if (
            hashlib.sha256(row["document"].encode()).hexdigest()
            != row["document_sha256"]
            or hashlib.sha256(row["continuation"].encode()).hexdigest()
            != row["continuation_sha256"]
        ):
            raise AuditError("candidate content hash changed")
        renders = row["render_checks"]
        if (
            not isinstance(renders, Mapping)
            or set(renders) != ALIASES
            or any(
                not _render_shape(
                    value, row["document_sha256"], row["continuation_sha256"]
                )
                for value in renders.values()
            )
        ):
            raise AuditError("four-model render evidence changed")
        source = row["source_file_sha256"]
        if (
            not isinstance(source, Mapping)
            or not source
            or any(
                not isinstance(path, str) or not path or not _sha(digest)
                for path, digest in source.items()
            )
        ):
            raise AuditError("candidate source identity changed")
        cases, articles = local[bucket]
        if case_id in cases or article in articles:
            raise AuditError("duplicate identity within prefix bucket")
        cases.add(case_id)
        articles.add(article)
        identity = (
            article,
            row["corpus_revision"],
            canonical(dict(source)),
            row["split"],
            row["study_split"],
        )
        if case_id in by_case and by_case[case_id] != identity:
            raise AuditError("cross-bucket case alias is incoherent")
        if article in article_case and article_case[article] != case_id:
            raise AuditError("article is attached to different case IDs")
        by_case[case_id], article_case[article] = identity, case_id
        row.pop("audit_only_eligible_candidate")
        grouped[bucket].append(row)
    return grouped


def _content_rows(value: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = value.get("validation_cases")
    if not isinstance(rows, list) or len(rows) != 64:
        raise AuditError("accepted GH64 cohort changed")
    return rows


def validate_inputs(
    raws: Mapping[str, bytes], bindings: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[dict[str, Any]]]]:
    parsed = {
        name: json.loads(raws[name])
        for name in (
            "proposal_review",
            "amendment_review",
            "gh_audit",
            "gh_audit_acceptance",
            "gh_cohort",
            "gh_cohort_acceptance",
        )
    }
    audit, acceptance = parsed["gh_audit"], parsed["gh_audit_acceptance"]
    if (
        parsed["proposal_review"].get("verdict")
        != "APPROVE_PROSPECTIVE_PRIMARY_CAPACITY_PROPOSAL_ONLY"
        or parsed["amendment_review"].get("verdict")
        != "APPROVE_CONSERVATIVE_FROZEN_INVENTORY_AVAILABILITY_METHOD"
    ):
        raise AuditError("prospective authorization changed")
    if (
        audit.get("schema") != "qwen-granite-latent-capacity-availability-audit/v1"
        or any(audit.get(k) is not False for k in FLAGS)
        or audit.get("selection_performed") is not False
    ):
        raise AuditError("accepted GH inventory envelope changed")
    check = dict(audit)
    payload_digest = check.pop("payload_sha256", None)
    if (
        canonical(check) != payload_digest
        or acceptance.get("verdict")
        != "ACCEPT_FROZEN_LATENT_CAPACITY_ELIGIBILITY_INVENTORY"
        or acceptance.get("approved") is not True
        or acceptance.get("audit", {}).get("sha256") != bindings["gh_audit"]["sha256"]
        or acceptance.get("eligible_rows") != 3753
        or acceptance.get("eligible_inventory_sha256")
        != audit.get("inventory", {}).get("eligible_inventory_sha256")
    ):
        raise AuditError("accepted GH inventory acceptance changed")
    cohort, cohort_acceptance = parsed["gh_cohort"], parsed["gh_cohort_acceptance"]
    if (
        cohort_acceptance.get("verdict") != "ACCEPT_FROZEN_LATENT_CAPACITY_DEV64_COHORT"
        or cohort_acceptance.get("approved") is not True
        or cohort_acceptance.get("data", {}).get("sha256")
        != bindings["gh_cohort"]["sha256"]
        or cohort.get("schema") != "qwen-granite-latent-capacity-cases/v1"
    ):
        raise AuditError("accepted GH64 lineage changed")
    grouped = validate_pool_rows(audit.get("inventory", {}).get("eligible_candidates"))
    return audit, cohort, grouped


def validate_dependency_equivalence(
    audit: Mapping[str, Any],
    h_raw: bytes,
    h_acceptance_raw: bytes,
    h_binding: Mapping[str, Any],
) -> dict[str, Any]:
    h = json.loads(h_raw)
    h_acceptance = json.loads(h_acceptance_raw)
    if (
        h_acceptance.get("schema")
        != "olmo-granite-cache-supervision-fresh-dev-independent-acceptance/v1"
        or h_acceptance.get("verdict") != "ACCEPT_FROZEN_FRESH_DEV_COHORT"
        or h_acceptance.get("approved") is not True
        or h_acceptance.get("candidate", {}).get("sha256") != h_binding["sha256"]
    ):
        raise AuditError("accepted H dependency lineage changed")
    h_dep = h.get("dependencies", {}).get("selection_dependency_closure", {})
    g_dep = audit.get("dependency_receipt")
    if not isinstance(h_dep, Mapping) or not isinstance(g_dep, Mapping):
        raise AuditError("dependency receipts missing")
    hd, gd = h_dep.get("dependencies"), g_dep.get("dependencies")
    pairs = {
        "corpus_pin": "corpus_pin",
        "mesh_data": "mesh_data",
        "original_cases": "original_cases",
        "original_prepare": "original_prepare",
        "rendering": "rendering",
        "selector": "coverage_prepare",
    }
    if (
        not isinstance(hd, Mapping)
        or not isinstance(gd, Mapping)
        or any(
            hd.get(left, {}).get("sha256") != gd.get(right, {}).get("sha256")
            or hd.get(left, {}).get("bytes") != gd.get(right, {}).get("bytes")
            for left, right in pairs.items()
        )
    ):
        raise AuditError("H and GH corpus/rendering dependencies differ")

    def normalized_tokenizers(value: Any) -> Any:
        return {
            name: [
                {key: row[key] for key in ("name", "bytes", "sha256")}
                for row in spec["files"]
            ]
            for name, spec in value.items()
        }

    if normalized_tokenizers(h_dep.get("tokenizers", {})) != normalized_tokenizers(
        g_dep.get("tokenizers", {})
    ):
        raise AuditError("H and GH tokenizer inventories differ")

    def parquet(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [{key: row[key] for key in ("bytes", "sha256")} for row in rows]

    if parquet(h_dep.get("parquet_files", [])) != parquet(
        g_dep.get("parquet_files", [])
    ):
        raise AuditError("H and GH corpus shards differ")
    return {
        "h_selection_dependencies": h_binding,
        "equivalent": True,
        "four_tokenizers": sorted(h_dep["tokenizers"]),
    }


def snapshot_dependency_path(path: Path, expected: Mapping[str, Any]) -> dict[str, Any]:
    lexical = path.lstat()
    if stat.S_ISLNK(lexical.st_mode):
        target = os.readlink(path)
        if expected.get("symlink_target") != target:
            raise AuditError(f"dependency symlink changed: {path}")
        resolved = path.resolve(strict=True)
        _, observed = read_regular(resolved)
        observed = {
            **observed,
            "path": str(path),
            "resolved_path": str(resolved),
            "symlink_target": target,
        }
    else:
        _, observed = read_regular(path)
        observed["path"] = str(path)
    if observed["bytes"] != expected.get("bytes") or observed["sha256"] != expected.get(
        "sha256"
    ):
        raise AuditError(f"dependency content changed: {path}")
    return observed


def snapshot_runtime_dependencies(h_raw: bytes) -> dict[str, Any]:
    h = json.loads(h_raw)
    receipt = h.get("dependencies", {}).get("selection_dependency_closure", {})
    dependencies = receipt.get("dependencies")
    tokenizers = receipt.get("tokenizers")
    parquet = receipt.get("parquet_files")
    if (
        not isinstance(dependencies, Mapping)
        or not isinstance(tokenizers, Mapping)
        or not isinstance(parquet, list)
    ):
        raise AuditError("runtime dependency receipt changed")
    files: list[dict[str, Any]] = []
    for name in sorted(dependencies):
        expected = dependencies[name]
        files.append(
            {
                "kind": "metadata_dependency",
                "name": name,
                **snapshot_dependency_path(Path(expected["path"]), expected),
            }
        )
    for tokenizer in sorted(tokenizers):
        spec = tokenizers[tokenizer]
        for expected in spec["files"]:
            files.append(
                {
                    "kind": "tokenizer",
                    "name": tokenizer + "/" + expected["name"],
                    **snapshot_dependency_path(
                        Path(spec["path"]) / expected["name"], expected
                    ),
                }
            )
    for index, expected in enumerate(parquet):
        files.append(
            {
                "kind": "corpus_shard",
                "name": str(index),
                **snapshot_dependency_path(Path(expected["path"]), expected),
            }
        )
    return {"files": files, "files_sha256": canonical(files)}


def write_all(descriptor: int, raw: bytes) -> None:
    remaining = memoryview(raw)
    while remaining:
        written = os.write(descriptor, remaining)
        if written <= 0:
            raise OSError("metadata write made no progress")
        remaining = remaining[written:]


def acquire_claim(path: Path = CLAIM) -> None:
    fd = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644
    )
    try:
        write_all(
            fd,
            b'{"schema":"olmo-granite-primary-capacity-availability-audit-claim/v1"}\n',
        )
        os.fsync(fd)
    finally:
        os.close(fd)
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def publish_json(path: Path, value: Mapping[str, Any]) -> None:
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        os.fchmod(fd, 0o644)
        write_all(fd, raw)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.link(temporary, path)
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if fd >= 0:
            os.close(fd)
        temporary.unlink(missing_ok=True)


def build_payload(
    auditor: Any,
    audit: Mapping[str, Any],
    cohort: Mapping[str, Any],
    grouped: Mapping[str, Sequence[Mapping[str, Any]]],
    exposure: tuple[Any, ...],
    bindings: Mapping[str, Any],
    dependency: Mapping[str, Any],
) -> dict[str, Any]:
    articles, cases, exposure_inputs, audit_only = exposure
    cohort_rows = _content_rows(cohort)
    cohort_ids = {row.get("id") for row in cohort_rows}
    cohort_articles = {row.get("article_sha256") for row in cohort_rows}
    if (
        len(cohort_ids) != 64
        or len(cohort_articles) != 64
        or not cohort_ids <= cases
        or not cohort_articles <= articles
    ):
        raise AuditError(
            "accepted GH64 is not fully present in current exposure closure"
        )
    inventory, counts, feasibility = auditor.freeze_dev_inventory(
        grouped, exposed_articles=articles, exposed_cases=cases
    )
    payload = {
        "schema": SCHEMA,
        "state": "H_DEV_ELIGIBILITY_FROZEN_SELECTION_NOT_PERFORMED",
        "input_bindings": dict(bindings),
        "dependency_equivalence": dict(dependency),
        "source_inventory": {
            "rows": 3753,
            "payload_sha256": audit["payload_sha256"],
            "inventory_sha256": audit["inventory"]["eligible_inventory_sha256"],
            "no_candidates_introduced": True,
        },
        "exposure_closure": {
            "article_count": len(articles),
            "case_count": len(cases),
            "inputs": exposure_inputs,
            "inputs_sha256": canonical(exposure_inputs),
            "audit_only_snapshots_ignored_as_exposure": audit_only,
            "gh64_case_ids_exposed": True,
            "gh64_articles_exposed": True,
            "identity_extraction_only": True,
            "outcome_fields_used": False,
        },
        "inventory": inventory,
        "counts": counts,
        "feasibility": feasibility,
        "inventory_policy": {
            "fixed_accepted_pool_only": True,
            "conservative_reuse": True,
            "candidates_are_not_exposures": True,
            "selection_performed": False,
            "required_per_bucket_quartile": 8,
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


def run(
    *, output: Path = OUTPUT, failure: Path = FAILURE, claim: Path = CLAIM
) -> dict[str, Any]:
    acquire_claim(claim)
    try:
        raws, bindings = snapshot_fixed()
        auditor = compile_verified(
            "primary_capacity_reviewed_identity_auditor", GH_AUDITOR, raws["gh_auditor"]
        )
        compatibility = compile_verified(
            "primary_capacity_exact_count_compatibility",
            COUNT_COMPATIBILITY,
            raws["count_compatibility"],
        )
        fallback = auditor.identities_from_raw
        auditor.identities_from_raw = (
            lambda path, raw: compatibility.parse_exact_count_receipt(
                path, raw, fallback
            )
        )
        audit, cohort, grouped = validate_inputs(raws, bindings)
        dependency = validate_dependency_equivalence(
            audit,
            raws["h_dependencies"],
            raws["h_dependencies_acceptance"],
            bindings["h_dependencies"],
        )
        dependency_before = snapshot_runtime_dependencies(raws["h_dependencies"])
        before = auditor.exposure_inventory(results_root=RESULTS)
        payload = build_payload(
            auditor, audit, cohort, grouped, before, bindings, dependency
        )
        after = auditor.exposure_inventory(results_root=RESULTS)
        if before != after:
            raise AuditError("exposure closure changed during availability audit")
        dependency_after = snapshot_runtime_dependencies(raws["h_dependencies"])
        if dependency_before != dependency_after:
            raise AuditError("runtime dependencies changed during availability audit")
        _, bindings_after = snapshot_fixed()
        if bindings_after != bindings:
            raise AuditError("fixed inputs changed during availability audit")
        payload["runtime_dependency_closure"] = dependency_before
        payload["payload_sha256"] = canonical(
            {key: value for key, value in payload.items() if key != "payload_sha256"}
        )
        publish_json(output, payload)
        return payload
    except BaseException as error:
        publish_json(
            failure,
            {
                "schema": FAILURE_SCHEMA,
                "error_type": type(error).__name__,
                "error_message": str(error),
                **FLAGS,
            },
        )
        raise


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.parse_args(list(argv) if argv is not None else None)
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
