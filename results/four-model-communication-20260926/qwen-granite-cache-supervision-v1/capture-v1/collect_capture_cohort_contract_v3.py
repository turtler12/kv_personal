"""Final additive cohort-field contract repair for the completed capture."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import types
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / "collect_capture.py"
ORIGINAL_TEST = HERE / "test_collect_capture.py"
ORIGINAL_ERROR = HERE / "capture-collector-error-v1.json"
PRIOR_WRAPPER = HERE / "collect_capture_cohort_contract_v2.py"
PRIOR_TEST = HERE / "test_collect_capture_cohort_contract_v2.py"
PRIOR_REVIEW = HERE / "capture-cohort-contract-v2-independent-review-v1.json"
PRIOR_CLAIM = HERE / "capture-cohort-contract-v2-collector-once.claim"
PRIOR_ERROR = HERE / "capture-cohort-contract-v2-collector-error-v1.json"
PREHASH_DIAGNOSTIC = HERE / "root-prehash-cohort-contract-v3-diagnostic-v1.json"
CONFIG = HERE / "protocol-gh200-v1.json"
COHORT_ACCEPTANCE = HERE.parent / "cohort-v1/cohort-independent-acceptance-v1.json"
COHORT_DATA = HERE.parent / "cohort-v1/data-v1/cases-v1.json"
REVIEW = HERE / "capture-cohort-contract-v3-independent-review-v1.json"
RAW_RESPONSE = HERE / "capture-cohort-contract-v3-collector-response-v1.json"
CLAIM = HERE / "capture-cohort-contract-v3-collector-once.claim"
ERROR = HERE / "capture-cohort-contract-v3-collector-error-v1.json"
LOCAL_ERROR = HERE / "capture-cohort-contract-v3-collector-local-error-v1.json"
ORIGINAL_SHA256 = "773054a2d43783c70b24ac9aad436d9dede9442b834c27a5867cd4afd53147be"
ORIGINAL_TEST_SHA256 = (
    "773296da989b7757b6da8b8b7e5d7b6d45a86cae908f04df233b3a6c26fd5061"
)
CONFIG_SHA256 = "465f0471fe1ff91b04507dc44ceb2adf9bd55f42bdadc381b9064b77835ea1ac"
COHORT_ACCEPTANCE_SHA256 = (
    "7b71117475c7bffb8f6252acdae10365f24b1e2cfe47928a4812b8acf635973d"
)
COHORT_DATA_SHA256 = "07a16b5d45157d8125ea93f1eb735a9badccab204aee8b47f5786bdd39b54907"
ORIGINAL_ERROR_SHA256 = (
    "4d459a953d9b64f2cbf6ccb2c1ebf9f7b03456e619b082e82dca7544bcdfb2ee"
)
PRIOR_WRAPPER_SHA256 = (
    "f5121f92db7af202510849f89d6c79f9ee001f69829587358a34f2cef65087f6"
)
PRIOR_TEST_SHA256 = "9153351583d14cd71a18a5032859e56ea6c5d90256db503622de9025561ef57a"
PRIOR_REVIEW_SHA256 = "3358876c17e4cbc5a230e70d904d18d0015af3554d7f7f2a28157dcdf18f67d5"
PRIOR_CLAIM_SHA256 = "74b465092c8fe201b655cf97fe03ef447996083017ab08f6081b3b0dcc11c044"
PRIOR_ERROR_SHA256 = "830cb7c1076840d54c75382ff27705d70cf2d675f428c22721507649eeaab393"
PREHASH_DIAGNOSTIC_SHA256 = (
    "5435ce7229db254fe2e50aaa7d91e59e356391c87e2e11ab17a6fc0a50df34d8"
)


def _read(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError(f"regular reviewed file required: {path}")
        chunks: list[bytes] = []
        while block := os.read(descriptor, 8 << 20):
            chunks.append(block)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int]:
            return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

        if (
            identity(before) != identity(after)
            or identity(after) != identity(current)
            or len(raw) != after.st_size
        ):
            raise RuntimeError(f"reviewed file changed during read: {path}")
        return raw, identity(after)
    finally:
        os.close(descriptor)


def _binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _revalidate(path: Path, identity: tuple[int, int, int, int]) -> None:
    current = path.lstat()
    observed = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
    if not stat.S_ISREG(current.st_mode) or observed != identity:
        raise RuntimeError(f"reviewed file identity changed: {path}")


_original_raw, _original_identity = _read(ORIGINAL)
if hashlib.sha256(_original_raw).hexdigest() != ORIGINAL_SHA256:
    raise RuntimeError("frozen original collector changed")
BASE = types.ModuleType("frozen_cache_capture_collector_v1")
BASE.__file__ = str(ORIGINAL)
sys.modules[BASE.__name__] = BASE
exec(compile(_original_raw, str(ORIGINAL), "exec"), BASE.__dict__)

# Preserve the frozen collector API for its full regression suite.
for _name, _value in vars(BASE).items():
    if not _name.startswith("__") and _name not in globals():
        globals()[_name] = _value
finish = BASE.finish


def _derive_remote(source: str) -> str:
    replacements = {
        "fresh.get('unique_cases')": "fresh.get('validation_case_count')",
        "fresh.get('unique_articles')": "fresh.get('validation_article_count')",
        "fresh.get('order_sha256')!=data['validation_order_sha256'] or ": "",
        "fresh.get('wrong_source_donors_verified')!=64 or ": "",
        "fresh.get('source_raw_bytes')": "fresh.get('projected_source_capture_raw_bytes')",
        "fresh.get('source_serialized_maximum')": "fresh.get('source_serialized_bytes_maximum')",
    }
    derived = source
    for old, new in replacements.items():
        if derived.count(old) != 1:
            raise RuntimeError(f"frozen cohort gate occurrence changed: {old}")
        derived = derived.replace(old, new)
    return derived


REMOTE_CHECK = _derive_remote(BASE.REMOTE_CHECK)
DERIVED_REMOTE_RAW = REMOTE_CHECK.encode()


def cohort_contract_matches(
    data: Mapping[str, Any], accepted: Mapping[str, Any]
) -> bool:
    """The corrected field-domain portion of the deployed REMOTE cohort gate."""
    return (
        accepted.get("schema")
        == "qwen-granite-cache-supervision-cohort-independent-acceptance/v1"
        and accepted.get("verdict") == "ACCEPT_FROZEN_CACHE_SUPERVISION_COHORT"
        and accepted.get("approved") is True
        and accepted.get("validation_case_count") == 64
        and accepted.get("validation_article_count") == 64
        and accepted.get("source_prefix_tokens_total") == 25735
        and accepted.get("projected_source_capture_raw_bytes") == 7_589_560_320
        and accepted.get("source_serialized_bytes_maximum") == 8_482_734_081
        and data.get("validation_order_sha256")
        == "0ba37cce17c4f5a03649ec98d314f234b4af6f6b077d622a2c4da457fb6448e2"
        and data.get("source_prefix_tokens_total") == 25735
        and data.get("projected_source_capture_raw_bytes") == 7_589_560_320
        and data.get("storage_projection", {}).get("source_serialized_bytes_maximum")
        == 8_482_734_081
    )


def validate_frozen_donor_contract(data: Mapping[str, Any]) -> None:
    ordered = data.get("validation_ids")
    rows = data.get("validation_cases")
    donors = data.get("wrong_source_ids")
    evidence = data.get("wrong_source_evidence")
    if (
        not isinstance(ordered, list)
        or len(ordered) != 64
        or len(set(ordered)) != 64
        or data.get("validation_order_sha256") != BASE.canonical(ordered)
        or not isinstance(rows, list)
        or len(rows) != 64
        or not isinstance(donors, Mapping)
        or set(donors) != set(ordered)
        or not isinstance(evidence, list)
        or len(evidence) != 64
    ):
        raise RuntimeError("frozen cohort donor contract changed")
    indexed = {row.get("id"): row for row in rows if isinstance(row, Mapping)}
    donor_rows = {
        row.get("case_id"): row for row in evidence if isinstance(row, Mapping)
    }
    if set(indexed) != set(ordered) or set(donor_rows) != set(ordered):
        raise RuntimeError("frozen cohort donor contract changed")
    for case_id in ordered:
        donor_id = donors.get(case_id)
        case = indexed[case_id]
        donor = indexed.get(donor_id)
        proof = donor_rows[case_id]
        if (
            not isinstance(donor_id, str)
            or donor_id == case_id
            or not isinstance(donor, Mapping)
            or donor.get("prefix_bucket") != case.get("prefix_bucket")
            or donor.get("article_sha256") == case.get("article_sha256")
            or proof
            != {
                "case_id": case_id,
                "case_article_sha256": case.get("article_sha256"),
                "donor_case_id": donor_id,
                "donor_article_sha256": donor.get("article_sha256"),
                "prefix_bucket": case.get("prefix_bucket"),
                "method": "cyclic_next_within_bucket",
            }
        ):
            raise RuntimeError("frozen cohort donor contract changed")


def _reviewed_inputs() -> tuple[
    dict[Path, tuple[int, int, int, int]], bytes, str, bytes
]:
    paths = (
        ORIGINAL,
        ORIGINAL_TEST,
        CONFIG,
        COHORT_ACCEPTANCE,
        COHORT_DATA,
        ORIGINAL_ERROR,
        PRIOR_WRAPPER,
        PRIOR_TEST,
        PRIOR_REVIEW,
        PRIOR_CLAIM,
        PRIOR_ERROR,
        PREHASH_DIAGNOSTIC,
    )
    snapshots = {path: _read(path) for path in paths}
    expected_hashes = {
        ORIGINAL: ORIGINAL_SHA256,
        ORIGINAL_TEST: ORIGINAL_TEST_SHA256,
        CONFIG: CONFIG_SHA256,
        COHORT_ACCEPTANCE: COHORT_ACCEPTANCE_SHA256,
        COHORT_DATA: COHORT_DATA_SHA256,
        ORIGINAL_ERROR: ORIGINAL_ERROR_SHA256,
        PRIOR_WRAPPER: PRIOR_WRAPPER_SHA256,
        PRIOR_TEST: PRIOR_TEST_SHA256,
        PRIOR_REVIEW: PRIOR_REVIEW_SHA256,
        PRIOR_CLAIM: PRIOR_CLAIM_SHA256,
        PRIOR_ERROR: PRIOR_ERROR_SHA256,
        PREHASH_DIAGNOSTIC: PREHASH_DIAGNOSTIC_SHA256,
    }
    for path, expected in expected_hashes.items():
        if hashlib.sha256(snapshots[path][0]).hexdigest() != expected:
            raise RuntimeError(f"reviewed prerequisite changed: {path}")
    cohort_data = json.loads(snapshots[COHORT_DATA][0])
    if not isinstance(cohort_data, Mapping):
        raise RuntimeError("frozen cohort data must be an object")
    validate_frozen_donor_contract(cohort_data)
    diagnostic = json.loads(snapshots[PREHASH_DIAGNOSTIC][0])
    if (
        not isinstance(diagnostic, Mapping)
        or diagnostic.get("base_wrapper_sha256") != PRIOR_WRAPPER_SHA256
        or diagnostic.get("derived_full_remote_sha256")
        != hashlib.sha256(DERIVED_REMOTE_RAW).hexdigest()
        or diagnostic.get("returncode") != 0
        or diagnostic.get("tensor_files_hashed") != 0
        or diagnostic.get("tensor_values_loaded") != 0
        or diagnostic.get("gpu_started") is not False
    ):
        raise RuntimeError("prehash diagnostic changed")
    wrapper_raw, wrapper_identity = _read(Path(__file__).resolve())
    review_raw, review_identity = _read(REVIEW)
    review = json.loads(review_raw)
    expected_review = {
        "schema",
        "verdict",
        "approved",
        "reviewed_by",
        "wrapper",
        "derived_remote",
        "original_collector",
        "original_test",
        "config",
        "cohort_acceptance",
        "cohort_data",
        "original_error",
        "prior_wrapper",
        "prior_test",
        "prior_review",
        "prior_claim",
        "prior_error",
        "prehash_diagnostic",
        *BASE.FLAGS,
    }
    bindings = {
        "wrapper": _binding(Path(__file__).resolve(), wrapper_raw),
        "original_collector": _binding(ORIGINAL, snapshots[ORIGINAL][0]),
        "original_test": _binding(ORIGINAL_TEST, snapshots[ORIGINAL_TEST][0]),
        "config": _binding(CONFIG, snapshots[CONFIG][0]),
        "cohort_acceptance": _binding(
            COHORT_ACCEPTANCE, snapshots[COHORT_ACCEPTANCE][0]
        ),
        "cohort_data": _binding(COHORT_DATA, snapshots[COHORT_DATA][0]),
        "original_error": _binding(ORIGINAL_ERROR, snapshots[ORIGINAL_ERROR][0]),
        "prior_wrapper": _binding(PRIOR_WRAPPER, snapshots[PRIOR_WRAPPER][0]),
        "prior_test": _binding(PRIOR_TEST, snapshots[PRIOR_TEST][0]),
        "prior_review": _binding(PRIOR_REVIEW, snapshots[PRIOR_REVIEW][0]),
        "prior_claim": _binding(PRIOR_CLAIM, snapshots[PRIOR_CLAIM][0]),
        "prior_error": _binding(PRIOR_ERROR, snapshots[PRIOR_ERROR][0]),
        "prehash_diagnostic": _binding(
            PREHASH_DIAGNOSTIC, snapshots[PREHASH_DIAGNOSTIC][0]
        ),
    }
    if (
        set(review) != expected_review
        or review.get("schema")
        != "qwen-granite-cache-supervision-source-capture-cohort-contract-v3-independent-review/v1"
        or review.get("verdict")
        != "APPROVE_SOURCE_CAPTURE_COHORT_CONTRACT_V3_COLLECTOR"
        or review.get("approved") is not True
        or any(review.get(key) is not value for key, value in BASE.FLAGS.items())
        or any(review.get(key) != value for key, value in bindings.items())
        or review.get("derived_remote")
        != {
            "bytes": len(DERIVED_REMOTE_RAW),
            "sha256": hashlib.sha256(DERIVED_REMOTE_RAW).hexdigest(),
        }
    ):
        raise RuntimeError("independent cohort-contract review changed")
    identities = {path: value[1] for path, value in snapshots.items()}
    identities[Path(__file__).resolve()] = wrapper_identity
    identities[REVIEW] = review_identity
    return (
        identities,
        snapshots[CONFIG][0],
        hashlib.sha256(wrapper_raw).hexdigest(),
        review_raw,
    )


def _claim_raw(wrapper_sha: str, config_sha: str, review_raw: bytes) -> bytes:
    return (
        json.dumps(
            {
                "schema": "qwen-granite-cache-supervision-source-capture-cohort-contract-v3-claim/v1",
                "wrapper_sha256": wrapper_sha,
                "original_collector_sha256": ORIGINAL_SHA256,
                "derived_remote_sha256": hashlib.sha256(DERIVED_REMOTE_RAW).hexdigest(),
                "config_sha256": config_sha,
                "review_sha256": hashlib.sha256(review_raw).hexdigest(),
                **BASE.FLAGS,
            },
            sort_keys=True,
        )
        + "\n"
    ).encode()


def _persist(path: Path, raw: bytes) -> tuple[int, int, int, int]:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        BASE.write_all(descriptor, raw)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    BASE.fsync_directory(path.parent)
    persisted, identity = _read(path)
    if persisted != raw:
        raise RuntimeError(f"persisted bytes changed: {path}")
    return identity


def collect(*, recover: bool = False) -> dict[str, Any]:
    if BASE.DESTINATION.exists() or BASE.PHYSICAL.exists():
        raise FileExistsError("canonical capture output already exists")
    identities, config_raw, wrapper_sha, review_raw = _reviewed_inputs()
    manifest_raw, manifest_identity = BASE.read_regular_with_identity(
        BASE.ROOT / "upload-manifest-v1.json"
    )
    installed = BASE.validate_upload_manifest(manifest_raw)
    stage_snapshots, staged_payloads = BASE.snapshot_local_stage(installed)
    if staged_payloads["protocol-gh200-v1.json"] != config_raw:
        raise RuntimeError("reviewed config differs from installed config")
    expected_claim = _claim_raw(
        wrapper_sha, installed["protocol-gh200-v1.json"], review_raw
    )

    def revalidate_common(claim_identity: tuple[int, int, int, int]) -> None:
        for path, identity in identities.items():
            _revalidate(path, identity)
        BASE.revalidate_identity(
            BASE.ROOT / "upload-manifest-v1.json", manifest_identity
        )
        BASE.revalidate_identities(stage_snapshots)
        _revalidate(CLAIM, claim_identity)

    if recover:
        claim, claim_identity = _read(CLAIM)
        if claim != expected_claim:
            raise RuntimeError("additive collector claim changed")
        response_raw, response_identity = _read(RAW_RESPONSE)
        revalidate_common(claim_identity)
    else:
        if any(path.exists() for path in (CLAIM, RAW_RESPONSE, ERROR, LOCAL_ERROR)):
            raise FileExistsError("additive collection evidence already exists")
        claim_identity = _persist(CLAIM, expected_claim)
        revalidate_common(claim_identity)
        try:
            response = BASE.operate.transport()._remote_python(
                "gh200",
                REMOTE_CHECK,
                [str(BASE.REMOTE), json.dumps(installed)],
                timeout=900,
            )
        except BaseException as error:
            _persist(
                ERROR,
                (
                    json.dumps(
                        {
                            "schema": "qwen-granite-cache-supervision-source-capture-cohort-contract-v3-error/v1",
                            "error_type": type(error).__name__,
                            "returncode": getattr(error, "returncode", None),
                            "stdout_tail": str(getattr(error, "stdout", ""))[-65536:],
                            "stderr_tail": str(getattr(error, "stderr", ""))[-65536:],
                            "wrapper_sha256": wrapper_sha,
                            **BASE.FLAGS,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n"
                ).encode(),
            )
            raise RuntimeError(f"remote closure failed; see {ERROR}") from None
        response_raw = response.stdout.encode()
        response_identity = _persist(RAW_RESPONSE, response_raw)

    def revalidate() -> None:
        revalidate_common(claim_identity)
        _revalidate(RAW_RESPONSE, response_identity)

    revalidate()
    try:
        return finish(
            response_raw,
            installed,
            config_raw=config_raw,
            staged_payloads=staged_payloads,
            collector_sha256=wrapper_sha,
            before_publish=revalidate,
        )
    except BaseException as error:
        _persist(
            LOCAL_ERROR,
            (
                json.dumps(
                    {
                        "schema": "qwen-granite-cache-supervision-source-capture-cohort-contract-v3-local-error/v1",
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "wrapper_sha256": wrapper_sha,
                        **BASE.FLAGS,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            ).encode(),
        )
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args(argv)
    receipt = collect(recover=args.recover)
    print(json.dumps({"verdict": receipt["verdict"], "files": len(receipt["files"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
