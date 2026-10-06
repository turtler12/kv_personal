"""Pure-local recovery of the already hashed cache-supervision capture."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import stat
import sys
import types
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
PRIOR_WRAPPER = HERE / "collect_capture_cohort_contract_v3.py"
PRIOR_TEST = HERE / "test_collect_capture_cohort_contract_v3.py"
PRIOR_REVIEW = HERE / "capture-cohort-contract-v3-independent-review-v1.json"
PRIOR_CLAIM = HERE / "capture-cohort-contract-v3-collector-once.claim"
PRIOR_RAW = HERE / "capture-cohort-contract-v3-collector-response-v1.json"
PRIOR_LOCAL_ERROR = HERE / "capture-cohort-contract-v3-collector-local-error-v1.json"
CONFIG = HERE / "protocol-gh200-v1.json"
DIAGNOSTIC = HERE / "root-local-helper-contract-diagnostic-v1.json"
REVIEW = HERE / "capture-local-helper-contract-v4-independent-review-v1.json"
CLAIM = HERE / "capture-local-helper-contract-v4-once.claim"
ERROR = HERE / "capture-local-helper-contract-v4-error-v1.json"

PRIOR_WRAPPER_SHA256 = (
    "e0f254305c49d2ca5b92c3c665548ca3d92adb074f48cc3161709745ac3502a4"
)
PRIOR_TEST_SHA256 = "e8b4d9646fd1e7f5ab0bc8a1625bf190c62c8a63c2405358c9cdf210505ee94a"
PRIOR_REVIEW_SHA256 = "0f61d501d5b544271f943f89c7de5baa2a9188e6531066e683b0aaae5b2751bf"
PRIOR_CLAIM_SHA256 = "ce538be7ba889979c4617f620d4ca8e4b7372b392eb9edbcec7be595cfdb441b"
PRIOR_RAW_SHA256 = "5b185687bec6f2549ef30cd29ba48440f5c19408ea8bbe30798f4ec3215d79d8"
PRIOR_LOCAL_ERROR_SHA256 = (
    "84f5aaf5ed2d75e4b3ba5a52b9eb27310d89b7577626f3c5a9b3a3dc418eeb9c"
)
CONFIG_SHA256 = "465f0471fe1ff91b04507dc44ceb2adf9bd55f42bdadc381b9064b77835ea1ac"
DIAGNOSTIC_SHA256 = "b42bf761172820bea3842db969951592551a14f2ad732cd9b1d9377165c8fb60"

HELPER_ROOT = CAMPAIGN / "qwen-granite-generalization-v1/upload-v1"
HELPERS = {
    "continuation_scoring": (
        HELPER_ROOT / "continuation_scoring.py",
        10666,
        "f3de16243bf61fec81465c0919f27c0eabbe0eba0c705a4c0f1c4671533936cb",
    ),
    "mesh_architectures": (
        HELPER_ROOT / "mesh_architectures.py",
        10357,
        "21422064c47aa9c8616365ada997199973da93a4d8c915b353bcb75359ce7ed6",
    ),
    "mesh_rendering": (
        HELPER_ROOT / "mesh_rendering.py",
        34984,
        "267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded",
    ),
    "resource_guard": (
        HELPER_ROOT / "resource_guard.py",
        17088,
        "87ecf028e85006b4462868a558b6a65fbaa4a7280e6fc6dd019c236afb8d2079",
    ),
    "roster_runtime": (
        HELPER_ROOT / "roster_runtime.py",
        30766,
        "37f493adfbc76700ff21bf97f85d616b02f108a6782869cb0923b7a18ff1f96b",
    ),
    "transfer_runtime": (
        HELPER_ROOT / "transfer_runtime.py",
        10847,
        "050f4420748e76afcf77503c95a4bab7731e8293df906ca79d1149295754072e",
    ),
}


def read_regular(path: Path) -> tuple[bytes, tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError(f"regular reviewed file required: {path}")
        chunks: list[bytes] = []
        while block := os.read(descriptor, 8 << 20):
            chunks.append(block)
        after = os.fstat(descriptor)
        current = path.lstat()
    finally:
        os.close(descriptor)

    def identity(value: os.stat_result) -> tuple[int, int, int, int]:
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns

    raw = b"".join(chunks)
    if (
        identity(before) != identity(after)
        or identity(after) != identity(current)
        or len(raw) != after.st_size
    ):
        raise RuntimeError(f"reviewed file changed during read: {path}")
    return raw, identity(after)


def revalidate(path: Path, identity: tuple[int, int, int, int]) -> None:
    current = path.lstat()
    observed = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
    if not stat.S_ISREG(current.st_mode) or observed != identity:
        raise RuntimeError(f"reviewed file identity changed: {path}")


def binding(path: Path, raw: bytes) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


_prior_raw, _prior_identity = read_regular(PRIOR_WRAPPER)
if hashlib.sha256(_prior_raw).hexdigest() != PRIOR_WRAPPER_SHA256:
    raise RuntimeError("frozen v3 wrapper changed")
V3 = types.ModuleType("frozen_capture_cohort_contract_v3")
V3.__file__ = str(PRIOR_WRAPPER)
sys.modules[V3.__name__] = V3
exec(compile(_prior_raw, str(PRIOR_WRAPPER), "exec"), V3.__dict__)
BASE = V3.BASE

_validator_source = inspect.getsource(BASE.validate_staged_config)
_validator_occurrence = 'for group in ("helpers", "code"):'
if _validator_source.count(_validator_occurrence) != 1:
    raise RuntimeError("frozen staged inventory validator changed")
DERIVED_VALIDATOR_SOURCE = _validator_source.replace(
    _validator_occurrence, 'for group in ("code",):'
)
_validator_namespace = dict(BASE.__dict__)
exec(
    compile(DERIVED_VALIDATOR_SOURCE, str(V3.ORIGINAL), "exec"),
    _validator_namespace,
)
DERIVED_VALIDATE_STAGED_CONFIG = _validator_namespace["validate_staged_config"]


def reviewed_inputs() -> tuple[
    dict[Path, tuple[int, int, int, int]],
    bytes,
    bytes,
    dict[str, str],
    str,
    bytes,
]:
    fixed = {
        PRIOR_WRAPPER: PRIOR_WRAPPER_SHA256,
        PRIOR_TEST: PRIOR_TEST_SHA256,
        PRIOR_REVIEW: PRIOR_REVIEW_SHA256,
        PRIOR_CLAIM: PRIOR_CLAIM_SHA256,
        PRIOR_RAW: PRIOR_RAW_SHA256,
        PRIOR_LOCAL_ERROR: PRIOR_LOCAL_ERROR_SHA256,
        CONFIG: CONFIG_SHA256,
        DIAGNOSTIC: DIAGNOSTIC_SHA256,
    }
    snapshots = {path: read_regular(path) for path in fixed}
    for path, digest in fixed.items():
        if hashlib.sha256(snapshots[path][0]).hexdigest() != digest:
            raise RuntimeError(f"frozen recovery input changed: {path}")
    helper_bindings: dict[str, dict[str, Any]] = {}
    for name, (path, size, digest) in HELPERS.items():
        raw, identity = read_regular(path)
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise RuntimeError(f"accepted helper changed: {name}")
        snapshots[path] = (raw, identity)
        helper_bindings[name] = binding(path, raw)

    config = json.loads(snapshots[CONFIG][0])
    if not isinstance(config, Mapping) or set(config.get("helpers", {})) != set(
        HELPERS
    ):
        raise RuntimeError("frozen helper inventory changed")
    remote_helper_root = Path(
        "/home/ubuntu/model-mesh-20260926/qwen-granite-generalization-v1/code-v1"
    )
    for name, (_path, size, digest) in HELPERS.items():
        if config["helpers"].get(name) != {
            "path": str(remote_helper_root / f"{name}.py"),
            "bytes": size,
            "sha256": digest,
        }:
            raise RuntimeError(f"frozen helper binding changed: {name}")

    diagnostic = json.loads(snapshots[DIAGNOSTIC][0])
    if (
        diagnostic.get("verdict")
        != "PASS_FULL_CACHED_METADATA_DECODER_WITH_BOUND_EXISTING_HELPERS"
        or diagnostic.get("raw_response_sha256") != PRIOR_RAW_SHA256
        or diagnostic.get("validator_derivation_sha256")
        != "dade7f530cb1f0e8579d6b57ac5e218e82dcf57afe9c7658a7614fb153019e08"
        or diagnostic.get("decoded_metadata_files") != 21
        or diagnostic.get("cached_new_tensor_hashes") != 64
        or diagnostic.get("new_hashes_performed") != 0
        or diagnostic.get("remote_calls") != 0
        or diagnostic.get("metadata_published") is not False
        or diagnostic.get("gpu_started") is not False
        or diagnostic.get("helper_bindings") != helper_bindings
    ):
        raise RuntimeError("full cached decoder diagnostic changed")

    self_path = Path(__file__).resolve()
    wrapper_raw, wrapper_identity = read_regular(self_path)
    review_raw, review_identity = read_regular(REVIEW)
    review = json.loads(review_raw)
    bindings = {
        "wrapper": binding(self_path, wrapper_raw),
        "prior_wrapper": binding(PRIOR_WRAPPER, snapshots[PRIOR_WRAPPER][0]),
        "prior_test": binding(PRIOR_TEST, snapshots[PRIOR_TEST][0]),
        "prior_review": binding(PRIOR_REVIEW, snapshots[PRIOR_REVIEW][0]),
        "prior_claim": binding(PRIOR_CLAIM, snapshots[PRIOR_CLAIM][0]),
        "prior_raw_response": binding(PRIOR_RAW, snapshots[PRIOR_RAW][0]),
        "prior_local_error": binding(
            PRIOR_LOCAL_ERROR, snapshots[PRIOR_LOCAL_ERROR][0]
        ),
        "config": binding(CONFIG, snapshots[CONFIG][0]),
        "diagnostic": binding(DIAGNOSTIC, snapshots[DIAGNOSTIC][0]),
    }
    expected_review = {
        "schema",
        "verdict",
        "approved",
        "reviewed_by",
        *bindings,
        "helpers",
        "derived_validator",
        *BASE.FLAGS,
    }
    if (
        set(review) != expected_review
        or review.get("schema")
        != "qwen-granite-cache-supervision-source-capture-local-helper-contract-v4-independent-review/v1"
        or review.get("verdict")
        != "APPROVE_SOURCE_CAPTURE_LOCAL_HELPER_CONTRACT_V4_RECOVERY"
        or review.get("approved") is not True
        or any(review.get(key) is not value for key, value in BASE.FLAGS.items())
        or any(review.get(key) != value for key, value in bindings.items())
        or review.get("helpers") != helper_bindings
        or review.get("derived_validator")
        != {
            "bytes": len(DERIVED_VALIDATOR_SOURCE.encode()),
            "sha256": hashlib.sha256(DERIVED_VALIDATOR_SOURCE.encode()).hexdigest(),
        }
    ):
        raise RuntimeError("independent local recovery review changed")
    identities = {path: value[1] for path, value in snapshots.items()}
    identities[self_path] = wrapper_identity
    identities[REVIEW] = review_identity
    return (
        identities,
        snapshots[CONFIG][0],
        snapshots[PRIOR_RAW][0],
        {name: value["sha256"] for name, value in helper_bindings.items()},
        hashlib.sha256(wrapper_raw).hexdigest(),
        review_raw,
    )


def claim_bytes(wrapper_sha: str, review_raw: bytes) -> bytes:
    return (
        json.dumps(
            {
                "schema": "qwen-granite-cache-supervision-source-capture-local-helper-contract-v4-claim/v1",
                "wrapper_sha256": wrapper_sha,
                "prior_wrapper_sha256": PRIOR_WRAPPER_SHA256,
                "raw_response_sha256": PRIOR_RAW_SHA256,
                "config_sha256": CONFIG_SHA256,
                "review_sha256": hashlib.sha256(review_raw).hexdigest(),
                "remote_calls": 0,
                "new_tensor_hashes": 0,
                **BASE.FLAGS,
            },
            sort_keys=True,
        )
        + "\n"
    ).encode()


def persist(path: Path, raw: bytes) -> tuple[int, int, int, int]:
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
    observed, identity = read_regular(path)
    if observed != raw:
        raise RuntimeError(f"persisted recovery evidence changed: {path}")
    return identity


def verify_publication(closure: Mapping[str, Any]) -> None:
    physical_raw, _physical_identity = read_regular(BASE.PHYSICAL)
    if json.loads(physical_raw) != closure:
        raise RuntimeError("published physical closure content changed")
    expected = closure.get("files")
    if not isinstance(expected, Mapping):
        raise RuntimeError("published file inventory missing")
    entries = list(BASE.DESTINATION.rglob("*"))
    if any(path.is_symlink() for path in entries):
        raise RuntimeError("published metadata tree contains symlink")
    observed = {
        str(path.relative_to(BASE.DESTINATION)) for path in entries if path.is_file()
    }
    if observed != set(expected):
        raise RuntimeError("published metadata inventory changed")
    expected_directories = {
        str(parent)
        for name in expected
        for parent in Path(name).parents
        if str(parent) != "."
    }
    observed_directories = {
        str(path.relative_to(BASE.DESTINATION)) for path in entries if path.is_dir()
    }
    if observed_directories != expected_directories:
        raise RuntimeError("published metadata directory inventory changed")
    for name, record in expected.items():
        raw, _identity = read_regular(BASE.DESTINATION / name)
        if binding(BASE.DESTINATION / name, raw) != record:
            raise RuntimeError("published metadata binding changed: " + name)


def recover(
    *,
    resume: bool = False,
    after_physical_link: Any | None = None,
    after_finish: Any | None = None,
) -> dict[str, Any]:
    if BASE.DESTINATION.exists() or BASE.PHYSICAL.exists():
        raise FileExistsError("canonical capture output already exists")
    identities, config_raw, response_raw, _helpers, wrapper_sha, review_raw = (
        reviewed_inputs()
    )
    manifest_raw, manifest_identity = BASE.read_regular_with_identity(
        BASE.ROOT / "upload-manifest-v1.json"
    )
    installed = BASE.validate_upload_manifest(manifest_raw)
    stage_snapshots, staged_payloads = BASE.snapshot_local_stage(installed)
    if staged_payloads["protocol-gh200-v1.json"] != config_raw:
        raise RuntimeError("reviewed config differs from installed config")
    v3_review_raw = read_regular(PRIOR_REVIEW)[0]
    expected_v3_claim = V3._claim_raw(
        PRIOR_WRAPPER_SHA256,
        installed["protocol-gh200-v1.json"],
        v3_review_raw,
    )
    if read_regular(PRIOR_CLAIM)[0] != expected_v3_claim:
        raise RuntimeError("v3 remote collection claim changed")
    expected_claim = claim_bytes(wrapper_sha, review_raw)
    if resume:
        claim_raw, claim_identity = read_regular(CLAIM)
        if claim_raw != expected_claim or ERROR.exists():
            raise RuntimeError("local recovery claim or failure evidence changed")
    else:
        if CLAIM.exists() or ERROR.exists():
            raise FileExistsError("local recovery evidence already exists")
        claim_identity = persist(CLAIM, expected_claim)

    def recheck() -> None:
        for path, identity in identities.items():
            revalidate(path, identity)
        BASE.revalidate_identity(
            BASE.ROOT / "upload-manifest-v1.json", manifest_identity
        )
        BASE.revalidate_identities(stage_snapshots)
        revalidate(CLAIM, claim_identity)

    recheck()
    original_validator = BASE.validate_staged_config
    original_publish = BASE.publish
    original_link = BASE.os.link
    published_identity: list[tuple[int, int]] = []
    physical_identity: list[tuple[int, int]] = []

    def owned_publish(decoded: Mapping[str, bytes]) -> tuple[int, int]:
        identity = original_publish(decoded)
        published_identity.append(identity)
        return identity

    def owned_link(source: Any, destination: Any, *args: Any, **kwargs: Any) -> None:
        source_stat = Path(source).lstat()
        original_link(source, destination, *args, **kwargs)
        physical_identity.append((source_stat.st_dev, source_stat.st_ino))

    BASE.validate_staged_config = DERIVED_VALIDATE_STAGED_CONFIG
    BASE.publish = owned_publish
    BASE.os.link = owned_link
    try:
        closure = V3.finish(
            response_raw,
            installed,
            config_raw=config_raw,
            staged_payloads=staged_payloads,
            collector_sha256=wrapper_sha,
            before_publish=recheck,
            after_physical_link=after_physical_link,
        )
        if len(physical_identity) != 1:
            raise RuntimeError("physical receipt publication boundary changed")
        if after_finish is not None:
            after_finish()
        verify_publication(closure)
        recheck()
        return closure
    except BaseException as error:
        if BASE.PHYSICAL.exists() and physical_identity:
            current = BASE.PHYSICAL.lstat()
            if (current.st_dev, current.st_ino) == physical_identity[0]:
                BASE.PHYSICAL.unlink()
                BASE.fsync_directory(BASE.PHYSICAL.parent)
        cleanup_error: BaseException | None = None
        if BASE.DESTINATION.exists() and published_identity:
            try:
                BASE.rollback(published_identity[0])
            except BaseException as observed_cleanup_error:
                cleanup_error = observed_cleanup_error
        if not ERROR.exists():
            persist(
                ERROR,
                (
                    json.dumps(
                        {
                            "schema": "qwen-granite-cache-supervision-source-capture-local-helper-contract-v4-error/v1",
                            "error_type": type(error).__name__,
                            "error": str(error),
                            "cleanup_error": (
                                None if cleanup_error is None else str(cleanup_error)
                            ),
                            "wrapper_sha256": wrapper_sha,
                            "remote_calls": 0,
                            "new_tensor_hashes": 0,
                            **BASE.FLAGS,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n"
                ).encode(),
            )
        raise
    finally:
        BASE.validate_staged_config = original_validator
        BASE.publish = original_publish
        BASE.os.link = original_link


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    closure = recover(resume=args.resume)
    print(json.dumps({"verdict": closure["verdict"], "files": len(closure["files"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
