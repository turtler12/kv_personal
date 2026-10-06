"""Collect the frozen training run with exact deployed-schema repairs.

This additive entry point derives the frozen collector with five bounded
compatibility corrections: three-argument producer validation, the reviewed
runtime Python monitor path, same-content objective aliases at two installed
paths, producer-emitted four-field gradient rows, and the producer-emitted
seven-field admission record.  It does not fabricate gradient hashes or
admission flags.  All numeric, physical, scientific, lifecycle, cleanup, and
endpoint-hash checks remain active.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "collect_training.py"
ORIGINAL_TEST = ROOT / "test_collect_training.py"
CONFIG = ROOT / "protocol-gh200-v1.json"
ORIGINAL_REVIEW = ROOT / "training-code-review-v1.json"
UPLOAD_MANIFEST = ROOT / "upload-manifest-v1.json"
WRAPPER_TEST = ROOT / "test_collect_training_objective_alias_v3.py"
REVIEW = ROOT / "objective-alias-collector-code-review-v3.json"

FROZEN = {
    "collect_training.py": (
        99_208,
        "87efb6c7c875e1c302d050e93cafb49ec2bd94aa699e05ef898a6bd33168faac",
    ),
    "test_collect_training.py": (
        43_260,
        "478154aeb7133ec4fccce48285e292b31f6d1485336ce6ab031947d8edecf36e",
    ),
    "protocol-gh200-v1.json": (
        16_460,
        "d71406ad1ac8099de5fc335d4852149ef26c3552d85dfbe178f4113a6fae5d61",
    ),
    "training-code-review-v1.json": (
        4_003,
        "7f421cf92851c91d102d20aeca35c386e30958913be33b0df7af2dad1ad4bf7f",
    ),
    "upload-manifest-v1.json": (
        13_871,
        "70ad699a18657096c2efdbd782e2c839b5ca9698abb6d9d13df22193dd3ae725",
    ),
    "collect_training_objective_alias_v2.py": (
        19_183,
        "c0986ec488b35725a3b141f0e3e227a481760ea9307754b19d5693aab74f7d00",
    ),
    "test_collect_training_objective_alias_v2.py": (
        10_299,
        "8582a132b7afb9c16d5352e7e8209f559518567a2454402674758100486a7d99",
    ),
    "objective-alias-collector-code-review-v2.json": (
        2_707,
        "cc3033b710180c41867129af96ec7d0fca26cc4cfc14138ac7d3ea26cd5b1a1f",
    ),
    "paired-training-objective-alias-v2-collector-error.json": (
        1_186,
        "1b8c460b4edd0af524c10f9f43a8abba148554b3ebb682b2b523738e53e49b28",
    ),
    "paired-training-objective-alias-v2-collector-once.claim": (
        6_525,
        "59e7b3b4a00288dc9cb203aa740adbd2b24ef7404a19a545125433570871a410",
    ),
    "root-prehash-producer-contract-v3-diagnostic-v1.json": (
        639,
        "57a3fcec246b86e4bb94c98ccf0023965b1fcdbf56479c732455416b9f5760bd",
    ),
    "root-training-first-updates-v1.json": (
        17_349,
        "7505924bbae3335cd8d225be0b615f368a29ee4e303bac07ccf8524ed6f57a25",
    ),
    "root-prehash-producer-contract-v3-diagnostic-v2.json": (
        585,
        "5eb62bc278f2c162fe5ea42ec74c4cf84224a0b7b760a2c194c5d955be6a3bd1",
    ),
    "root-training-metadata-diagnostic-v1.json": (
        19_816_170,
        "8da5821be41351a65a3bd7d6b62bc63c25971acd048814a7a448ae4230315b51",
    ),
}
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
REVIEW_SCHEMA = (
    "qwen-granite-cache-supervision-paired-training-"
    "objective-alias-collector-code-review/v3"
)
REVIEW_VERDICT = "APPROVE_OBJECTIVE_ALIAS_COLLECTOR_V3"


Identity = tuple[int, int, int, int]


def _identity(value: os.stat_result) -> Identity:
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def snapshot(path: Path) -> tuple[bytes, dict[str, Any], Identity]:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"regular file required: {path}")
        chunks: list[bytes] = []
        while block := os.read(fd, 8 << 20):
            chunks.append(block)
        raw = b"".join(chunks)
        after = os.fstat(fd)
        current = path.lstat()
        if (
            _identity(before) != _identity(after)
            or _identity(after) != _identity(current)
            or len(raw) != after.st_size
        ):
            raise ValueError(f"file changed during snapshot: {path}")
        binding = {
            "path": str(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        return raw, binding, _identity(after)
    finally:
        os.close(fd)


def revalidate(path: Path, expected: Identity) -> None:
    if _identity(path.lstat()) != expected:
        raise ValueError(f"reviewed input changed: {path}")


def same_content(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and type(left.get("bytes")) is int
        and left.get("bytes") == right.get("bytes")
        and isinstance(left.get("sha256"), str)
        and left.get("sha256") == right.get("sha256")
    )


def validator_sha256() -> str:
    return hashlib.sha256(
        inspect.getsource(validate_protocol_contract).encode()
    ).hexdigest()


GRADIENT_OLD = """or set(item) != {"name", "shape", "norm", "sha256", "finite"}
            or item.get("name") != name
            or item.get("shape") != shape
            or item.get("finite") is not True
            or isinstance(item.get("norm"), bool)
            or not isinstance(item.get("norm"), (int, float))
            or not math.isfinite(item["norm"])
            or item["norm"] < 0
            or not isinstance(item.get("sha256"), str)
            or len(item["sha256"]) != 64"""
GRADIENT_NEW = """or set(item) != {"name", "shape", "norm", "finite"}
            or item.get("name") != name
            or item.get("shape") != shape
            or item.get("finite") is not True
            or isinstance(item.get("norm"), bool)
            or not isinstance(item.get("norm"), (int, float))
            or not math.isfinite(item["norm"])
            or item["norm"] < 0"""
ADMISSION_OLD = """if set(admission) != {
        "schema",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
        *FLAGS,
    } or any(admission.get(key) is not value for key, value in FLAGS.items()):"""
ADMISSION_NEW = """if set(admission) != {
        "schema",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
    }:"""


def repaired_collector_source(original: bytes) -> bytes:
    text = original.decode()
    for old, new, label in (
        (GRADIENT_OLD, GRADIENT_NEW, "gradient"),
        (ADMISSION_OLD, ADMISSION_NEW, "admission"),
    ):
        if text.count(old) != 1:
            raise ValueError(f"frozen {label} validator marker changed")
        text = text.replace(old, new)
    return text.encode()


def repaired_remote_check(original: str) -> str:
    replacements = {
        "claim=root/'collector-once.claim'": "claim=root/'objective-alias-v3-collector-once.claim'",
        "validated=phase.validate_config(config,config_path,config_sha,snapshot(config_path))": "validated=phase.validate_config(config,config_path,config_sha)",
        "'/home/ubuntu/model-mesh-20260926/venv/bin/python'": "'/home/ubuntu/model-mesh-20260926/runtime/bin/python'",
    }
    value = original
    for old, new in replacements.items():
        if value.count(old) != 1:
            raise ValueError("frozen remote compatibility marker changed")
        value = value.replace(old, new)
    collector_exec = "collector=types.ModuleType('collector');collector.__file__=str(collector_path);exec(compile(snapshot(collector_path),str(collector_path),'exec'),collector.__dict__)"
    repaired_exec = (
        "collector=types.ModuleType('collector');collector.__file__=str(collector_path);"
        "collector_source=snapshot(collector_path).decode();"
        f"gradient_old={GRADIENT_OLD!r};gradient_new={GRADIENT_NEW!r};"
        f"admission_old={ADMISSION_OLD!r};admission_new={ADMISSION_NEW!r};"
        "\nif collector_source.count(gradient_old)!=1 or collector_source.count(admission_old)!=1:raise RuntimeError('reviewed collector validator marker changed')"
        "\ncollector_source=collector_source.replace(gradient_old,gradient_new).replace(admission_old,admission_new);"
        "exec(compile(collector_source,str(collector_path),'exec'),collector.__dict__)"
    )
    if value.count(collector_exec) != 1:
        raise ValueError("frozen collector execution marker changed")
    value = value.replace(collector_exec, repaired_exec)
    return value


def prehash_remote_check(repaired: str) -> str:
    start = "claim=root/'objective-alias-v3-collector-once.claim'\n"
    end = "except FileExistsError:raise RuntimeError('remote collector claim already exists')\n"
    if repaired.count(start) != 1 or repaired.count(end) != 1:
        raise ValueError("repaired remote claim block changed")
    before, remainder = repaired.split(start, 1)
    _, after = remainder.split(end, 1)
    value = before + after
    marker = "endpoint_bindings={};endpoint_stats={}"
    if value.count(marker) != 1:
        raise ValueError("endpoint hash boundary changed")
    prefix = value.split(marker, 1)[0]
    return prefix + (
        "signal.alarm(0);print(json.dumps({'phase':'prehash-metadata-validated',"
        "'source_files_statted':len(source_stats),'endpoint_files_hashed':0},"
        "sort_keys=True))\n"
    )


def validate_protocol_contract(
    original_validate: Any,
    config: Mapping[str, Any],
    config_raw: bytes,
    installed: Mapping[str, str],
    remote_root: Path,
) -> None:
    """Apply the sole reviewed delta, then delegate the full frozen validator."""
    helpers = config.get("helpers")
    if not isinstance(helpers, Mapping):
        raise ValueError("objective alias helpers changed")
    helper_alias = helpers.get("objective_switch")
    objective_alias = config.get("objective_switch")
    remote_code = remote_root / "code-v1"
    expected_paths = {
        "helper": remote_code / "helper-objective_switch.py",
        "objective": remote_code / "objective_switch.py",
    }
    for label, record in (
        ("helper", helper_alias),
        ("objective", objective_alias),
    ):
        if (
            not isinstance(record, Mapping)
            or set(record) != {"path", "bytes", "sha256"}
            or Path(str(record.get("path"))) != expected_paths[label]
            or installed.get(expected_paths[label].name) != record.get("sha256")
        ):
            raise ValueError("objective alias installed binding changed")
    if not same_content(helper_alias, objective_alias):
        raise ValueError("objective alias content changed")
    normalized = dict(config)
    normalized["objective_switch"] = helper_alias
    original_validate(normalized, config_raw, installed, remote_root)


def validate_decoded_metadata(
    original_validate: Any,
    decoded: Mapping[str, bytes],
    config: Mapping[str, Any],
    remote_root: Path,
    config_raw: bytes,
) -> None:
    monitor = json.loads(decoded["monitor-launch.json"])
    expected = [
        "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
        str(remote_root / "code-v1/bounded_launcher.py"),
        "--config",
        str(remote_root / "code-v1/protocol-gh200-v1.json"),
        "--config-sha256",
        hashlib.sha256(config_raw).hexdigest(),
        "--monitor",
    ]
    if not isinstance(monitor, dict) or monitor.get("arguments") != expected:
        raise ValueError("deployed monitor argument contract changed")
    normalized_monitor = dict(monitor)
    normalized_monitor["arguments"] = [
        "/home/ubuntu/model-mesh-20260926/venv/bin/python",
        *expected[1:],
    ]
    normalized = dict(decoded)
    normalized["monitor-launch.json"] = json.dumps(normalized_monitor).encode()
    original_validate(normalized, config, remote_root, config_raw)


def _load_context(root: Path | None = None) -> dict[str, Any]:
    if root is None:
        root = ROOT
    paths = {
        "collect_training.py": root / "collect_training.py",
        "test_collect_training.py": root / "test_collect_training.py",
        "protocol-gh200-v1.json": root / "protocol-gh200-v1.json",
        "training-code-review-v1.json": root / "training-code-review-v1.json",
        "upload-manifest-v1.json": root / "upload-manifest-v1.json",
        "collect_training_objective_alias_v2.py": root
        / "collect_training_objective_alias_v2.py",
        "test_collect_training_objective_alias_v2.py": root
        / "test_collect_training_objective_alias_v2.py",
        "objective-alias-collector-code-review-v2.json": root
        / "objective-alias-collector-code-review-v2.json",
        "paired-training-objective-alias-v2-collector-error.json": root
        / "paired-training-objective-alias-v2-collector-error.json",
        "paired-training-objective-alias-v2-collector-once.claim": root
        / "paired-training-objective-alias-v2-collector-once.claim",
        "root-prehash-producer-contract-v3-diagnostic-v1.json": root
        / "root-prehash-producer-contract-v3-diagnostic-v1.json",
        "root-training-first-updates-v1.json": root
        / "root-training-first-updates-v1.json",
        "root-prehash-producer-contract-v3-diagnostic-v2.json": root
        / "root-prehash-producer-contract-v3-diagnostic-v2.json",
        "root-training-metadata-diagnostic-v1.json": root
        / "root-training-metadata-diagnostic-v1.json",
        "collect_training_objective_alias_v3.py": root
        / "collect_training_objective_alias_v3.py",
        "test_collect_training_objective_alias_v3.py": root
        / "test_collect_training_objective_alias_v3.py",
        "objective-alias-collector-code-review-v3.json": root
        / "objective-alias-collector-code-review-v3.json",
    }
    snaps = {name: snapshot(path) for name, path in paths.items()}
    for name, (size, digest) in FROZEN.items():
        binding = snaps[name][1]
        if binding["bytes"] != size or binding["sha256"] != digest:
            raise ValueError("frozen collector lineage changed: " + name)
    review = json.loads(snaps["objective-alias-collector-code-review-v3.json"][0])
    if (
        set(review)
        != {"schema", "verdict", "approved", "files", "lineage", "scope", *FLAGS}
        or review.get("schema") != REVIEW_SCHEMA
        or review.get("verdict") != REVIEW_VERDICT
        or review.get("approved") is not True
        or review.get("scope")
        != "Exact deployed signature, monitor path, objective alias, four-field gradient, and seven-field admission compatibility; no fabricated hashes or flags; numeric, physical, scientific, lifecycle, cleanup, and endpoint-hash checks retained."
        or any(review.get(key) is not value for key, value in FLAGS.items())
    ):
        raise ValueError("objective alias collector review changed")
    expected_files = {
        name: snaps[name][1]
        for name in (
            "collect_training_objective_alias_v3.py",
            "test_collect_training_objective_alias_v3.py",
        )
    }
    expected_lineage = {name: snaps[name][1] for name in FROZEN}
    if (
        review.get("files") != expected_files
        or review.get("lineage") != expected_lineage
    ):
        raise ValueError("objective alias collector review bindings changed")
    original_raw = repaired_collector_source(snaps["collect_training.py"][0])
    frozen = types.ModuleType("frozen_cache_supervision_training_collector")
    frozen.__file__ = str(paths["collect_training.py"])
    exec(
        compile(original_raw, str(paths["collect_training.py"]), "exec"),
        frozen.__dict__,
    )
    return {"paths": paths, "snapshots": snaps, "frozen": frozen}


def _claim_payload(
    context: Mapping[str, Any],
    installed: Mapping[str, str],
    config_raw: bytes,
    remote_root: Path,
) -> bytes:
    snaps = context["snapshots"]
    value = {
        "schema": "qwen-granite-cache-supervision-paired-training-objective-alias-collector-claim/v3",
        "wrapper": snaps["collect_training_objective_alias_v3.py"][1],
        "wrapper_test": snaps["test_collect_training_objective_alias_v3.py"][1],
        "review": snaps["objective-alias-collector-code-review-v3.json"][1],
        "original_collector": snaps["collect_training.py"][1],
        "derived_validator_sha256": validator_sha256(),
        "config": {
            "path": str(remote_root / "code-v1/protocol-gh200-v1.json"),
            "bytes": len(config_raw),
            "sha256": hashlib.sha256(config_raw).hexdigest(),
        },
        "installed": dict(installed),
        "adaptation": "exact three-argument producer validation, reviewed runtime Python monitor path, same-content objective aliases, four-field gradient rows, and seven-field admission records; no fabricated hashes or flags",
        **FLAGS,
    }
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def _revalidate_context(context: Mapping[str, Any]) -> None:
    for name, path in context["paths"].items():
        revalidate(path, context["snapshots"][name][2])


def _record_failure(
    frozen: types.ModuleType,
    path: Path,
    failure: BaseException,
    context: Mapping[str, Any],
) -> None:
    raw = (
        json.dumps(
            {
                "schema": "qwen-granite-cache-supervision-paired-training-objective-alias-collector-error/v3",
                "error_type": type(failure).__name__,
                "returncode": getattr(failure, "returncode", None),
                "stdout_tail": str(getattr(failure, "stdout", ""))[-65536:],
                "stderr_tail": str(getattr(failure, "stderr", ""))[-65536:],
                "wrapper": context["snapshots"][
                    "collect_training_objective_alias_v3.py"
                ][1],
                "original_collector": context["snapshots"]["collect_training.py"][1],
                "derived_validator_sha256": validator_sha256(),
                **FLAGS,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode()
    frozen.publish_exclusive(path, raw)


def publish_exclusive(path: Path, raw: bytes) -> tuple[int, int]:
    temporary: Path | None = None
    staged_identity: tuple[int, int] | None = None
    linked = False
    try:
        with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            view = memoryview(raw)
            while view:
                written = os.write(stream.fileno(), view)
                if written <= 0:
                    raise OSError("zero-progress metadata write")
                view = view[written:]
            stream.flush()
            os.fsync(stream.fileno())
        if snapshot(temporary)[0] != raw:
            raise OSError("metadata write verification failed")
        staged = temporary.lstat()
        staged_identity = (staged.st_dev, staged.st_ino)
        os.link(temporary, path)
        linked = True
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        current = path.lstat()
        if (
            not stat.S_ISREG(current.st_mode)
            or (current.st_dev, current.st_ino) != staged_identity
            or snapshot(path)[0] != raw
        ):
            raise RuntimeError("published metadata was replaced")
        return staged_identity
    except BaseException:
        if linked:
            try:
                current = path.lstat()
            except FileNotFoundError:
                current = None
            if (
                current is not None
                and staged_identity is not None
                and (current.st_dev, current.st_ino) == staged_identity
            ):
                path.unlink()
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def rollback_owned_file(path: Path, identity: tuple[int, int]) -> None:
    try:
        current = path.lstat()
    except FileNotFoundError:
        return
    if (
        not stat.S_ISREG(current.st_mode)
        or (current.st_dev, current.st_ino) != identity
    ):
        raise RuntimeError(f"refusing to remove unowned file: {path}")
    path.unlink()


def verify_tree(
    destination: Path, decoded: Mapping[str, bytes], identity: tuple[int, int]
) -> None:
    current = destination.lstat()
    if (
        not stat.S_ISDIR(current.st_mode)
        or (current.st_dev, current.st_ino) != identity
        or any(snapshot(destination / name)[0] != raw for name, raw in decoded.items())
    ):
        raise RuntimeError("published training metadata tree changed")


def publish_collection(
    frozen: types.ModuleType,
    destination: Path,
    decoded: Mapping[str, bytes],
    receipt_path: Path,
    receipt_raw: bytes,
    provenance_path: Path,
    provenance_raw: bytes,
) -> None:
    tree_identity: tuple[int, int] | None = None
    receipt_identity: tuple[int, int] | None = None
    provenance_identity: tuple[int, int] | None = None
    try:
        provenance_identity = publish_exclusive(provenance_path, provenance_raw)
        tree_identity = frozen.publish_metadata_tree(destination, decoded)
        receipt_identity = publish_exclusive(receipt_path, receipt_raw)
        assert tree_identity is not None
        verify_tree(destination, decoded, tree_identity)
        for path, raw, identity in (
            (receipt_path, receipt_raw, receipt_identity),
            (provenance_path, provenance_raw, provenance_identity),
        ):
            current = path.lstat()
            if (
                not stat.S_ISREG(current.st_mode)
                or (current.st_dev, current.st_ino) != identity
                or snapshot(path)[0] != raw
            ):
                raise RuntimeError("published training receipt changed")
    except BaseException as failure:
        cleanup_errors: list[BaseException] = []
        if receipt_identity is not None:
            try:
                rollback_owned_file(receipt_path, receipt_identity)
            except BaseException as cleanup:
                cleanup_errors.append(cleanup)
        if tree_identity is not None:
            try:
                frozen.rollback_published_tree(destination, tree_identity)
            except BaseException as cleanup:
                cleanup_errors.append(cleanup)
        if provenance_identity is not None:
            try:
                rollback_owned_file(provenance_path, provenance_identity)
            except BaseException as cleanup:
                cleanup_errors.append(cleanup)
        for cleanup in cleanup_errors:
            failure.add_note(str(cleanup))
        raise


def _collect() -> None:
    import operate_training  # pyright: ignore[reportMissingImports]

    context = _load_context()
    frozen = context["frozen"]
    original_validate = frozen.validate_protocol_contract
    original_decoded_validate = frozen.validate_decoded_metadata
    frozen.validate_protocol_contract = lambda config, raw, installed, remote: (  # noqa: E731
        validate_protocol_contract(original_validate, config, raw, installed, remote)
    )
    frozen.validate_decoded_metadata = (  # noqa: E731
        lambda decoded, config, remote, raw: validate_decoded_metadata(
            original_decoded_validate, decoded, config, remote, raw
        )
    )
    frozen.REMOTE_CHECK = repaired_remote_check(frozen.REMOTE_CHECK)
    destination = ROOT / "retrieved-paired-training-v1"
    receipt_path = ROOT / "paired-training-physical-closure-v1.json"
    error_path = ROOT / "paired-training-objective-alias-v3-collector-error.json"
    recovery_path = ROOT / "paired-training-objective-alias-v3-collector-response.json"
    claim_path = ROOT / "paired-training-objective-alias-v3-collector-once.claim"
    provenance_path = ROOT / "paired-training-objective-alias-v3-provenance.json"
    if any(
        path.exists()
        for path in (destination, receipt_path, error_path, provenance_path)
    ):
        raise FileExistsError("paired training collection output already exists")
    remote_root = Path(str(operate_training.REMOTE))
    config_raw = context["snapshots"]["protocol-gh200-v1.json"][0]
    config = frozen._json_object(config_raw, "protocol")
    installed = frozen.validate_upload_manifest(
        context["snapshots"]["upload-manifest-v1.json"][0],
        ROOT / "upload-v1",
        remote_root / "code-v1",
        config_raw,
    )
    expected_claim = _claim_payload(context, installed, config_raw, remote_root)
    claim_identity: Identity
    if recovery_path.exists():
        if not claim_path.exists():
            raise RuntimeError("collector recovery exists without durable claim")
        claim_raw, _, claim_identity = snapshot(claim_path)
        if claim_raw != expected_claim:
            raise RuntimeError("collector durable claim changed")
        raw_response, _, recovery_identity = snapshot(recovery_path)
    else:
        if claim_path.exists():
            raise RuntimeError("collector claim exists without persisted response")
        publish_exclusive(claim_path, expected_claim)
        claim_raw, _, claim_identity = snapshot(claim_path)
        if claim_raw != expected_claim:
            raise RuntimeError("collector durable claim changed")
        _revalidate_context(context)
        try:
            response = operate_training.transport()._remote_python(
                "gh200",
                frozen.REMOTE_CHECK,
                [str(remote_root), json.dumps(installed)],
                timeout=600,
            )
        except BaseException as failure:
            _record_failure(frozen, error_path, failure, context)
            raise RuntimeError(
                f"paired training closure failed; see {error_path}"
            ) from None
        raw_response = response.stdout.encode()
        publish_exclusive(recovery_path, raw_response)
        _, _, recovery_identity = snapshot(recovery_path)
    decoded, receipt = frozen.decode_remote_payload(
        raw_response, installed, remote_root, config, config_raw
    )
    _revalidate_context(context)
    revalidate(claim_path, claim_identity)
    revalidate(recovery_path, recovery_identity)
    provenance = {
        "schema": "qwen-granite-cache-supervision-paired-training-objective-alias-provenance/v3",
        "claim": {
            "path": str(claim_path),
            "bytes": len(expected_claim),
            "sha256": hashlib.sha256(expected_claim).hexdigest(),
        },
        "remote_checker_sha256": hashlib.sha256(
            frozen.REMOTE_CHECK.encode()
        ).hexdigest(),
        "derived_validator_sha256": validator_sha256(),
        "original_collector": context["snapshots"]["collect_training.py"][1],
        "review": context["snapshots"]["objective-alias-collector-code-review-v3.json"][
            1
        ],
        **FLAGS,
    }
    provenance_raw = (json.dumps(provenance, indent=2, sort_keys=True) + "\n").encode()
    receipt_raw = (
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    publish_collection(
        frozen,
        destination,
        decoded,
        receipt_path,
        receipt_raw,
        provenance_path,
        provenance_raw,
    )
    print(
        json.dumps(
            {"verdict": receipt["verdict"], "files": len(receipt["files"])},
            sort_keys=True,
        )
    )


def _prehash() -> None:
    import operate_training  # pyright: ignore[reportMissingImports]

    context = _load_context()
    frozen = context["frozen"]
    remote_root = Path(str(operate_training.REMOTE))
    config_raw = context["snapshots"]["protocol-gh200-v1.json"][0]
    installed = frozen.validate_upload_manifest(
        context["snapshots"]["upload-manifest-v1.json"][0],
        ROOT / "upload-v1",
        remote_root / "code-v1",
        config_raw,
    )
    repaired = repaired_remote_check(frozen.REMOTE_CHECK)
    script = prehash_remote_check(repaired)
    _revalidate_context(context)
    response = operate_training.transport()._remote_python(
        "gh200", script, [str(remote_root), json.dumps(installed)], timeout=600
    )
    value = json.loads(response.stdout)
    if value != {
        "phase": "prehash-metadata-validated",
        "source_files_statted": 960,
        "endpoint_files_hashed": 0,
    }:
        raise RuntimeError("metadata prehash result changed")
    _revalidate_context(context)
    print(json.dumps(value, sort_keys=True))


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "--prehash":
        _prehash()
    elif len(sys.argv) == 1:
        _collect()
    else:
        raise SystemExit("usage: collect_training_objective_alias_v3.py [--prehash]")


if __name__ == "__main__":
    main()
