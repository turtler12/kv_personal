"""Python 3.10 compatibility wrapper for the frozen diagnostic collector."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import types
import typing

HERE = Path(__file__).resolve().parent
SELF = HERE / "collect_diagnostic_typing_v2.py"
TEST = HERE / "test_collect_diagnostic_typing_v2.py"
REVIEW = HERE / "typing-v2-independent-review-v1.json"
ORIGINAL = HERE / "collect_diagnostic.py"
ORIGINAL_SHA256 = "7c210b0ebff9ee90e830e037e96de57cc0b487edf40bb64690050cbf0ce53a67"
ORIGINAL_BYTES = 26929
FAILED = HERE / "collection-v1"
FAILURE_BINDINGS = {
    "collector-claim-v1.json": "696165fb02aafc63b1d49ef5b878c6dee67a708e19e87dbc3a4d5aabb28a08bf",
    "raw.stderr": "ae01f342f2582d832874ffc30d8319ea0cc2c7cba1a2765bc366938a509e10b2",
    "raw.stdout": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "remote-result-v1.json": "9e7a45f3cfb04a99376d3d5c2f776fdc92f41e1426f8d625b3a77743bfdce022",
}
OUTPUT_NAME = "collection-typing-v2"
RUNTIME_PYTHON = "/home/ubuntu/model-mesh-20260926/runtime/bin/python"
REAL_RUN = subprocess.run
SHIM = (
    "    import typing\n"
    "    if not hasattr(typing, 'Never'):\n"
    "        typing.Never = typing.NoReturn\n"
)
REVIEW_SCHEMA = "qwen-granite-layer-diagnostic-typing-v2-independent-review/v1"
REVIEW_VERDICT = "APPROVE_PYTHON310_TYPING_AND_RUNTIME_COMPATIBILITY"


def _snapshot(
    path: Path, maximum: int = 512 * 1024**2
) -> tuple[bytes, tuple[int, int, int, int]]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
            raise RuntimeError("regular bounded lineage file required")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        current = path.lstat()
        identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if (
            len(raw) != after.st_size
            or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != identity
            or (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
            != identity
        ):
            raise RuntimeError("lineage file changed during snapshot")
        return raw, identity
    finally:
        os.close(descriptor)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _revalidate(path: Path, expected: tuple[int, int, int, int]) -> None:
    current = path.lstat()
    if (
        current.st_dev,
        current.st_ino,
        current.st_size,
        current.st_mtime_ns,
    ) != expected:
        raise RuntimeError("verified compatibility lineage changed")


def _binding(path: Path, raw: bytes) -> dict[str, object]:
    return {"path": str(path), "bytes": len(raw), "sha256": _sha(raw)}


def _load_original() -> tuple[
    types.ModuleType,
    dict[Path, tuple[int, int, int, int]],
    dict[str, dict[str, object]],
]:
    original_raw, original_identity = _snapshot(ORIGINAL)
    if len(original_raw) != ORIGINAL_BYTES or _sha(original_raw) != ORIGINAL_SHA256:
        raise RuntimeError("frozen original collector changed")
    identities = {ORIGINAL: original_identity}
    provenance: dict[str, dict[str, object]] = {
        "original_collector": _binding(ORIGINAL, original_raw)
    }
    for name, expected_sha in FAILURE_BINDINGS.items():
        path = FAILED / name
        raw, item = _snapshot(path)
        if _sha(raw) != expected_sha:
            raise RuntimeError("original failed collection evidence changed: " + name)
        identities[path] = item
        provenance["original_failure_" + name.replace(".", "_")] = _binding(path, raw)
    self_raw, self_identity = _snapshot(SELF)
    test_raw, test_identity = _snapshot(TEST)
    review_raw, review_identity = _snapshot(REVIEW)
    review = json.loads(review_raw)
    if (
        review.get("schema") != REVIEW_SCHEMA
        or review.get("verdict") != REVIEW_VERDICT
        or review.get("approved") is not True
        or review.get("files", {}).get(SELF.name) != _binding(SELF, self_raw)
        or review.get("files", {}).get(TEST.name) != _binding(TEST, test_raw)
    ):
        raise RuntimeError("typing-v2 independent review changed")
    identities.update(
        {SELF: self_identity, TEST: test_identity, REVIEW: review_identity}
    )
    provenance.update(
        {
            "wrapper": _binding(SELF, self_raw),
            "wrapper_test": _binding(TEST, test_raw),
            "wrapper_review": _binding(REVIEW, review_raw),
        }
    )
    spec = importlib.util.spec_from_loader(
        "frozen_layer_collector_typing_v2", loader=None
    )
    if spec is None:
        raise RuntimeError("cannot construct frozen collector module")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(ORIGINAL)
    exec(compile(original_raw, str(ORIGINAL), "exec"), module.__dict__)
    return module, identities, provenance


def _typing_remote_source(
    original_source: str, provenance: dict[str, dict[str, object]]
) -> str:
    marker = 'if __name__ == "__main__":\n    main()\n'
    if original_source.count(marker) != 1:
        raise RuntimeError("frozen collector entrypoint changed")
    addition = (
        SHIM
        + "    _typing_v2_original_remote_collect = remote_collect\n"
        + "    def remote_collect(*args):\n"
        + "        result = _typing_v2_original_remote_collect(*args)\n"
        + "        result['closure']['typing_v2'] = "
        + repr(provenance)
        + "\n"
        + "        return result\n"
    )
    return original_source.replace(
        marker, 'if __name__ == "__main__":\n' + addition + "    remote_main()\n"
    )


def _install_local_shim() -> None:
    if not hasattr(typing, "Never"):
        setattr(typing, "Never", typing.NoReturn)


def _runtime_run(arguments, *args, **kwargs):
    if (
        not isinstance(arguments, list)
        or len(arguments) != 7
        or arguments[:6]
        != [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            "ubuntu@192.222.58.253",
        ]
    ):
        raise RuntimeError("frozen SSH collector command changed")
    remote_arguments = shlex.split(arguments[-1])
    if len(remote_arguments) != 6 or remote_arguments[0:2] != ["python3", "-c"]:
        raise RuntimeError("frozen remote Python command changed")
    remote_arguments[0] = RUNTIME_PYTHON
    return REAL_RUN([*arguments[:-1], shlex.join(remote_arguments)], *args, **kwargs)


def run(protocol: Path, output: Path, *, recover_from_raw: bool) -> None:
    if output.name != OUTPUT_NAME:
        raise ValueError("typing-v2 output namespace changed")
    original, identities, provenance = _load_original()
    original.__dict__["_remote_source"] = lambda source: _typing_remote_source(
        source, provenance
    )
    original_claim = original._claim_raw
    original_validate_claim = original._validate_claim
    original_decode = original._decode_response
    original_publish = original.publish_tree

    def claim_raw(*args, **kwargs):
        claim = json.loads(original_claim(*args, **kwargs))
        claim["typing_v2"] = provenance
        return (json.dumps(claim, sort_keys=True, indent=2) + "\n").encode()

    def validate_claim(raw, *args, **kwargs):
        claim = json.loads(raw)
        if claim.pop("typing_v2", None) != provenance:
            raise RuntimeError("typing-v2 claim provenance changed")
        original_validate_claim(
            (json.dumps(claim, sort_keys=True) + "\n").encode(), *args, **kwargs
        )

    def decode_response(raw, *args, **kwargs):
        response = json.loads(raw)
        if response.get("closure", {}).get("typing_v2") != provenance:
            raise RuntimeError("typing-v2 physical provenance changed")
        return original_decode(raw, *args, **kwargs)

    def publish_tree(output, payloads):
        for path, expected in identities.items():
            _revalidate(path, expected)
        return original_publish(output, payloads)

    original.__dict__["_claim_raw"] = claim_raw
    original.__dict__["_validate_claim"] = validate_claim
    original.__dict__["_decode_response"] = decode_response
    original.__dict__["publish_tree"] = publish_tree
    _install_local_shim()
    previous_run = original.subprocess.run
    original.subprocess.run = _runtime_run
    previous = sys.argv
    sys.argv = [
        str(Path(__file__)),
        "--protocol",
        str(protocol),
        "--output",
        str(output),
        *(["--recover-from-raw"] if recover_from_raw else []),
    ]
    try:
        original.main()
    finally:
        sys.argv = previous
        original.subprocess.run = previous_run
    for path, expected in identities.items():
        _revalidate(path, expected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / OUTPUT_NAME)
    parser.add_argument("--recover-from-raw", action="store_true")
    args = parser.parse_args()
    run(args.protocol, args.output, recover_from_raw=args.recover_from_raw)


if __name__ == "__main__":
    main()
