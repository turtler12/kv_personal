"""Restore omitted reference files in qualification scratch from immutable source bytes.

Never changes a candidate archive, preflight, score, or already-present source file.
The original preliminary receipt and raw archive independently pin every restored byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def safe_path(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("unsafe reference path")
    target = root / relative
    if any(p.is_symlink() for p in [target, *target.parents] if p != root.parent):
        raise ValueError("reference symlink is forbidden")
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("reference escapes scratch")
    return target


def repair_reference(evidence, reference):
    evidence, reference = Path(evidence), Path(reference)
    baseline = evidence / "baseline"
    preflight = read(evidence / "preflight.json")
    pin = preflight["native_quality_receipt_sha256"]
    if sha(baseline / "verified.json") != pin or sha(reference / "verified.json") != pin:
        raise ValueError("original preliminary receipt differs from frozen candidate")
    preliminary = read(reference / "verified.json")
    if not preliminary["readback_verified"]:
        raise ValueError("preliminary publication not verified")
    for name, expected in preliminary["files"].items():
        if sha(safe_path(reference, name)) != expected or sha(safe_path(baseline, name)) != expected:
            raise ValueError("original preliminary member differs")
    manifest = read(baseline / "source-hashes.json")
    if manifest != read(reference / "source-hashes.json"):
        raise ValueError("original source manifest differs")
    raw = reference / "raw-evidence"
    receipt = read(raw / "verified.json")
    archive = raw / "evidence.tar.gz"
    if (
        not receipt["readback_verified"]
        or receipt["source_preliminary_receipt_sha256"] != pin
        or sha(archive) != receipt["sha256"]
    ):
        raise ValueError("original raw archive lacks matching readback proof")
    source = baseline / "source"
    missing = {}
    for name, expected in manifest.items():
        target = safe_path(source, name)
        if receipt["files"].get(name) != expected:
            raise ValueError("reference manifests disagree")
        if target.exists():
            if not target.is_file() or sha(target) != expected:
                raise ValueError("existing candidate reference was modified")
        else:
            missing[name] = expected
    # Validate the complete repair before writing any bytes.
    restored = {}
    with tarfile.open(archive) as stream:
        entries = stream.getmembers()
        if len({m.name for m in entries}) != len(entries):
            raise ValueError("duplicate original archive member")
        indexed = {m.name: m for m in entries}
        for name, expected in missing.items():
            entry = indexed[name]
            if not entry.isfile():
                raise ValueError("original reference is not a regular file")
            data = stream.extractfile(entry).read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("original reference bytes differ")
            restored[name] = data
    for name, data in restored.items():
        target = safe_path(source, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
    return dict(
        format="inkling-anchor-scratch-reference-repair-v1",
        preliminary_receipt_sha256=pin,
        raw_reference_archive_sha256=receipt["sha256"],
        restored=missing,
        all_source_hashes_verified=True,
        published_candidate_archive_changed=False,
        scores_or_gates_changed=False,
        model_requests=0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    result = repair_reference(a.evidence, a.reference)
    text = json.dumps(result, indent=2) + "\n"
    if a.report:
        a.report.write_text(text)
    print(text, end="")
