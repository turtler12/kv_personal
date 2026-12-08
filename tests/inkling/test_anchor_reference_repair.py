import hashlib
import io
import json
import tarfile

import pytest

from scripts.inkling_anchor_reference_repair import repair_reference, sha


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path, name="standalone/131072/mini/measurement-inspect.json"):
    reference, evidence = tmp_path / "reference", tmp_path / "scratch"
    data = b'{"pinned":"native-reference"}'
    h = hashlib.sha256(data).hexdigest()
    for root in (reference, evidence / "baseline"):
        save(root / "source-hashes.json", {name: h})
    preliminary = dict(readback_verified=True, files={"source-hashes.json": sha(reference / "source-hashes.json")})
    for root in (reference, evidence / "baseline"):
        save(root / "verified.json", preliminary)
    pin = sha(reference / "verified.json")
    save(evidence / "preflight.json", dict(native_quality_receipt_sha256=pin))
    raw = reference / "raw-evidence"
    raw.mkdir()
    with tarfile.open(raw / "evidence.tar.gz", "w:gz") as stream:
        entry = tarfile.TarInfo(name)
        entry.size = len(data)
        stream.addfile(entry, io.BytesIO(data))
    save(
        raw / "verified.json",
        dict(
            readback_verified=True,
            source_preliminary_receipt_sha256=pin,
            sha256=sha(raw / "evidence.tar.gz"),
            files={name: h},
        ),
    )
    return reference, evidence, name, data


def test_restore_only_missing_pinned_files_and_idempotent(tmp_path):
    reference, evidence, name, data = fixture(tmp_path)
    before = {str(p): sha(p) for p in tmp_path.rglob("*") if p.is_file()}
    result = repair_reference(evidence, reference)
    assert (evidence / "baseline/source" / name).read_bytes() == data
    assert result["restored"] == {name: hashlib.sha256(data).hexdigest()}
    assert result["model_requests"] == 0 and not result["published_candidate_archive_changed"]
    assert all(sha(p) == pin for p, pin in before.items())
    assert repair_reference(evidence, reference)["restored"] == {}


def test_existing_mutation_never_overwritten(tmp_path):
    reference, evidence, name, _ = fixture(tmp_path)
    target = evidence / "baseline/source" / name
    target.parent.mkdir(parents=True)
    target.write_bytes(b"bad")
    with pytest.raises(ValueError, match="modified"):
        repair_reference(evidence, reference)
    assert target.read_bytes() == b"bad"


def test_reference_archive_mutation_rejected(tmp_path):
    reference, evidence, _, _ = fixture(tmp_path)
    (reference / "raw-evidence/evidence.tar.gz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="readback"):
        repair_reference(evidence, reference)


@pytest.mark.parametrize("name", ["../escape", "/outside"])
def test_reference_traversal_rejected(tmp_path, name):
    reference, evidence, _, _ = fixture(tmp_path, name)
    with pytest.raises(ValueError, match="unsafe"):
        repair_reference(evidence, reference)


def test_reference_symlink_rejected(tmp_path):
    reference, evidence, name, _ = fixture(tmp_path)
    (evidence / "baseline/source").symlink_to(reference, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        repair_reference(evidence, reference)


def test_preflight_pin_cannot_be_substituted(tmp_path):
    reference, evidence, _, _ = fixture(tmp_path)
    save(evidence / "preflight.json", dict(native_quality_receipt_sha256="other"))
    with pytest.raises(ValueError, match="frozen"):
        repair_reference(evidence, reference)
