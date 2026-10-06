"""Publish the reviewed metadata-only P training bundle once; never start a job."""

from pathlib import Path
import gzip
import hashlib
import importlib.util
import io
import json
import os
import stat
import tarfile

ROOT = Path(
    "/Users/medha/Desktop/yc/kv_cache/results/four-model-communication-20260926/qwen-granite-direct-map-quality-v1/training-v1"
)
NAMES = (
    "training_phase.py",
    "bounded_launcher.py",
    "collect_training.py",
    "dispatch_training.py",
)
FLAGS = dict.fromkeys(
    (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ),
    False,
)


def identity(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def binding(raw, path):
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main():
    observations = {}

    def read(path):
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            before = os.fstat(fd)
            assert stat.S_ISREG(before.st_mode)
            with os.fdopen(fd, "rb", closefd=False) as f:
                raw = f.read()
            after = os.fstat(fd)
        finally:
            os.close(fd)
        assert identity(before) == identity(after) == identity(path.lstat())
        assert len(raw) == after.st_size
        observations[path] = identity(after)
        return raw

    def revalidate():
        for path, expected in observations.items():
            assert identity(path.lstat()) == expected, path

    def write(path, raw):
        with path.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())

    for name in (
        "upload-v1",
        "protocol-gh200-v1.json",
        "upload-manifest-v1.json",
        "code-config-data-v1.tar.gz",
        "bundle-receipt-v1.json",
    ):
        assert not (ROOT / name).exists(), name
    builder_path = ROOT / "build_training_bundle.py"
    builder_raw = read(builder_path)
    review = json.loads(read(ROOT / "builder-code-review-v1.json"))
    assert set(review) == {
        "schema",
        "verdict",
        "approved",
        "reviewed_by",
        "files",
        *FLAGS,
    }
    assert (
        review["schema"]
        == "qwen-granite-direct-map-quality-training-component-code-review/v1"
    )
    assert review["verdict"] == "APPROVE_IN_MEMORY_ONE_ARM_TRAINING_BUILDER"
    assert review["reviewed_by"] == "/root/local_probe_review"
    assert all(review.get(key) is value for key, value in FLAGS.items())
    assert set(review["files"]) == {
        "build_training_bundle.py",
        "test_build_training_bundle.py",
    }
    assert review["approved"] is True and review["files"][
        "build_training_bundle.py"
    ] == binding(builder_raw, builder_path)
    assert review["files"]["test_build_training_bundle.py"] == binding(
        read(ROOT / "test_build_training_bundle.py"),
        ROOT / "test_build_training_bundle.py",
    )
    spec = importlib.util.spec_from_loader(
        "p_training_bundle_frozen", loader=None, origin=str(builder_path)
    )
    if spec is None:
        raise RuntimeError("unable to construct verified builder module")
    builder = importlib.util.module_from_spec(spec)
    builder.__file__ = str(builder_path)
    exec(compile(builder_raw, str(builder_path), "exec"), builder.__dict__)
    for path in builder.file_sources().values():
        assert path.suffix in {".py", ".json", ".jsonl", ".md"}
        read(path)
    main_review = json.loads(read(ROOT / "training-code-review-v2.json"))
    gate = json.loads(read(ROOT / "capture-gate-v1.json"))
    assert set(gate) == {
        "schema",
        "verdict",
        "approved",
        "acceptance",
        "result",
        "physical_closure",
        "actual_capture",
        *FLAGS,
    }
    assert gate["schema"] == "qwen-granite-direct-map-quality-capture-gate/v1"
    assert gate["verdict"] == "ACCEPT_ACTUAL_CAPTURE_FOR_TRAINING_PREREQUISITE"
    assert gate["approved"] is True and gate["actual_capture"] is True
    assert all(gate.get(key) is value for key, value in FLAGS.items())
    for record in (gate["acceptance"], gate["result"], gate["physical_closure"]):
        assert binding(read(Path(record["path"])), Path(record["path"])) == record
    accepted = json.loads(read(Path(gate["acceptance"]["path"])))
    assert (
        accepted["schema"]
        == "qwen-granite-direct-map-quality-source-capture-independent-acceptance/v1"
    )
    assert accepted["reviewed_by"] == "/root/local_probe_review"
    assert all(accepted.get(key) is value for key, value in FLAGS.items())
    assert (
        accepted["approved"] is True
        and accepted["verdict"] == "ACCEPT_VALID_DIRECT_MAP_QUALITY_SOURCE_CAPTURE"
    )
    assert (
        accepted["result"] == gate["result"]
        and accepted["physical_closure"] == gate["physical_closure"]
    )
    codes = {
        name: read(
            ROOT / ("training_phase_v2.py" if name == "training_phase.py" else name)
        )
        for name in NAMES
    }
    built = builder.build_payload(
        capture_gate=gate,
        code_files=codes,
        code_roles={"driver": "training_phase.py", "launcher": "bounded_launcher.py"},
        code_review=main_review,
    )
    files, manifest = built["files"], built["manifest"]
    assert len(files) == 32 and set(files) == set(manifest["files"])
    assert manifest["contains_tensors"] is False
    for name, raw in files.items():
        assert Path(name).name == name and Path(name).suffix in {".py", ".json", ".md"}
        assert binding(raw, builder.REMOTE_CODE / name) == manifest["files"][name]
    revalidate()
    archive_buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=archive_buffer, mode="wb", filename="", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name, raw in sorted(files.items()):
                item = tarfile.TarInfo(name)
                item.size, item.mtime, item.mode = len(raw), 0, 0o644
                item.uid = item.gid = 0
                item.uname = item.gname = ""
                tar.addfile(item, io.BytesIO(raw))
    archive = archive_buffer.getvalue()
    manifest_raw = builder.encoded(manifest)
    config_raw = files["protocol-gh200-v1.json"]
    revalidate()
    stage = ROOT / "upload-v1"
    stage.mkdir(exist_ok=False)
    for name, raw in sorted(files.items()):
        write(stage / name, raw)
    for name, raw in [
        ("protocol-gh200-v1.json", config_raw),
        ("upload-manifest-v1.json", manifest_raw),
        ("code-config-data-v1.tar.gz", archive),
    ]:
        write(ROOT / name, raw)
    revalidate()
    receipt = {
        "config": binding(config_raw, ROOT / "protocol-gh200-v1.json"),
        "manifest": binding(manifest_raw, ROOT / "upload-manifest-v1.json"),
        "archive": binding(archive, ROOT / "code-config-data-v1.tar.gz"),
        "files": 32,
        "new_tensor_files": 0,
        "new_tensor_bytes": 0,
        **FLAGS,
    }
    write(ROOT / "bundle-receipt-v1.json", builder.encoded(receipt))
    for directory in (stage, ROOT):
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
