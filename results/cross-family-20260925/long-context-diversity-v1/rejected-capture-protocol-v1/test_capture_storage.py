from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch


FAMILY = Path(__file__).resolve().parents[1]


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


STORAGE = load("diversity_capture_storage", Path(__file__).with_name("capture_storage.py"))
CODEC = load("diversity_capture_codec", FAMILY / "long-context-curriculum-v1/lossless-captures-v1/capture_codec.py")
DATA = load("diversity_capture_data", FAMILY / "long-context-curriculum-v1/training-v1/curriculum_data.py")
GEOMETRY = DATA.CaptureGeometry(source_layers=2, source_width=3, target_layers=4, target_width=5)


def identity(case_ids: list[str]) -> dict[str, Any]:
    return {
        "source": "source-model", "target": "target-model",
        "train_cases_sha256": "1" * 64, "checkpoint_sha256": "2" * 64,
        "alignment": "overlap", "source_attention": "sdpa",
        "ordered_case_ids_sha256": STORAGE.ordered_case_ids_sha256(case_ids),
    }


def capture(offset: int = 0, tokens: int = 6) -> dict[str, Any]:
    return {
        "source": (torch.arange(2 * tokens * 3, dtype=torch.bfloat16) + offset).reshape(2, tokens, 3),
        "target": (torch.arange(4 * tokens * 5, dtype=torch.bfloat16) + offset).reshape(4, tokens, 5),
        "source_tokens": tokens + 3, "target_tokens": tokens,
    }


def prepared(tmp_path: Path, case_ids: list[str] | None = None) -> tuple[Any, Path, dict[str, Any]]:
    case_ids = case_ids or ["case-a", "case-b"]
    root, scratch = tmp_path / "captures", tmp_path / "scratch"
    root.mkdir()
    scratch.mkdir()
    writer = STORAGE.CompressedCaptureWriter(
        root, expected_case_ids=case_ids, identity=identity(case_ids), geometry=GEOMETRY,
        codec=CODEC, capture_data=DATA, torch_module=torch,
    )
    for index, case_id in enumerate(case_ids):
        writer.append(capture(index), case_id=case_id)
    manifest = writer.build_manifest()
    path = root / "capture-manifest.json"
    path.write_text(json.dumps(manifest))
    return STORAGE.CompressedCaptureStore(
        path, expected_case_ids=case_ids, expected_identity=identity(case_ids),
        geometry=GEOMETRY, scratch_dir=scratch, codec=CODEC,
        capture_data=DATA, torch_module=torch,
    ), scratch, manifest


def test_writer_manifest_and_verified_context_roundtrip(tmp_path: Path) -> None:
    store, scratch, manifest = prepared(tmp_path)
    assert manifest["schema"] == STORAGE.SCHEMA
    assert [entry["case_id"] for entry in manifest["captures"]] == ["case-a", "case-b"]
    assert set(manifest["captures"][0]) == STORAGE.ENTRY_KEYS
    assert set(manifest["captures"][0]["codec"]) == {
        "schema", "codec", "chunk_bytes", "raw", "compressed",
    }
    with store.open_verified(1) as restored:
        assert torch.equal(restored["target"], capture(1)["target"])
        assert list(scratch.glob(".capture-decoded-*.spool"))
    assert not list(scratch.iterdir())


def test_failing_consumer_still_cleans_decoded_spool(tmp_path: Path) -> None:
    store, scratch, _ = prepared(tmp_path, ["case-a"])
    with pytest.raises(RuntimeError, match="consumer"):
        with store.open_verified(0):
            assert list(scratch.iterdir())
            raise RuntimeError("consumer failed")
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("failure", ["order", "identity", "geometry", "raw_hash", "compressed_hash"])
def test_manifest_and_integrity_fail_closed(tmp_path: Path, failure: str) -> None:
    store, scratch, manifest = prepared(tmp_path)
    path = store.manifest_path
    if failure == "order":
        manifest["captures"][0]["case_id"] = "case-b"
    elif failure == "identity":
        manifest["identity"]["alignment"] = "right-edge"
    elif failure == "geometry":
        manifest["captures"][0]["source"]["shape"][0] = 9
    elif failure == "raw_hash":
        manifest["captures"][0]["codec"]["raw"]["sha256"] = "0" * 64
    else:
        manifest["captures"][0]["codec"]["compressed"]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    if failure in {"order", "identity"}:
        with pytest.raises(ValueError):
            STORAGE.CompressedCaptureStore(
                path, expected_case_ids=["case-a", "case-b"],
                expected_identity=identity(["case-a", "case-b"]), geometry=GEOMETRY,
                scratch_dir=scratch, codec=CODEC, capture_data=DATA, torch_module=torch,
            )
    else:
        changed = STORAGE.CompressedCaptureStore(
            path, expected_case_ids=["case-a", "case-b"],
            expected_identity=identity(["case-a", "case-b"]), geometry=GEOMETRY,
            scratch_dir=scratch, codec=CODEC, capture_data=DATA, torch_module=torch,
        )
        with pytest.raises(ValueError):
            with changed.open_verified(0):
                pytest.fail("invalid capture reached consumer")
        assert not list(scratch.iterdir())


def test_writer_rejects_order_and_destination_overwrite(tmp_path: Path) -> None:
    root = tmp_path / "captures"
    root.mkdir()
    writer = STORAGE.CompressedCaptureWriter(
        root, expected_case_ids=["case-a"], identity=identity(["case-a"]), geometry=GEOMETRY,
        codec=CODEC, capture_data=DATA, torch_module=torch,
    )
    with pytest.raises(ValueError, match="order"):
        writer.append(capture(), case_id="case-b")
    destination = root / "shards/00000.pt.zlib"
    destination.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        writer.append(capture(), case_id="case-a")
    assert destination.read_bytes() == b"preserve"
    assert not list(root.glob(".raw-*.pt"))


def test_writer_preserves_explicit_committed_cleanup_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "captures"
    root.mkdir()
    writer = STORAGE.CompressedCaptureWriter(
        root, expected_case_ids=["case-a"], identity=identity(["case-a"]), geometry=GEOMETRY,
        codec=CODEC, capture_data=DATA, torch_module=torch,
    )
    original_encode = CODEC.encode_file
    owned_temp: Path | None = None

    def committed(source: Path, destination: Path) -> dict[str, Any]:
        nonlocal owned_temp
        metadata = original_encode(source, destination)
        owned_temp = destination.parent / ".owned-committed.partial"
        owned_temp.write_bytes(destination.read_bytes())
        raise CODEC.CommittedCaptureCleanupError(destination, owned_temp, metadata)

    monkeypatch.setattr(CODEC, "encode_file", committed)
    with pytest.raises(STORAGE.CommittedCaptureWriteError) as raised:
        writer.append(capture(), case_id="case-a")
    error = raised.value
    assert error.committed is True and error.entry["case_id"] == "case-a"
    assert error.destination.is_file() and error.temporary == owned_temp
    assert error.entry["codec"] == error.codec_error.metadata
    assert not list(root.glob(".raw-*.pt"))
    assert writer.entries == []
    assert owned_temp is not None
    owned_temp.unlink()


@pytest.mark.parametrize("malformed", [False, True])
def test_writer_reports_post_encode_integrity_failures_as_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, malformed: bool,
) -> None:
    root = tmp_path / "captures"
    root.mkdir()
    writer = STORAGE.CompressedCaptureWriter(
        root, expected_case_ids=["case-a"], identity=identity(["case-a"]), geometry=GEOMETRY,
        codec=CODEC, capture_data=DATA, torch_module=torch,
    )
    original_encode = CODEC.encode_file

    def changed(source: Path, destination: Path) -> Any:
        metadata = original_encode(source, destination)
        if malformed:
            return {"codec": metadata["codec"]}
        metadata["raw"]["sha256"] = "0" * 64
        return metadata

    monkeypatch.setattr(CODEC, "encode_file", changed)
    with pytest.raises(STORAGE.CommittedCaptureIntegrityError) as raised:
        writer.append(capture(), case_id="case-a")
    error = raised.value
    destination = root / "shards/00000.pt.zlib"
    assert error.committed is True and error.destination == destination
    assert destination.is_file() and error.codec_metadata is not None
    assert error.verified_raw_metadata["bytes"] > 0
    assert ("malformed" in error.reason) is malformed
    assert writer.entries == []
    assert not list(root.glob(".raw-*.pt"))


def test_incomplete_manifest_and_duplicate_paths_rejected(tmp_path: Path) -> None:
    root = tmp_path / "captures"
    root.mkdir()
    writer = STORAGE.CompressedCaptureWriter(
        root, expected_case_ids=["a", "b"], identity=identity(["a", "b"]), geometry=GEOMETRY,
        codec=CODEC, capture_data=DATA, torch_module=torch,
    )
    writer.append(capture(), case_id="a")
    with pytest.raises(ValueError, match="incomplete"):
        writer.build_manifest()
    writer.append(capture(1), case_id="b")
    manifest = writer.build_manifest()
    manifest["captures"][1]["path"] = manifest["captures"][0]["path"]
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(ValueError, match="repeats"):
        STORAGE.CompressedCaptureStore(
            path, expected_case_ids=["a", "b"], expected_identity=identity(["a", "b"]),
            geometry=GEOMETRY, scratch_dir=scratch, codec=CODEC,
            capture_data=DATA, torch_module=torch,
        )
