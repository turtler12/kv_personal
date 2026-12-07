"""Actual CPU HTTP/tar/provenance tests on tiny synthetic state-file fixtures."""

import json
import threading
from contextlib import contextmanager
from http.server import HTTPServer

import pytest

from scripts import inkling_capture_transfer as t
from scripts.inkling_day1_supervisor import REVISIONS, STATES


@contextmanager
def serving(publisher):
    server = HTTPServer(("127.0.0.1", 0), t.handler(publisher, "documents-hash"))
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01), daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:" + str(server.server_port)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def captured(tmp_path):
    row = {"id": "fixture", "input_ids_sha256": t.digest([1, 2, 3]), "prompt_sha256": t.digest("fixture-text")}
    key = t.digest(row["id"])
    root = tmp_path / "source"
    directory = root / "mini" / key
    directory.mkdir(parents=True)

    def ref(name, raw):
        (directory / name).write_bytes(raw)
        return {"path": name, "sha256": t.file_hash(directory / name)}

    metadata = {"settings": {"role": "mini", "document_id": row["id"], "input_ids_sha256": row["input_ids_sha256"],
                             "text_sha256": row["prompt_sha256"], "model": {"revision": REVISIONS["mini"]},
                             "stride": 16, "chunk_size": 1024}, "visits": [{}] * 48,
                "shared": ref("shared.pt", b"fixture shared"), "states": {}}
    for visit in range(48):
        for state in STATES:
            name = f"{visit}.{state}"
            metadata["states"][name] = ref(name + ".pt", name.encode())
    t.write(directory / "metadata.json", metadata)
    publisher = t.Publisher(root, tmp_path / "bundles", {key: row})
    return publisher, key, row, directory


def test_only_atomic_metadata_marker_publishes_frozen_document(tmp_path):
    publisher, key, row, directory = captured(tmp_path)
    marker = directory / "metadata.json"
    backup = marker.rename(directory / "metadata.pending")
    assert publisher.manifest(key) is None
    backup.rename(marker)
    manifest = publisher.manifest(key)
    assert manifest["document_id"] == row["id"] and manifest["file_count"] == 290
    assert publisher.manifest(key) == manifest
    with pytest.raises(ValueError, match="outside frozen"):
        publisher.manifest("unknown")


def test_real_stream_sha_verify_repository_validation_then_atomic_publish(tmp_path, monkeypatch):
    publisher, key, row, source = captured(tmp_path)
    target, receipts = tmp_path / "target", tmp_path / "receipts"
    original = t.verify_capture
    verified_before_publish = []

    def verify(root, role, item):
        if ".incoming" in str(root):
            assert not (target / "mini" / key).exists()
            verified_before_publish.append(True)
        return original(root, role, item)

    monkeypatch.setattr(t, "verify_capture", verify)
    with serving(publisher) as url:
        manifest = t.fetch_json(url + "/manifest/" + key)
        result = t.pull_one(url, target, receipts, row, manifest)
        reused = t.pull_one(url, target, receipts, row, manifest)
    assert verified_before_publish == [True]
    assert result["received_bytes"] == manifest["tar_bytes"] and result["source_preserved"]
    assert reused["reused_verified_destination"] and original(target, "mini", row)
    assert (source / "metadata.json").exists()
    assert json.loads((receipts / (key + ".json")).read_text()) == result


def test_corrupted_transport_never_publishes_destination(tmp_path):
    publisher, key, row, source = captured(tmp_path)
    manifest = publisher.manifest(key)
    archive = publisher.bundles / (key + ".tar")
    with archive.open("r+b") as stream:
        stream.write(b"corrupted")
    with serving(publisher) as url:
        with pytest.raises(ValueError, match="hash/size mismatch"):
            t.pull_one(url, tmp_path / "target", tmp_path / "receipts", row, manifest)
    assert not (tmp_path / "target/mini" / key).exists()
    assert (source / "metadata.json").exists()


def test_provenance_mismatch_and_unsafe_reference_rejected(tmp_path):
    publisher, key, row, directory = captured(tmp_path)
    path = directory / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["settings"]["input_ids_sha256"] = "wrong"
    t.write(path, metadata)
    with pytest.raises(ValueError, match="provenance mismatch"):
        publisher.manifest(key)
    metadata["settings"]["input_ids_sha256"] = row["input_ids_sha256"]
    metadata["shared"]["path"] = "../outside"
    t.write(path, metadata)
    with pytest.raises(ValueError, match="plain filenames"):
        publisher.manifest(key)


def test_refuse_overwriting_existing_partial_capture(tmp_path):
    publisher, key, row, _ = captured(tmp_path)
    manifest = publisher.manifest(key)
    target = tmp_path / "target"
    (target / "mini" / key).mkdir(parents=True)
    with pytest.raises(ValueError, match="refusing overwrite"):
        t.pull_one("unused", target, tmp_path / "receipts", row, manifest)
