"""CPU-only, hash-verified completed Mini capture transfer over a scoped SSH link.

Serve only the frozen24 training documents after their atomic metadata marker.
Tar bundles are uncompressed, deterministic, private to this project, and kept
for audit. Pull through loopback forwarding into a private temporary directory;
verify all settings and tensor references before atomically publishing a whole
document. Source captures are never removed. No GPU/model/API-key operations.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from scripts.inkling_day1_supervisor import digest, file_hash, require, verify_capture, write


def documents(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["split"] == "train"]
    require(len(rows) == 24 and len({r["id"] for r in rows}) == 24, "transfer requires the frozen24 training documents")
    return {digest(r["id"]): r for r in rows}


def safe_files(metadata):
    refs = [metadata["shared"], *metadata["states"].values()]
    names = [r["path"] for r in refs]
    require(len(names) == len(set(names)) == 289
            and all(isinstance(n, str) and Path(n).name == n and n not in {"", ".", "..", "metadata.json"} for n in names),
            "capture references must be289 distinct plain filenames")
    return refs


class Publisher:
    def __init__(self, source, bundles, rows):
        self.source, self.bundles, self.rows = Path(source), Path(bundles), rows
        self.bundles.mkdir(parents=True, exist_ok=True)

    def manifest(self, key):
        require(key in self.rows, "document outside frozen training set")
        source = self.source / "mini" / key
        marker = source / "metadata.json"
        if not marker.is_file():
            return None
        saved = self.bundles / (key + ".json")
        archive = self.bundles / (key + ".tar")
        if saved.is_file():
            value = json.loads(saved.read_text())
            require(value["metadata_sha256"] == file_hash(marker) and archive.stat().st_size == value["tar_bytes"],
                    "completed source or bundle changed")
            return value
        metadata = json.loads(marker.read_text())
        refs = safe_files(metadata)
        files = ["metadata.json", *(r["path"] for r in refs)]
        for name in files:
            require((source / name).is_file() and not (source / name).is_symlink(), "source file missing or symlinked")
        require(verify_capture(self.source, "mini", self.rows[key]), "source capture incomplete")
        partial = self.bundles / (key + ".tar.partial")
        began = time.perf_counter()
        with tarfile.open(partial, "w", format=tarfile.USTAR_FORMAT) as tar:
            for name in files:
                path = source / name
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.mtime = path.stat().st_size, 0o600, 0
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
        sha = file_hash(partial)
        partial.replace(archive)
        result = {"format": "inkling-complete-capture-tar-v1", "document_key": key, "document_id": self.rows[key]["id"],
                  "role": "mini", "settings": metadata["settings"], "metadata_sha256": file_hash(marker),
                  "tar_bytes": archive.stat().st_size, "tar_sha256": sha, "file_count": len(files), "compression": "none",
                  "bundle_creation_and_hash_wall_seconds": time.perf_counter() - began}
        write(saved, result)
        return result


def handler(publisher, documents_sha256):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def json(self, status, value):
            raw = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/ready":
                self.json(200, {"format": "inkling-capture-transfer-v1", "documents_sha256": documents_sha256,
                                "document_keys": sorted(publisher.rows), "compression": "none", "gpu_operations": 0})
                return
            parts = self.path.split("/")
            try:
                require(len(parts) == 3 and parts[1] in {"manifest", "bundle"}, "invalid transfer route")
                key = parts[2]
                manifest = publisher.manifest(key)
                if manifest is None:
                    self.json(404, {"status": "not_yet_complete", "document_key": key})
                    return
                if parts[1] == "manifest":
                    self.json(200, manifest)
                    return
                path = publisher.bundles / (key + ".tar")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-tar")
                self.send_header("Content-Length", str(manifest["tar_bytes"]))
                self.send_header("X-SHA256", manifest["tar_sha256"])
                self.end_headers()
                with path.open("rb") as stream:
                    shutil.copyfileobj(stream, self.wfile, 8 * 1024 * 1024)
                self.wfile.flush()
            except (ValueError, OSError, KeyError) as exc:
                self.json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def fetch_json(url):
    with urllib.request.urlopen(url, timeout=1800) as response:
        return json.load(response)


def pull_one(url, target, receipts, row, manifest):
    key, target, receipts = digest(row["id"]), Path(target), Path(receipts)
    require(manifest["format"] == "inkling-complete-capture-tar-v1" and manifest["document_key"] == key
            and manifest["document_id"] == row["id"] and manifest["role"] == "mini" and manifest["compression"] == "none"
            and manifest["file_count"] == 290 and 0 < manifest["tar_bytes"] <= 128 * 1024 ** 3,
            "capture transport manifest differs")
    final = target / "mini" / key
    if final.exists():
        require(verify_capture(target, "mini", row), "existing target is incomplete or invalid; refusing overwrite")
        require(file_hash(final / "metadata.json") == manifest["metadata_sha256"], "existing target differs from donor capture")
        return {"document_key": key, "reused_verified_destination": True}
    receipts.mkdir(parents=True, exist_ok=True)
    incoming = target / ".incoming" / (key + "-" + uuid.uuid4().hex)
    incoming.mkdir(parents=True)
    tar_path = incoming / "capture.tar.partial"
    began = time.perf_counter()
    count, h = 0, hashlib.sha256()
    with urllib.request.urlopen(url + "/bundle/" + key, timeout=1800) as response:
        require(int(response.headers["Content-Length"]) == manifest["tar_bytes"]
                and response.headers["X-SHA256"] == manifest["tar_sha256"], "capture HTTP headers differ")
        with tar_path.open("xb") as stream:
            while chunk := response.read(8 * 1024 * 1024):
                count += len(chunk)
                require(count <= manifest["tar_bytes"], "capture stream exceeds declared size")
                stream.write(chunk)
                h.update(chunk)
    require(count == manifest["tar_bytes"] and h.hexdigest() == manifest["tar_sha256"], "capture transfer hash/size mismatch")
    tar_path = tar_path.rename(incoming / "capture.tar")
    elapsed_transfer = time.perf_counter() - began
    temporary_root = incoming / "verified"
    unpacked = temporary_root / "mini" / key
    unpacked.mkdir(parents=True)
    with tarfile.open(tar_path, "r:") as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        require(len(members) == len(set(names)) == 290 and "metadata.json" in names
                and all(m.isfile() and Path(m.name).name == m.name and m.name not in {"", ".", ".."} for m in members),
                "unsafe or incomplete capture tar")
        for member in members:
            with tar.extractfile(member) as source, (unpacked / member.name).open("xb") as output:
                shutil.copyfileobj(source, output, 8 * 1024 * 1024)
    metadata = json.loads((unpacked / "metadata.json").read_text())
    refs = safe_files(metadata)
    require(set(names) == {"metadata.json", *(r["path"] for r in refs)}
            and metadata["settings"] == manifest["settings"]
            and file_hash(unpacked / "metadata.json") == manifest["metadata_sha256"], "tar metadata differs from completed donor")
    require(verify_capture(temporary_root, "mini", row), "transferred capture failed repository verifier")
    final.parent.mkdir(parents=True, exist_ok=True)
    require(not final.exists(), "another process published this capture; refusing overwrite")
    unpacked.rename(final)
    receipt = {**manifest, "reused_verified_destination": False, "received_bytes": count,
               "transfer_hash_and_write_wall_seconds": elapsed_transfer, "total_verify_publish_wall_seconds": time.perf_counter() - began,
               "destination": str(final), "retained_tar": str(tar_path), "source_preserved": True,
               "link": "direct encrypted primary-to-secondary SSH forwarding; no compression or workstation relay",
               "encrypted_wire_bytes": None}
    write(receipts / (key + ".json"), receipt)
    return receipt


def pull(args, rows):
    parsed = urllib.parse.urlparse(args.url)
    require(parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}, "use the scoped loopback SSH link")
    args.target.mkdir(parents=True, exist_ok=True)
    args.receipts.mkdir(parents=True, exist_ok=True)
    lock = (args.receipts / "process.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ready = fetch_json(args.url + "/ready")
    require(ready["format"] == "inkling-capture-transfer-v1" and ready["documents_sha256"] == file_hash(args.documents)
            and ready["document_keys"] == sorted(rows), "donor frozen training set differs")
    completed = {}
    while len(completed) != len(rows):
        for key, row in rows.items():
            if key in completed:
                continue
            try:
                manifest = fetch_json(args.url + "/manifest/" + key)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    continue
                raise
            completed[key] = pull_one(args.url, args.target, args.receipts, row, manifest)
            print(json.dumps({"document_id": row["id"], "completed": len(completed), "received_bytes": completed[key].get("received_bytes", 0)}), flush=True)
            write(args.receipts / "status.json", {"stage": "complete" if len(completed) == 24 else "pulling",
                                                  "completed": len(completed), "document_keys": sorted(completed)})
        if len(completed) < len(rows):
            write(args.receipts / "status.json", {"stage": "waiting_for_completed_captures", "completed": len(completed),
                                                  "document_keys": sorted(completed)})
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--source", type=Path, required=True)
    serve.add_argument("--bundles", type=Path, required=True)
    serve.add_argument("--port", type=int, default=18531)
    receiver = sub.add_parser("pull")
    receiver.add_argument("--url", default="http://127.0.0.1:18531")
    receiver.add_argument("--target", type=Path, required=True)
    receiver.add_argument("--receipts", type=Path, required=True)
    for command in (serve, receiver):
        command.add_argument("--documents", type=Path, required=True)
    args = parser.parse_args()
    rows = documents(args.documents)
    if args.command == "serve":
        publisher = Publisher(args.source, args.bundles, rows)
        lock = (args.bundles / "process.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with HTTPServer(("127.0.0.1", args.port), handler(publisher, file_hash(args.documents))) as server:
            print(json.dumps({"ready": True, "port": args.port, "pid": os.getpid(), "gpu_operations": 0}), flush=True)
            server.serve_forever()
    else:
        try:
            pull(args, rows)
        except Exception as exc:
            write(args.receipts / "status.json", {"stage": "blocked", "error": f"{type(exc).__name__}: {exc}"})
            raise


if __name__ == "__main__":
    main()
