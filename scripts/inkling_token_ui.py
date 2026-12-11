"""Serve the Inkling token inspector on localhost.

    python -m scripts.inkling_token_ui --port 8784

The input directory defaults to the sibling inkling-baseline-input checkout.
Use --live-config with an existing remote probe configuration to enable fresh
captures. Search always uses the saved, document-aligned day-one ridge results.
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import hashlib
import json
import re
import subprocess
import sys
import threading
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs/inkling/figures"
MAX_TOKENS = 128
MAX_RESULTS = 100
CHECKPOINT = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"

REPORT_FILES = {
    "cache-distributions.html": "text/html; charset=utf-8",
    "cache-population.svg": "image/svg+xml",
    "cache-coordinate-shapes.svg": "image/svg+xml",
    "cache-transfer-heads.svg": "image/svg+xml",
    "cache-space-data.js": "text/javascript; charset=utf-8",
    "cache-distribution-space.js": "text/javascript; charset=utf-8",
    "cache-token-measurements.csv.gz": "application/gzip",
    "cache-coordinate-population.json": "application/json; charset=utf-8",
    "cache-coordinate-counts.npz": "application/octet-stream",
}


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Captures:
    def __init__(self, archive, inputs):
        with gzip.open(archive, "rt") as stream:
            data = json.load(stream)
        if data["format"] != "inkling-token-inspector-v1" or data["checkpoint_sha256"] != CHECKPOINT:
            raise ValueError("Unexpected capture archive or ridge identity")
        pins = json.loads((inputs / "tokenizers/manifest.json").read_text())["models"]
        tokenizer = inputs / "tokenizers/mini/tokenizer.json"
        tokenizer_hash = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
        if any(pins[r]["files"]["tokenizer.json"]["sha256"] != tokenizer_hash for r in ("mini", "small")):
            raise ValueError("Tokenizer differs from the shared Mini/Small pin")
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.layers = data["layers"]
        self.visits = sorted(map(int, self.layers))
        self.fields = data["metric_fields"]
        self.docs = {}
        documents = {d["id"]: (i, d) for i, d in enumerate(data["documents"])}
        with (inputs / "day1-train/documents.jsonl").open() as stream:
            for line in stream:
                source = json.loads(line)
                name = source["id"]
                if name not in documents:
                    continue
                i, doc = documents[name]
                text = source["prompt"]
                encoded = self.tokenizer.encode(text, add_special_tokens=False)
                if (text_hash(text) != doc["text_sha256"] or encoded.ids != doc["input_ids"]
                        or encoded.ids != source["input_ids"]):
                    raise ValueError(f"Saved token sequence differs from document {name}")
                offsets = encoded.offsets
                self.docs[name] = dict(index=i, text=text, ids=encoded.ids, pieces=encoded.tokens,
                                       offsets=offsets, ends=[end for _, end in offsets],
                                       sampled={p: j for j, p in enumerate(doc["positions"])})
        if self.docs.keys() != documents.keys():
            raise ValueError("Some captured documents are missing")

        self.coordinate_rows = {}
        self.coordinate_vectors = {}
        samples = archive.with_name("token-coordinate-sample.npz")
        if samples.exists():
            with np.load(samples, allow_pickle=False) as vectors:
                for row, (name, pos, tok) in enumerate(zip(vectors["doc"], vectors["pos"], vectors["tok"], strict=True)):
                    doc = self.docs[str(name)]
                    if pos not in doc["sampled"] or doc["ids"][pos] != tok:
                        raise ValueError("Coordinate sample differs from the archived token sequence")
                    self.coordinate_rows[str(name), int(pos)] = row
                count = len(self.coordinate_rows)
                for visit in self.visits:
                    pair, donor = vectors[f"v{visit}"], vectors[f"mini{visit}"]
                    if pair.shape != (count, 2, 1024) or donor.shape != (count, 1024):
                        raise ValueError("Unexpected coordinate sample shape")
                    self.coordinate_vectors[visit] = pair, donor

        self.full_coordinates = self.load_full_coordinates(ROOT.parent / "inkling-results/token-coordinates-full", data)

    def load_full_coordinates(self, directory, archive):
        metadata_path = directory / "metadata.json"
        if not metadata_path.exists():
            return {}
        metadata = json.loads(metadata_path.read_text())
        documents = [{"id": doc["id"], "positions": doc["positions"]} for doc in archive["documents"]]
        count = sum(len(doc["positions"]) for doc in documents)
        shape = (count, 3, 1024)
        if (metadata["checkpoint_sha256"] != CHECKPOINT
                or metadata["features_sha256"] != archive["features_sha256"]
                or metadata["documents"] != documents
                or metadata["shape"] != list(shape)
                or metadata["order"] != ["mini", "small", "mapped"]
                or metadata["dtype"] != "little-endian-bfloat16"):
            raise ValueError("Full coordinates differ from the archived capture identity or layout")
        coordinates = {}
        for visit in self.visits:
            for state in ("cached_k", "cached_v"):
                name = f"{visit}.{state}.bin"
                path = directory / name
                if path.stat().st_size != count * 3 * 1024 * 2:
                    raise ValueError(f"Incomplete coordinate capture {name}")
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["file_sha256"][name]:
                        raise ValueError(f"Coordinate digest differs for {name}")
                coordinates[visit, state] = np.memmap(path, dtype="<u2", mode="r", shape=shape)
        self.coordinate_offsets = {}
        offset = 0
        for doc in documents:
            self.coordinate_offsets[doc["id"]] = offset
            offset += len(doc["positions"])
        return coordinates

    def search(self, query):
        if not query or len(query) > 256:
            raise ValueError("Enter a word, phrase, or #tokenID (up to 256 characters).")
        # Text matches include all measured subwords that overlap the matched span.
        by_id = re.fullmatch(r"#([0-9]+)", query)
        if by_id:
            token_id = int(by_id.group(1))
        else:
            start = r"(?<!\w)" if re.match(r"\w", query[0]) else ""
            end = r"(?!\w)" if re.match(r"\w", query[-1]) else ""
            pattern = re.compile(start + re.escape(query) + end, re.I)
        rows, total, measured = [], 0, 0
        for name, doc in self.docs.items():
            sampled = doc["sampled"]
            if by_id:
                matches = [i for i, t in enumerate(doc["ids"]) if t == token_id]
                total += len(matches)
                positions = [i for i in matches if i in sampled]
            else:
                positions = set()
                for match in pattern.finditer(doc["text"]):
                    total += 1
                    i = bisect.bisect_right(doc["ends"], match.start())
                    while i < len(doc["ids"]) and doc["offsets"][i][0] < match.end():
                        if i in sampled:
                            positions.add(i)
                        i += 1
                positions = sorted(positions)
            measured += len(positions)
            for pos in positions:
                has_coordinates = bool(self.full_coordinates) or (name, pos) in self.coordinate_rows
                if len(rows) >= MAX_RESULTS and not has_coordinates:
                    continue
                a, b = doc["offsets"][pos]
                rows.append(dict(doc=name, pos=pos, has_coordinates=has_coordinates, id=doc["ids"][pos], piece=doc["pieces"][pos],
                                 before=doc["text"][max(0, a-68):a], hit=doc["text"][a:b], after=doc["text"][b:b+68]))
        if len(rows) > MAX_RESULTS:
            # Preserve sampled coordinate matches even for very common token IDs.
            rows.sort(key=lambda hit: not hit["has_coordinates"])
            rows = rows[:MAX_RESULTS]
        return dict(occurrences=total, measured=measured, rows=rows, truncated=measured > len(rows))

    def score(self, name, pos, visit):
        doc = self.docs[name]
        row = doc["sampled"][pos]
        states = {}
        for state, layer in self.layers[str(visit)].items():
            metrics = dict(zip(self.fields, layer["rows"][doc["index"]][row], strict=True))
            metrics["rms_ratio"] = metrics["norm_ratio"]
            states[state] = metrics
        sample = self.coordinate_rows.get((name, pos))
        def decode(bits):
            return (bits.astype(np.uint32) << 16).view(np.float32).tolist()
        if self.full_coordinates:
            global_row = self.coordinate_offsets[name] + row
            for state in states:
                vectors = self.full_coordinates[visit, state][global_row]
                states[state].update(mini=decode(vectors[0]), small=decode(vectors[1]), mapped=decode(vectors[2]))
        elif sample is not None:
            pair, donor = self.coordinate_vectors[visit]
            states["cached_v"].update(small=decode(pair[sample, 0]), mapped=decode(pair[sample, 1]),
                                      mini=decode(donor[sample]))
        angle = self.fields.index("angle_degrees")
        profile = []
        for layer_visit in self.visits:
            layer = self.layers[str(layer_visit)]
            profile.append(dict(visit=layer_visit, key_angle=layer["cached_k"]["rows"][doc["index"]][row][angle],
                                value_angle=layer["cached_v"]["rows"][doc["index"]][row][angle]))
        return dict(visit=visit, token=dict(doc=name, position=pos, id=doc["ids"][pos], has_3d_sample=sample is not None), states=states, profile=profile)

    def tokens(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8192:
            raise ValueError("Enter a short example with at least one visible character (up to 8,192 characters).")
        enc = self.tokenizer.encode(prompt, add_special_tokens=False)
        return [dict(position=i, id=t, piece=piece, start=a, end=b, text=prompt[a:b])
                for i, (t, piece, (a, b)) in enumerate(zip(enc.ids, enc.tokens, enc.offsets, strict=True))]


class LiveJobs:
    """One native capture at a time; exact duplicate submissions share a job."""
    def __init__(self, config):
        self.config = config
        self.jobs = {}
        self.by_request = {}
        self.lock = threading.Lock()
        self.running = False

    def submit(self, payload):
        if self.config is None:
            raise ValueError("Fresh model captures are offline. Start the server with --live-config.")
        key = (payload["prompt"], payload["position"], payload["visit"])
        with self.lock:
            if key in self.by_request:
                return self.by_request[key]
            if self.running:
                raise ValueError("A fresh capture is already running. Try again after it finishes.")
            if len(self.jobs) >= 128:
                expired = next(iter(self.jobs))
                self.jobs.pop(expired)
                self.by_request = {k: v for k, v in self.by_request.items() if v != expired}
            job = uuid.uuid4().hex
            self.jobs[job] = dict(status="running", message="Capturing Mini and Small on the probe hosts…")
            self.by_request[key] = job
            self.running = True
        threading.Thread(target=self.run, args=(job, key, payload), daemon=True).start()
        return job

    def run(self, job, key, request):
        try:
            command = [sys.executable, "-m", "scripts.inkling_token_remote", "--config", str(self.config)]
            proc = subprocess.run(command, cwd=ROOT, input=json.dumps(request), capture_output=True, text=True)
            if proc.returncode:
                message = proc.stderr.strip().splitlines()
                raise ValueError(message[-1][:600] if message else "The native capture did not complete.")
            result = json.loads(proc.stdout)
            if (result["format"] != "inkling-token-probe-v1" or result["prompt"] != request["prompt"]
                    or result["token"]["position"] != request["position"] or result["visit"] != request["visit"]
                    or result["provenance"]["ridge_index_sha256"] != CHECKPOINT):
                raise ValueError("Probe result does not match the request or the deployed checkpoint.")
            outcome = dict(status="done", result=result)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            outcome = dict(status="error", message=str(exc))
        with self.lock:
            self.jobs[job] = outcome
            if outcome["status"] == "error":
                self.by_request.pop(key, None)
            self.running = False


def handler_for(captures, jobs):
    examples = [q for q in ["bank", "knight", "Alice", "river", "debug", "money"] if captures.search(q)["measured"]]
    info = dict(visits=captures.visits, positions=sum(len(d["sampled"]) for d in captures.docs.values()),
                documents=len(captures.docs), max_tokens=MAX_TOKENS, examples=examples, live=bool(jobs.config))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Search terms and submitted prompts stay out of access logs.

        def send(self, status, data, mime="application/json"):
            if mime == "application/json":
                data = json.dumps(data, ensure_ascii=True, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def local(self):
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            port = self.server.server_port
            return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and origin in (None, "http://" + host)

        def do_GET(self):
            if not self.local():
                return self.send(403, {"error": "Local access only"})
            path = urlsplit(self.path)
            args = parse_qs(path.query)
            try:
                if path.path == "/":
                    return self.send(200, (FIGURES / "token-probe.html").read_bytes(), "text/html; charset=utf-8")
                if path.path == "/value-vectors-3d":
                    return self.send(200, (FIGURES / "mini-small-value-vectors-3d.html").read_bytes(), "text/html; charset=utf-8")
                if path.path == "/token-dimensions.js":
                    return self.send(200, (FIGURES / "token-dimensions.js").read_bytes(), "text/javascript; charset=utf-8")
                report = path.path.removeprefix("/")
                if report in REPORT_FILES:
                    return self.send(200, (FIGURES / report).read_bytes(), REPORT_FILES[report])
                if path.path == "/api/info":
                    result = info
                elif path.path == "/api/search":
                    result = captures.search(args["q"][0])
                elif path.path == "/api/score":
                    result = captures.score(args["doc"][0], int(args["pos"][0]), int(args["visit"][0]))
                elif path.path == "/api/job":
                    with jobs.lock:
                        result = jobs.jobs[args["id"][0]]
                else:
                    return self.send(404, {"error": "Unknown endpoint"})
                self.send(200, result)
            except (KeyError, IndexError, FileNotFoundError):
                self.send(404, {"error": "No matching measurement or request"})
            except ValueError as exc:
                self.send(400, {"error": str(exc)})

        def do_POST(self):
            if not self.local():
                return self.send(403, {"error": "Local access only"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 65536:
                    raise ValueError("Expected a small JSON request")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                tokens = captures.tokens(body.get("prompt"))
                if self.path == "/api/tokenize":
                    return self.send(200, dict(tokens=tokens))
                if self.path != "/api/run":
                    return self.send(404, {"error": "Unknown endpoint"})
                pos, visit = body.get("position"), body.get("visit")
                if len(tokens) > MAX_TOKENS:
                    raise ValueError(f"Use a prompt of at most {MAX_TOKENS} tokens for an interactive capture.")
                if type(pos) is not int or not 0 <= pos < len(tokens) or type(visit) is not int or not 1 <= visit <= 48:
                    raise ValueError("Choose a token in the prompt and a visit from 1 to 48.")
                job = jobs.submit(dict(prompt=body["prompt"], position=pos, visit=visit))
                self.send(HTTPStatus.ACCEPTED, dict(job=job))
            except (ValueError, UnicodeError) as exc:
                self.send(400, {"error": str(exc)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT.parent / "inkling-baseline-input")
    parser.add_argument("--archive", type=Path, default=FIGURES / "token-probe-captures.json.gz")
    parser.add_argument("--port", type=int, default=8784)
    parser.add_argument("--live-config", type=Path)
    args = parser.parse_args()
    if args.live_config and not args.live_config.is_file():
        parser.error("Live probe configuration does not exist")
    config = args.live_config.resolve() if args.live_config else None
    handler = handler_for(Captures(args.archive, args.inputs), LiveJobs(config))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Inkling token inspector on http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
