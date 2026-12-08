"""Manual-only 32K same-node live transport candidate. Never starts other jobs.

Start two dedicated serve processes with the approved GPU lease; run one case
at a time from a mapper process. This module contains no supervisor/retry/waiter.
The run command reserves the case in a persistent ledger BEFORE any generation,
including failed attempts, capped at one nonpublic and three diagnostic cases.
Startup, arena allocation and optional tensor-equivalence checks are outside
the end-to-end request clock and explicitly reported. Capture, embeddings,
mapping, restore, native suffix, JSON IPC and delivery are inside one clock.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

from kvt_vllm.inkling_live import Arena, LiveMapper
from kvt_vllm.inkling_live_rpc import WORKER_EXTENSION
from kvt_vllm.inkling_map import _tensor_digest, translate
from kvt_vllm.inkling_online import device_placement, engine_timing, signature
from kvt_vllm.inkling_pilot import loaded_request_id, native_generate
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import VERSION, _require
from scripts.inkling_ridge_apply import ResidentRidge


def implementation_digest():
    names = ("inkling_live.py", "inkling_live_connector.py", "inkling_live_rpc.py", "inkling_live_smoke.py",
             "inkling_connector.py", "inkling_worker.py", "inkling_map.py", "inkling_rpc.py", "inkling_transfer.py",
             "inkling_pilot.py", "inkling_training.py", "inkling_online.py")
    files = {name: file_digest(Path(__file__).with_name(name)) for name in names}
    files["inkling_ridge_apply.py"] = file_digest(Path(__file__).parents[1] / "scripts" / "inkling_ridge_apply.py")
    return digest(files)


def engine_settings(args):
    _require(args.role in {"mini", "small"} and args.tp == (4 if args.role == "mini" else 8),
             "candidate is Mini TP4 and Small TP8 only")
    _require(args.kv_bytes > 0 and 0 < args.memory_utilization < 1, "explicit bounded cache/memory required")
    return dict(model=args.model, revision=args.revision, tensor_parallel_size=args.tp,
                worker_extension_cls=WORKER_EXTENSION, dtype="bfloat16", kv_cache_dtype="bfloat16",
                enforce_eager=True, enable_prefix_caching=False, async_scheduling=False,
                speculative_config=None, enable_sleep_mode=False, max_num_seqs=1,
                max_model_len=32769, max_num_batched_tokens=8192, enable_chunked_prefill=True,
                generation_config="vllm", gpu_memory_utilization=args.memory_utilization,
                kv_cache_memory_bytes=args.kv_bytes, seed=42,
                kv_transfer_config={"kv_connector": "InklingLiveConnector", "kv_role": "kv_both",
                    "kv_connector_module_path": "kvt_vllm.inkling_live_connector",
                    "kv_connector_extra_config": {"directory": str(args.arena_root), "model_revision": args.revision}})


class Client:
    def __init__(self, port):
        _require(type(port) is int and 1024 <= port <= 65535, "loopback port required")
        self.url = f"http://127.0.0.1:{port}"
        self.metadata = self.call("/ready")

    def call(self, route, body=None):
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(self.url + route, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise RuntimeError(error.read(65536).decode()) from error


class Service:
    def __init__(self, args):
        from vllm import LLM

        _require(args.arena_root.resolve().is_relative_to(Path("/dev/shm")), "live arena must reside in /dev/shm")
        args.arena_root.mkdir(parents=True, exist_ok=True)
        self.root, self.role = args.arena_root, args.role
        settings = engine_settings(args)
        started = time.perf_counter()
        self.llm = LLM(**settings)
        geometry = self.llm.collective_rpc("inkling_geometry", args=(args.revision,))
        _require(sorted(g["rank"] for g in geometry) == list(range(args.tp))
                 and len({digest({k: v for k, v in g.items() if k != "rank"}) for g in geometry}) == 1,
                 "worker geometry mismatch")
        placements = self.llm.collective_rpc("inkling_placement")
        _require(all(p["actual_kv_cache_memory_bytes"] == args.kv_bytes for p in placements),
                 "native cache budget differs from requested bytes")
        self.metadata = {"format": "inkling-live-service-v1", "role": args.role, "runtime": VERSION,
                         "identity": geometry[0]["identity"], "signature": geometry[0]["signature"],
                         "placement": placements, "settings": settings, "instance": uuid.uuid4().hex,
                         "startup_seconds": time.perf_counter() - started, "arena_root": str(self.root),
                         "implementation_sha256": implementation_digest()}
        self.metadata["deployment_sha256"] = digest(self.metadata)
        args.audit.mkdir(parents=True, exist_ok=True)
        atomic_write(args.audit / f"{args.role}-ready.json", self.metadata)

    def request(self, route, body):
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "live service changed")
        ids, artifact = body["input_ids"], body["artifact"]
        _require(isinstance(ids, list) and all(type(x) is int and x >= 0 for x in ids), "invalid native IDs")
        _require(isinstance(artifact, str) and len(artifact) == 32 and all(c in "0123456789abcdef" for c in artifact),
                 "invalid live artifact")
        arena = Arena(self.root / artifact)
        try:
            if route == "/capture":
                _require(self.role == "mini" and len(ids) == 32767 and digest(ids) == arena.config["prefix_sha256"],
                         "source role/extent differs")
                result = native_generate(self.llm, ids, {}, capture=True,
                    transfer={"inkling_action": "capture", "inkling_artifact": artifact})
                # Native response may precede the final connector callback.
                deadline = time.monotonic() + 30
                while not all((arena.directory / f"source.{r}.ready.json").exists() for r in range(4)):
                    _require(time.monotonic() < deadline, "live capture completion timed out")
                    time.sleep(0.001)
                replies = self.llm.collective_rpc("inkling_live_embeddings", args=(ids, str(self.root), artifact))
                _require(sorted(r["rank"] for r in replies) == list(range(4))
                         and all(r["generation"] == arena.config["generation"] for r in replies), "embedding RPC mismatch")
                return {"request_id": result.request_id, "generation": arena.config["generation"]}
            _require(route == "/generate" and self.role == "small" and len(ids) == 32768
                     and digest(ids[:-1]) == arena.config["prefix_sha256"], "target role/extent differs")
            began = time.perf_counter()
            result = native_generate(self.llm, ids, {"temperature": 0, "seed": 42, "max_tokens": 1},
                transfer={"inkling_action": "load", "inkling_artifact": artifact, "inkling_prefix_length": 32767})
            _require(len(result.outputs[0].token_ids) == 1, "receiver did not produce one token")
            internal_id = loaded_request_id(result, artifact, 32767, 32768)
            traces = [json.loads((self.root / f"{artifact}.loaded.rank{rank}.json").read_text()) for rank in range(8)]
            _require(all(t["prefill_complete"] and t["native_tokens_observed"] == 1
                         and t["generation"] == arena.config["generation"] and t["request_id"] == internal_id
                         for t in traces), "receiver restore/native suffix evidence incomplete")
            return {"request_id": result.request_id, "token_ids": list(result.outputs[0].token_ids),
                    "timing": engine_timing(result, time.perf_counter() - began), "load_receipts": traces,
                    "kv_transfer_params": result.kv_transfer_params}
        finally:
            arena.close()


def serve(args):
    service = Service(args)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.reply(service.metadata if self.path == "/ready" else {"error": "unknown route"},
                       200 if self.path == "/ready" else 404)

        def do_POST(self):
            try:
                size = int(self.headers["Content-Length"])
                _require(0 < size <= 1024 * 1024, "control request too large")
                self.reply(service.request(self.path, json.loads(self.rfile.read(size))))
            except Exception as exc:
                self.reply({"error": f"{type(exc).__name__}: {exc}"}, 500)

        def reply(self, value, status=200):
            raw = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_):
            pass

    print(json.dumps({"ready": True, "role": args.role, "port": args.port}), flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


def reserve_case(audit, kind, artifact):
    _require(kind in {"nonpublic-sanity", "mapped-diagnostic"}, "unknown case class")
    audit.mkdir(parents=True, exist_ok=True)
    path = audit / "attempts.jsonl"
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        rows = [json.loads(line) for line in stream if line.strip()]
        limit = 1 if kind == "nonpublic-sanity" else 3
        _require(sum(row["kind"] == kind for row in rows) < limit, "bounded candidate case cap exhausted")
        stream.write(json.dumps({"kind": kind, "artifact": artifact, "status": "reserved-before-generation"}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def require_verified_sanity(audit, checkpoint_sha256):
    path = audit / "attempts.jsonl"
    _require(path.is_file(), "mapped diagnostics require the verified nonpublic sanity case")
    attempts = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    sanity = [row for row in attempts if row["kind"] == "nonpublic-sanity"]
    _require(len(sanity) == 1, "exactly one nonpublic sanity reservation required")
    report_path = audit / f"{sanity[0]['artifact']}.json"
    _require(report_path.is_file(), "nonpublic sanity report is incomplete")
    report = json.loads(report_path.read_text())
    _require(report.get("status") == "ok" and report.get("reference_audit", {}).get("all_tensors_bitwise_equal") is True
             and report.get("checkpoint_index_sha256") == checkpoint_sha256
             and report.get("mini", {}).get("implementation_sha256") == implementation_digest(),
             "nonpublic sanity must pass exact reference audit with this checkpoint and implementation")


def run(args):
    ids = json.loads(args.input_ids.read_text())
    _require(isinstance(ids, list) and len(ids) == 32768 and all(type(t) is int and t >= 0 for t in ids),
             "candidate requires exactly 32768 real token IDs")
    checkpoint_sha256 = file_digest(args.checkpoint / "index.json")
    if args.kind == "mapped-diagnostic":
        require_verified_sanity(args.audit, checkpoint_sha256)
    else:
        _require(args.verify_reference, "nonpublic sanity must verify exact staged reference tensors")
    mini, small = Client(args.mini_port), Client(args.small_port)
    _require(mini.metadata["role"] == "mini" and small.metadata["role"] == "small"
             and mini.metadata["arena_root"] == small.metadata["arena_root"] == str(args.arena_root),
             "same-node arena/role identity differs")
    _require(mini.metadata["implementation_sha256"] == small.metadata["implementation_sha256"] == implementation_digest(),
             "live processes run different implementations")
    index = json.loads((args.checkpoint / "index.json").read_text())
    provenance = index["run"]["provenance"]
    artifact = uuid.uuid4().hex
    arena = Arena.create(args.arena_root / artifact, source_identity=mini.metadata["identity"],
        source_signature=signature(mini.metadata), target_identity=small.metadata["identity"],
        target_signature=signature(small.metadata), length=len(ids) - 1, prefix_sha256=digest(ids[:-1]))
    with ResidentRidge(args.checkpoint, provenance, device=args.device) as resident:
        mapper = LiveMapper(resident, arena, provenance=provenance, batch_rows=args.batch_rows)
        placement = device_placement(args.device)
        # One lock covers the full case, not only the reservation append.
        args.audit.mkdir(parents=True, exist_ok=True)
        with (args.audit / "case.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            reserve_case(args.audit, args.kind, artifact)
            result = {"artifact": artifact, "kind": args.kind, "status": "running",
                      "checkpoint_index_sha256": checkpoint_sha256,
                      "mini": mini.metadata, "small": small.metadata, "mapper_placement": placement,
                      "mapper_resident_bytes": resident.resident_bytes, "shared_bytes": arena.config["bytes"],
                      "input_ids_sha256": digest(ids), "comparison": "no native same-placement control measured"}
            atomic_write(args.audit / f"{artifact}.json", result)
            started = time.perf_counter()
            try:
                result["capture"] = mini.call("/capture", {"deployment_sha256": mini.metadata["deployment_sha256"],
                                                          "artifact": artifact, "input_ids": ids[:-1]})
                result["map"] = mapper.run(artifact)
                result["receiver"] = small.call("/generate", {"deployment_sha256": small.metadata["deployment_sha256"],
                                                             "artifact": artifact, "input_ids": ids})
                result["client_first_token_ms"] = (time.perf_counter() - started) * 1000
                result["timing_scope"] = "one monotonic clock: source request through delivered Small token; excludes startup/preallocation/reference audit"
                result["status"] = "ok"
                if args.verify_reference:
                    audit_started = time.perf_counter()
                    embeddings = arena.tensor("embeddings")
                    bundle = {"identity": mini.metadata["identity"], "embeddings": embeddings,
                              "info": {"token_hash": digest(ids[:-1]), "stride": 1, "shape": list(embeddings.shape),
                                       "sha256": _tensor_digest(embeddings)}}
                    expected, _ = translate(resident, arena.envelopes("source"), provenance=provenance,
                        source_input_ids=ids[:-1], target_input_ids=ids[:-1], embedding_bundle=bundle,
                        target_identity=small.metadata["identity"], target_signature=signature(small.metadata),
                        batch_rows=args.batch_rows)
                    for left, right in zip(expected, arena.envelopes("target"), strict=True):
                        for a, b in zip(left["snapshot"]["states"], right["snapshot"]["states"], strict=True):
                            _require(all(torch.equal(a["groups"][key], b["groups"][key]) for key in a["groups"]),
                                     "live tensors differ from staged reference")
                    result["reference_audit"] = {"all_tensors_bitwise_equal": True, "seconds": time.perf_counter() - audit_started,
                                                 "timed_path": False, "extra_model_requests": 0}
            except Exception as exc:
                result.update(status="error", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                atomic_write(args.audit / f"{artifact}.json", result)
    print(json.dumps({"artifact": artifact, "status": result["status"], "report": str(args.audit / f"{artifact}.json")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    native = sub.add_parser("serve")
    native.add_argument("--role", choices=["mini", "small"], required=True)
    native.add_argument("--model", required=True)
    native.add_argument("--revision", required=True)
    native.add_argument("--tp", type=int, required=True)
    native.add_argument("--port", type=int, required=True)
    native.add_argument("--kv-bytes", type=int, required=True)
    native.add_argument("--memory-utilization", type=float, required=True)
    case = sub.add_parser("run")
    case.add_argument("--mini-port", type=int, required=True)
    case.add_argument("--small-port", type=int, required=True)
    case.add_argument("--checkpoint", type=Path, required=True)
    case.add_argument("--device", default="cuda:0")
    case.add_argument("--batch-rows", type=int, default=512)
    case.add_argument("--input-ids", type=Path, required=True)
    case.add_argument("--kind", choices=["nonpublic-sanity", "mapped-diagnostic"], required=True)
    case.add_argument("--verify-reference", action="store_true")
    for command in (native, case):
        command.add_argument("--arena-root", type=Path, required=True)
        command.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    serve(args) if args.command == "serve" else run(args)


if __name__ == "__main__":
    main()
