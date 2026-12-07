"""Cold one-token HTTP timing through resident native Mini -> ridge -> Small.

Prototype transport is a shared LOCAL filesystem. All synchronous capture,
embedding export, rank hashing/loading, CPU or CUDA matmul, rank serialization,
native suffix execution, audit writing and HTTP delivery are inside the client
first-token clock. Startup/model/checkpoint loading is outside that clock and
recorded separately. No independent phase timings are added to create TTFT.
The first SSE token carries a real Small token ID, including special tokens.

Run serve-native for each model on explicitly assigned available GPUs, then
serve-mapped, then measure. Services are serialized, prefix caching and sleep
are disabled, and every mapped request uses fresh artifacts. No process starts
or stops another service. This does not establish that any particular Mini,
Small and mapper placement fits; only a tested placement/context is certified.
Native control routes use the SAME resident engines for matched comparisons.
Quality and held-out selection remain in inkling_pilot's independent stages.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_map import _layout, _provenance, read_envelopes, save_translated, translate
from kvt_vllm.inkling_training import tensor_digest
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, verify_ranks
from kvt_vllm.inkling_worker import VERSION, _require
from scripts.inkling_ridge_apply import ResidentRidge

ARMS = ("mapped", "native-mini", "native-small")
SCOPE = ("online cold prefix; resident weights; synchronous shared-file transport and all CPU/IO overhead included; "
         "actual one-token terminal result audited before SSE delivery")


def store_root(directory):
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "online-store.json"
    if not marker.exists():
        _require(not any(root.iterdir()), "online shared store must start empty")
        # Exclusive creation: startup collisions fail rather than split stores.
        with marker.open("x") as stream:
            json.dump({"format": "inkling-online-store-v1", "id": uuid.uuid4().hex}, stream)
    value = json.loads(marker.read_text())
    _require(value["format"] == "inkling-online-store-v1", "invalid shared store")
    return root, value


def device_placement(device):
    result = {"hostname": socket.gethostname(), "pid": os.getpid(), "device": str(device),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if torch.device(device).type != "cuda":
        return result
    props = torch.cuda.get_device_properties(device)
    gpu_uuid = str(props.uuid) if hasattr(props, "uuid") else None
    driver, error = None, None
    if gpu_uuid:
        try:
            driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader",
                                               "--id=" + gpu_uuid], text=True, timeout=10).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            error = str(exc)
    return {**result, "gpu_uuid": gpu_uuid, "gpu_name": props.name, "gpu_total_bytes": props.total_memory,
            "torch_allocated_bytes": torch.cuda.memory_allocated(device),
            "torch_reserved_bytes": torch.cuda.memory_reserved(device), "cuda_runtime": torch.version.cuda,
            "driver_version": driver, "driver_probe_error": error}


def placement_rpc(worker):
    config = worker.vllm_config
    return {"rank": int(worker.rank), **device_placement(worker.device),
            "actual_max_model_len": config.model_config.max_model_len,
            "actual_max_num_batched_tokens": config.scheduler_config.max_num_batched_tokens,
            "actual_enable_prefix_caching": config.cache_config.enable_prefix_caching,
            "actual_gpu_memory_utilization": config.cache_config.gpu_memory_utilization,
            "actual_kv_cache_memory_bytes": getattr(config.cache_config, "kv_cache_memory_bytes", None),
            "actual_num_gpu_blocks": getattr(config.cache_config, "num_gpu_blocks", None)}


def implementation_digest():
    package = Path(__file__).parent
    paths = [package / name for name in ("inkling_online.py", "inkling_pilot.py", "inkling_map.py", "inkling_worker.py",
                                         "inkling_training.py", "inkling_connector.py", "inkling_transfer.py", "inkling_rpc.py")]
    paths.append(package.parent / "scripts" / "inkling_ridge_apply.py")
    return digest({path.name: file_digest(path) for path in paths})


def signature(info):
    return [{**s, "streams": [tuple(pair) for pair in s["streams"]]} for s in info["signature"]]


def _ids(value, maximum, *, minimum=2):
    _require(isinstance(value, list) and minimum <= len(value) < maximum
             and all(type(t) is int and t >= 0 for t in value), "require exact token IDs with room for one output")
    return value


def _artifact(value):
    _require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None, "invalid unique artifact")
    return value


class NativeService:
    """One dedicated loaded native engine; never falls back to ordinary context prefill."""

    def __init__(self, args):
        root, store = store_root(args.directory)
        self.stage, self.role = root / args.role, args.role
        self.maximum = args.max_model_len
        # A capacity descriptor, not an inference warmup or synthetic result.
        capacity = pilot.prepare_raw([{"id": "capacity", "input_ids": [0, 1]}], kind="latency")
        self.llm, self.info = pilot.open_engine(args, self.stage, capacity)
        placements = self.llm.collective_rpc("inkling_placement")
        _require(sorted(v["rank"] for v in placements) == list(range(args.tp)), "incomplete placement telemetry")
        _require(all(p["actual_max_model_len"] == self.maximum and p["actual_max_num_batched_tokens"] == args.batch_tokens
                     and p["actual_enable_prefix_caching"] is False for p in placements), "actual native capacity/cache settings differ")
        launch = json.loads((self.stage / "latest-launch.json").read_text())
        self.metadata = {"format": "inkling-online-native-v1", "role": args.role, "store": store,
                         **self.info, "launch": launch, "placement": placements,
                         "max_model_len": self.maximum, "residency": "native LLM initialized; sleep disabled",
                         "startup_instance": uuid.uuid4().hex, "transport": "shared-local-filesystem",
                         "implementation_sha256": implementation_digest()}
        self.metadata["deployment_sha256"] = digest(self.metadata)
        atomic_write(self.stage / "online-ready.json", self.metadata)

    def request(self, route, body):
        ids = _ids(body["input_ids"], self.maximum, minimum=1 if route == "/capture" else 2)
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "native deployment changed")
        if route == "/capture":
            _require(self.role == "mini", "only Mini accepts source capture")
            artifact = _artifact(body["artifact"])
            _require(not any(self.stage.glob(artifact + ".*")), "cold source artifact already exists")
            pilot.native_generate(self.llm, ids, {}, capture=True,
                                  transfer={"inkling_action": "capture", "inkling_artifact": artifact})
            ranks = verify_ranks(self.stage, artifact, self.info["identity"], len(ids), digest(ids), self.info["identity"]["world"])
            replies = self.llm.collective_rpc("inkling_embeddings", args=(ids, 1, str(self.stage), artifact))
            _require(sorted(r["rank"] for r in replies) == list(range(self.info["identity"]["world"]))
                     and len({digest({k: v for k, v in r.items() if k != "rank"}) for r in replies}) == 1,
                     "Mini embedding replicas differ")
            return {"artifact": artifact, "rank_receipts": ranks, "embedding": replies[0],
                    "deployment_sha256": self.metadata["deployment_sha256"], "input_ids_sha256": digest(ids)}
        _require(route == "/generate", "unsupported native operation")
        artifact = body.get("artifact")
        transfer, ranks = None, None
        began = time.time_ns()
        if artifact:
            _require(self.role == "small", "only Small accepts translated states")
            artifact = _artifact(artifact)
            ranks = verify_ranks(self.stage, artifact, self.info["identity"], len(ids) - 1, digest(ids[:-1]),
                                 self.info["identity"]["world"])
            transfer = {"inkling_action": "load", "inkling_artifact": artifact, "inkling_prefix_length": len(ids) - 1}
        result = pilot.native_generate(self.llm, ids, {"temperature": 0, "seed": 42, "max_tokens": 1}, transfer=transfer)
        output = result.outputs[0]
        _require(len(output.token_ids) == 1, "native engine did not produce exactly one real token")
        receipts = None
        if artifact:
            job = pilot.prepare_raw([{"id": "request", "input_ids": ids}], kind="latency")["items"][0]
            receipts = pilot.verify_loaded(self.stage, artifact, ranks, job, result.request_id, began)
        return {"request_id": result.request_id, "token_ids": list(output.token_ids), "text": output.text,
                "finish_reason": output.finish_reason, "load_receipts": receipts,
                "deployment_sha256": self.metadata["deployment_sha256"], "input_ids_sha256": digest(ids)}


class NativeClient:
    def __init__(self, url, *, timeout=1800):
        parsed = urllib.parse.urlparse(url)
        _require(parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
                 and not parsed.username and not parsed.password, "shared-file services must use loopback HTTP")
        self.url, self.timeout = url.rstrip("/"), timeout
        self.metadata = self.call("/ready")

    def call(self, route, body=None):
        data = json.dumps(body, separators=(",", ":")).encode() if body is not None else None
        request = urllib.request.Request(self.url + route, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"native HTTP {exc.code}: {exc.read(65536).decode(errors='replace')}") from exc

    def request(self, route, body):
        result = self.call(route, {**body, "deployment_sha256": self.metadata["deployment_sha256"]})
        _require(result["deployment_sha256"] == self.metadata["deployment_sha256"], "native service changed during request")
        return result


class MappedService:
    def __init__(self, args):
        self.root, store = store_root(args.directory)
        self.mini, self.small = NativeClient(args.mini_url), NativeClient(args.small_url)
        for role, client in (("mini", self.mini), ("small", self.small)):
            _require(client.metadata["store"] == store and client.metadata["role"] == role,
                     "native services do not share this artifact store/role")
            _require(client.metadata["implementation_sha256"] == implementation_digest(),
                     "native services and coordinator implementation digests differ")
            _require(json.loads((self.root / role / "online-ready.json").read_text()) == client.metadata,
                     "native service files are not visible in this shared store")
        began = time.perf_counter()
        index = json.loads((args.checkpoint / "index.json").read_text())
        self.provenance = index["run"]["provenance"]
        _provenance(self.provenance, self.mini.metadata["identity"], self.small.metadata["identity"],
                    _layout(signature(self.mini.metadata)), _layout(signature(self.small.metadata)))
        self.mapper = ResidentRidge(args.checkpoint, self.provenance, device=args.device)
        index = self.mapper.index
        self.batch_rows = args.batch_rows
        self.maximum = min(self.mini.metadata["max_model_len"], self.small.metadata["max_model_len"])
        self.metadata = {"format": "inkling-online-mapped-v1", "store": store, "scope": SCOPE,
                         "mini": self.mini.metadata, "small": self.small.metadata,
                         "mapper_digest": digest(index), "mapper_device": str(self.mapper.device),
                         "mapper_resident_bytes": self.mapper.resident_bytes,
                         "mapper_placement": device_placement(self.mapper.device),
                         "mapper_startup_wall_seconds": time.perf_counter() - began,
                         "max_model_len": self.maximum, "max_prompt_tokens": self.maximum - 1,
                         "transport": "shared-local-filesystem; CPU persisted rank envelopes",
                         "artifact_retention": "all rank/embedding files retained for audit; no request artifact reuse",
                         "implementation_sha256": implementation_digest(),
                         "startup_instance": uuid.uuid4().hex}
        self.metadata["deployment_sha256"] = digest(self.metadata)
        atomic_write(self.root / "online-ready.json", self.metadata)

    def request(self, route, body):
        _require(route == "/generate" and body["arm"] in ARMS, "unsupported online route/arm")
        ids = _ids(body["input_ids"], min(self.maximum, 262145))
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "coordinator deployment changed")
        nonce = body["request_nonce"]
        _require(isinstance(nonce, str) and re.fullmatch(r"[a-f0-9]{32}", nonce) is not None, "invalid unique request nonce")
        attempt_dir = self.root / "online-attempts"
        attempt_dir.mkdir(exist_ok=True)
        path = attempt_dir / (nonce + ".json")
        # Never reuse an attempt, even one whose capture or receiver failed.
        with path.open("x") as stream:
            json.dump({"status": "running", "request_nonce": nonce}, stream)
        began = time.perf_counter_ns()
        record = {"format": "inkling-online-attempt-v1", "request_nonce": nonce, "arm": body["arm"],
                  "input_ids": ids, "input_ids_sha256": digest(ids), "scope": SCOPE,
                  "deployment_sha256": self.metadata["deployment_sha256"], "status": "error"}
        try:
            if body["arm"] == "mapped":
                source_artifact, target_artifact = digest([nonce, "mini"]), digest([nonce, "small"])
                record["capture"] = self.mini.request("/capture", {"input_ids": ids[:-1], "artifact": source_artifact})
                sources = read_envelopes(self.root / "mini", source_artifact, self.mini.metadata["identity"], ids[:-1])
                embedding_path = self.root / "mini" / (source_artifact + ".embeddings.pt")
                bundle = torch.load(embedding_path, weights_only=True, map_location="cpu", mmap=True)
                _require(tensor_digest(bundle["embeddings"]) == bundle["info"]["sha256"], "native embeddings changed")
                bundle["identity"] = self.mini.metadata["identity"]
                envelopes, translation = translate(self.mapper, sources, provenance=self.provenance,
                    source_input_ids=ids[:-1], target_input_ids=ids[:-1], embedding_bundle=bundle,
                    target_identity=self.small.metadata["identity"], target_signature=signature(self.small.metadata),
                    batch_rows=self.batch_rows, output_device="cpu")
                record["translation"] = translation
                record["target_save"] = save_translated(self.root / "small", target_artifact, envelopes)
                record["file_transport_bytes"] = {"source_rank_bytes": sum(r["bytes"] for r in record["capture"]["rank_receipts"]),
                    "source_embedding_bytes": embedding_path.stat().st_size,
                    "target_rank_bytes": sum(r["bytes"] for r in record["target_save"]["rank_receipts"])}
                # Release map/source CPU tensors before terminal generation;
                # their serialization/hash and release remain inside the clock.
                del envelopes, sources, bundle
                result = self.small.request("/generate", {"input_ids": ids, "artifact": target_artifact})
                _require(result["load_receipts"] and len(result["load_receipts"]) == self.small.metadata["identity"]["world"],
                         "receiver did not prove every translated TP rank")
            else:
                client = self.mini if body["arm"] == "native-mini" else self.small
                result = client.request("/generate", {"input_ids": ids})
            _require(result["input_ids_sha256"] == digest(ids) and len(result["token_ids"]) == 1,
                     "terminal generation used different IDs or produced no single token")
            record.update(status="ok", terminal=result)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["pipeline_wall_seconds"] = (time.perf_counter_ns() - began) / 1e9
        atomic_write(path, record)
        return record


def handler(service, *, streaming=False):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, status, value):
            raw = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._json(200 if self.path == "/ready" else 404,
                       service.metadata if self.path == "/ready" else {"error": "unknown route"})

        def do_POST(self):
            sent = False
            try:
                length = int(self.headers.get("Content-Length", 0))
                _require(0 < length <= 16 * 1024 * 1024, "invalid request size")
                body = json.loads(self.rfile.read(length))
                result = service.request(self.path, body)
                if not streaming:
                    self._json(200, result)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                sent = True
                if result["status"] == "ok":
                    first = {"event": "token", "token_ids": result["terminal"]["token_ids"],
                             "text": result["terminal"]["text"], "request_nonce": result["request_nonce"]}
                    self.wfile.write(("data: " + json.dumps(first) + "\n\n").encode())
                    self.wfile.flush()
                self.wfile.write(("data: " + json.dumps({"event": "receipt", "receipt": result}) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except Exception as exc:
                if not sent:
                    self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
                else:
                    self.close_connection = True

    return Handler


def first_token_request(url, body, *, timeout=1800):
    """One observed client clock, including HTTP upload and every upstream phase."""
    raw = json.dumps(body, separators=(",", ":")).encode()
    request = urllib.request.Request(url.rstrip("/") + "/generate", data=raw, headers={"Content-Type": "application/json"})
    began = time.perf_counter_ns()
    result = {"client_ttft_ms": None, "status": "error", "raw_sse": [], "request_bytes": len(raw)}
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for line in response:
                observed_ns = time.perf_counter_ns()
                result["raw_sse"].append(line.decode())
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if event["event"] == "token":
                    _require(result["client_ttft_ms"] is None and event["request_nonce"] == body["request_nonce"]
                             and len(event["token_ids"]) == 1, "invalid or repeated first token event")
                    result["client_ttft_ms"] = (observed_ns - began) / 1e6
                    result["token"] = event
                elif event["event"] == "receipt":
                    result["receipt"] = event["receipt"]
        receipt = result.get("receipt", {})
        _require(receipt.get("status") == "ok" and result["client_ttft_ms"] is not None
                 and receipt["request_nonce"] == body["request_nonce"] and receipt["arm"] == body["arm"]
                 and receipt["deployment_sha256"] == body["deployment_sha256"]
                 and receipt["input_ids_sha256"] == digest(body["input_ids"])
                 and receipt["terminal"]["token_ids"] == result["token"]["token_ids"], "missing/failed/mismatched terminal receipt")
        result["status"] = "ok"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, urllib.error.HTTPError):
            result["raw_http_error"] = exc.read(65536).decode(errors="replace")
    result["request_wall_seconds"] = (time.perf_counter_ns() - began) / 1e9
    return result


def measure(args):
    client = NativeClient(args.url)
    plan = json.loads(args.plan.read_text())
    pilot.check_plan(plan)
    _require(plan["kind"] == "latency", "online timing accepts raw latency plans only")
    _require(args.arms and len(set(args.arms)) == len(args.arms), "measurement arms must be distinct")
    for job in plan["items"]:
        _ids(job["boundary"]["input_ids"], min(client.metadata["max_model_len"], 262145))
        _require(job["boundary"]["native_head_tokens"] == 0 and job["boundary"]["native_suffix_tokens"] == 1
                 and job["generation"]["max_tokens"] == 1, "raw latency must use zero head, one native tail and one output")
    _require(not args.output.exists(), "measurement output must be fresh; no silent retries")
    args.output.mkdir(parents=True)
    atomic_write(args.output / "plan.json", plan)
    atomic_write(args.output / "deployment.json", client.metadata)
    rows = []
    for job in plan["items"]:
        ids = job["boundary"]["input_ids"]
        _ids(ids, client.metadata["max_model_len"])
        for arm in args.arms:
            body = {"request_nonce": uuid.uuid4().hex, "input_ids": ids, "arm": arm,
                    "deployment_sha256": client.metadata["deployment_sha256"]}
            result = first_token_request(args.url, body)
            result.update(uid=job["uid"], arm=arm, input_ids_sha256=digest(ids), prompt_tokens=len(ids))
            atomic_write(args.output / (body["request_nonce"] + ".json"), result)
            rows.append(result)
            print(json.dumps({k: result.get(k) for k in ("uid", "arm", "status", "client_ttft_ms", "error")}), flush=True)
    medians = {arm: {str(n): statistics.median(r["client_ttft_ms"] for r in rows if r["arm"] == arm
                  and r["prompt_tokens"] == n and r["status"] == "ok")
                for n in sorted({r["prompt_tokens"] for r in rows if r["arm"] == arm and r["status"] == "ok"})}
               for arm in args.arms}
    counts = {arm: {str(n): {"attempts": sum(r["arm"] == arm and r["prompt_tokens"] == n for r in rows),
                            "successful": sum(r["arm"] == arm and r["prompt_tokens"] == n and r["status"] == "ok" for r in rows)}
                   for n in sorted({r["prompt_tokens"] for r in rows if r["arm"] == arm})} for arm in args.arms}
    atomic_write(args.output / "summary.json", {"scope": SCOPE, "deployment_sha256": client.metadata["deployment_sha256"],
        "preliminary": True, "attempts": len(rows), "successful": sum(r["status"] == "ok" for r in rows),
        "tested_max_prompt_tokens": max((r["prompt_tokens"] for r in rows if r["status"] == "ok"), default=None),
        "per_length_median_client_ttft_ms": medians, "per_length_counts": counts, "ratio": None,
        "comparison_limit": "only this exact co-resident layout/context; other native deployments require remeasurement"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    native = sub.add_parser("serve-native")
    native.add_argument("--role", choices=["mini", "small"], required=True)
    native.add_argument("--model", required=True)
    native.add_argument("--revision", required=True)
    native.add_argument("--tp", type=int, required=True)
    native.add_argument("--max-model-len", type=int, required=True)
    native.add_argument("--batch-tokens", type=int, default=1024)
    native.add_argument("--gpu-memory-utilization", type=float, required=True)
    native.add_argument("--engine-config", type=Path)
    mapped = sub.add_parser("serve-mapped")
    mapped.add_argument("--mini-url", required=True)
    mapped.add_argument("--small-url", required=True)
    mapped.add_argument("--checkpoint", type=Path, required=True)
    mapped.add_argument("--device", default="cpu")
    mapped.add_argument("--batch-rows", type=int, default=512)
    for command in (native, mapped):
        command.add_argument("--directory", type=Path, required=True)
        command.add_argument("--port", type=int, required=True)
    bench = sub.add_parser("measure")
    bench.add_argument("--url", required=True)
    bench.add_argument("--plan", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--arm", choices=ARMS, action="append", dest="arms", required=True)
    args = parser.parse_args()
    if args.command == "measure":
        measure(args)
        return
    _require(args.command == "serve-mapped" or importlib.metadata.version("vllm") == VERSION, "pinned vLLM required")
    service = NativeService(args) if args.command == "serve-native" else MappedService(args)
    server = HTTPServer(("127.0.0.1", args.port), handler(service, streaming=args.command == "serve-mapped"))
    print(json.dumps({"ready": True, "port": args.port, "deployment_sha256": service.metadata["deployment_sha256"]}), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if isinstance(service, MappedService):
            service.mapper.close()


if __name__ == "__main__":
    main()
