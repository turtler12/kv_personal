"""Cold one-token HTTP timing through resident native Mini -> ridge -> Small.

Transport is a shared LOCAL filesystem or streamed source files through an
explicit loopback HTTP/SSH forwarding link. The latter records actual payload
bytes and verifies every downloaded file; it does not estimate encrypted wire
bytes or assume zero network cost. All synchronous capture,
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
import hashlib
import http.client
import importlib.metadata
import json
import math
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
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_map import _layout, _provenance, read_envelopes, save_translated, translate
from kvt_vllm.inkling_prefill_clock import PROTOCOL as PREFILL_CLOCK_PROTOCOL
from kvt_vllm.inkling_prefill_clock import clock_domain, prefill_result, projection_plan
from kvt_vllm.inkling_training import tensor_digest
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, verify_ranks, wait_capture_receipts
from kvt_vllm.inkling_worker import VERSION, _require
from scripts.inkling_ridge_apply import ResidentRidge

ARMS = ("mapped", "native-mini", "native-small")
OVERNIGHT_NOT_BEFORE = datetime(2026, 12, 8, 6, tzinfo=UTC)  # Dec7 22:00 America/Los_Angeles.
SCOPE = ("online cold prefix; resident weights; synchronous artifact transport and all CPU/IO overhead included; "
         "actual one-token terminal result audited before SSE delivery")


def window_limit(window):
    _require(window in {"daytime", "overnight"}, "invalid timing window")
    return 262145 if window == "daytime" else 1048576


def validate_window_run(window, *, now=None):
    maximum = window_limit(window)
    if window == "overnight":
        _require((now or datetime.now(UTC)) >= OVERNIGHT_NOT_BEFORE,
                 "overnight is manual-only after Dec7 22:00 America/Los_Angeles; no automatic waiting")
    return maximum


def engine_timing(result, elapsed):
    """Preserve optional native timestamps without calling them kernel prefill."""
    metrics = getattr(result, "metrics", None)
    timestamps = {}
    for name in ("arrival_time", "first_scheduled_time", "first_token_time", "finished_time"):
        value = getattr(metrics, name, None)
        timestamps[name] = value if type(value) in (int, float) and math.isfinite(value) else None
    arrival, first = timestamps["arrival_time"], timestamps["first_token_time"]
    return {"native_generate_call_wall_seconds": elapsed,
            "native_generate_call_scope": "blocking native generation including scheduler, connector I/O and one output; excludes outer audit",
            "engine_timestamps_seconds": timestamps,
            "engine_arrival_to_first_token_ms": (first - arrival) * 1000 if arrival is not None and first is not None and first >= arrival else None,
            "pure_engine_prefill_ms": None,
            "pure_engine_prefill_unavailable_reason": "no isolated uncached prefill counter or kernel interval exported by this direct LLM path"}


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
                                         "inkling_training.py", "inkling_connector.py", "inkling_transfer.py", "inkling_rpc.py",
                                         "inkling_prefill_clock.py")]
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
        self.window = getattr(args, "window", "daytime")
        _require(3 <= args.max_model_len <= validate_window_run(self.window), "native context limit exceeds chosen timing window")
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
                         "max_model_len": self.maximum, "window": self.window, "residency": "native LLM initialized; sleep disabled",
                         "startup_instance": uuid.uuid4().hex, "transport": "shared-local-filesystem",
                         "prefill_clock_protocol": PREFILL_CLOCK_PROTOCOL, "prefill_clock_batch_tokens": args.batch_tokens,
                         "implementation_sha256": implementation_digest()}
        self.metadata["deployment_sha256"] = digest(self.metadata)
        atomic_write(self.stage / "online-ready.json", self.metadata)

    def start_prefill(self, nonce, computed_prompt_tokens, expected_projection_calls, *, defer_hook=False):
        _require(isinstance(nonce, str) and re.fullmatch(r"[a-f0-9]{32}", nonce) is not None, "invalid prefill request nonce")
        plan = projection_plan(computed_prompt_tokens, self.metadata["prefill_clock_batch_tokens"])
        _require(computed_prompt_tokens < self.maximum and type(expected_projection_calls) is int
                 and expected_projection_calls == plan["expected_projection_calls"], "prefill projection contract mismatch")
        self.prefill_attempts = getattr(self, "prefill_attempts", {})
        _require(nonce not in self.prefill_attempts, "prefill request nonce already used")
        state = {"nonce": nonce, "domain": clock_domain(), "start_ns": time.monotonic_ns(), "plan": plan,
                 "arm_records": [], "arm_error": None}
        self.prefill_attempts[nonce] = state
        if defer_hook:
            state["deferred_hook"] = True
            return {**state, "deployment_sha256": self.metadata["deployment_sha256"]}
        try:
            state["arm_records"] = self.llm.collective_rpc("inkling_arm_prefill_clock",
                                                         args=(nonce, computed_prompt_tokens, expected_projection_calls))
        except Exception as exc:
            state["arm_error"] = f"{type(exc).__name__}: {exc}"
        return {**state, "deployment_sha256": self.metadata["deployment_sha256"]}

    def finish_prefill(self, nonce):
        state = getattr(self, "prefill_attempts", {}).get(nonce)
        if state is None:
            return {"prefill_to_logits_ms": None, "basis": "unsupported", "reason": "no receiver prefill-start handshake"}
        _require(not state.get("finished"), "prefill clock already read")
        state["finished"] = True
        records, read_error = [], None
        try:
            records = self.llm.collective_rpc("inkling_read_prefill_clock", args=(nonce,))
        except Exception as exc:
            read_error = f"{type(exc).__name__}: {exc}"
        result = prefill_result(nonce, state["start_ns"], state["domain"], records,
                               self.info["identity"]["world"], plan=state["plan"])
        if state["arm_error"] or read_error:
            result.update(prefill_to_logits_ms=None, reason="prefill RPC unsupported or failed")
        return {**result, "clock": state, "records": records, "read_error": read_error,
                "scope": "terminal receiver clock armed before all pipeline work to CUDA-synchronized next-token logits, before sampling; includes donor/map/hash/transport, not kernel-only prefill"}

    def export_manifest(self, artifact):
        _require(self.role in {"mini", "small"}, "invalid native artifact role")
        _artifact(artifact)
        files = []
        for rank in range(self.info["identity"]["world"]):
            for extension in ("pt", "json"):
                path = self.stage / f"{artifact}.rank{rank}.{extension}"
                files.append({"name": path.name, "bytes": path.stat().st_size, "sha256": file_digest(path)})
        if self.role == "mini":
            path = self.stage / f"{artifact}.embeddings.pt"
            files.append({"name": path.name, "bytes": path.stat().st_size, "sha256": file_digest(path)})
        value = {"format": "inkling-online-source-files-v1", "artifact": artifact, "files": files,
                 "deployment_sha256": self.metadata["deployment_sha256"], "compression": "none"}
        self.exports = getattr(self, "exports", {})
        self.exports[artifact] = value
        return value

    def artifact_response(self, route):
        parts = route.split("/")
        _require(len(parts) == 4 and parts[1] == "artifact", "invalid source file route")
        artifact, name = _artifact(parts[2]), parts[3]
        manifest = getattr(self, "exports", {}).get(artifact)
        _require(manifest is not None, "source export was not completed")
        entries = [v for v in manifest["files"] if v["name"] == name]
        _require(len(entries) == 1, "file not in completed source export")
        path = self.stage / name
        _require(path.stat().st_size == entries[0]["bytes"], "source export changed")
        return path, entries[0]

    def prepare_receive(self, body):
        _require(self.role == "small" and body["identity"] == self.info["identity"], "uploaded receiver identity differs")
        ids, artifact = _ids(body["input_ids"], self.maximum), _artifact(body["artifact"])
        expected = {f"{artifact}.rank{rank}.{extension}" for rank in range(self.info["identity"]["world"])
                    for extension in ("pt", "json")}
        files = body["files"]
        _require(len(files) == len(expected) and {f["name"] for f in files} == expected,
                 "uploaded rank filenames differ")
        for entry in files:
            _require(type(entry["bytes"]) is int and 0 < entry["bytes"] <= 128 * 1024 ** 3
                     and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]) is not None, "invalid uploaded rank declaration")
        _require(not any(self.stage.glob(artifact + ".*")), "receiver artifact already exists")
        incoming = self.stage / ".incoming" / artifact
        incoming.mkdir(parents=True, exist_ok=False)
        prefix = body.get("prefix_length", len(ids) - 1)
        _require(type(prefix) is int and 0 < prefix < len(ids), "invalid uploaded prefix boundary")
        value = {"artifact": artifact, "prefix_length": prefix, "prefix_sha256": digest(ids[:prefix]), "files": files}
        atomic_write(incoming / "upload.json", value)
        self.pending = getattr(self, "pending", {})
        self.pending[artifact] = value
        return {"accepted": True, "deployment_sha256": self.metadata["deployment_sha256"]}

    def receive_file(self, route, stream, headers):
        parts = route.split("/")
        _require(len(parts) == 4 and parts[1] == "incoming", "invalid receiver file route")
        artifact, name = _artifact(parts[2]), parts[3]
        pending = getattr(self, "pending", {}).get(artifact)
        _require(pending is not None and headers.get("X-Deployment-SHA256") == self.metadata["deployment_sha256"],
                 "receiver upload is unknown or deployment changed")
        entries = [e for e in pending["files"] if e["name"] == name]
        _require(len(entries) == 1 and int(headers["Content-Length"]) == entries[0]["bytes"], "receiver file declaration differs")
        entry = entries[0]
        path = self.stage / ".incoming" / artifact / name
        h, count = hashlib.sha256(), 0
        with path.open("xb") as output:
            while count < entry["bytes"]:
                chunk = stream.read(min(8 * 1024 * 1024, entry["bytes"] - count))
                _require(bool(chunk), "receiver upload ended early")
                output.write(chunk)
                h.update(chunk)
                count += len(chunk)
        _require(h.hexdigest() == entry["sha256"], "receiver upload hash differs")
        return {"bytes": count, "sha256": h.hexdigest(), "deployment_sha256": self.metadata["deployment_sha256"]}

    def publish_received(self, artifact):
        artifact = _artifact(artifact)
        pending = getattr(self, "pending", {}).get(artifact)
        _require(pending is not None, "no pending receiver upload")
        incoming = self.stage / ".incoming" / artifact
        ranks = verify_ranks(incoming, artifact, self.info["identity"], pending["prefix_length"],
                             pending["prefix_sha256"], self.info["identity"]["world"])
        _require(all(r["layout_sha256"] == digest(self.info["signature"]) for r in ranks), "uploaded target geometry differs")
        for entry in pending["files"]:
            destination = self.stage / entry["name"]
            _require(not destination.exists(), "receiver output appeared during upload")
            (incoming / entry["name"]).rename(destination)
        del self.pending[artifact]
        return {"rank_receipts": ranks, "deployment_sha256": self.metadata["deployment_sha256"]}

    def request(self, route, body):
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "native deployment changed")
        if route == "/prefill-start":
            return self.start_prefill(body["request_nonce"], body["computed_prompt_tokens"], body["expected_projection_calls"],
                                      defer_hook=body.get("defer_hook", False))
        if route == "/export":
            return self.export_manifest(body["artifact"])
        if route == "/receive":
            return self.prepare_receive(body)
        if route == "/publish":
            return self.publish_received(body["artifact"])
        ids = _ids(body["input_ids"], self.maximum, minimum=1 if route in {"/capture", "/head-capture"} else 2)
        if route in {"/capture", "/head-capture"}:
            _require(self.role == ("mini" if route == "/capture" else "small"), "native capture role differs")
            artifact = _artifact(body["artifact"])
            _require(not any(self.stage.glob(artifact + ".*")), "cold source artifact already exists")
            pilot.native_generate(self.llm, ids, {}, capture=True,
                                  transfer={"inkling_action": "capture", "inkling_artifact": artifact})
            wait_capture_receipts(self.stage, artifact, self.info["identity"]["world"])
            ranks = verify_ranks(self.stage, artifact, self.info["identity"], len(ids), digest(ids), self.info["identity"]["world"])
            if route == "/head-capture":
                return {"artifact": artifact, "rank_receipts": ranks, "native_head_tokens": len(ids),
                        "deployment_sha256": self.metadata["deployment_sha256"], "input_ids_sha256": digest(ids)}
            replies = self.llm.collective_rpc("inkling_embeddings", args=(ids, 1, str(self.stage), artifact))
            _require(sorted(r["rank"] for r in replies) == list(range(self.info["identity"]["world"]))
                     and len({digest({k: v for k, v in r.items() if k != "rank"}) for r in replies}) == 1,
                     "Mini embedding replicas differ")
            return {"artifact": artifact, "rank_receipts": ranks, "embedding": replies[0],
                    "deployment_sha256": self.metadata["deployment_sha256"], "input_ids_sha256": digest(ids)}
        _require(route == "/generate", "unsupported native operation")
        artifact = body.get("artifact")
        prefix = body.get("prefix_length", len(ids) - 1) if artifact else 0
        _require(type(prefix) is int and 0 <= prefix < len(ids), "invalid receiver prefix boundary")
        clock_state = getattr(self, "prefill_attempts", {}).get(body.get("request_nonce"))
        if clock_state is not None:
            computed = len(ids) - prefix
            _require(not clock_state.get("finished") and clock_state["plan"] ==
                     projection_plan(computed, self.metadata["prefill_clock_batch_tokens"]),
                     "generate request differs from armed prefill work")
            if clock_state.pop("deferred_hook", False):
                try:
                    clock_state["arm_records"] = self.llm.collective_rpc("inkling_arm_prefill_clock", args=(
                        body["request_nonce"], computed, clock_state["plan"]["expected_projection_calls"]))
                except Exception as exc:
                    clock_state["arm_error"] = f"{type(exc).__name__}: {exc}"
        transfer, ranks = None, None
        began = time.time_ns()
        if artifact:
            _require(self.role == "small", "only Small accepts translated states")
            artifact = _artifact(artifact)
            ranks = verify_ranks(self.stage, artifact, self.info["identity"], prefix, digest(ids[:prefix]),
                                 self.info["identity"]["world"])
            transfer = {"inkling_action": "load", "inkling_artifact": artifact, "inkling_prefix_length": prefix}
        generate_began = time.perf_counter()
        result = pilot.native_generate(self.llm, ids, {"temperature": 0, "seed": 42, "max_tokens": 1}, transfer=transfer)
        timing = engine_timing(result, time.perf_counter() - generate_began)
        prefill_timing = self.finish_prefill(body.get("request_nonce"))
        output = result.outputs[0]
        _require(len(output.token_ids) == 1, "native engine did not produce exactly one real token")
        receipts = None
        if artifact:
            job = {"boundary": {"input_ids": ids}, "prefix_length": prefix}
            internal_id = pilot.loaded_request_id(result, artifact, prefix, len(ids))
            receipts = pilot.verify_loaded(self.stage, artifact, ranks, job, internal_id, began)
        return {"request_id": result.request_id, "token_ids": list(output.token_ids), "text": output.text,
                "finish_reason": output.finish_reason, "load_receipts": receipts, "timing": timing,
                "kv_transfer_params": getattr(result, "kv_transfer_params", None),
                "prefill_to_logits_ms": prefill_timing["prefill_to_logits_ms"], "prefill_timing": prefill_timing,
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
                raw = response.read()
            self.last_exchange = {"request_body_bytes": len(data) if data else 0, "response_body_bytes": len(raw)}
            return json.loads(raw)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"native HTTP {exc.code}: {exc.read(65536).decode(errors='replace')}") from exc

    def request(self, route, body):
        result = self.call(route, {**body, "deployment_sha256": self.metadata["deployment_sha256"]})
        _require(result["deployment_sha256"] == self.metadata["deployment_sha256"], "native service changed during request")
        return result

    def pull_source(self, artifact, destination):
        """Stream actual immutable source bytes over the configured loopback/tunnel."""
        began = time.perf_counter()
        manifest = self.request("/export", {"artifact": _artifact(artifact)})
        _require(manifest["format"] == "inkling-online-source-files-v1" and manifest["artifact"] == artifact
                 and manifest["compression"] == "none", "source export manifest mismatch")
        expected = {f"{artifact}.rank{rank}.{extension}" for rank in range(self.metadata["identity"]["world"])
                    for extension in ("pt", "json")}
        if self.metadata.get("role", "mini") == "mini":
            expected.add(f"{artifact}.embeddings.pt")
        _require(len(manifest["files"]) == len(expected) and {f["name"] for f in manifest["files"]} == expected,
                 "source export contains missing, duplicate or unexpected paths")
        exchange = dict(self.last_exchange)
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        downloaded = 0
        for entry in manifest["files"]:
            path = destination / entry["name"]
            partial = path.with_suffix(path.suffix + ".partial")
            _require(not path.exists() and not partial.exists(), "incoming source artifact already exists")
            _require(type(entry["bytes"]) is int and 0 < entry["bytes"] <= 128 * 1024 ** 3
                     and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"]) is not None, "invalid source byte/hash declaration")
            h, count = hashlib.sha256(), 0
            with urllib.request.urlopen(self.url + "/artifact/" + artifact + "/" + entry["name"], timeout=self.timeout) as response:
                _require(response.headers.get("X-Deployment-SHA256") == self.metadata["deployment_sha256"]
                         and response.headers.get("X-Artifact-SHA256") == entry["sha256"]
                         and int(response.headers["Content-Length"]) == entry["bytes"], "source HTTP headers differ")
                with partial.open("xb") as output:
                    while chunk := response.read(8 * 1024 * 1024):
                        count += len(chunk)
                        _require(count <= entry["bytes"], "source response exceeds declared bytes")
                        output.write(chunk)
                        h.update(chunk)
            _require(count == entry["bytes"] and h.hexdigest() == entry["sha256"], "transferred source digest/length differs")
            partial.replace(path)
            downloaded += count
        return {"mode": "streamed-http-files", "compression": "none", "downloaded_file_bytes": downloaded,
                "manifest_exchange": exchange, "encrypted_wire_bytes": None, "files": manifest["files"],
                "export_transfer_hash_and_persist_wall_seconds": time.perf_counter() - began}

    def push_target(self, artifact, source, ids, ranks, *, prefix_length=None):
        """Send only translated retained Small rows; no donor states/embeddings."""
        began, source = time.perf_counter(), Path(source)
        files = []
        for rank in ranks:
            for extension in ("pt", "json"):
                path = source / f"{artifact}.rank{rank['rank']}.{extension}"
                files.append({"name": path.name, "bytes": path.stat().st_size,
                              "sha256": rank["sha256"] if extension == "pt" else file_digest(path)})
        self.request("/receive", {"artifact": artifact, "input_ids": ids, "identity": self.metadata["identity"],
                                  "files": files, "prefix_length": len(ids) - 1 if prefix_length is None else prefix_length})
        manifest_exchange = dict(self.last_exchange)
        parsed = urllib.parse.urlparse(self.url)
        uploaded = 0
        for entry in files:
            connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=self.timeout)
            try:
                with (source / entry["name"]).open("rb") as stream:
                    connection.request("PUT", "/incoming/" + artifact + "/" + entry["name"], body=stream,
                        headers={"Content-Length": str(entry["bytes"]), "X-Deployment-SHA256": self.metadata["deployment_sha256"]})
                response = connection.getresponse()
                raw = response.read()
                _require(response.status == 200, "target file upload failed: " + raw[:4096].decode(errors="replace"))
                receipt = json.loads(raw)
                _require(receipt["bytes"] == entry["bytes"] and receipt["sha256"] == entry["sha256"]
                         and receipt["deployment_sha256"] == self.metadata["deployment_sha256"], "target upload receipt differs")
                uploaded += entry["bytes"]
            finally:
                connection.close()
        published = self.request("/publish", {"artifact": artifact})
        _require(published["rank_receipts"] == ranks, "published target ranks differ from CUDA mapper output")
        return {"mode": "streamed-target-http-files", "uploaded_file_bytes": uploaded, "files": files,
                "manifest_exchange": manifest_exchange, "publish_exchange": dict(self.last_exchange),
                "compression": "none", "encrypted_wire_bytes": None,
                "upload_hash_and_publish_wall_seconds": time.perf_counter() - began}


class MappedService:
    def __init__(self, args):
        self.window = getattr(args, "window", "daytime")
        validate_window_run(self.window)
        self.root, store = store_root(args.directory)
        self.mini, self.small = NativeClient(args.mini_url), NativeClient(args.small_url)
        self.mini.timeout = self.small.timeout = getattr(args, "request_timeout", 1800)
        self.donor_transport = getattr(args, "donor_transport", "shared")
        self.target_transport = getattr(args, "target_transport", "shared")
        self.profile_next_smoke = getattr(args, "profile_next_smoke", False)
        if "http-files" in {self.donor_transport, self.target_transport}:
            _require(getattr(args, "link_description", "") not in {"", "same-node shared filesystem"},
                     "remote transfer requires an explicit operational link description")
        for role, client in (("mini", self.mini), ("small", self.small)):
            _require(client.metadata["role"] == role, "native service role differs")
            _require(client.metadata.get("window", "daytime") == self.window, "native and mapper timing windows differ")
            _require(client.metadata["implementation_sha256"] == implementation_digest(),
                     "native services and coordinator implementation digests differ")
            if (self.target_transport if role == "small" else self.donor_transport) == "shared":
                _require(client.metadata["store"] == store
                         and json.loads((self.root / role / "online-ready.json").read_text()) == client.metadata,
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
                         "max_model_len": self.maximum, "max_prompt_tokens": self.maximum - 1, "window": self.window,
                         "transport": self.donor_transport, "link_description": getattr(args, "link_description", "same-node shared filesystem"),
                         "target_transport": self.target_transport, "profile_next_smoke": self.profile_next_smoke,
                         "artifact_retention": "all rank/embedding files retained for audit; no request artifact reuse",
                         "implementation_sha256": implementation_digest(),
                         "startup_instance": uuid.uuid4().hex}
        self.metadata["deployment_sha256"] = digest(self.metadata)
        atomic_write(self.root / "online-ready.json", self.metadata)

    def request(self, route, body):
        _require(route == "/generate" and body["arm"] in ARMS, "unsupported online route/arm")
        window = getattr(self, "window", "daytime")
        ids = _ids(body["input_ids"], min(self.maximum, validate_window_run(window)))
        prefix, head = body.get("prefix_length", len(ids) - 1), body.get("native_head_tokens", 0)
        _require(type(prefix) is int and type(head) is int and 0 <= head < prefix < len(ids),
                 "invalid mapped opening/prefix boundary")
        if window == "overnight" and not body.get("infrastructure_smoke", False):
            _require(len(ids) in {524288, 1048575}, "overnight accepts only the frozen exact long lengths")
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "coordinator deployment changed")
        profile = getattr(self, "profile_next_smoke", False)
        if profile:
            _require(body.get("infrastructure_smoke") is True and len(ids) <= 1024 and body["arm"] == "mapped"
                     and self.mapper.device.type == "cuda", "CUDA profiling requires a short explicit nonpublic mapped smoke")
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
                  "native_head_tokens": head, "prefix_length": prefix, "native_suffix_tokens": len(ids) - prefix,
                  "deployment_sha256": self.metadata["deployment_sha256"], "status": "error"}
        record["infrastructure_smoke"] = bool(body.get("infrastructure_smoke", False))
        try:
            terminal = self.mini if body["arm"] == "native-mini" else self.small
            if terminal.metadata.get("prefill_clock_protocol") == PREFILL_CLOCK_PROTOCOL:
                plan = projection_plan(len(ids) - prefix if body["arm"] == "mapped" else len(ids), terminal.metadata["prefill_clock_batch_tokens"])
                record["prefill_start"] = terminal.request("/prefill-start", {"request_nonce": nonce,
                    "computed_prompt_tokens": plan["computed_prompt_tokens"],
                    "expected_projection_calls": plan["expected_projection_calls"],
                    **({"defer_hook": True} if body["arm"] == "mapped" and head else {})})
            else:
                record["prefill_start"] = {"supported": False, "reason": "terminal does not advertise prefill clock protocol v2"}
            if body["arm"] == "mapped":
                source_artifact, target_artifact = digest([nonce, "mini"]), digest([nonce, "small"])
                heads = None
                if head:
                    head_artifact = digest([nonce, "head"])
                    record["native_opening_capture"] = self.small.request("/head-capture", {"input_ids": ids[:head], "artifact": head_artifact})
                    if self.target_transport == "http-files":
                        record["native_opening_transport"] = self.small.pull_source(head_artifact, self.root / "small")
                    heads = read_envelopes(self.root / "small", head_artifact, self.small.metadata["identity"], ids[:head])
                record["capture"] = self.mini.request("/capture", {"input_ids": ids[:prefix], "artifact": source_artifact})
                record["capture_rpc_transport"] = getattr(self.mini, "last_exchange", None)
                if getattr(self, "donor_transport", "shared") == "http-files":
                    record["source_transport"] = self.mini.pull_source(source_artifact, self.root / "mini")
                sources = read_envelopes(self.root / "mini", source_artifact, self.mini.metadata["identity"], ids[:prefix])
                embedding_path = self.root / "mini" / (source_artifact + ".embeddings.pt")
                bundle = torch.load(embedding_path, weights_only=True, map_location="cpu", mmap=True)
                _require(tensor_digest(bundle["embeddings"]) == bundle["info"]["sha256"], "native embeddings changed")
                bundle["identity"] = self.mini.metadata["identity"]
                def mapping():
                    return translate(self.mapper, sources, provenance=self.provenance,
                        source_input_ids=ids[:prefix], target_input_ids=ids[:prefix], embedding_bundle=bundle,
                        target_identity=self.small.metadata["identity"], target_signature=signature(self.small.metadata),
                        head_input_ids=ids[:head], heads=heads, batch_rows=self.batch_rows, output_device="cpu")

                if profile:
                    self.profile_next_smoke = False
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                                record_shapes=True, profile_memory=True) as profiler:
                        envelopes, translation = mapping()
                    trace = attempt_dir / (nonce + ".cuda-trace.json")
                    profiler.export_chrome_trace(str(trace))
                    record["cuda_profile"] = {"path": str(trace), "sha256": file_digest(trace),
                                               "scope": "nonpublic smoke only; profiler overhead included; not an official timing sample"}
                else:
                    envelopes, translation = mapping()
                record["translation"] = translation
                record["target_save"] = save_translated(self.root / "small", target_artifact, envelopes)
                record["file_transport_bytes"] = {"source_rank_bytes": sum(r["bytes"] for r in record["capture"]["rank_receipts"]),
                    "source_embedding_bytes": embedding_path.stat().st_size,
                    "target_rank_bytes": sum(r["bytes"] for r in record["target_save"]["rank_receipts"])}
                # Release map/source CPU tensors before terminal generation;
                # their serialization/hash and release remain inside the clock.
                del envelopes, sources, bundle
                if getattr(self, "target_transport", "shared") == "http-files":
                    record["target_transport"] = self.small.push_target(target_artifact, self.root / "small", ids,
                                                                        record["target_save"]["rank_receipts"], prefix_length=prefix)
                result = self.small.request("/generate", {"input_ids": ids, "artifact": target_artifact,
                                                          "prefix_length": prefix, "request_nonce": nonce})
                _require(result["load_receipts"] and len(result["load_receipts"]) == self.small.metadata["identity"]["world"],
                         "receiver did not prove every translated TP rank")
            else:
                client = self.mini if body["arm"] == "native-mini" else self.small
                result = client.request("/generate", {"input_ids": ids, "request_nonce": nonce})
            _require(result["input_ids_sha256"] == digest(ids) and len(result["token_ids"]) == 1,
                     "terminal generation used different IDs or produced no single token")
            if "prefill_timing" not in result:
                result = {**result, "prefill_to_logits_ms": None,
                          "prefill_timing": {"prefill_to_logits_ms": None, "basis": "unsupported", "reason": "terminal timing unsupported"}}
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
            if self.path.startswith("/artifact/") and hasattr(service, "artifact_response"):
                try:
                    path, entry = service.artifact_response(self.path)
                except Exception as exc:
                    self._json(404, {"error": str(exc)})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(entry["bytes"]))
                self.send_header("X-Artifact-SHA256", entry["sha256"])
                self.send_header("X-Deployment-SHA256", service.metadata["deployment_sha256"])
                self.end_headers()
                with path.open("rb") as stream:
                    while chunk := stream.read(8 * 1024 * 1024):
                        self.wfile.write(chunk)
                self.wfile.flush()
                return
            self._json(200 if self.path == "/ready" else 404,
                       service.metadata if self.path == "/ready" else {"error": "unknown route"})

        def do_PUT(self):
            try:
                _require(hasattr(service, "receive_file"), "this service does not receive rank files")
                result = service.receive_file(self.path, self.rfile, self.headers)
                self._json(200, result)
            except Exception as exc:
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self):
            server_began = time.perf_counter_ns()
            sent = False
            try:
                length = int(self.headers.get("Content-Length", 0))
                _require(0 < length <= 16 * 1024 * 1024, "invalid request size")
                body = json.loads(self.rfile.read(length))
                result = service.request(self.path, body)
                if not streaming:
                    self._json(200, result)
                    return
                result["server_elapsed_to_first_token_ms"] = (time.perf_counter_ns() - server_began) / 1e6 if result["status"] == "ok" else None
                result["server_elapsed_scope"] = "HTTP handler entry through body read, full pipeline and persisted audit, before first SSE write; includes hashing/transport, excludes client return network"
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
        result["server_elapsed_to_first_token_ms"] = receipt.get("server_elapsed_to_first_token_ms")
        result["terminal_engine_timing"] = receipt["terminal"].get("timing", {})
        result["prefill_to_logits_ms"] = receipt["terminal"].get("prefill_to_logits_ms")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, urllib.error.HTTPError):
            result["raw_http_error"] = exc.read(65536).decode(errors="replace")
    result["request_wall_seconds"] = (time.perf_counter_ns() - began) / 1e9
    return result


def measure(args):
    plan = json.loads(args.plan.read_text())
    pilot.check_plan(plan)
    _require(plan["kind"] == "latency", "online timing accepts raw latency plans only")
    validate_window_run(plan.get("window", "daytime"))
    client = NativeClient(args.url)
    client.timeout = getattr(args, "request_timeout", 1800)
    _require(plan.get("window", "daytime") == client.metadata.get("window", "daytime")
             or getattr(args, "infrastructure_smoke", False), "plan and deployed timing window differ")
    _require(args.arms and len(set(args.arms)) == len(args.arms), "measurement arms must be distinct")
    smoke = getattr(args, "infrastructure_smoke", False)
    if smoke:
        _require(len(plan["items"]) == 1 and args.arms == ["mapped"]
                 and len(plan["items"][0]["boundary"]["input_ids"]) <= 1024, "nonpublic smoke must be one short mapped-only request")
    for job in plan["items"]:
        _ids(job["boundary"]["input_ids"], min(client.metadata["max_model_len"], window_limit(plan.get("window", "daytime"))))
        boundary = job["boundary"]
        head, suffix = boundary["native_head_tokens"], boundary["native_suffix_tokens"]
        _require(type(head) is int and type(suffix) is int and 0 <= head < job["prefix_length"]
                 and suffix >= 1 and job["prefix_length"] + suffix == len(boundary["input_ids"])
                 and boundary["mapped_context_tokens"] + head == job["prefix_length"]
                 and job["generation"]["max_tokens"] == 1, "invalid fixed-boundary one-token latency plan")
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
                    "deployment_sha256": client.metadata["deployment_sha256"], "infrastructure_smoke": smoke,
                    "prefix_length": job["prefix_length"], "native_head_tokens": job["boundary"]["native_head_tokens"]}
            result = first_token_request(args.url, body, **(
                {"timeout": args.request_timeout} if hasattr(args, "request_timeout") else {}))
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
    paired = []
    for mapped_row in (r for r in rows if r["arm"] == "mapped" and r["status"] == "ok"):
        for native_row in (r for r in rows if r["arm"] == "native-small" and r["status"] == "ok"
                           and r["uid"] == mapped_row["uid"] and r["input_ids_sha256"] == mapped_row["input_ids_sha256"]):
            paired.append({"uid": mapped_row["uid"], "input_ids_sha256": mapped_row["input_ids_sha256"],
                           "prompt_tokens": mapped_row["prompt_tokens"], "mapped_client_ttft_ms": mapped_row["client_ttft_ms"],
                           "native_small_client_ttft_ms": native_row["client_ttft_ms"],
                           "native_over_mapped_client_ttft": native_row["client_ttft_ms"] / mapped_row["client_ttft_ms"],
                           "mapped_prefill_to_logits_ms": mapped_row.get("prefill_to_logits_ms"),
                           "native_small_prefill_to_logits_ms": native_row.get("prefill_to_logits_ms"),
                           "native_over_mapped_prefill_to_logits": native_row["prefill_to_logits_ms"] / mapped_row["prefill_to_logits_ms"]
                               if native_row.get("prefill_to_logits_ms") is not None and mapped_row.get("prefill_to_logits_ms", 0) else None})
    server_medians = {arm: {str(n): statistics.median(r["server_elapsed_to_first_token_ms"] for r in rows
                              if r["arm"] == arm and r["prompt_tokens"] == n and r["status"] == "ok")
                           for n in sorted({r["prompt_tokens"] for r in rows if r["arm"] == arm and r["status"] == "ok"})}
                      for arm in args.arms}
    prefill_medians = {arm: {str(n): statistics.median(r["prefill_to_logits_ms"] for r in rows
                               if r["arm"] == arm and r["prompt_tokens"] == n and r["status"] == "ok" and r.get("prefill_to_logits_ms") is not None)
                            for n in sorted({r["prompt_tokens"] for r in rows if r["arm"] == arm and r["status"] == "ok"
                                             and r.get("prefill_to_logits_ms") is not None})}
                       for arm in args.arms}
    atomic_write(args.output / "summary.json", {"scope": SCOPE, "deployment_sha256": client.metadata["deployment_sha256"],
        "preliminary": True, "infrastructure_smoke": smoke, "attempts": len(rows), "successful": sum(r["status"] == "ok" for r in rows),
        "tested_max_prompt_tokens": max((r["prompt_tokens"] for r in rows if r["status"] == "ok"), default=None),
        "per_length_median_client_ttft_ms": medians, "per_length_counts": counts, "ratio": None,
        "per_length_median_server_elapsed_to_first_token_ms": server_medians,
        "per_length_median_prefill_to_logits_ms": prefill_medians,
        "paired_same_deployment_client_ttft": paired, "pure_engine_prefill_ms": None,
        "timing_contract": {"client_ttft": "single client monotonic clock through actual first SSE token, all upload/network/CPU/CUDA/file overhead included",
                            "server_elapsed": "handler entry until pre-SSE emit; never kernel-only prefill",
                            "engine_prefill": "missing unless independently measured; never derived by subtracting phases",
                            "prefill_to_logits": "terminal receiver monotonic start before pipeline to synchronized logits before sampling; includes donor/map/transport; requires all ranks in same clock domain"},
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
    mapped.add_argument("--donor-transport", choices=["shared", "http-files"], default="shared")
    mapped.add_argument("--target-transport", choices=["shared", "http-files"], default="shared")
    mapped.add_argument("--profile-next-smoke", action="store_true")
    mapped.add_argument("--link-description", default="same-node shared filesystem")
    for command in (native, mapped):
        command.add_argument("--directory", type=Path, required=True)
        command.add_argument("--port", type=int, required=True)
        command.add_argument("--window", choices=["daytime", "overnight"], default="daytime")
    bench = sub.add_parser("measure")
    bench.add_argument("--url", required=True)
    bench.add_argument("--plan", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--arm", choices=ARMS, action="append", dest="arms", required=True)
    bench.add_argument("--infrastructure-smoke", action="store_true")
    for command in (mapped, bench):
        command.add_argument("--request-timeout", type=float, default=1800)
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
