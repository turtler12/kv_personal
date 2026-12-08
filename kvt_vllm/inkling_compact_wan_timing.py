"""Optional two-host MiniTP8→compact features→SmallTP8 timing ceiling.

STAGE ONLY until both hosts are leased after the single-host experiment.
Donor binds loopback; use a dedicated authenticated SSH port forward. The
coordinator and resident mapper run beside Small. Full original prompt IDs are
sent in the timed donor request; only pooled FP32 features return. Receiver
allocates zero virtual local/conv states and computes its real native opening.
No source/receiver shared filesystem or synchronized cross-host clock is used.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_compact_shared import PooledArena
from kvt_vllm.inkling_compact_wire import encoded_header, receive_frame, write_payload
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require

SCOPE = "compact-wide-salience-two-host-mini-tp8-pooled-features-v1"


def implementation_sha():
    return digest({"fast": fast.implementation_sha(), "wan": file_digest(__file__),
                   "wire": file_digest(Path(__file__).with_name("inkling_compact_wire.py"))})


class DonorService(fast.Service):
    scope = SCOPE

    def __init__(self, args):
        _require(args.role == "mini" and args.tp == 8 and str(args.directory).startswith("/dev/shm/"),
                 "WAN donor requires dedicated MiniTP8 with local shared memory")
        super().__init__(args)

    def implementation_digest(self):
        return implementation_sha()

    def request(self, route, body, emit):
        _require(route == "/capture" and body["deployment_sha256"] == self.metadata["deployment_sha256"],
                 "invalid WAN donor route/deployment")
        nonce, ids = body["nonce"], body["input_ids"]
        _require(isinstance(nonce, str) and len(nonce) == 32 and all(c in "0123456789abcdef" for c in nonce), "invalid nonce")
        _require(isinstance(ids, list) and 1 < len(ids) < self.maximum
                 and all(type(t) is int and t >= 0 for t in ids), "invalid donor prompt")
        artifact = digest([nonce, "pooled-mini"])
        # Donor-local creation; no receiver path is used on this host.
        arena = PooledArena.create(self.root / artifact, self.info["identity"], base.signature(self.info), ids, body["bins"])
        arena.close()
        return super().request(route, body, emit)

    def payload(self, body):
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "payload donor changed")
        nonce = body["nonce"]
        artifact = digest([nonce, "pooled-mini"])
        _require(body["artifact"] == artifact, "payload nonce/artifact differs")
        arena = PooledArena(self.root / artifact)
        _require(arena.config["prefix_sha256"] == body["input_ids_sha256"], "payload prompt differs")
        return arena, encoded_header(arena, nonce, self.metadata["deployment_sha256"])


def serve(args, service_class=DonorService):
    service = service_class(args)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/ready" else 404)
            self.end_headers()
            self.wfile.write(json.dumps(service.metadata if self.path == "/ready" else {}).encode())

        def do_POST(self):
            arena = None
            sent = False
            try:
                size = int(self.headers["Content-Length"])
                _require(0 < size <= 32 * 1024 * 1024, "donor request body too large")
                body = json.loads(self.rfile.read(size))
                if self.path == "/pooled-payload":
                    arena, header = service.payload(body)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(header) + arena.config["bytes"]))
                    self.end_headers()
                    sent = True
                    self.wfile.write(header)
                    write_payload(arena, self.wfile)
                else:
                    result = service.request(self.path, body, lambda _: None)
                    encoded = json.dumps(result).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    sent = True
                    self.wfile.write(encoded)
            except Exception as exc:
                if not sent:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": repr(exc)}).encode())
                else:
                    self.close_connection = True
            finally:
                if arena is not None:
                    arena.close()

        def log_message(self, *_):
            pass
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


class RemoteMini(base.Client):
    """Loopback endpoint must be an authenticated dedicated SSH WAN forward."""
    def call(self, route, body=None):
        if body is not None:
            body = {**body, "deployment_sha256": self.metadata["deployment_sha256"]}
        encoded = json.dumps(body).encode() if body is not None else None
        started = time.perf_counter()
        request = urllib.request.Request(self.url + route, data=encoded, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=7200) as response:
            raw = response.read()
        self.last_exchange = dict(request_body_bytes=len(encoded) if encoded else 0, response_body_bytes=len(raw),
                                  roundtrip_ms=(time.perf_counter() - started) * 1000,
                                  scope="actual JSON HTTP body bytes and round trip, includes donor compute when /capture")
        return json.loads(raw)

    def capture_into(self, body, arena):
        capture = self.call("/capture", {**body, "bins": arena.config["bins"]})
        control = self.last_exchange
        _require(capture["artifact"] == digest([body["nonce"], "pooled-mini"]), "remote capture artifact differs")
        request_body = dict(nonce=body["nonce"], artifact=capture["artifact"],
                            input_ids_sha256=arena.config["prefix_sha256"], deployment_sha256=self.metadata["deployment_sha256"])
        encoded = json.dumps(request_body).encode()
        request = urllib.request.Request(self.url + "/pooled-payload", data=encoded, headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=7200) as response:
            _require(response.headers.get_content_type() == "application/octet-stream", "expected compact binary response")
            transfer = receive_frame(response, arena, nonce=body["nonce"], deployment=self.metadata["deployment_sha256"],
                                     content_length=int(response.headers["Content-Length"]))
        _require(capture["rank_receipts"] == [arena.ready("source", rank) for rank in range(arena.config["identity"]["world"])]
                 and capture["shared_bytes"] == arena.config["bytes"], "wire and capture RPC proofs differ")
        transfer.update(request_body_bytes=len(encoded), payload_roundtrip_and_verify_ms=(time.perf_counter() - started) * 1000,
                        total_timed_http_request_body_bytes=control["request_body_bytes"] + len(encoded),
                        total_timed_http_response_body_bytes=control["response_body_bytes"] + transfer["received_body_bytes"],
                        encrypted_tcp_bytes=None, encrypted_tcp_bytes_reason="not instrumented; application bytes are measured, not claimed as wire bytes")
        capture.update(transport=transfer, capture_control_transport=control)
        return capture


def capture_remote(mini, body, arena):
    return mini.capture_into(body, arena)


def read_counters(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/counters", timeout=15) as response:
        value = json.load(response)
    _require(type(value.get("pid")) is int and all(type(value.get(k)) is int and value[k] >= 0
             for k in ("bytes_sent", "bytes_received")), "owned SSH counters unavailable")
    return value


def counter_delta(before, after):
    _require(before["pid"] == after["pid"] and all(after[k] >= before[k] for k in ("bytes_sent", "bytes_received")),
             "SSH connection changed or counters decreased")
    return dict(sent=after["bytes_sent"] - before["bytes_sent"], received=after["bytes_received"] - before["bytes_received"],
                scope="actual dedicated SSH encrypted TCP payload; includes lease heartbeats, excludes TCP/IP/link headers",
                before=before, after=after)


def measure_one(job, arm, mini, small, mapper, tokenizer, directory, *, counter_port=None, **kwargs):
    before = read_counters(counter_port) if counter_port else None
    result = fast.measure_one(job, arm, mini, small, mapper, tokenizer, directory,
                              capture_fn=capture_remote, scope=SCOPE, **kwargs)
    result["transfer_scope"] = "actual SSH-forwarded HTTP compact features between distinct hosts; receiver-local shared target state"
    result["cross_host_clock_subtraction"] = False
    if before is not None:
        try:
            result["wan_encrypted_tcp_payload_bytes"] = counter_delta(before, read_counters(counter_port))
        except Exception as exc:
            result["wan_counter_error"] = repr(exc)
    return result


def preflight(mini, small, args):
    _require(mini.metadata["hostname"] != small.metadata["hostname"] == os.uname().nodename,
             "WAN mode requires distinct native donor host and receiver-local coordinator")
    _require(small.metadata["directory"] == str(args.directory) and str(args.directory).startswith("/dev/shm/"),
             "receiver shared memory must be local to coordinator")
    _require(mini.metadata["identity"]["world"] == small.metadata["identity"]["world"] == 8, "ceiling requires MiniTP8 and SmallTP8")
    _require(mini.metadata["implementation_sha256"] == implementation_sha()
             and small.metadata["implementation_sha256"] == fast.implementation_sha(), "WAN/receiver code pins differ")
    _require(mini.metadata["scope"] == SCOPE and small.metadata["scope"] == fast.SCOPE, "wrong resident service roles")
    _require(args.mini_port != args.small_port and len(args.link_description.strip()) >= 16, "explicit operational WAN link description required")
    # Include actual host/placement and declared operational tunnel routing in
    # the immutable deployment snapshot and per-request paired identity.
    mini.metadata["operational_link_description"] = args.link_description


def measure(args):
    def factory(port):
        return RemoteMini(port) if port == args.mini_port else base.Client(port)
    from functools import partial
    measured = partial(measure_one, counter_port=args.counter_port)
    return base.measure(args, mapper_class=fast.ResidentPooled, measure_fn=measured, scope=SCOPE,
                        implementation=implementation_sha, client_class=factory, preflight=preflight)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        base.main(service_class=DonorService, description=__doc__, serve_fn=serve)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["measure"])
    for name in ("inputs", "checkpoint", "tokenizer", "output", "directory"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--mini-port", type=int, required=True, help="receiver loopback port forwarded to donor")
    parser.add_argument("--small-port", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--counter-port", type=int, required=True, help="receiver-local owned SSH TCP observer")
    parser.add_argument("--link-description", required=True)
    measure(parser.parse_args())


if __name__ == "__main__":
    main()
