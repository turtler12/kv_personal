"""Measured cold-prompt compact-wide timing, using resident real Mini/Small.

One Mini full-prompt forward captures both global salience and actual cache.
All synchronous file serialization, checksums, CPU pooling, CUDA projections,
local HTTP and evidence suffix execution are inside ONE client first-token clock.
Only global projection weights are resident. No native Small context is executed
before injection beyond the12-token opening: raw timing charges that opening,
32 virtual slots,and all real evidence on every request.
This first operational path deliberately reports shared-file IO; it is not a
claim of zero-copy handoff. Native Small uses the identical resident deployment.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import statistics
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_compact_memory import compact_job, pool
from kvt_vllm.inkling_online import device_placement, engine_timing, signature
from kvt_vllm.inkling_prefill_clock import clock_domain, prefill_result, projection_plan
from kvt_vllm.inkling_salience import SalienceWorker
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, verify_ranks, wait_capture_receipts
from kvt_vllm.inkling_worker import FORMAT, VERSION, _require
from scripts.inkling_ridge_apply import _check_index, _load_map, _sync

POLICY = dict(slots=32, budget=8192, evidence_fraction=0.5, short_fraction=0.9, protect_literals=True)
SCOPE = "compact-wide-salience-same-host-shared-files-v1"


class CompactSalienceWorker(SalienceWorker):
    allowed_tensor_parallel_worlds = (1, 2, 4, 8)

    def inkling_salience_end(self):
        from vllm.distributed import get_tensor_model_parallel_rank
        return {**super().inkling_salience_end(), "rank": get_tensor_model_parallel_rank()}


def merge_salience(replies):
    _require(bool(replies), "no salience TP results")
    _require(sorted(r["rank"] for r in replies) == list(range(len(replies))), "missing salience TP ranks")
    metadata = [{k: v for k, v in r.items() if k not in {"mass", "rank"}} for r in replies]
    _require(len({digest(m) for m in metadata}) == 1 and len(metadata[0]["visits"]) == 4, "salience geometry/spec differs")
    count = (metadata[0]["end"] - metadata[0]["head"] + 255) // 256
    _require(all(len(r["mass"]) == 4 and all(len(m) == count and all(math.isfinite(v) and v >= 0 for v in m)
                 and abs(sum(m) - 1) < 1e-4 for m in r["mass"]) for r in replies), "invalid salience mass")
    return {**metadata[0], "mass": [[sum(r["mass"][v][i] for r in replies) / len(replies)
                                    for i in range(count)] for v in range(4)]}


def raw_job(uid, ids):
    boundary = dict(input_ids=ids, input_ids_sha256=digest(ids), prompt_sha256=digest(ids),
                    native_head_tokens=12, mapped_context_tokens=len(ids) - 13, native_suffix_tokens=1, prompt_tokens=len(ids))
    return pilot._job(uid, boundary, {"max_tokens": 1, "temperature": 0, "seed": 42}, item_id=uid, messages=[])


def probe_spec(job):
    ids, end = job["boundary"]["input_ids"], job["prefix_length"]
    n = len(ids) - end
    return dict(head=job["boundary"]["native_head_tokens"], end=end, chunk=256, original_ids_sha256=digest(ids),
                q_positions=[end + i for i in sorted(set(range(min(n, 32))) | set(range(max(0, n - 32), n)))])


class ResidentCompact:
    """Same global mean pooling and ridge projection as compact_map, zero head."""
    def __init__(self, checkpoint, mini, small, device):
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        self.mini, self.small = mini, small
        self.target = signature(small)
        self.directory = Path(checkpoint)
        self.index = json.loads((self.directory / "index.json").read_text())
        self.provenance = self.index["run"]["provenance"]
        _check_index(self.directory, self.provenance)
        mapping._provenance(self.provenance, mini["identity"], small["identity"],
                            mapping._layout(signature(mini)), mapping._layout(self.target))
        self.weights = {}
        started = time.perf_counter()
        for key, ref in self.index["maps"].items():
            visit, state = key.split(".")
            if self.target[int(visit)]["window"] is None and state in STATES[:2]:
                value = _load_map(self.directory, self.index, key, ref)
                self.weights[int(visit), state] = (value["metadata"]["map"]["source_visits"], value["W"].to(self.device))
        _require(len(self.weights) == 2 * sum(s["window"] is None for s in self.target), "missing global maps")
        _sync(self.device)
        self.startup_seconds = time.perf_counter() - started
        self.adapter_id = digest(["compact-global-mean-v1", digest(self.index), False])
        self.checkpoint_sha256 = file_digest(self.directory / "index.json")
        self.resident_bytes = sum(w.numel() * w.element_size() for _, w in self.weights.values())

    @torch.inference_mode()
    def translate(self, job, sources, embeddings, heads=None):
        original = job["replay"]["original_boundary"]["input_ids"]
        _, sig, sources = mapping._checked(sources, original)
        head = job["boundary"]["native_head_tokens"]
        if head:
            _, head_sig, heads = mapping._checked(heads, original[:head], expected_identity=self.small["identity"])
            _require(head_sig == self.target, "native opening geometry differs")
        _require(embeddings["info"]["token_hash"] == digest(original) and embeddings["info"]["stride"] == 1
                 and embeddings["info"]["sha256"] == mapping._tensor_digest(embeddings["embeddings"]), "unaligned embeddings")
        bins = job["memory"]["bins"]
        e = pool(embeddings["embeddings"].flatten(1), bins).to(self.device)
        prefix = job["boundary"]["input_ids"][:job["prefix_length"]]
        world, length = self.small["identity"]["world"], len(prefix)
        snapshots = [dict(format=FORMAT, runtime=VERSION, rank=r, world=world, request_id="compact",
                          prefix_length=length, signature=self.target, states=[]) for r in range(world)]
        for visit, spec in enumerate(self.target):
            ks, cs = mapping._start(spec, "cached_k", length), mapping._start(spec, "conv_k", length)
            states = [dict(kv_start=ks, conv_start=cs, groups={}) for _ in range(world)]
            for state in STATES:
                start = ks if state in STATES[:2] else cs
                width = mapping._width(spec, state)
                pred = None
                if (visit, state) in self.weights:
                    neighbors, weights = self.weights[visit, state]
                    _require(neighbors == mapping.source_visits(mapping._layout(sig), mapping._layout(self.target), visit), "source visit mismatch")
                    rows = [pool(env["snapshot"]["states"][v]["groups"][state].flatten(1), bins)
                            for v in neighbors for env in sources]
                    pred = (torch.cat([r.to(self.device) for r in rows] + [e], 1) @ weights).bfloat16().cpu()
                    _require(bool(pred.isfinite().all()), "nonfinite compact projection")
                for rank, output in enumerate(states):
                    value = torch.zeros(length - start, width, dtype=torch.bfloat16)
                    if start < head:
                        value[:head - start].copy_(mapping._slice([heads[rank]], visit, state, start, head, "cpu", replicate=True))
                    if pred is not None:
                        value[head - start:].copy_(pred[:, rank * width:(rank + 1) * width])
                    output["groups"][state] = value.reshape(-1, spec["heads"], spec["head_dim"]) if state in STATES[:2] else value
            for snap, state in zip(snapshots, states, strict=True):
                snap["states"].append(state)
        receipt = dict(format="inkling-compact-global-memory-v1", mapper_sha256=self.adapter_id,
                       source_identity=self.mini["identity"], target_identity=self.small["identity"], memory=job["memory"],
                       target_input_ids_sha256=digest(prefix), source_full_prompt_sha256=digest(original),
                       active_projections=len(self.weights), zero_memory_control=False,
                       source_capture_scope="one full Mini prompt including query; pooled bins exclude query tokens")
        for snapshot in snapshots:
            snapshot["translation"] = receipt
        return [dict(snapshot=s, identity=self.small["identity"], prefix_sha256=digest(prefix)) for s in snapshots], receipt


def implementation_sha():
    names = ("inkling_compact_timing.py", "inkling_compact_memory.py", "inkling_salience.py", "inkling_evidence_replay.py",
             "inkling_pilot.py", "inkling_connector.py", "inkling_worker.py", "inkling_prefill_clock.py")
    return digest({n: file_digest(Path(__file__).with_name(n)) for n in names})


class Service:
    max_chunk_tokens = 1024
    scope = SCOPE

    def configure_settings(self, settings, role):
        if role == "mini":
            settings["worker_extension_cls"] = "kvt_vllm.inkling_compact_timing.CompactSalienceWorker"

    def implementation_digest(self):
        return implementation_sha()

    def verify_target(self, artifact, prefix, ids):
        return verify_ranks(self.root, artifact, self.info["identity"], prefix,
                            digest(ids[:prefix]), self.info["identity"]["world"])

    def __init__(self, args):
        from vllm import LLM
        _require(importlib.metadata.version("vllm") == VERSION, "pinned native runtime required")
        self.role, self.root, self.maximum = args.role, args.directory / args.role, args.max_model_len
        self.root.mkdir(parents=True, exist_ok=True)
        capacity = pilot.prepare_raw([{"id": "capacity", "input_ids": [1, 2]}], kind="latency")
        settings = pilot.engine_kwargs(args, self.root, capacity, max_chunk_tokens=self.max_chunk_tokens)
        settings["kv_cache_memory_bytes"] = args.kv_bytes
        settings["language_model_only"] = True
        self.configure_settings(settings, args.role)
        began = time.perf_counter()
        self.llm = LLM(**settings)
        geometry = self.llm.collective_rpc("inkling_geometry", args=(args.revision,))
        _require(sorted(r["rank"] for r in geometry) == list(range(args.tp)), "incomplete geometry")
        self.info = {k: v for k, v in geometry[0].items() if k != "rank"}
        _require(all({k: v for k, v in r.items() if k != "rank"} == self.info for r in geometry), "inconsistent geometry")
        placements = self.llm.collective_rpc("inkling_placement")
        _require(all(p["actual_enable_prefix_caching"] is False and p["actual_max_model_len"] == self.maximum
                     and p["actual_kv_cache_memory_bytes"] == args.kv_bytes for p in placements), "deployment settings differ")
        self.metadata = dict(scope=self.scope, role=self.role, **self.info, settings=settings, placement=placements,
                             hostname=os.uname().nodename, directory=str(args.directory), startup_seconds=time.perf_counter() - began,
                             implementation_sha256=self.implementation_digest(), instance=uuid.uuid4().hex)
        self.metadata["deployment_sha256"] = digest(self.metadata)
        self.clocks = {}
        atomic_write(self.root / "ready.json", self.metadata)

    def request(self, route, body, emit):
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "service deployment changed")
        nonce = body["nonce"]
        _require(isinstance(nonce, str) and len(nonce) == 32 and all(c in "0123456789abcdef" for c in nonce), "invalid nonce")
        if route == "/begin":
            _require(self.role == "small" and nonce not in self.clocks, "duplicate/invalid receiver clock")
            self.clocks[nonce] = {"start": time.monotonic_ns(), "domain": clock_domain()}
            return {"started": True}
        ids = body["input_ids"]
        _require(isinstance(ids, list) and 1 < len(ids) < self.maximum and all(type(t) is int and t >= 0 for t in ids), "invalid prompt")
        if route == "/head-capture":
            _require(self.role == "small" and len(ids) == 12, "native head must be twelve actual tokens")
            artifact = digest([nonce, "head"])
            _require(not any(self.root.glob(artifact + ".*")), "head artifact already exists")
            pilot.native_generate(self.llm, ids, {}, capture=True, transfer={"inkling_action": "capture", "inkling_artifact": artifact})
            wait_capture_receipts(self.root, artifact, self.info["identity"]["world"])
            ranks = verify_ranks(self.root, artifact, self.info["identity"], len(ids), digest(ids), self.info["identity"]["world"])
            return dict(artifact=artifact, rank_receipts=ranks, native_head_tokens=len(ids), reused=False)
        if route == "/capture":
            _require(self.role == "mini", "source capture role differs")
            artifact = digest([nonce, "mini"])
            _require(not any(self.root.glob(artifact + ".*")), "source artifact already exists")
            if body["probe"] is not None:
                self.llm.collective_rpc("inkling_salience_start", args=(body["probe"],))
            pilot.native_generate(self.llm, ids, {}, capture=True, transfer={"inkling_action": "capture", "inkling_artifact": artifact})
            probe = merge_salience(self.llm.collective_rpc("inkling_salience_end")) if body["probe"] is not None else None
            wait_capture_receipts(self.root, artifact, self.info["identity"]["world"])
            ranks = verify_ranks(self.root, artifact, self.info["identity"], len(ids), digest(ids), self.info["identity"]["world"])
            self.llm.collective_rpc("inkling_embeddings", args=(ids, 1, str(self.root), artifact))
            return dict(artifact=artifact, probe=probe, rank_receipts=ranks, source_prompt_tokens=len(ids))
        _require(route == "/generate" and self.role == "small", "invalid receiver route")
        prefix = body.get("prefix_length", 0)
        artifact = body.get("artifact")
        ranks, transfer = None, None
        if artifact:
            _require(isinstance(prefix, int) and 0 < prefix < len(ids), "invalid injected extent")
            ranks = self.verify_target(artifact, prefix, ids)
            transfer = {"inkling_action": "load", "inkling_artifact": artifact, "inkling_prefix_length": prefix}
        plan = projection_plan(len(ids) - prefix, self.metadata["settings"]["max_num_batched_tokens"])
        clock = self.clocks.pop(nonce)
        clock_error = None
        try:
            self.llm.collective_rpc("inkling_arm_prefill_clock", args=(nonce, plan["computed_prompt_tokens"], plan["expected_projection_calls"]))
        except Exception as exc:
            clock_error = str(exc)
        began, started_ns = time.perf_counter(), time.time_ns()
        result = pilot.native_generate(self.llm, ids, {"temperature": 0, "seed": 42, "max_tokens": 1}, transfer=transfer)
        output = list(result.outputs[0].token_ids)
        _require(len(output) == 1, "one native output token required")
        emit({"event": "token", "token_ids": output, "nonce": nonce})
        timing = engine_timing(result, time.perf_counter() - began)
        loaded = []
        if artifact:
            job = {"boundary": {"input_ids": ids}, "prefix_length": prefix}
            request_id = pilot.loaded_request_id(result, artifact, prefix, len(ids))
            loaded = pilot.verify_loaded(self.root, artifact, ranks, job, request_id, started_ns)
        try:
            records = self.llm.collective_rpc("inkling_read_prefill_clock", args=(nonce,))
            prefill = prefill_result(nonce, clock["start"], clock["domain"], records, self.info["identity"]["world"], plan=plan)
        except Exception as exc:
            prefill = {"prefill_to_logits_ms": None, "reason": str(exc), "basis": "unsupported"}
        if clock_error:
            prefill = {"prefill_to_logits_ms": None, "reason": clock_error, "basis": "unsupported"}
        return dict(token_ids=output, load_receipts=loaded, timing=timing, prefill_timing=prefill,
                    original_prompt_tokens=len(ids), injected_tokens=prefix, native_prompt_tokens=len(ids) - prefix)


def serve(args, service_class=Service):
    service = service_class(args)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/ready" else 404)
            self.end_headers()
            self.wfile.write(json.dumps(service.metadata if self.path == "/ready" else {}).encode())

        def do_POST(self):
            streaming = self.path == "/generate"
            if streaming:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
            def emit(value):
                self.wfile.write(("data: " + json.dumps(value) + "\n\n").encode())
                self.wfile.flush()
            try:
                size = int(self.headers["Content-Length"])
                _require(0 < size < 32 * 1024 * 1024, "request body too large")
                result = service.request(self.path, json.loads(self.rfile.read(size)), emit)
                if streaming:
                    emit({"event": "receipt", "receipt": result})
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps(result).encode())
            except Exception as exc:
                if streaming:
                    emit({"event": "error", "error": repr(exc)})
                else:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": repr(exc)}).encode())

        def log_message(self, *_):
            pass
    print(json.dumps({"ready": True, "role": args.role, "port": args.port}), flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


class Client:
    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}"
        self.metadata = self.call("/ready")

    def call(self, route, body=None):
        if body is not None:
            body = {**body, "deployment_sha256": self.metadata["deployment_sha256"]}
        request = urllib.request.Request(self.url + route, data=json.dumps(body).encode() if body is not None else None,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=7200) as response:
            return json.load(response)

    def generate(self, body, on_token):
        body = {**body, "deployment_sha256": self.metadata["deployment_sha256"]}
        request = urllib.request.Request(self.url + "/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        receipt, seen = None, False
        with urllib.request.urlopen(request, timeout=7200) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                event = json.loads(line[6:])
                _require(event["event"] != "error", event.get("error", "terminal error"))
                if event["event"] == "token":
                    _require(not seen and event["nonce"] == body["nonce"] and len(event["token_ids"]) == 1, "invalid first token")
                    seen = True
                    on_token(event["token_ids"])
                elif event["event"] == "receipt":
                    receipt = event["receipt"]
        _require(seen and receipt is not None, "missing first token/receipt")
        return receipt


def measure_one(job, arm, mini, small, mapper, tokenizer, directory, *, clock=time.perf_counter, begun_nonce=None):
    nonce = begun_nonce or uuid.uuid4().hex
    ids = job["boundary"]["input_ids"]
    result = dict(scope=SCOPE, uid=job["uid"], arm=arm, nonce=nonce, status="error", prompt_tokens=len(ids),
                  original_input_ids_sha256=digest(ids), client_ttft_ms=None, pure_engine_prefill_ms=None,
                  deployment_sha256=digest([mini.metadata, small.metadata, mapper.checkpoint_sha256, POLICY]))
    started = clock()
    try:
        if begun_nonce is None:
            small.call("/begin", {"nonce": nonce})
        body = {"nonce": nonce, "input_ids": ids}
        if arm == "compact-wide":
            head = small.call("/head-capture", {"nonce": nonce, "input_ids": ids[:12]})
            capture = mini.call("/capture", {"nonce": nonce, "input_ids": ids, "probe": probe_spec(job) if job["boundary"]["mapped_context_tokens"] >= 1024 else None})
            actual = compact_job(job, tokenizer, **POLICY, salience=capture["probe"])
            artifact = digest([nonce, "small"])
            sources = mapping.read_envelopes(directory / "mini", capture["artifact"], mini.metadata["identity"], ids)
            embeddings = torch.load(directory / "mini" / (capture["artifact"] + ".embeddings.pt"), weights_only=True, mmap=True, map_location="cpu")
            heads = mapping.read_envelopes(directory / "small", head["artifact"], small.metadata["identity"], ids[:12])
            envelopes, translation = mapper.translate(actual, sources, embeddings, heads)
            saved = mapping.save_translated(directory / "small", artifact, envelopes)
            source_files = list((directory / "mini").glob(capture["artifact"] + ".*"))
            target_files = list((directory / "small").glob(artifact + ".*"))
            result.update(source_artifact_bytes=sum(p.stat().st_size for p in source_files),
                          target_artifact_bytes=sum(p.stat().st_size for p in target_files),
                          transfer_scope="actual same-host shared-file artifacts; bytes are file sizes, not network wire bytes",
                          memory=actual["memory"], compact_input_ids_sha256=actual["boundary"]["input_ids_sha256"],
                          target_prompt_tokens=len(actual["boundary"]["input_ids"]), capture=capture, translation=translation,
                          target_rank_receipts=saved, native_head_capture=head, native_head_amortized=False, mapper_device=str(mapper.device))
            body = {"nonce": nonce, "input_ids": actual["boundary"]["input_ids"], "artifact": artifact, "prefix_length": actual["prefix_length"]}
        else:
            _require(arm == "native-small", "unknown timing arm")
        def first_token(tokens):
            result["client_ttft_ms"] = (clock() - started) * 1000
            result["token_ids"] = tokens
        terminal = small.generate(body, first_token)
        _require(terminal["token_ids"] == result["token_ids"], "terminal receipt token differs")
        result.update(status="ok", terminal=terminal, prefill_to_logits_ms=terminal["prefill_timing"]["prefill_to_logits_ms"])
    except Exception as exc:
        result["error"] = repr(exc)
    result["request_through_receipt_ms"] = (clock() - started) * 1000
    return result


def measure(args, *, mapper_class=ResidentCompact, measure_fn=measure_one, scope=SCOPE,
            implementation=implementation_sha, client_class=Client, preflight=None):
    from tokenizers import Tokenizer
    mini, small = client_class(args.mini_port), client_class(args.small_port)
    if preflight is None:
        _require(mini.metadata["hostname"] == small.metadata["hostname"] == os.uname().nodename
                 and mini.metadata["directory"] == small.metadata["directory"] == str(args.directory), "same-host store differs")
        _require(mini.metadata["implementation_sha256"] == small.metadata["implementation_sha256"] == implementation(), "implementation differs")
    else:
        preflight(mini, small, args)
    rows = [json.loads(line) for line in args.inputs.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if len(r["input_ids"]) == args.length]
    _require(len(rows) == 3 and len({r["id"] for r in rows}) == 3, "exact three frozen length IDs required")
    _require(all(args.length < c.metadata["settings"]["max_model_len"] for c in (mini, small)), "profile capacity insufficient")
    _require(not args.output.exists(), "measurement output must be fresh; no repeated successful cases")
    args.output.mkdir(parents=True)
    mapper = mapper_class(args.checkpoint, mini.metadata, small.metadata, args.device)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    atomic_write(args.output / "deployment.json", dict(mini=mini.metadata, small=small.metadata, policy=POLICY,
        mapper_resident_bytes=mapper.resident_bytes, mapper_placement=device_placement(args.device),
        checkpoint_sha256=mapper.checkpoint_sha256, implementation_sha256=implementation(),
        mapper_startup_seconds=mapper.startup_seconds, input_file_sha256=file_digest(args.inputs)))
    attempts = []
    for row in sorted(rows, key=lambda r: r["id"]):
        job = raw_job(row["id"], row["input_ids"])
        for arm in ("native-small", "compact-wide"):
            reserve = args.output / (digest([row["id"], arm]) + ".intent.json")
            with reserve.open("x") as stream:
                json.dump({"uid": row["id"], "arm": arm, "input_ids_sha256": digest(row["input_ids"])}, stream)
            result = measure_fn(job, arm, mini, small, mapper, tokenizer, args.directory)
            atomic_write(args.output / (result["nonce"] + ".json"), result)
            attempts.append(result)
            print(json.dumps({k: result.get(k) for k in ("uid", "arm", "status", "client_ttft_ms", "error")}), flush=True)
    summaries = {arm: {"attempts": sum(r["arm"] == arm for r in attempts),
                      "successful": sum(r["arm"] == arm and r["status"] == "ok" for r in attempts),
                      "median_client_ttft_ms": statistics.median(values) if (values := [r["client_ttft_ms"] for r in attempts
                          if r["arm"] == arm and r["status"] == "ok"]) else None} for arm in ("native-small", "compact-wide")}
    pairs = []
    for row in rows:
        a = {r["arm"]: r for r in attempts if r["uid"] == row["id"] and r["status"] == "ok"}
        if len(a) == 2:
            pairs.append(dict(uid=row["id"], original_input_ids_sha256=digest(row["input_ids"]),
                              native_over_compact_client_ttft=a["native-small"]["client_ttft_ms"] / a["compact-wide"]["client_ttft_ms"]))
    atomic_write(args.output / "summary.json", dict(scope=scope, context_tokens=args.length, arms=summaries, paired=pairs,
        timing_scope="one client clock from before donor work to actual Small streamed first token; files/CPU/CUDA/transport included",
        target_semantics="compressed virtual memory + verbatim evidence; not the original full target context",
        pure_engine_prefill_ms=None, startup_excluded=True))


def main(service_class=Service, measure_fn=measure, description=__doc__, serve_fn=serve):
    p = argparse.ArgumentParser(description=description)
    sub = p.add_subparsers(dest="command", required=True)
    native = sub.add_parser("serve")
    native.add_argument("--role", choices=["mini", "small"], required=True)
    native.add_argument("--model", required=True)
    native.add_argument("--revision", required=True)
    native.add_argument("--tp", type=int, required=True)
    native.add_argument("--max-model-len", type=int, required=True)
    native.add_argument("--kv-bytes", type=int, required=True)
    native.add_argument("--batch-tokens", type=int, default=1024)
    native.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    native.add_argument("--engine-config", type=Path)
    native.add_argument("--port", type=int, required=True)
    bench = sub.add_parser("measure")
    for key in ("inputs", "checkpoint", "tokenizer", "output"):
        bench.add_argument("--" + key, type=Path, required=True)
    bench.add_argument("--length", type=int, required=True)
    bench.add_argument("--mini-port", type=int, default=18630)
    bench.add_argument("--small-port", type=int, default=18631)
    bench.add_argument("--device", default="cuda:0")
    for command in (native, bench):
        command.add_argument("--directory", type=Path, required=True)
    args = p.parse_args()
    serve_fn(args, service_class) if args.command == "serve" else measure_fn(args)


if __name__ == "__main__":
    main()
