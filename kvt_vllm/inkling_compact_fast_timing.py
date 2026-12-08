"""GPU-pooled same-host compact-wide timing; shared payload, resident mapper.

Uses the identical frozen wide policy and original cold first-token clock as
inkling_compact_timing. Native source tensor bytes never serialize to disk.
Small's 12-token opening is freshly charged. Native global K/V pooling is FP32
on the source GPU; its reduction order may differ from the CPU reference.
All pooled GPU→shared-host→mapper-GPU and target host→GPU copies are timed.
"""
from __future__ import annotations

import time
import uuid
from contextlib import ExitStack
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_compact_memory import compact_job
from kvt_vllm.inkling_compact_shared import PooledArena
from kvt_vllm.inkling_live import Arena
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require

SCOPE = "compact-wide-salience-same-host-gpu-pooled-shared-memory-v1"


def implementation_sha():
    files = ("inkling_compact_fast_timing.py", "inkling_compact_shared.py", "inkling_compact_shared_rpc.py",
             "inkling_compact_shared_connector.py", "inkling_live.py", "inkling_live_connector.py")
    return digest({"baseline": base.implementation_sha(), **{n: file_digest(Path(__file__).with_name(n)) for n in files}})


def planned_bins(job, tokenizer):
    """Long bins precede salience; short literal-protection uses the real policy."""
    head, end = job["boundary"]["native_head_tokens"], job["prefix_length"]
    if end - head < 1024:
        return compact_job(job, tokenizer, **base.POLICY)["memory"]["bins"]
    count = min(base.POLICY["slots"], max(1, (end - head) // 16))
    edges = [head + (end - head) * i // count for i in range(count + 1)]
    return [[a, b] for a, b in zip(edges[:-1], edges[1:], strict=True)]


class ResidentPooled(base.ResidentCompact):
    def source_neighbors(self, visit):
        return base.mapping.source_visits(base.mapping._layout(base.signature(self.mini)),
                                          base.mapping._layout(self.target), visit)

    @torch.inference_mode()
    def translate_pooled(self, job, source, heads, directory):
        ids = job["replay"]["original_boundary"]["input_ids"]
        bins, head = job["memory"]["bins"], job["boundary"]["native_head_tokens"]
        source.verified(self.mini["identity"], base.signature(self.mini), ids, bins)
        if head:
            _, signature, heads = base.mapping._checked(heads, ids[:head], expected_identity=self.small["identity"])
            _require(signature == self.target, "native opening geometry differs")
        # Stage each compact feature once; repeated neighbor use stays on GPU.
        features = {key: source.tensor(key).to(self.device) for key in source.slots}
        _require(all(bool(value.isfinite().all()) for value in features.values()), "nonfinite pooled feature")
        prefix = job["boundary"]["input_ids"][:job["prefix_length"]]
        target = Arena.create(directory, source_identity=self.small["identity"], source_signature=self.target,
                              target_identity=self.small["identity"], target_signature=self.target,
                              length=len(prefix), prefix_sha256=digest(prefix))
        world = self.small["identity"]["world"]
        for rank in range(world):
            target.claim("target", rank)
        for visit, spec in enumerate(self.target):
            for state in STATES:
                start, width = base.mapping._start(spec, state, len(prefix)), base.mapping._width(spec, state)
                pred = None
                if (visit, state) in self.weights:
                    neighbors, weights = self.weights[visit, state]
                    _require(neighbors == self.source_neighbors(visit), "source visit mismatch")
                    rows = [features[f"source/{rank}/{v}/{state}"] for v in neighbors
                            for rank in range(self.mini["identity"]["world"])]
                    pred = (torch.cat(rows + [features["embeddings"]], 1) @ weights).bfloat16().cpu()
                    _require(bool(pred.isfinite().all()), "nonfinite compact projection")
                for rank in range(world):
                    value = target.tensor(f"target/{rank}/{visit}/{state}").flatten(1)
                    value.zero_()
                    if start < head:
                        value[:head - start].copy_(base.mapping._slice([heads[rank]], visit, state, start, head, "cpu", replicate=True))
                    if pred is not None:
                        value[head - start:].copy_(pred[:, rank * width:(rank + 1) * width])
        del value
        for rank in range(world):
            target.publish("target", rank, source.config["generation"])
        return target, dict(format=SCOPE, mapper_sha256=self.adapter_id, source_identity=self.mini["identity"],
            target_identity=self.small["identity"], memory=job["memory"], source_full_prompt_sha256=digest(ids),
            target_input_ids_sha256=digest(prefix), active_projections=len(self.weights), zero_memory_control=False,
            source_capture_scope="actual native global K/V pooled on GPU before HMA pages released",
            pooled_dtype="float32", reduction_device="source GPU", target_storage_dtype="bfloat16",
            tensor_serialization=False, tensor_hashing=False, source_generation=source.config["generation"],
            target_generation=target.config["generation"])


class Service(base.Service):
    scope = SCOPE

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        connector = settings["kv_transfer_config"]
        connector["kv_connector_module_path"] = "kvt_vllm.inkling_compact_shared_connector"
        connector["kv_connector"] = "CompactSourceConnector" if role == "mini" else "CompactTargetConnector"
        if role == "mini":
            settings["worker_extension_cls"] = "kvt_vllm.inkling_compact_shared_rpc.CompactSharedWorker"

    def implementation_digest(self):
        return implementation_sha()

    def verify_target(self, artifact, prefix, ids):
        arena = Arena(self.root / artifact)
        try:
            _require(arena.config["target"]["identity"] == self.info["identity"] and arena.config["length"] == prefix
                     and arena.config["prefix_sha256"] == digest(ids[:prefix]), "compact target provenance differs")
            return [{**arena.ready("target", rank), "identity": self.info["identity"]}
                    for rank in range(self.info["identity"]["world"])]
        finally:
            arena.close()

    def request(self, route, body, emit):
        if route != "/capture":
            return super().request(route, body, emit)
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"] and self.role == "mini", "source deployment differs")
        nonce, ids = body["nonce"], body["input_ids"]
        _require(isinstance(nonce, str) and len(nonce) == 32 and all(c in "0123456789abcdef" for c in nonce), "invalid nonce")
        _require(isinstance(ids, list) and 1 < len(ids) < self.maximum and all(type(t) is int and t >= 0 for t in ids), "invalid prompt")
        artifact = digest([nonce, "pooled-mini"])
        arena = PooledArena(self.root / artifact)
        _require(arena.config["identity"] == self.info["identity"] and arena.config["prefix_sha256"] == digest(ids)
                 and arena.config["length"] == len(ids), "pooled request differs")
        if body["probe"] is not None:
            self.llm.collective_rpc("inkling_salience_start", args=(body["probe"],))
        base.pilot.native_generate(self.llm, ids, {}, capture=True,
                                   transfer={"inkling_action": "capture", "inkling_artifact": artifact})
        probe = base.merge_salience(self.llm.collective_rpc("inkling_salience_end")) if body["probe"] is not None else None
        deadline = time.monotonic() + 300
        while not all((arena.directory / f"source.{rank}.ready.json").exists() for rank in range(self.info["identity"]["world"])):
            _require(time.monotonic() < deadline, "pooled capture timeout")
            time.sleep(0.01)
        embeddings = self.llm.collective_rpc("inkling_compact_embeddings", args=(ids, str(self.root), artifact))
        _require(sorted(r["rank"] for r in embeddings) == list(range(self.info["identity"]["world"]))
                 and all(r["generation"] == arena.config["generation"] for r in embeddings), "incomplete pooled embedding TP")
        receipts = arena.verified(self.info["identity"], base.signature(self.info), ids, arena.config["bins"])
        result = dict(artifact=artifact, probe=probe, rank_receipts=receipts, source_prompt_tokens=len(ids),
                      embedding_receipts=embeddings, shared_bytes=arena.config["bytes"], pooled_rows=len(arena.config["bins"]))
        arena.close()
        return result


def measure_one(job, arm, mini, small, mapper, tokenizer, directory, *, clock=time.perf_counter,
                job_transform=None, scope=SCOPE, evidence_policy=None, capture_fn=None, source_visits=None, route_after_capture=None,
                head_capture_fn=None, head_context=None):
    if arm == "native-small":
        result = base.measure_one(job, arm, mini, small, mapper, tokenizer, directory, clock=clock)
        result["scope"] = scope
        if evidence_policy is not None:
            result["evidence_policy"] = evidence_policy
            result["deployment_sha256"] = digest([result["deployment_sha256"], evidence_policy])
        return result
    _require(arm == "compact-wide", "unknown fast timing arm")
    ids, nonce = job["boundary"]["input_ids"], uuid.uuid4().hex
    source, target = None, None
    result = dict(scope=scope, uid=job["uid"], arm=arm, nonce=nonce, status="error", prompt_tokens=len(ids),
                  original_input_ids_sha256=digest(ids), client_ttft_ms=None, pure_engine_prefill_ms=None,
                  deployment_sha256=digest([mini.metadata, small.metadata, mapper.checkpoint_sha256, base.POLICY]))
    if evidence_policy is not None:
        result["evidence_policy"] = evidence_policy
        result["deployment_sha256"] = digest([result["deployment_sha256"], evidence_policy])
    started = clock()
    last_phase = started
    phases = result["stage_wall_ms"] = {}
    result["stage_timing_scope"] = "disjoint client wall intervals through first token; synchronous calls include RPC, CPU and CUDA work; not kernel timers"
    contexts = ExitStack()
    def phase(name):
        nonlocal last_phase
        now = clock()
        phases[name] = phases.get(name, 0.0) + (now - last_phase) * 1000
        last_phase = now
        return now
    def fresh_head():
        return (head_capture_fn(small, nonce, ids[:12], directory) if head_capture_fn else
                small.call("/head-capture", {"nonce": nonce, "input_ids": ids[:12]}))
    try:
        small.call("/begin", {"nonce": nonce})
        bins = planned_bins(job, tokenizer)
        artifact = digest([nonce, "pooled-mini"])
        source = PooledArena.create(directory / "mini" / artifact, mini.metadata["identity"], base.signature(mini.metadata), ids, bins, global_visits=source_visits)
        phase("setup")
        head = None if route_after_capture else fresh_head()
        phase("head_capture")
        capture_body = {"nonce": nonce, "input_ids": ids,
                        "probe": base.probe_spec(job) if job["boundary"]["mapped_context_tokens"] >= 1024 else None}
        capture = capture_fn(mini, capture_body, source) if capture_fn else mini.call("/capture", capture_body)
        phase("donor_capture")
        actual = compact_job(job, tokenizer, **base.POLICY, salience=capture["probe"])
        if route_after_capture is not None:
            route, features = route_after_capture(actual, capture["probe"])
            result.update(route=route, route_features=features, donor_prefill_performed=True)
            if route == "native_fallback":
                phase("selector")
                def first_native(tokens):
                    first_at = phase("receiver_to_first_token")
                    result.update(client_ttft_ms=(first_at - started) * 1000, token_ids=tokens)
                terminal = small.generate(dict(nonce=nonce, input_ids=ids), first_native)
                _require(terminal["token_ids"] == result["token_ids"], "fallback token differs")
                result.update(status="ok", terminal=terminal, capture=capture, target_prompt_tokens=len(ids),
                              prefill_to_logits_ms=terminal["prefill_timing"]["prefill_to_logits_ms"],
                              request_through_receipt_ms=(clock() - started) * 1000)
                return result
            _require(route == "transfer", "unknown route")
            phase("selector")
            head = fresh_head()
            phase("head_capture")
        if job_transform is not None:
            actual = job_transform(actual, capture["probe"], tokenizer)
        _require(actual["memory"]["bins"] == bins and capture["artifact"] == artifact, "capture/selection bins changed")
        phase("selector")
        heads = (contexts.enter_context(head_context(small, head, ids[:12], directory)) if head_context else
                 base.mapping.read_envelopes(directory / "small", head["artifact"], small.metadata["identity"], ids[:12]))
        phase("head_read")
        target_artifact = digest([nonce, "shared-small"])
        mapping_started = clock()
        target, translation = mapper.translate_pooled(actual, source, heads, directory / "small" / target_artifact)
        result.update(mapping_wall_ms=(clock() - mapping_started) * 1000, source_payload_bytes=source.config["bytes"],
                      target_arena_bytes=target.config["bytes"], transfer_scope="same-host FP32 pooled mmap and BF16 target mmap; copies timed",
                      memory=actual["memory"], coverage=actual.get("coverage"), compact_input_ids_sha256=actual["boundary"]["input_ids_sha256"],
                      target_prompt_tokens=len(actual["boundary"]["input_ids"]), capture=capture, translation=translation,
                      native_head_capture=head, native_head_amortized=False, mapper_device=str(mapper.device),
                      source_arena_config=source.config, target_arena_config=target.config)
        phase("mapper_and_target_handoff")
        def first_token(tokens):
            first_at = phase("receiver_to_first_token")
            result["client_ttft_ms"] = (first_at - started) * 1000
            result["token_ids"] = tokens
        terminal = small.generate(dict(nonce=nonce, input_ids=actual["boundary"]["input_ids"],
                                       artifact=target_artifact, prefix_length=actual["prefix_length"]), first_token)
        _require(terminal["token_ids"] == result["token_ids"], "terminal receipt token differs")
        result.update(status="ok", terminal=terminal, prefill_to_logits_ms=terminal["prefill_timing"]["prefill_to_logits_ms"])
    except Exception as exc:
        result["error"] = repr(exc)
    finally:
        heads = None
        contexts.close()
        for arena in (source, target):
            if arena is not None:
                arena.close()
    result["request_through_receipt_ms"] = (clock() - started) * 1000
    return result


def measure(args):
    _require(str(args.directory).startswith("/dev/shm/"), "fast backend requires same-host /dev/shm storage")
    return base.measure(args, mapper_class=ResidentPooled, measure_fn=measure_one, scope=SCOPE, implementation=implementation_sha)


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
