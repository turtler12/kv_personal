"""Full-position fixed-tail transfer over trusted same-host shared memory.

Retains the full six-state ridge mapping and fresh native opening. Model/mapper
startup is excluded, while allocation, capture, copies, mapping and first-token
delivery are included. Optional reference checks run after the timed request.
"""

import argparse
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_map as mapping
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_live import Arena, LiveMapper
from kvt_vllm.inkling_live_rpc import WORKER_EXTENSION
from kvt_vllm.inkling_online import signature
from kvt_vllm.inkling_training import REPLICAS, STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_ridge_apply import ResidentRidge, _sync

SCOPE = "full-state-fixed-tail-shared-v1"


def implementation_digest():
    return digest(
        {
            n: file_digest(Path(__file__).with_name(n))
            for n in (
                "inkling_fixed_tail_fast.py",
                "inkling_fixed_tail_fast_rpc.py",
                "inkling_live.py",
                "inkling_live_connector.py",
                "inkling_live_rpc.py",
                "inkling_compact_timing.py",
                "inkling_map.py",
                "inkling_worker.py",
            )
        }
    )


class Service(base.Service):
    scope = SCOPE
    arena_class = Arena

    def implementation_digest(self):
        return implementation_digest()

    def configure_settings(self, settings, role):
        settings["worker_extension_cls"] = (
            "kvt_vllm.inkling_fixed_tail_fast_rpc.FastEmbeddingWorker" if role == "mini" else WORKER_EXTENSION
        )
        settings["kv_transfer_config"].update(
            kv_connector="InklingLiveConnector", kv_connector_module_path="kvt_vllm.inkling_live_connector"
        )

    def verify_target(self, artifact, prefix, ids):
        arena = self.arena_class(self.root / artifact)
        try:
            _require(
                arena.config["target"]["identity"] == self.info["identity"]
                and arena.config["length"] == prefix
                and arena.config["prefix_sha256"] == digest(ids[:prefix]),
                "shared target identity differs",
            )
            return [
                {**arena.ready("target", r), "identity": self.info["identity"]}
                for r in range(self.info["identity"]["world"])
            ]
        finally:
            arena.close()

    def request(self, route, body, emit):
        if route == "/native-mini":
            _require(
                self.role == "mini" and body["deployment_sha256"] == self.metadata["deployment_sha256"],
                "native Mini deployment differs",
            )
            ids = body["input_ids"]
            _require(
                isinstance(ids, list)
                and 1 < len(ids) < self.maximum
                and all(type(token) is int and token >= 0 for token in ids),
                "invalid native Mini prompt",
            )
            result = pilot.native_generate(self.llm, ids, {"temperature": 0, "seed": 42, "max_tokens": 1})
            tokens = list(result.outputs[0].token_ids)
            _require(len(tokens) == 1, "native Mini must emit one token")
            return dict(
                token_ids=tokens,
                original_input_ids_sha256=digest(ids),
                prompt_tokens=len(ids),
                capture_performed=False,
                generation=dict(temperature=0, seed=42, max_tokens=1),
            )
        if route == "/quality":
            from kvt_vllm.inkling_fixed_tail_quality import quality_request

            return quality_request(self, body)
        if route not in {"/capture", "/head-capture"}:
            return super().request(route, body, emit)
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "deployment differs")
        ids, artifact = body["input_ids"], body["artifact"]
        _require(
            route == "/capture"
            and self.role == "mini"
            or route == "/head-capture"
            and self.role == "small"
            and len(ids) == 12,
            "invalid capture role/extent",
        )
        arena = self.arena_class(self.root / artifact)
        try:
            _require(
                arena.config["source"]["identity"] == self.info["identity"]
                and arena.config["prefix_sha256"] == digest(ids),
                "source identity differs",
            )
            result = pilot.native_generate(
                self.llm, ids, {}, capture=True, transfer={"inkling_action": "capture", "inkling_artifact": artifact}
            )
            deadline = time.monotonic() + 120
            world = self.info["identity"]["world"]
            while not all((arena.directory / f"source.{r}.ready.json").exists() for r in range(world)):
                _require(time.monotonic() < deadline, "shared capture timed out")
                time.sleep(0.001)
            if self.role == "mini":
                replies = self.llm.collective_rpc("inkling_live_embeddings", args=(ids, str(self.root), artifact))
                _require(
                    sorted(r["rank"] for r in replies) == list(range(world))
                    and all(r["generation"] == arena.config["generation"] for r in replies),
                    "embedding generation differs",
                )
            return dict(
                artifact=artifact,
                generation=arena.config["generation"],
                request_id=result.request_id,
                rank_receipts=[arena.ready("source", r) for r in range(world)],
            )
        finally:
            arena.close()


class FastMapper(LiveMapper):
    weight_dtypes = (torch.float32, torch.bfloat16)

    @torch.inference_mode()
    def run_head(self, request_id, heads, head_length):
        arena, device = self.arena, self.resident.device
        sources = arena.envelopes("source")
        arena.ready("embeddings")
        embeddings = arena.tensor("embeddings")
        _require(
            bool((embeddings[0, 1] == 0).all()) and torch.equal(embeddings[1:, 1], embeddings[:-1, 0]),
            "unaligned embeddings",
        )
        # Move each source feature to the mapper once, then reuse both neighbor visits.
        features = {}
        for _visit, name, neighbors, _, _, _ in self.plans:
            for neighbor in neighbors:
                key = neighbor, name
                if key in features:
                    continue
                rows = [s["snapshot"]["states"][neighbor]["groups"][name].flatten(1) for s in sources]
                if name in REPLICAS:
                    _require(all(torch.equal(rows[0], r) for r in rows[1:]), "hidden replicas differ")
                    rows = rows[:1]
                features[key] = torch.cat(rows, dim=1).to(device)
        embedding_gpu = embeddings.flatten(1).to(device)
        world, length = arena.config["target"]["identity"]["world"], arena.config["length"]
        for rank in range(world):
            arena.claim("target", rank)
        finite = torch.ones((), dtype=torch.bool, device=device)
        for visit, name, neighbors, weights, begin, width in self.plans:
            outputs = [arena.tensor(f"target/{r}/{visit}/{name}").flatten(1) for r in range(world)]
            if begin < head_length:
                for rank, output in enumerate(outputs):
                    output[: head_length - begin].copy_(
                        mapping._slice([heads[rank]], visit, name, begin, head_length, "cpu", replicate=True)
                    )
            mapped_begin = max(begin, head_length)
            for offset in range(mapped_begin, length, self.batch_rows):
                stop = min(length, offset + self.batch_rows)
                rows = []
                for neighbor in neighbors:
                    origin = sources[0]["snapshot"]["states"][neighbor][
                        "kv_start" if name in STATES[:2] else "conv_start"
                    ]
                    rows.append(features[neighbor, name][offset - origin : stop - origin])
                rows.append(embedding_gpu[offset:stop])
                x = torch.cat(rows, dim=-1).to(weights.dtype)
                prediction = (x @ weights).to(torch.bfloat16)
                finite.logical_and_(x.isfinite().all() & prediction.isfinite().all())
                # A single contiguous device-to-host copy serves every target rank.
                cpu = prediction.cpu()
                for rank, output in enumerate(outputs):
                    part = cpu if name in REPLICAS else cpu[:, rank * width : (rank + 1) * width]
                    output[offset - begin : stop - begin].copy_(part)
        _require(bool(finite), "nonfinite mapped state")
        _sync(device)
        for rank in range(world):
            arena.publish("target", rank, request_id)
        return dict(
            scope=SCOPE,
            native_head_tokens=head_length,
            mapped_context_tokens=length - head_length,
            positions_preserved=True,
            all_six_state_groups=True,
            tensor_serialization=False,
            tensor_hashing=False,
            matmul_precision=torch.get_float32_matmul_precision(),
            batch_rows=self.batch_rows,
            weight_dtypes=sorted({str(plan[3].dtype) for plan in self.plans}),
        )


def create_arena(path, mini, small, ids):
    return Arena.create(
        path,
        source_identity=mini["identity"],
        source_signature=signature(mini),
        target_identity=small["identity"],
        target_signature=signature(small),
        length=len(ids),
        prefix_sha256=digest(ids),
    )


def reference_check(mapper, arena, heads, ids, head):
    embeddings = arena.tensor("embeddings")
    bundle = dict(
        identity=arena.config["source"]["identity"],
        embeddings=embeddings,
        info=dict(
            token_hash=digest(ids), stride=1, shape=list(embeddings.shape), sha256=mapping._tensor_digest(embeddings)
        ),
    )
    expected, _ = mapping.translate(
        mapper,
        arena.envelopes("source"),
        provenance=mapper.index["run"]["provenance"],
        source_input_ids=ids,
        target_input_ids=ids,
        embedding_bundle=bundle,
        target_identity=arena.config["target"]["identity"],
        target_signature=signature(arena.config["target"]),
        head_input_ids=ids[:head],
        heads=heads,
        batch_rows=512,
    )
    squared, energy, different, elements, maximum = 0.0, 0.0, 0, 0, 0.0
    for left, right in zip(expected, arena.envelopes("target"), strict=True):
        for a, b in zip(left["snapshot"]["states"], right["snapshot"]["states"], strict=True):
            for state in STATES:
                x, y = a["groups"][state].float().cpu(), b["groups"][state].float().cpu()
                d = x - y
                squared += float(d.square().sum())
                energy += float(x.square().sum())
                different += int((d != 0).sum())
                elements += d.numel()
                maximum = max(maximum, float(d.abs().max()))
    return dict(
        elements=elements,
        differing_elements=different,
        relative_rmse=(squared / max(energy, 1e-30)) ** 0.5,
        maximum_absolute_error=maximum,
        same_weights=True,
        timed=False,
    )


@torch.inference_mode()
def measure(
    args,
    *,
    create=create_arena,
    mapper_class=FastMapper,
    implementation=implementation_digest,
    scope=SCOPE,
    resident_class=ResidentRidge,
):
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    _require(mini.metadata["hostname"] == small.metadata["hostname"] == os.uname().nodename, "same host required")
    _require(
        mini.metadata["implementation_sha256"] == small.metadata["implementation_sha256"] == implementation(),
        "service version differs",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(args.plan.read_text())
    provenance = json.loads((args.checkpoint / "index.json").read_text())["run"]["provenance"]
    torch.set_float32_matmul_precision(args.precision)
    with resident_class(args.checkpoint, provenance, device=args.device) as resident:
        atomic_write(
            args.output / "deployment.json",
            dict(
                mini=mini.metadata,
                small=small.metadata,
                mapper_index_sha256=file_digest(args.checkpoint / "index.json"),
                weight_dtypes=sorted({str(entry[3].dtype) for entry in resident._entries}),
                resident_ridge_bytes=resident.resident_bytes,
                precision=args.precision,
                batch_rows=args.batch_rows,
                scope=scope,
                resident_weight_bytes=resident.resident_bytes,
                startup_excluded=True,
                allocation_included=True,
            ),
        )
        records = []
        for job in plan["items"]:
            ids = job["boundary"]["input_ids"]
            head = job["boundary"]["native_head_tokens"]
            end = job["prefix_length"]
            _require(head == 12 and head < end < len(ids), "invalid job")
            for arm in ("native-small", "mapped"):
                nonce = uuid.uuid4().hex
                phases = {}
                arenas = []
                row = dict(
                    uid=job["uid"],
                    arm=arm,
                    status="error",
                    nonce=nonce,
                    prompt_tokens=len(ids),
                    original_input_ids_sha256=digest(ids),
                    phases_ms=phases,
                    native_tail_tokens=len(ids) - end,
                )
                started = checkpoint = time.perf_counter()

                def phase(name, phases=phases):
                    nonlocal checkpoint
                    now = time.perf_counter()
                    phases[name] = (now - checkpoint) * 1000
                    checkpoint = now

                try:
                    small.call("/begin", dict(nonce=nonce))
                    phase("receiver_clock")
                    body = dict(nonce=nonce, input_ids=ids)
                    if arm == "mapped":
                        artifact = digest([nonce, "full-shared"])
                        h_artifact = digest([nonce, "head-shared"])
                        arena = create(args.directory / "small" / artifact, mini.metadata, small.metadata, ids[:end])
                        arenas.append(arena)
                        (args.directory / "mini" / artifact).symlink_to(arena.directory)
                        h_arena = create(
                            args.directory / "small" / h_artifact, small.metadata, small.metadata, ids[:head]
                        )
                        arenas.append(h_arena)
                        mapper = mapper_class(resident, arena, provenance=provenance, batch_rows=args.batch_rows)
                        phase("arena_allocation")
                        small.call("/head-capture", dict(nonce=nonce, input_ids=ids[:head], artifact=h_artifact))
                        phase("native_head_capture")
                        captured = mini.call("/capture", dict(nonce=nonce, input_ids=ids[:end], artifact=artifact))
                        if "donor_step_trace" in captured:
                            row["donor_step_trace"] = captured["donor_step_trace"]
                        phase("mini_capture_embeddings")
                        heads = h_arena.envelopes("source")
                        row["translation"] = mapper.run_head(artifact, heads, head)
                        phase("map_and_handoff")
                        body.update(artifact=artifact, prefix_length=end)

                    def first(tokens, row=row, started=started):
                        row.update(client_ttft_ms=(time.perf_counter() - started) * 1000, token_ids=tokens)
                        phase("receiver_to_first_token")

                    terminal = small.generate(body, first)
                    _require(terminal["token_ids"] == row["token_ids"], "token receipt differs")
                    injected = end if arm == "mapped" else 0
                    _require(
                        terminal["original_prompt_tokens"] == len(ids)
                        and terminal["injected_tokens"] == injected
                        and terminal["native_prompt_tokens"] == len(ids) - injected,
                        "terminal prompt accounting differs",
                    )
                    expected = set(range(small.metadata["identity"]["world"])) if injected else set()
                    receipts = terminal["load_receipts"]
                    _require(
                        len(receipts) == len(expected) and {r["rank"] for r in receipts} == expected,
                        "invalid receiver load receipts",
                    )
                    row.update(status="ok", terminal=terminal)
                    if arm == "mapped" and args.verify:
                        row["reference_check"] = reference_check(resident, arena, heads, ids[:end], head)
                except Exception as exc:
                    row.update(status="error", error=repr(exc))
                finally:
                    heads = None
                    mapper = None
                    for arena in arenas:
                        path = arena.directory
                        arena.close()
                        shutil.rmtree(path)
                    if arm == "mapped":
                        (args.directory / "mini" / digest([nonce, "full-shared"])).unlink(missing_ok=True)
                atomic_write(args.output / (nonce + ".json"), row)
                records.append(row)
                print(
                    json.dumps(
                        {k: row.get(k) for k in ("uid", "arm", "status", "client_ttft_ms", "reference_check", "error")}
                    ),
                    flush=True,
                )
        atomic_write(args.output / "summary.json", dict(scope=scope, records=records))


def main(*, service=Service, measurement=measure):
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        return base.main(service_class=service, description=__doc__)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["measure"])
    for name in ("plan", "directory", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mini-port", type=int, default=19630)
    p.add_argument("--small-port", type=int, default=19631)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-rows", type=int, default=4096)
    p.add_argument("--precision", choices=["highest", "high", "medium"], default="highest")
    p.add_argument("--verify", action="store_true")
    measurement(p.parse_args())


if __name__ == "__main__":
    main()
