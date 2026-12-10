"""Audit serial versus overlapping capture by hashing every translated BF16 byte.

Client only: uses existing device services without changing their implementation.
Hashing and one-token receiver checks are untimed and make no quality claim.
"""

import argparse
import hashlib
import json
import os
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_fixed_tail_device as device
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_live import _slots
from kvt_vllm.inkling_overlap_timing import timed_call
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require

CANARY_PLAN_SHA256 = "7700e9160dfa3605b017eb5cbf7296f6fec20a199e4fb864bd716aa90cbd32f6"


def capture_pair(pool, mini, small, donor_body, head_body, *, concurrent):
    """Neither request may outlive its arena, including failed submissions/RPCs."""
    if not concurrent:
        timed_call(small, "/head-capture", head_body)
        return timed_call(mini, "/capture", donor_body)[0]
    futures = []
    try:
        futures.append(pool.submit(timed_call, mini, "/capture", donor_body))
        futures.append(pool.submit(timed_call, small, "/head-capture", head_body))
    finally:
        wait(futures)
    donor, _ = futures[0].result()
    futures[1].result()
    return donor


def validate_trace(reply, world, length, depth):
    _require(depth == 24, "this audit requires the existing instrumented 24-visit donor")
    traces = reply.get("donor_step_trace")
    _require(isinstance(traces, list) and len(traces) == world, "missing donor rank traces")
    for trace in traces:
        _require(
            isinstance(trace, list)
            and bool(trace)
            and all(type(s.get("tokens")) is int and s["tokens"] > 0 and s.get("visits") == depth for s in trace)
            and sum(s["tokens"] for s in trace) == length,
            "donor trace has incorrect token extent or logical depth",
        )
    return traces


def packed_sha256(tensor, chunk_bytes=8 * 1024 * 1024):
    _require(tensor.dtype == torch.bfloat16 and tensor.is_contiguous(), "expected contiguous packed BF16")
    _require(type(chunk_bytes) is int and chunk_bytes > 0, "invalid hash chunk extent")
    if tensor.is_cuda:
        torch.cuda.synchronize(tensor.device)
    raw = tensor.detach().reshape(-1).view(torch.uint8)
    checksum = hashlib.sha256()
    for start in range(0, raw.numel(), chunk_bytes):
        checksum.update(raw[start : start + chunk_bytes].to("cpu", non_blocking=False).numpy().tobytes())
    return checksum.hexdigest()


def target_hashes(arena, ids):
    config = arena.config
    _require(config["length"] == len(ids) and config["prefix_sha256"] == digest(ids), "target prefix differs")
    _require(config["target"]["identity"]["world"] == 8, "all eight target ranks are required")
    _require([s["visit"] for s in config["target"]["signature"]] == list(range(48)), "target visits are incomplete")
    slots, _ = _slots(config)
    _require(arena.slots == slots, "target slot geometry differs")
    rows = []
    for rank in range(8):
        group = f"target/{rank}"
        expected = {f"{group}/{visit}/{state}" for visit in range(48) for state in STATES}
        actual = {key for key in slots if key.startswith(group + "/")}
        _require(actual == expected, "target lacks one or more of the 48 by six state groups")
        ready = arena.ready("target", rank)
        _require(ready["prefix_length"] == len(ids) and ready["prefix_sha256"] == digest(ids), "target receipt differs")
        packed = arena.local_buffer(group)
        extent = arena.groups[group][1] - arena.groups[group][0]
        _require(packed.numel() * packed.element_size() == extent, "packed buffer includes missing bytes or spare capacity")
        _require(sum(2 * slots[key]["count"] for key in expected) == extent, "target state extents do not cover packed buffer")
        rows.append(
            dict(
                rank=rank,
                bytes=extent,
                slots=len(expected),
                layout_sha256=digest({key: slots[key] for key in sorted(expected)}),
                packed_bf16_sha256=packed_sha256(packed),
            )
        )
    return rows


def validate_receiver(terminal, ids, prefix, tokens):
    _require(
        len(tokens) == 1
        and terminal["token_ids"] == tokens
        and terminal["original_prompt_tokens"] == len(ids)
        and terminal["injected_tokens"] == prefix
        and terminal["native_prompt_tokens"] == len(ids) - prefix,
        "receiver prompt extent differs",
    )
    receipts = terminal["load_receipts"]
    _require(len(receipts) == 8 and {r["rank"] for r in receipts} == set(range(8)), "receiver ranks differ")
    compact = []
    for receipt in sorted(receipts, key=lambda r: r["rank"]):
        expected = dict(
            prefix_length=prefix,
            prefix_sha256=digest(ids[:prefix]),
            prompt_length=len(ids),
            native_prompt_start=prefix,
            native_prompt_stop=len(ids),
            native_tokens_expected=len(ids) - prefix,
            native_tokens_scheduled=len(ids) - prefix,
            native_tokens_observed=len(ids) - prefix,
            prefill_complete=True,
        )
        _require(all(receipt.get(k) == v for k, v in expected.items()), "receiver loaded an incomplete extent")
        position = prefix
        for i, chunk in enumerate(receipt["native_prefill_chunks"]):
            _require(
                chunk["start"] == position
                and chunk["stop"] > position
                and chunk["scheduled"] == chunk["observed"] == chunk["stop"] - position
                and chunk["restored_prefix"] == (i == 0),
                "receiver suffix has a gap or duplicate restore",
            )
            position = chunk["stop"]
        _require(position == len(ids), "receiver suffix did not finish")
        compact.append(dict(rank=receipt["rank"], **expected))
    return compact


def audit_arm(args, job, mini, small, ridge, provenance, pool, *, concurrent):
    ids = job["boundary"]["input_ids"]
    head, prefix = job["boundary"]["native_head_tokens"], job["prefix_length"]
    _require(head == 12 and head < prefix < len(ids), "invalid canary boundary")
    nonce = uuid.uuid4().hex
    artifact, opening = digest([nonce, "prefix"]), digest([nonce, "opening"])
    link = args.directory / "mini" / artifact
    arenas, mapper, heads = [], None, None
    try:
        small.call("/begin", dict(nonce=nonce))
        arena = device.create_arena(args.directory / "small" / artifact, mini.metadata, small.metadata, ids[:prefix])
        arenas.append(arena)
        link.symlink_to(arena.directory)
        head_arena = device.create_arena(args.directory / "small" / opening, small.metadata, small.metadata, ids[:head])
        arenas.append(head_arena)
        mapper = device.DeviceMapper(ridge, arena, provenance=provenance, batch_rows=args.batch_rows)
        _require(not mapper.proxy, "unfitted proxy is not a parity baseline")
        donor = capture_pair(
            pool, mini, small,
            dict(nonce=nonce, input_ids=ids[:prefix], artifact=artifact),
            dict(nonce=nonce, input_ids=ids[:head], artifact=opening),
            concurrent=concurrent,
        )
        traces = validate_trace(donor, mini.metadata["identity"]["world"], prefix, arena.config["source_visit_limit"])
        heads = head_arena.envelopes("source")
        translation = mapper.run_head(artifact, heads, head)
        hashes = target_hashes(arena, ids[:prefix])
        tokens = []
        terminal = small.generate(
            dict(nonce=nonce, input_ids=ids, artifact=artifact, prefix_length=prefix), tokens.extend
        )
        loaded = validate_receiver(terminal, ids, prefix, tokens)
        return dict(
            schedule="concurrent" if concurrent else "serial",
            nonce=nonce,
            original_input_ids_sha256=digest(ids),
            prefix_tokens=prefix,
            native_tail_tokens=len(ids) - prefix,
            donor_step_trace=traces,
            translation=translation,
            target_ranks=hashes,
            receiver_load=loaded,
            first_token_ids=tokens,
        )
    finally:
        heads = mapper = None
        for arena in reversed(arenas):
            arena.close()
            shutil.rmtree(arena.directory)
        link.unlink(missing_ok=True)


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    check_plan(plan)
    _require(plan["plan_sha256"] == CANARY_PLAN_SHA256 and len(plan["items"]) == 3, "expected the frozen three canaries")
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    transport = device.implementation_digest()
    for client in (mini, small):
        _require(client.metadata["implementation_sha256"] == transport, "deployed device implementation differs")
        _require(client.metadata["settings"]["enable_prefix_caching"] is False, "prefix caching must be disabled")
        _require(client.metadata["hostname"] == os.uname().nodename, "CUDA IPC requires this host")
        _require(client.metadata["directory"] == str(args.directory), "shared directory differs")
    index = json.loads((args.checkpoint / "index.json").read_text())
    provenance = index["run"]["provenance"]
    args.output.mkdir(parents=True, exist_ok=False)
    audit = dict(
        scope="serial-versus-concurrent-full-packed-target-state-parity",
        complete=False,
        all_equal=False,
        timing_claim=False,
        quality_claim=False,
        plan_sha256=plan["plan_sha256"],
        checkpoint_index_sha256=file_digest(args.checkpoint / "index.json"),
        client_sha256=file_digest(Path(__file__)),
        overlap_helper_sha256=file_digest(Path(__file__).with_name("inkling_overlap_timing.py")),
        transport_sha256=transport,
        deployments={c.metadata["role"]: dict(identity=c.metadata["identity"], settings=c.metadata["settings"],
                                               deployment_sha256=c.metadata["deployment_sha256"])
                     for c in (mini, small)},
        records=[],
    )
    path = args.output / "audit.json"
    atomic_write(path, audit)
    torch.set_float32_matmul_precision("highest")
    try:
        with device.resident_class(args.checkpoint, provenance, device=args.device) as ridge, ThreadPoolExecutor(2) as pool:
            audit["weight_dtypes"] = sorted({str(entry[3].dtype) for entry in ridge._entries})
            for job in plan["items"]:
                row = dict(uid=job["uid"], arms=[], equal=False)
                audit["records"].append(row)
                for concurrent in (False, True):
                    row["arms"].append(audit_arm(args, job, mini, small, ridge, provenance, pool, concurrent=concurrent))
                    atomic_write(path, audit)
                serial, parallel = row["arms"]
                _require(serial["nonce"] != parallel["nonce"], "request IDs must be fresh")
                row["equal"] = (
                    serial["target_ranks"] == parallel["target_ranks"]
                    and serial["donor_step_trace"] == parallel["donor_step_trace"]
                    and serial["receiver_load"] == parallel["receiver_load"]
                    and serial["first_token_ids"] == parallel["first_token_ids"]
                )
                row["mismatched_target_ranks"] = [
                    a["rank"] for a, b in zip(serial["target_ranks"], parallel["target_ranks"], strict=True) if a != b
                ]
                atomic_write(path, audit)
                print(job["uid"], "equal=" + str(row["equal"]), flush=True)
        audit.update(complete=True, all_equal=all(row["equal"] for row in audit["records"]))
        atomic_write(path, audit)
        _require(audit["all_equal"], "serial/concurrent state or receiver parity failed; see audit.json")
    except Exception as exc:
        audit["error"] = repr(exc)
        atomic_write(path, audit)
        raise
    finally:
        POOL.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "checkpoint", "output", "directory"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--batch-rows", type=int, default=8192)
    parser.add_argument("--mini-port", type=int, default=19740)
    parser.add_argument("--small-port", type=int, default=19741)
    run(parser.parse_args())
