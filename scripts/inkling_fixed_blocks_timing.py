"""Measure actual deterministic native blocks / Mini-mapped gaps through first Small token."""

import argparse
import copy
import json
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_cuda_arena import POOL, DeviceArena
from kvt_vllm.inkling_fixed_blocks import MODES, chunks, native_work, standalone_ids, used
from kvt_vllm.inkling_fixed_blocks_timing import SCOPE, GlobalMaps, capture_arena, implementation_digest, overlay_block
from kvt_vllm.inkling_map import save_translated
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, rank_paths


def read(path):
    return json.loads(Path(path).read_text())


def timed_capture(client, body):
    started = time.perf_counter()
    result = client.call("/capture", body)
    return result, (time.perf_counter() - started) * 1000


def cpu_envelopes(arena):
    output = []
    for rank in range(8):
        snap = arena.snapshot("target", rank, "fixed-block-export")
        snap = {
            **snap,
            "states": [{**s, "groups": {k: v.cpu().clone() for k, v in s["groups"].items()}} for s in snap["states"]],
        }
        output.append(
            dict(
                identity=copy.deepcopy(arena.config["target"]["identity"]),
                prefix_sha256=arena.config["prefix_sha256"],
                snapshot=snap,
            )
        )
    return output


def audit(envelopes, root, mode, uid):
    label = "blocks-" + mode
    manifest = read(root / label / label / "mapping.json")
    row = manifest["items"][uid]
    ranks = []
    for rank, actual in enumerate(envelopes):
        path, _ = rank_paths(root / "small", row["artifact"], rank)
        assert file_digest(path) == row["rank_receipts"][rank]["sha256"]
        expected = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        assert actual["identity"] == expected["identity"] and actual["prefix_sha256"] == expected["prefix_sha256"]
        diffs = []
        for visit, (x, y) in enumerate(zip(actual["snapshot"]["states"], expected["snapshot"]["states"], strict=True)):
            assert (x["kv_start"], x["conv_start"]) == (y["kv_start"], y["conv_start"])
            for name in STATES:
                a, b = x["groups"][name], y["groups"][name]
                assert a.shape == b.shape and a.dtype == b.dtype
                if not torch.equal(a, b):
                    delta = a.float() - b.float()
                    diffs.append(
                        dict(
                            visit=visit,
                            state=name,
                            changed=int((a != b).sum()),
                            max_abs=float(delta.abs().max()),
                            rms=float(delta.square().mean().sqrt()),
                        )
                    )
        ranks.append(dict(rank=rank, compared=288, equal=288 - len(diffs), differences=diffs))
    return dict(
        equal=sum(r["equal"] for r in ranks) == 2304,
        ranks=ranks,
        reference_mapping_sha256=file_digest(root / label / label / "mapping.json"),
    )


@torch.inference_mode()
def run(a):
    assert a.native_batch in {1, 2, 4, 8}
    os.environ["INKLING_DONOR_VISITS"] = "6"
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("highest")
    mini, small = Client(a.mini_port), Client(a.small_port)
    assert mini.metadata["hostname"] == small.metadata["hostname"] == os.uname().nodename
    assert all(
        c.metadata["scope"] == SCOPE
        and c.metadata["implementation_sha256"] == implementation_digest()
        and not c.metadata["settings"]["enable_prefix_caching"]
        for c in (mini, small)
    )
    plan = read(a.plan)
    pilot.check_plan(plan)
    a.output.mkdir(parents=True, exist_ok=False)
    mapper = (
        GlobalMaps(a.checkpoint, mini.metadata, small.metadata, a.map_device, a.batch_rows)
        if any(m not in {"all-native", "native-small"} for m in a.modes)
        else None
    )
    recipe = dict(
        scope=SCOPE,
        code_sha256=implementation_digest(),
        client_sha256=file_digest(Path(__file__)),
        checkpoint_index_sha256=file_digest(a.checkpoint / "index.json"),
        block_tokens=1024,
        overlap=128,
        right_aligned=True,
        original_positions=True,
        native_batch=a.native_batch,
        map_device=a.map_device,
        map_dtype="bfloat16",
        batch_rows=a.batch_rows,
        mini_visits=6,
        cpu_threads=a.threads,
        prefix_caching=False,
        small_chunk=small.metadata["settings"]["max_num_batched_tokens"],
        mini_chunk=mini.metadata["settings"]["max_num_batched_tokens"],
    )
    atomic_write(
        a.output / "deployment.json",
        dict(
            recipe=recipe,
            mini=mini.metadata,
            small=small.metadata,
            resident_global_weight_bytes=mapper.bytes if mapper else 0,
            initialization_excluded=True,
        ),
    )
    records = []
    manifests = {}
    for mode in a.modes:
        if mode == "native-small":
            continue
        label = "blocks-" + mode
        case = a.output / label
        (case / label).mkdir(parents=True, exist_ok=False)
        atomic_write(case / "plan.json", plan)
        atomic_write(case / label / "plan.json", plan)
        atomic_write(case / label / "variant.json", dict(recipe={**recipe, "mode": mode}))
        manifests[mode] = dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest([recipe, mode]), items={})
    try:
        with ThreadPoolExecutor(1) as pool:
            for job in plan["items"]:
                ids = job["boundary"]["input_ids"]
                n = job["prefix_length"]
                h = job["boundary"]["native_head_tokens"]
                assert h == 12 and h < n < len(ids)
                partition = chunks(n, h)
                for mode in a.modes:
                    nonce = uuid.uuid4().hex
                    artifact = "blocks-" + nonce
                    row = dict(
                        uid=job["uid"],
                        nonce=nonce,
                        prefix_caching=False,
                        mode=mode,
                        original_tokens=len(ids),
                        original_input_ids_sha256=digest(ids),
                        prefix=n,
                        native_suffix=len(ids) - n,
                        recipe_sha256=digest([recipe, mode]),
                        audit_only=bool(a.reference),
                        status="error",
                    )
                    arena = None
                    source_link = None
                    future = None
                    started = time.perf_counter()
                    try:
                        small.call("/begin", dict(nonce=nonce))
                        body = dict(nonce=nonce, input_ids=ids)
                        if mode != "native-small":
                            arena = DeviceArena.from_deployments(
                                a.directory / "small" / artifact, mini.metadata, small.metadata, ids[:n]
                            )
                            for rank in range(8):
                                arena.claim("target", rank)
                            row["allocation_ms"] = (time.perf_counter() - started) * 1000
                            if mode != "all-native":
                                source_link = a.directory / "mini" / artifact
                                source_link.symlink_to(arena.directory)
                                capture_start = time.perf_counter()
                                future = pool.submit(
                                    timed_capture, mini, dict(nonce=nonce, input_ids=ids[:n], artifact=artifact)
                                )
                            selected = [c for c in partition if used(c, mode) or c.from_end == 0]
                            block_started = time.perf_counter()
                            captures = []
                            for i in range(0, len(selected), a.native_batch):
                                group = selected[i : i + a.native_batch]
                                buffers = []
                                requests = []
                                try:
                                    for c in group:
                                        short = standalone_ids(ids, h, c)
                                        name = "block-" + uuid.uuid4().hex
                                        b = capture_arena(a.directory / "small" / name, small.metadata, short)
                                        buffers.append(b)
                                        requests.append(dict(input_ids=short, artifact=name))
                                    result = small.call("/blocks-capture", dict(nonce=nonce, blocks=requests))
                                    assert len(result["blocks"]) == len(group)
                                    for c, b, q, receipt in zip(
                                        group, buffers, requests, result["blocks"], strict=True
                                    ):
                                        assert receipt["input_ids_sha256"] == digest(q["input_ids"])
                                        overlay_block(arena, b, c, h, mode)
                                        captures.append(
                                            dict(start=c.start, stop=c.stop, overlap_start=c.overlap_start, **receipt)
                                        )
                                finally:
                                    for b in buffers:
                                        b.close()
                                        shutil.rmtree(b.directory)
                            row["native_blocks_ms"] = (time.perf_counter() - block_started) * 1000
                            row["native_work"] = native_work(partition, h, mode)
                            row["native_block_receipts"] = captures
                            if future:
                                donor, donor_ms = future.result(timeout=180)
                                future = None
                                row["mini_join_ms"] = (time.perf_counter() - capture_start) * 1000
                                row["donor_step_trace"] = donor["donor_step_trace"]
                                row["mini_capture_ms"] = donor_ms
                                map_started = time.perf_counter()
                                row["mapping"] = mapper.apply(arena, partition, h, mode)
                                row["map_ms"] = (time.perf_counter() - map_started) * 1000
                            for rank in range(8):
                                arena.publish("target", rank, artifact)
                            body.update(artifact=artifact, prefix_length=n)
                        handoff = time.perf_counter()

                        def first(tokens, row=row, started=started, handoff=handoff):
                            row.update(
                                ttft_ms=(time.perf_counter() - started) * 1000,
                                receiver_ms=(time.perf_counter() - handoff) * 1000,
                                first_token=tokens,
                            )

                        out = small.generate(body, first)
                        assert out["token_ids"] == row["first_token"] and out["original_prompt_tokens"] == len(ids)
                        if arena:
                            assert out["injected_tokens"] == n and {r["rank"] for r in out["load_receipts"]} == set(
                                range(8)
                            )
                        row.update(status="ok", terminal=out)
                        if arena and (a.reference or a.export):
                            envelopes = cpu_envelopes(arena)
                            if a.reference:
                                row["gate"] = audit(envelopes, a.reference, mode, job["uid"])
                            if a.export:
                                saved = save_translated(a.output / "small", artifact, envelopes)
                                manifests[mode]["items"][job["uid"]] = dict(
                                    artifact=artifact,
                                    **saved,
                                    translation=dict(
                                        recipe=recipe,
                                        mode=mode,
                                        original_input_ids_sha256=digest(ids),
                                        native_suffix_tokens=len(ids) - n,
                                        head=h,
                                        prefix=n,
                                    ),
                                )
                                label = "blocks-" + mode
                                atomic_write(a.output / label / label / "mapping.json", manifests[mode])
                            del envelopes
                            if a.reference and not row["gate"]["equal"]:
                                row["status"] = "gate_mismatch"
                                assert a.allow_mismatch, (
                                    "fixed-block target bytes differ; fresh paired quality is required"
                                )
                    except BaseException as exc:
                        row["error"] = repr(exc)
                        raise
                    finally:
                        records.append(row)
                        atomic_write(a.output / "summary.json", dict(complete=False, recipe=recipe, rows=records))
                        if future is not None:
                            # The owner must outlive every importer, including a failed capture.
                            future.result(timeout=180)
                        if arena is not None:
                            arena.close()
                            shutil.rmtree(arena.directory)
                        if source_link is not None:
                            source_link.unlink(missing_ok=True)
                    print(mode, job["uid"], round(row["ttft_ms"], 2), row["status"], flush=True)
        atomic_write(a.output / "summary.json", dict(complete=True, recipe=recipe, rows=records))
        if a.export:
            for mode, manifest in manifests.items():
                atomic_write(
                    a.output / ("blocks-" + mode) / "mapping-complete.json",
                    dict(n=len(manifest["items"]), variants=["blocks-" + mode]),
                )
    finally:
        POOL.clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "checkpoint", "directory", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--export", action="store_true")
    p.add_argument("--allow-mismatch", action="store_true")
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["native-small", *MODES],
        default=["native-small", "all-native", "half", "quarter"],
    )
    p.add_argument("--mini-port", type=int, default=19992)
    p.add_argument("--small-port", type=int, default=19991)
    p.add_argument("--native-batch", type=int, default=1)
    p.add_argument("--batch-rows", type=int, default=8192)
    p.add_argument("--map-device", default="cpu")
    p.add_argument("--threads", type=int, default=8)
    run(p.parse_args())
