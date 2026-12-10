"""Time concurrent fresh Mini prefix and Small opening on the same eight GPUs."""

import argparse
import importlib
import json
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


def timed_call(client, route, args):
    start = time.perf_counter()
    reply = client.call(route, args)
    return reply, time.perf_counter() - start


def measure(args):
    transport = importlib.import_module(args.transport_module)
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    expected = transport.implementation_digest()
    _require(
        mini.metadata["implementation_sha256"] == small.metadata["implementation_sha256"] == expected,
        "deployed transport differs",
    )
    plan = json.loads(args.plan.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = json.loads((args.checkpoint / "index.json").read_text())["run"]["provenance"]
    rows = []
    atomic_write(
        args.output / "deployment.json",
        dict(
            mini=mini.metadata,
            small=small.metadata,
            mapper_index_sha256=file_digest(args.checkpoint / "index.json"),
            client_sha256=file_digest(Path(__file__)),
            scope="concurrent-native-opening-cuda-ipc",
            transport_module=args.transport_module,
            mapper_implementation_sha256=(transport.mapper_implementation_digest()
                                           if hasattr(transport, 'mapper_implementation_digest') else None),
            startup_excluded=True,
            allocation_included=True,
            diagnostic_model_profile=getattr(args, 'profile_receiver', False),
        ),
    )
    with transport.resident_class(args.checkpoint, provenance, device=args.device) as ridge, ThreadPoolExecutor(2) as pool:
        for j, job in enumerate(plan["items"]):
            ids = job["boundary"]["input_ids"]
            h, p = job["boundary"]["native_head_tokens"], job["prefix_length"]
            for arm in ("mapped", "native-small") if j % 2 else ("native-small", "mapped"):
                nonce = uuid.uuid4().hex
                artifact, opening = digest([nonce, "prefix"]), digest([nonce, "opening"])
                phases, arenas = {}, []
                row = dict(
                    uid=job["uid"],
                    arm=arm,
                    nonce=nonce,
                    original_input_ids_sha256=digest(ids),
                    prompt_tokens=len(ids),
                    native_tail_tokens=len(ids) - p,
                    phases_ms=phases,
                    status="error",
                )
                start = last = time.perf_counter()

                def mark(name, phases=phases):
                    nonlocal last
                    now = time.perf_counter()
                    phases[name] = (now - last) * 1000
                    last = now

                link = args.directory / "mini" / artifact
                try:
                    small.call("/begin", {"nonce": nonce})
                    mark("receiver_clock")
                    body = dict(nonce=nonce, input_ids=ids)
                    if arm == "mapped":
                        arena = transport.create_arena(
                            args.directory / "small" / artifact, mini.metadata, small.metadata, ids[:p]
                        )
                        arenas.append(arena)
                        link.symlink_to(arena.directory)
                        head = transport.create_arena(
                            args.directory / "small" / opening, small.metadata, small.metadata, ids[:h]
                        )
                        arenas.append(head)
                        mapper = transport.FastMapper(ridge, arena, provenance=provenance, batch_rows=args.batch_rows)
                        mark("arena_allocation")
                        donor_future = pool.submit(
                            timed_call, mini, "/capture", dict(nonce=nonce, input_ids=ids[:p], artifact=artifact)
                        )
                        head_future = pool.submit(
                            timed_call, small, "/head-capture", dict(nonce=nonce, input_ids=ids[:h], artifact=opening)
                        )
                        # Always join both before releasing any allocation, including the error path.
                        wait([donor_future, head_future])
                        donor, donor_s = donor_future.result()
                        opening_reply, opening_s = head_future.result()
                        mark("parallel_opening_and_mini")
                        row["overlapping_wall_seconds"] = dict(mini=donor_s, small_opening=opening_s)
                        if "donor_step_trace" in donor:
                            row["donor_step_trace"] = donor["donor_step_trace"]
                        if "capture_profiles" in donor:
                            row["capture_profiles"] = donor["capture_profiles"]
                            row["opening_capture_profiles"] = opening_reply["capture_profiles"]
                        row["translation"] = mapper.run_head(artifact, head.envelopes("source"), h)
                        mark("map_and_handoff")
                        body.update(artifact=artifact, prefix_length=p)

                    if getattr(args, 'profile_receiver', False):
                        small.call('/profile-next', dict(nonce=nonce))
                        row['diagnostic_only'] = True
                        mark('diagnostic_profile_arm')

                    def first(tokens, row=row, start=start):
                        row.update(client_ttft_ms=(time.perf_counter() - start) * 1000, token_ids=tokens)
                        mark("receiver_to_first_token")

                    terminal = small.generate(body, first)
                    injected = p if arm == "mapped" else 0
                    _require(
                        terminal["token_ids"] == row["token_ids"]
                        and terminal["original_prompt_tokens"] == len(ids)
                        and terminal["native_prompt_tokens"] == len(ids) - injected
                        and terminal["injected_tokens"] == injected,
                        "prompt or token receipt mismatch",
                    )
                    receipts = terminal["load_receipts"]
                    expected_ranks = set(range(small.metadata["identity"]["world"])) if injected else set()
                    _require(
                        len(receipts) == len(expected_ranks) and {v["rank"] for v in receipts} == expected_ranks,
                        "load ranks differ",
                    )
                    row.update(status="ok", terminal=terminal)
                except Exception as exc:
                    row["error"] = repr(exc)
                finally:
                    for a in arenas:
                        a.close()
                        shutil.rmtree(a.directory)
                    link.unlink(missing_ok=True)
                atomic_write(args.output / (nonce + ".json"), row)
                rows.append(row)
                print(job["uid"], arm, row["status"], row.get("client_ttft_ms"), row.get("error"), flush=True)
                if row["status"] != "ok":
                    raise RuntimeError(row["error"])
    POOL.clear()
    atomic_write(args.output / "summary.json", dict(scope="concurrent-native-opening-cuda-ipc", records=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "checkpoint", "output", "directory"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--transport-module", default="kvt_vllm.inkling_fixed_tail_device")
    p.add_argument("--small-port", type=int, default=19741)
    p.add_argument("--mini-port", type=int, default=19740)
    p.add_argument("--device", default="cuda:4")
    p.add_argument("--batch-rows", type=int, default=8192)
    p.add_argument("--profile-receiver", action="store_true")
    measure(p.parse_args())
