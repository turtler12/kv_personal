"""Measure the complete frozen native-auxiliary recipe through first Small token."""

import argparse
import importlib
import json
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from functools import partial
from pathlib import Path

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_aux_base_map import AuxiliaryPeerMapper, resident
from kvt_vllm.inkling_aux_device import AuxArena, apply_auxiliary
from kvt_vllm.inkling_aux_transfer import implementation_digest
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_official_auxiliary import recipe
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_small_aux_map import AuxWeights
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


def timed_call(client, route, args):
    start = time.perf_counter()
    reply = client.call(route, args)
    return reply, time.perf_counter() - start


def map_then_overlay(mapper, request_id, heads, head_length, overlay):
    """A receiver can observe readiness only after every composite state is final."""
    arena, pending = mapper.arena, []
    publish = arena.publish

    def defer(role, rank, rid):
        _require(role == 'target' and rid == request_id, 'unexpected composite publication')
        pending.append((role, rank, rid))

    _require(not getattr(arena, 'auxiliary_overlay_pending', False), 'composite mapping already active')
    arena.publish = defer
    arena.auxiliary_overlay_pending = True
    try:
        result = mapper.run_head(request_id, heads, head_length)
        result['auxiliary'] = overlay()
    finally:
        arena.publish = publish
        arena.auxiliary_overlay_pending = False
    _require(sorted(rank for _, rank, _ in pending) == list(range(arena.config['target']['identity']['world'])),
             'missing or duplicated composite target ranks')
    for role, rank, rid in pending:
        publish(role, rank, rid)
    return result


def measure(args):
    transport = importlib.import_module(args.transport_module)
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    expected = implementation_digest()
    _require(
        mini.metadata["implementation_sha256"] == small.metadata["implementation_sha256"] == expected,
        "deployed transport differs",
    )
    plan = json.loads(args.plan.read_text())
    check_plan(plan)
    composition = recipe(args.checkpoint, args.aux_checkpoint, capture_early=args.capture_early,
                         document_tail=args.document_tail, base_map_batch_rows=args.batch_rows)
    _require(composition['recipe_digest'] == args.expected_recipe, 'timing composite recipe differs')
    weights = AuxWeights(args.aux_checkpoint, args.device)
    _require(weights.sha256 == composition['auxiliary_index_sha256']
             and weights.anchor == composition['auxiliary_anchor_visit'], 'auxiliary recipe fingerprint differs')
    auxiliary_source_sha256 = file_digest(Path(__file__).with_name('inkling_aux_device.py'))
    overlay, overlay_proof = apply_auxiliary, None
    if args.fast_overlay_proof:
        from kvt_vllm.inkling_aux_fast import apply_auxiliary_fast
        from kvt_vllm.inkling_aux_fast import implementation_digest as fast_digest

        proof = json.loads(args.fast_overlay_proof.read_text())
        _require(proof['complete'] and len(proof['items']) >= 2
                 and all(r['all_target_tensors_equal'] == 2304
                         and r['overlay']['checkpoint_index_sha256'] == weights.sha256
                         and r['overlay']['implementation_sha256'] == fast_digest() for r in proof['items']),
                 'fast overlay lacks the matching two-prompt full-state parity gate')
        overlay, overlay_proof = apply_auxiliary_fast, file_digest(args.fast_overlay_proof)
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
            scope="concurrent-mini-and-native-auxiliary-cuda-ipc",
            composite_recipe=composition,
            auxiliary_device_implementation_sha256=auxiliary_source_sha256,
            fast_overlay_proof_sha256=overlay_proof,
            transport_module=args.transport_module,
            mapper_implementation_sha256=(transport.mapper_implementation_digest()
                                           if hasattr(transport, 'mapper_implementation_digest') else None),
            startup_excluded=True,
            allocation_included=True,
            diagnostic_model_profile=getattr(args, 'profile_receiver', False),
        ),
    )
    with resident(args.checkpoint, provenance, device=args.device, anchor=weights.anchor,
                  early=args.capture_early) as ridge, ThreadPoolExecutor(2) as pool:
        placements = {}
        for _, _, _, matrix in ridge._entries:
            key = str(matrix.device)
            placements[key] = placements.get(key, 0) + matrix.numel()*matrix.element_size()
        atomic_write(args.output / 'weight-residency.json', dict(base_bytes_by_device=placements,
                     auxiliary_bytes=weights.w.numel()*weights.w.element_size()
                     + weights.bias.numel()*weights.bias.element_size(),
                     auxiliary_device=str(weights.w.device), startup_excluded=True))
        for j, job in enumerate(plan["items"]):
            ids = job["boundary"]["input_ids"]
            h, p = job["boundary"]["native_head_tokens"], job["prefix_length"]
            _require(h == 12 and len(ids)-p == args.document_tail+1,
                     "timing prompt does not implement the declared fixed opening/tail policy")
            for arm in ("mapped", "native-small") if j % 2 else ("native-small", "mapped"):
                nonce = uuid.uuid4().hex
                artifact, opening = digest([nonce, "prefix"]), digest([nonce, "opening"])
                phases, arenas = {}, []
                row = dict(
                    recipe_digest=composition["recipe_digest"],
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
                        auxiliary = AuxArena.create(args.directory / "small" / digest([nonce, "auxiliary"]),
                            small.metadata, ids[:p], weights.anchor, args.capture_early)
                        arenas.append(auxiliary)
                        mapper = AuxiliaryPeerMapper(ridge, arena, provenance=provenance, batch_rows=args.batch_rows,
                                                     anchor=weights.anchor, early=args.capture_early)
                        mark("arena_allocation")
                        donor_future = pool.submit(
                            timed_call, mini, "/capture", dict(nonce=nonce, input_ids=ids[:p], artifact=artifact)
                        )
                        head_future = pool.submit(
                            timed_call, small, "/aux-device-capture",
                            dict(nonce=nonce, input_ids=ids[:p], artifact=auxiliary.directory.name)
                        )
                        # Always join both before releasing any allocation, including the error path.
                        wait([donor_future, head_future])
                        donor, donor_s = donor_future.result()
                        opening_reply, opening_s = head_future.result()
                        _require(all(r['transport_implementation_sha256'] == auxiliary_source_sha256
                                     for r in opening_reply['ranks']), 'native auxiliary source fingerprint differs')
                        mark("parallel_auxiliary_and_mini")
                        row["overlapping_wall_seconds"] = dict(mini=donor_s, small_auxiliary=opening_s)
                        if "donor_step_trace" in donor:
                            row["donor_step_trace"] = donor["donor_step_trace"]
                        if "capture_profiles" in donor:
                            row["capture_profiles"] = donor["capture_profiles"]
                        row["auxiliary_capture"] = opening_reply
                        small.call("/head-capture", dict(nonce=nonce, input_ids=ids[:h], artifact=opening))
                        mark("native_opening")
                        row["translation"] = map_then_overlay(mapper, artifact, head.envelopes("source"), h,
                            partial(overlay, arena, auxiliary, weights, h, opening_reply))
                        row['translation']['recipe_digest'] = composition['recipe_digest']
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
    atomic_write(args.output / "summary.json", dict(scope="concurrent-mini-and-native-auxiliary-cuda-ipc",
            composite_recipe=composition, records=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "checkpoint", "aux-checkpoint", "output", "directory"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--transport-module", default="kvt_vllm.inkling_singlepass_peer")
    p.add_argument("--small-port", type=int, default=19741)
    p.add_argument("--mini-port", type=int, default=19740)
    p.add_argument("--device", default="cuda:4")
    p.add_argument("--batch-rows", type=int, default=8192)
    p.add_argument("--profile-receiver", action="store_true")
    p.add_argument("--capture-early", action="store_true")
    p.add_argument("--document-tail", type=int, choices=[0, 64, 1024], default=64)
    p.add_argument('--fast-overlay-proof', type=Path)
    p.add_argument('--expected-recipe', required=True)
    measure(p.parse_args())
