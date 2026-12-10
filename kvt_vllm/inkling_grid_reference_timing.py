"""Actual compact-grid TTFT with exact CPU reference corrections and CUDA IPC."""

import argparse
import json
import os
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_cuda_arena import POOL, DeviceArena
from kvt_vllm.inkling_grid_projection_student import entries, load_student
from kvt_vllm.inkling_grid_reference import (
    compact_ids,
    copy_and_correct,
    distilled_features,
    gate_targets,
    load_weights,
    project_columns,
    vocabulary_entries,
)
from kvt_vllm.inkling_grid_reference_service import implementation_digest
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


def clocked(function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    return result, time.perf_counter() - start


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    os.environ["INKLING_DONOR_VISITS"] = "6"
    mini = SimpleNamespace(metadata=json.loads(a.mini_metadata.read_text())) if a.mini_metadata else Client(a.mini_port)
    small = Client(a.small_port)
    _require(
        not a.mini_metadata or (a.vocabulary and "grid-true" not in a.arms),
        "offline Mini metadata requires frozen vocabulary and no live Mini arm",
    )
    expected = implementation_digest()
    _require(all(c.metadata["implementation_sha256"] == expected for c in (mini, small)), "grid service differs")
    _require(
        all(not c.metadata["settings"]["enable_prefix_caching"] for c in (mini, small)), "prefix cache must be off"
    )
    plan = json.loads(a.plan.read_text())
    check_plan(plan)
    a.output.mkdir(parents=True, exist_ok=False)
    weights, distilled = load_weights(a.weights), load_weights(a.distilled_weights)
    student = load_student(a.student)
    _require(
        distilled[1].get("source_student_index_sha256") == file_digest(a.student / "index.json"),
        "distilled weights were fitted with a different student",
    )
    setup = dict(
        mini=mini.metadata,
        small=small.metadata,
        implementation_sha256=expected,
        true_weights_index_sha256=file_digest(a.weights / "index.json"),
        distilled_weights_index_sha256=file_digest(a.distilled_weights / "index.json"),
        student_index_sha256=file_digest(a.student / "index.json"),
        cpu_threads=a.threads,
        selector=False,
        compact_position_policy="consecutive",
        block=64,
        kept_per_block=8,
        cpu_reference=True,
        model_startup_excluded=True,
        allocation_included=True,
        full_vocabulary_setup_excluded=True,
        mini_live_service=not bool(a.mini_metadata),
        raw_mini_feature_exit=not a.full_mini,
        client_source_sha256={
            name: file_digest(Path(__file__).with_name(name))
            for name in (
                "inkling_grid_reference_timing.py",
                "inkling_grid_reference.py",
                "inkling_grid_memory.py",
                "inkling_grid_projection_student.py",
            )
        },
        plan_sha256=plan["plan_sha256"],
    )
    atomic_write(a.output / "deployment.json", setup)
    vocabulary = None
    if "grid-distilled" in a.arms:
        if a.vocabulary:
            obj = torch.load(a.vocabulary, weights_only=True, mmap=True, map_location="cpu")
        else:
            artifact = "vocabulary-" + uuid.uuid4().hex
            prompts = [j["boundary"]["input_ids"][: j["prefix_length"]] for j in plan["items"][:2]]
            if len(prompts) == 1:
                prompts.append(prompts[0][: min(2049, len(prompts[0]))])
            receipt = mini.call("/grid-vocabulary", dict(artifact=artifact, prompts=prompts))
            atomic_write(a.output / "vocabulary-native-audit.json", receipt)
            path = a.directory / "mini" / artifact / "normalized-vocabulary.pt"
            obj = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        _require(obj["capture"]["identity"] == mini.metadata["identity"], "vocabulary model differs")
        vocabulary, seconds = clocked(vocabulary_entries, obj["table"], student)
        audit = []
        for job in plan["items"][:2]:
            ids = job["boundary"]["input_ids"][: job["prefix_length"]]
            direct = entries(obj["table"][ids], student)
            exact = torch.equal(vocabulary[ids], direct)
            audit.append(dict(uid=job["uid"], tokens=len(ids), exact=exact))
            _require(exact, "vocabulary entry GEMM differs from direct per-prompt reference")
        atomic_write(
            a.output / "vocabulary-entry-audit.json",
            dict(
                complete=True,
                items=audit,
                full_vocabulary_tokens=len(vocabulary),
                setup_seconds=seconds,
                benchmark_input_precomputation=False,
            ),
        )
        del obj
    references = {}
    for arm, root, label in [
        ("grid-true", a.true_reference, "grid-learned-memory"),
        ("grid-distilled", a.distilled_reference, "grid-distilled-memory"),
    ]:
        if root:
            path = root / label / "mapping.json"
            references[arm] = (root, json.loads(path.read_text()))
            references[arm][1]["_path"] = str(path)
    rows = []
    try:
        with ThreadPoolExecutor(2) as pool:
            for index, job in enumerate(plan["items"]):
                ids = job["boundary"]["input_ids"]
                p = job["prefix_length"]
                h = job["boundary"]["native_head_tokens"]
                arms = list(a.arms)
                if index % 2:
                    arms.reverse()
                for arm in arms:
                    nonce = uuid.uuid4().hex
                    phases = {}
                    start = last = time.perf_counter()
                    short, pos = (None, None) if arm == "native-full" else compact_ids(ids, p, h)
                    m = len(pos) if pos is not None else 0
                    row = dict(
                        uid=job["uid"],
                        arm=arm,
                        nonce=nonce,
                        status="error",
                        prompt_tokens=len(ids),
                        original_input_ids_sha256=digest(ids),
                        original_prefix_tokens=p,
                        compact_input_ids_sha256=digest(short) if short is not None else None,
                        compact_prefix_tokens=m,
                        native_suffix_tokens=len(ids) - p,
                        phase_ms=phases,
                        recipe_digest=digest(setup),
                    )

                    def mark(name, phases=phases):
                        nonlocal last
                        now = time.perf_counter()
                        phases[name] = (now - last) * 1000
                        last = now
                        return now

                    mark("input_preparation")
                    try:
                        with ExitStack() as lifetime:

                            def hold(arena):
                                lifetime.callback(shutil.rmtree, arena.directory)
                                lifetime.callback(arena.close)
                                return arena

                            small.call("/begin", dict(nonce=nonce))
                            mark("receiver_clock")
                            body = dict(nonce=nonce, input_ids=ids if arm == "native-full" else short)
                            injected = 0
                            if arm.startswith("grid-"):
                                art = digest([nonce, "compact"])
                                arena = hold(
                                    DeviceArena.from_deployments(
                                        a.directory / "small" / art, small.metadata, small.metadata, short[:m]
                                    )
                                )
                                donor = None
                                projected = None
                                if arm == "grid-true":
                                    source_art = digest([nonce, "source"])
                                    source = hold(
                                        DeviceArena.from_deployments(
                                            a.directory / "mini" / source_art, mini.metadata, mini.metadata, ids[:p]
                                        )
                                    )
                                    mark("allocation")
                                    donor = pool.submit(
                                        clocked,
                                        mini.call,
                                        "/grid-mini-reference" if a.full_mini else "/grid-mini-capture",
                                        dict(nonce=nonce, input_ids=ids[:p], artifact=source_art),
                                    )
                                elif arm == "grid-distilled":
                                    mark("allocation")
                                    donor = pool.submit(clocked, distilled_features, vocabulary, ids[:p], student)
                                else:
                                    mark("allocation")
                                capture = pool.submit(
                                    clocked,
                                    small.call,
                                    "/grid-native-capture",
                                    dict(nonce=nonce, input_ids=short[:m], artifact=art),
                                )
                                futures = [capture] + ([donor] if donor else [])
                                wait(futures)
                                row["compact_capture"], small_s = capture.result()
                                if donor:
                                    result, donor_s = donor.result()
                                    row["parallel_seconds"] = dict(small_compact=small_s, mini_or_distilled=donor_s)
                                    if arm == "grid-true":
                                        row["donor"] = result
                                    else:
                                        projected = result
                                mark("parallel_compact_and_features")
                                if arm == "grid-true":
                                    columns = [
                                        source.tensor(f"source/{r}/5/{s}").flatten(1).cpu()
                                        for s in ("cached_k", "cached_v")
                                        for r in range(8)
                                    ]
                                    columns.append(source.tensor("embeddings").flatten(1).cpu())
                                    mark("raw_features_to_cpu")
                                    projected = project_columns(columns, weights[0]["projection"])
                                    del columns
                                    mark("true_projection_cpu")
                                w = (
                                    weights[0]
                                    if arm == "grid-true"
                                    else distilled[0]
                                    if arm == "grid-distilled"
                                    else None
                                )
                                row["translation"] = copy_and_correct(arena, projected, pos, h, w)
                                mark("copy_pool_correct_handoff")
                                if arm in references:
                                    row["target_gate"] = gate_targets(arena, *references[arm], job["uid"])
                                    _require(
                                        row["target_gate"]["equal"] == 2304,
                                        "actual compact target differs from frozen reference",
                                    )
                                    row["timing_claim"] = False
                                    mark("outside_timing_target_audit")
                                for rank in range(8):
                                    arena.publish("target", rank, art)
                                body.update(artifact=art, prefix_length=m)
                                injected = m

                            def first(tokens, row=row, start=start, mark=mark):
                                now = mark("receiver_to_first_token")
                                row.update(client_ttft_ms=(now - start) * 1000, token_ids=tokens)

                            terminal = small.generate(body, first)
                            _require(
                                terminal["original_prompt_tokens"] == len(body["input_ids"])
                                and terminal["injected_tokens"] == injected
                                and terminal["native_prompt_tokens"] == len(body["input_ids"]) - injected,
                                "compact/native receiver extent mismatch",
                            )
                            receipts = terminal["load_receipts"]
                            _require(
                                {r["rank"] for r in receipts} == (set(range(8)) if injected else set()),
                                "receiver missing ranks",
                            )
                            row.update(status="ok", terminal=terminal)
                    except Exception as exc:
                        row["error"] = repr(exc)
                    atomic_write(a.output / (nonce + ".json"), row)
                    rows.append(row)
                    atomic_write(a.output / "summary.json", dict(complete=False, deployment=setup, records=rows))
                    print(job["uid"], arm, row["status"], row.get("client_ttft_ms"), row.get("error"), flush=True)
                    _require(row["status"] == "ok", row.get("error", "grid failed"))
        atomic_write(a.output / "summary.json", dict(complete=True, deployment=setup, records=rows))
    finally:
        POOL.clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "weights", "distilled-weights", "student", "directory", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("true-reference", "distilled-reference", "vocabulary", "mini-metadata"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--mini-port", type=int, default=19980)
    p.add_argument("--small-port", type=int, default=19981)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--full-mini", action="store_true")
    p.add_argument(
        "--arms",
        nargs="+",
        choices=["native-full", "native-grid-direct", "grid-native-cache", "grid-true", "grid-distilled"],
        default=["native-full", "native-grid-direct", "grid-native-cache", "grid-true", "grid-distilled"],
    )
    run(p.parse_args())
