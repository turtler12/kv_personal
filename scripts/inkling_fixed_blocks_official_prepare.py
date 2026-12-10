"""CPU-only resumable Mini6 base caches for a predeclared official fixed-block screen.

Retained official inputs are evaluation-only. This module never uses their labels,
fits weights, chooses a block mode, or calls a model/GPU.
"""

import argparse
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_fixed_blocks_global_base import GlobalBase
from kvt_vllm.inkling_map import read_envelopes, save_translated, translate
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_ridge_apply import ResidentRidge


def inventory(retained, plan):
    pilot.check_plan(plan)
    jobs = {j["uid"]: j for j in plan["items"]}
    assert len(jobs) == 100 and all(uid.startswith("ruler@off:") for uid in jobs)
    records = {}
    for path in sorted((retained / "records").glob("*.json")):
        row = read(path)
        if row["uid"] not in jobs:
            continue
        assert row["uid"] not in records and row["job"] == jobs[row["uid"]]
        assert row["status"] == "retained" and row["purpose"] == "official_evaluation_only"
        assert {"training", "calibration", "development selection"} <= set(row["prohibited_uses"])
        refs = [f for f in row["files"] if "/mini/" in f["path"] or "/small/" in f["path"]]
        assert len([f for f in refs if f["path"].endswith(".rank0.pt")]) == 2
        assert len([f for f in refs if f["path"].endswith(".embeddings.pt")]) == 1
        for ref in refs:
            target = (retained / ref["path"]).resolve()
            assert target.is_relative_to(retained.resolve()) and target.stat().st_size == ref["bytes"]
        records[row["uid"]] = dict(source_record=str(path), source_record_sha256=sha(path), files=refs, job=row["job"])
    assert set(records) == set(jobs)
    return records


def roots(record, retained):
    paths = [retained / f["path"] for f in record["files"]]
    source = next(p.parent for p in paths if p.name.endswith(".embeddings.pt"))
    target = next(p.parent for p in paths if "/small/" in str(p) and p.name.endswith(".rank0.pt"))
    return source, target


def unused_artifact(root, stem):
    """Preserve incomplete rank publications and give the retry a distinct name."""
    attempt = 0
    name = stem
    while any(root.glob(name + ".rank*")):
        attempt += 1
        name = stem + f"-retry{attempt}"
    return name


def verify_saved(root, row, job):
    ids, n = job["boundary"]["input_ids"], job["prefix_length"]
    identity = row["translation"]["target_identity"]
    envs = read_envelopes(root, row["artifact"], identity, ids[:n])
    assert len(envs) == 8 and row["translation"]["source_visit_limit"] == 6
    assert row["translation"]["target_input_ids_sha256"] == digest(ids[:n])
    assert row["input_ids_sha256"] == job["boundary"]["input_ids_sha256"]


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    assert not torch.cuda.is_available(), "CPU-only preparation must not expose CUDA"
    began = time.monotonic()
    plan = read(a.plan)
    records = inventory(a.retained, plan)
    shard, shards = a.shard
    assert 0 <= shard < shards <= 16
    assigned = plan["items"][shard::shards]
    index = read(a.base / "index.json")
    assert index["complete"] and index["source_visit_limit"] == 6
    recipe = dict(
        name="official-fixed-block-base6",
        shard=[shard, shards],
        global_only=a.global_only,
        global_runtime_sha256=sha(Path(GlobalBase.translate.__code__.co_filename)) if a.global_only else None,
        native_terminal_required=a.global_only,
        purpose="official_evaluation_only",
        base_index_sha256=sha(a.base / "index.json"),
        base_mapper_digest=digest(index),
        plan_sha256=plan["plan_sha256"],
        original_input_ids_and_generation_unchanged=True,
        arithmetic="CPU BF16; existing translate,8192 row blocks",
        source_visits_used=6,
        retained_source_states=48,
        selector=False,
        all_original_positions=True,
        mode_selection="separate dev12-only half/quarter decision; no official scores",
        code_sha256=sha(Path(__file__)),
        retained_records_digest=digest(records),
    )
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output / "recipe.json").exists():
        assert read(a.output / "recipe.json") == recipe
        assert read(a.output / "plan.json") == plan
    else:
        save(a.output / "recipe.json", recipe)
        save(a.output / "plan.json", plan)
        save(a.output / "retained-inputs.json", records)
        save(
            a.output / "batches.json",
            dict(
                batch_size=8,
                plan_sha256=plan["plan_sha256"],
                batches=[[j["uid"] for j in plan["items"][i : i + 8]] for i in range(0, 100, 8)],
            ),
        )
    path = a.output / "base6/mapping.json"
    mapping = (
        read(path) if path.exists() else dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(index), items={})
    )
    assert mapping["plan_sha256"] == plan["plan_sha256"] and mapping["mapper_digest"] == digest(index)
    jobs = {j["uid"]: j for j in assigned}
    assert set(mapping["items"]) <= set(jobs)
    for uid, row in mapping["items"].items():
        verify_saved(a.output / "small", row, jobs[uid])
    processed = 0
    context = (
        nullcontext(GlobalBase(a.base))
        if a.global_only
        else ResidentRidge(a.base, index["run"]["provenance"], device="cpu", dtype=torch.bfloat16)
    )
    with context as resident:
        for job in assigned:
            uid = job["uid"]
            if uid in mapping["items"]:
                continue
            if a.limit and processed >= a.limit:
                break
            start = time.monotonic()
            record = records[uid]
            # Original preservation receipts may be hardlinks: rehash every actual input.
            for ref in record["files"]:
                assert sha(a.retained / ref["path"]) == ref["sha256"]
            source, head = roots(record, a.retained)
            source_info, head_info = read(source / "engine.json"), read(head / "engine.json")
            ids, n, h = job["boundary"]["input_ids"], job["prefix_length"], job["boundary"]["native_head_tokens"]
            sources = read_envelopes(source, job["source_artifact"], source_info["identity"], ids[:n])
            heads = read_envelopes(head, job["head_artifact"], head_info["identity"], ids[:h])
            assert len(sources[0]["snapshot"]["states"]) == 48
            embeddings = torch.load(
                source / (job["source_artifact"] + ".embeddings.pt"), weights_only=True, map_location="cpu", mmap=True
            )
            bundle = dict(identity=source_info["identity"], **embeddings)
            if a.global_only:
                envelopes, receipt = resident.translate(sources, heads, bundle, ids[:n], h)
            else:
                envelopes, receipt = translate(
                    resident,
                    sources,
                    provenance=index["run"]["provenance"],
                    source_input_ids=ids[:n],
                    target_input_ids=ids[:n],
                    embedding_bundle=bundle,
                    target_identity=head_info["identity"],
                    target_signature=heads[0]["snapshot"]["signature"],
                    head_input_ids=ids[:h],
                    heads=heads,
                    batch_rows=8192,
                    device="cpu",
                    output_device="cpu",
                )
            artifact = unused_artifact(a.output / "small", "official-base6-" + digest([digest(recipe), uid]))
            saved = save_translated(a.output / "small", artifact, envelopes)
            row = dict(
                artifact=artifact,
                translation=receipt,
                input_ids_sha256=job["boundary"]["input_ids_sha256"],
                generation=job["generation"],
                source_record_sha256=record["source_record_sha256"],
                preparation_seconds=time.monotonic() - start,
                **saved,
            )
            verify_saved(a.output / "small", row, job)
            mapping["items"][uid] = row
            save(path, mapping)
            processed += 1
            save(a.output / "progress.json", dict(n=len(mapping["items"]), total=100, last_uid=uid))
            print("prepared", len(mapping["items"]), uid, row["preparation_seconds"], flush=True)
    complete = len(mapping["items"]) == len(assigned)
    save(
        a.output / "preparation-summary.json",
        dict(
            complete=complete,
            n=len(mapping["items"]),
            assigned=len(assigned),
            shard=[shard, shards],
            mapping_sha256=sha(path),
            recipe_sha256=sha(a.output / "recipe.json"),
            elapsed_seconds=time.monotonic() - began,
            bytes=sum(r["bytes"] for row in mapping["items"].values() for r in row["rank_receipts"]),
            actual_gpu_calls=0,
            block_capture_pending=True,
            actual_answers_pending=True,
        ),
    )
    if complete:
        marker = "global-base-complete.json" if a.global_only else "mapping-complete.json"
        save(
            a.output / marker,
            dict(n=len(assigned), shard=[shard, shards], variants=["base6"], native_terminal_required=a.global_only),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("retained", "plan", "base", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--global-only", action="store_true", help="scratch local/conv; native terminal required before decode"
    )
    parser.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("INDEX", "COUNT"))
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="maximum new rows; zero prepares all remaining")
    run(parser.parse_args())
