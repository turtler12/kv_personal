"""Capture frozen, disjoint real-text training inputs using the existing teacher service."""

import argparse
import json
import os
import shutil
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_retrieval_probe import allocate, collect, dense_capture, pair
from kvt_vllm.inkling_retrieval_run import cpu_snapshot
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest


def validate_inputs(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    plan = json.loads((directory / "capture-plan.json").read_text())
    rows = [json.loads(line) for line in (directory / "questions.jsonl").read_text().splitlines()]
    check_plan(plan)
    assert manifest["format"] == plan["training_queries"]["format"]
    assert manifest["format"] in ("inkling-realtext-queries-v3", "inkling-training-queries-v4")
    assert plan["synthetic"] is False and plan["split"] == "training_capture"
    assert manifest["plan_sha256"] == plan["plan_sha256"]
    assert manifest["questions_sha256"] == file_digest(directory / "questions.jsonl")
    assert len({r["uid"] for r in rows}) == len(rows)
    lookup = {r["uid"]: r for r in rows}
    assert set(lookup) == {j["uid"] for j in plan["items"]}
    groups = {}
    for split in ("fit", "calibration"):
        selected = [r for r in rows if r["split"] == split]
        assert {r["uid"] for r in selected} == set(plan["training_queries"][split])
        assert len(selected) == manifest[split]
        groups[split] = {u["group"] for r in selected for u in r["source_units"]}
    assert groups["fit"].isdisjoint(groups["calibration"])
    for job in plan["items"]:
        row = lookup[job["uid"]]
        assert row["input_ids_sha256"] == job["boundary"]["input_ids_sha256"]
        if row["gold_token_span"] is None:
            assert manifest["format"] == "inkling-training-queries-v4" and row["position_sampling"] == "uniform"
        else:
            assert 0 <= row["gold_token_span"][0] < row["gold_token_span"][1] <= job["prefix_length"]
        assert job["boundary"]["native_head_tokens"] == 12
    return manifest, plan, lookup


def capture_oracles(args, small):
    """Separate development-only references at the exact transferred boundaries."""
    plan = json.loads(args.oracle_plan.read_text())
    check_plan(plan)
    root = args.output.parent / "dev-native-prefix-oracles"
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "summary.json"
    result = (
        json.loads(manifest.read_text())
        if manifest.exists()
        else dict(plan_sha256=plan["plan_sha256"], purpose="oracle", records=[], complete=False)
    )
    assert result["plan_sha256"] == plan["plan_sha256"]
    for job in plan["items"]:
        if args.stop_at is not None and time.time() >= args.stop_at:
            break
        if any(r["uid"] == job["uid"] for r in result["records"]):
            continue
        ids = job["boundary"]["input_ids"][: job["prefix_length"]]
        nonce = uuid.uuid4().hex
        with ExitStack() as scope:
            arena = allocate(args.directory / "small" / nonce, small, small, ids, scope)
            receipt = small.call("/teacher-capture", dict(artifact=nonce, nonce=nonce, input_ids=ids, purpose="oracle"))
            assert receipt["prefix_sha256"] == digest(ids)
            assert {r["rank"] for r in receipt["rank_receipts"]} == set(range(8))
            folder = root / digest(job["uid"])
            folder.mkdir(exist_ok=True)
            refs = []
            for rank, envelope in enumerate(arena.envelopes("source")):
                path = folder / f"native.rank{rank}.pt"
                atomic_write(path, cpu_snapshot(envelope), tensor=True)
                refs.append(
                    dict(
                        rank=rank, file=str(path.relative_to(root)), sha256=file_digest(path), bytes=path.stat().st_size
                    )
                )
        result["records"].append(
            dict(
                uid=job["uid"],
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                prefix_length=len(ids),
                prefix_sha256=digest(ids),
                native=refs,
                receipt=receipt,
            )
        )
        atomic_write(manifest, result)
        print("oracle", job["uid"], flush=True)
    result["complete"] = len(result["records"]) == len(plan["items"])
    atomic_write(manifest, result)


@torch.inference_mode()
def run(args):
    manifest, plan, rows = validate_inputs(args.inputs)
    assert int(os.environ["INKLING_DONOR_VISITS"]) == args.collection_depth
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    assert (
        mini.metadata["implementation_sha256"]
        == small.metadata["implementation_sha256"]
        == depth.implementation_digest()
    )
    assert all(
        c.metadata["settings"]["enable_prefix_caching"] is False and c.metadata["hostname"] == os.uname().nodename
        for c in (mini, small)
    )
    args.action, args.dense_global = "train", True
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "manifest.json"
    design = dict(
        input_manifest_sha256=file_digest(args.inputs / "manifest.json"),
        plan_sha256=plan["plan_sha256"],
        source_sha256=file_digest(Path(__file__)),
        capture_helper_sha256=file_digest(Path(__file__).with_name("inkling_retrieval_probe.py")),
        donor_visits=args.collection_depth,
        periodic_auxiliary=args.periodic_aux,
        native_hidden=args.capture_hidden,
        samples=args.samples,
        query_positions="last32 suffix positions in the full original prompt",
        models={
            role: {key: client.metadata[key] for key in ("identity", "signature", "settings", "implementation_sha256")}
            for role, client in (("mini", mini), ("small", small))
        },
    )
    index = json.loads(path.read_text()) if path.exists() else dict(design=design, docs=[], complete=False)
    overrides = {}
    if getattr(args, "resume_contract", None):
        contract = json.loads(args.resume_contract.read_text())
        assert path.is_file() and not index["complete"] and file_digest(path) == contract["previous_manifest_sha256"]
        old = index["design"]
        assert digest(old) == contract["previous_design_sha256"]
        assert {k: v for k, v in old.items() if k != "source_sha256"} == {
            k: v for k, v in design.items() if k != "source_sha256"
        }
        assert len(index["docs"]) == contract["previous_documents"]
        overrides = contract["query_positions_by_uid"]
        pending = {j["uid"]: j for j in plan["items"] if j["uid"] not in {d["id"] for d in index["docs"]}}
        for uid, rule in overrides.items():
            job = pending[uid]
            assert job["boundary"]["input_ids_sha256"] == rule["input_ids_sha256"]
            assert len(rule["positions"]) == 32 and rule["positions"] == sorted(set(rule["positions"]))
            assert (
                job["prefix_length"]
                <= min(rule["positions"])
                <= max(rule["positions"])
                < len(job["boundary"]["input_ids"])
            )
        index.setdefault("capture_continuations", []).append(dict(previous_design=old, resume_contract=contract))
        design["query_positions"] += "; explicit per-UID exceptions in capture_continuations"
        index["design"] = design
    assert index["design"] == design
    deployment = dict(mini=mini.metadata, small=small.metadata)
    if deployment not in index.setdefault("deployments", []):
        index["deployments"].append(deployment)
    items = plan["items"][: args.limit]
    try:
        for job in items:
            if args.stop_at is not None and time.time() >= args.stop_at:
                break
            uid, stem = job["uid"], digest(job["uid"])
            existing = next((d for d in index["docs"] if d["id"] == uid), None)
            if existing:
                for key in ("sampled", "dense", "receipts"):
                    assert file_digest(args.output / existing[key]["file"]) == existing[key]["sha256"]
                if args.capture_hidden:
                    ref = existing["local_hidden"]
                    assert file_digest(Path(ref["path"])) == ref["sha256"]
                if args.periodic_aux:
                    aux = existing["periodic_auxiliary"]
                    assert file_digest(args.output / aux["file"]) == aux["sha256"]
                for query_file in existing["query_shards"]:
                    assert file_digest(args.output / query_file["file"]) == query_file["sha256"]
                continue
            started, row = time.perf_counter(), rows[uid]
            with ExitStack() as scope:
                donor, teacher, audit = pair(args, job, row, mini, small, scope)
                sample = args.output / f"{stem}.pt"
                dense = args.output / f"{stem}.all-global.pt"
                receipt = args.output / f"{stem}.receipts.json"
                collect(sample, donor, teacher, job, row, args)
                dense_capture(dense, donor, teacher, job)
                ids = job["boundary"]["input_ids"]
                positions = list(range(max(job["prefix_length"], len(ids) - 32), len(ids)))
                if uid in overrides:
                    positions = overrides[uid]["positions"]
                audit["queries"] = small.call(
                    "/teacher-queries",
                    dict(
                        uid=uid + "/capture/" + uuid.uuid4().hex,
                        purpose="train",
                        input_ids=ids,
                        query_positions=positions,
                    ),
                )
                audit["queries"]["original_uid"] = uid
                assert audit["queries"]["prompt_sha256"] == job["boundary"]["input_ids_sha256"]
                query_files = audit["queries"]["ranks"]
                assert {r["rank"] for r in query_files} == set(range(8))
                query_root = Path(audit["queries"]["directory"])
                archived = args.output / "query-shards" / stem
                archived.mkdir(parents=True, exist_ok=True)
                for query_file in query_files:
                    src, dst = query_root / query_file["file"], archived / query_file["file"]
                    assert file_digest(src) == query_file["sha256"]
                    shutil.copy2(src, dst)
                    assert file_digest(dst) == query_file["sha256"]
                audit["queries"]["original_directory"] = str(query_root)
                audit["queries"]["directory"] = str(archived)
                audit["split"] = row["split"]
                audit["source_prompt_sha256"] = row["source_prompt_sha256"]
                atomic_write(receipt, audit)
                record = dict(
                    id=uid,
                    split=row["split"],
                    family=row["family"],
                    source_prompt_sha256=row["source_prompt_sha256"],
                    context_sha256=row["context_sha256"],
                    input_ids_sha256=row["input_ids_sha256"],
                    file=sample.name,
                    sha256=file_digest(sample),
                    text_sha256=digest(job["messages"]),
                    sampled=dict(file=sample.name, sha256=file_digest(sample)),
                    dense=dict(file=dense.name, sha256=file_digest(dense)),
                    receipts=dict(file=receipt.name, sha256=file_digest(receipt)),
                    query_shards=[
                        dict(file=str((archived / q["file"]).relative_to(args.output)), sha256=q["sha256"])
                        for q in query_files
                    ],
                    query_positions=positions,
                    seconds=time.perf_counter() - started,
                    deployments={
                        role: client.metadata["deployment_sha256"]
                        for role, client in (("mini", mini), ("small", small))
                    },
                )
            if args.capture_hidden:
                hidden = audit["teacher"]["local_hidden"]
                assert hidden["input_ids_sha256"] == job["boundary"]["input_ids_sha256"] and hidden["tokens"] == len(
                    ids
                )
                record["local_hidden"] = {
                    k: hidden[k]
                    for k in (
                        "path",
                        "sha256",
                        "tensor_sha256",
                        "input_ids_sha256",
                        "tokens",
                        "shape",
                        "bytes",
                        "positions_sha256",
                    )
                }
            if args.periodic_aux:
                from kvt_vllm.inkling_periodic_aux import capture

                record["periodic_auxiliary"] = capture(
                    small, args.directory, job, args.output / f"{stem}.periodic.pt", "train"
                )
            index["docs"].append(record)
            index["complete"] = False
            atomic_write(path, index)
            print(json.dumps({k: record[k] for k in ("id", "split", "seconds")}), flush=True)
        index["complete"] = len(index["docs"]) == len(plan["items"])
        index["requested_complete"] = all(any(d["id"] == j["uid"] for d in index["docs"]) for j in items)
        index["expected_split_counts"] = {s: manifest[s] for s in ("fit", "calibration")}
        atomic_write(path, index)
        if args.oracle_plan and index["complete"]:
            capture_oracles(args, small)
    finally:
        POOL.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "output", "directory"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mini-port", type=int, default=19630)
    parser.add_argument("--small-port", type=int, default=19631)
    parser.add_argument("--capture-hidden", action="store_true")
    parser.add_argument("--periodic-aux", action="store_true")
    parser.add_argument("--collection-depth", type=int, choices=(12, 48), default=12)
    parser.add_argument("--samples", type=int, default=768)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--oracle-plan", type=Path)
    parser.add_argument("--resume-contract", type=Path)
    parser.add_argument("--stop-at", type=float, help="UTC epoch; do not begin another document after this time")
    run(parser.parse_args())
