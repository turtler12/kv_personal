"""Run fresh native controls or a frozen mapper on a synthetic retrieval panel."""

import argparse
import importlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_quality import final_content_response
from scripts.inkling_retrieval_panel import correct


@torch.inference_mode()
def run(args):
    transport = importlib.import_module(args.transport_module)
    plan = json.loads(args.plan.read_text())
    pilot.check_plan(plan)
    assert plan["synthetic"]
    gold = {r["uid"]: r for r in map(json.loads, args.gold.read_text().splitlines())}
    assert set(gold) == {j["uid"] for j in plan["items"]}
    args.output.mkdir(parents=True, exist_ok=False)
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    assert (
        mini.metadata["implementation_sha256"]
        == small.metadata["implementation_sha256"]
        == transport.implementation_digest()
    )
    assert mini.metadata["directory"] == small.metadata["directory"] == str(args.directory)
    deployment = dict(
        mini=mini.metadata,
        small=small.metadata,
        plan_sha256=plan["plan_sha256"],
        gold_sha256=file_digest(args.gold),
        label=args.label,
        timing_claim=False,
        transport_module=args.transport_module,
    )
    resident = None
    if args.checkpoint:
        index = json.loads((args.checkpoint / "index.json").read_text())
        depth = index.get("source_visit_limit", 48)
        os.environ["INKLING_DONOR_VISITS"] = str(depth)
        os.environ["INKLING_RIDGE_DTYPE"] = "bfloat16"
        resident = transport.resident_class(args.checkpoint, index["run"]["provenance"], device=args.device)
        deployment.update(
            checkpoint_index_sha256=file_digest(args.checkpoint / "index.json"),
            source_visit_limit=depth,
            weight_dtypes=sorted({str(e[3].dtype) for e in resident._entries}),
        )
    atomic_write(args.output / "deployment.json", deployment)
    records = []
    try:
        for job in plan["items"]:
            ids = job["boundary"]["input_ids"]
            assert digest(ids) == gold[job["uid"]]["input_ids_sha256"]
            for arm in ["mapped"] if resident else ["native-mini", "native-small"]:
                nonce, arenas = uuid.uuid4().hex, []
                artifact = digest([nonce, args.label, job["uid"]])
                row = dict(
                    uid=job["uid"],
                    arm=arm,
                    label=args.label,
                    status="error",
                    kind=gold[job["uid"]]["kind"],
                    input_ids_sha256=digest(ids),
                    gold=gold[job["uid"]]["gold"],
                )
                began = time.monotonic()
                mapper = heads = None
                try:
                    body = dict(nonce=nonce, job=job, max_tokens=0)
                    service = mini if arm == "native-mini" else small
                    if arm == "native-mini":
                        body["native_mini"] = True
                    if resident:
                        head, end = job["boundary"]["native_head_tokens"], job["prefix_length"]
                        arena = transport.create_arena(
                            args.directory / "small" / artifact, mini.metadata, small.metadata, ids[:end]
                        )
                        arenas.append(arena)
                        (args.directory / "mini" / artifact).symlink_to(arena.directory)
                        h_artifact = digest([nonce, "head"])
                        h_arena = transport.create_arena(
                            args.directory / "small" / h_artifact, small.metadata, small.metadata, ids[:head]
                        )
                        arenas.append(h_arena)
                        small.call("/head-capture", dict(nonce=nonce, input_ids=ids[:head], artifact=h_artifact))
                        row["donor_capture"] = mini.call(
                            "/capture", dict(nonce=nonce, input_ids=ids[:end], artifact=artifact)
                        )
                        heads = h_arena.envelopes("source")
                        mapper = transport.FastMapper(
                            resident, arena, provenance=index["run"]["provenance"], batch_rows=args.batch_rows
                        )
                        row["translation"] = mapper.run_head(artifact, heads, head)
                        body.update(artifact=artifact, prefix_length=end)
                    result = service.call("/quality", body)
                    assert result["input_ids_sha256"] == digest(ids) and result["generation"] == job["generation"]
                    assert final_content_response(
                        result["response"], {"kind": "python", "response_format": "inkling-final-content-v1"}
                    )
                    if resident:
                        assert len(result["load_receipts"]) == small.metadata["identity"]["world"]
                    row.update(
                        status="ok",
                        result=result,
                        correct=correct(result["response"]["text"], row["gold"]),
                        full_request_seconds=time.monotonic() - began,
                    )
                except Exception as exc:
                    row["error"] = repr(exc)
                    raise
                finally:
                    mapper = heads = None
                    for arena in arenas:
                        path = arena.directory
                        arena.close()
                        shutil.rmtree(path)
                    (args.directory / "mini" / artifact).unlink(missing_ok=True)
                    records.append(row)
                    atomic_write(args.output / (nonce + ".json"), row)
                    atomic_write(args.output / "summary.json", dict(complete=False, records=records))
                    print(json.dumps({k: row.get(k) for k in ("uid", "arm", "correct", "status", "error")}), flush=True)
    finally:
        if resident:
            resident.close()
    atomic_write(args.output / "summary.json", dict(complete=True, records=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "gold", "directory", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--label", required=True)
    p.add_argument("--transport-module", default="kvt_vllm.inkling_depth_transfer")
    p.add_argument("--mini-port", type=int, default=19630)
    p.add_argument("--small-port", type=int, default=19631)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-rows", type=int, default=4096)
    run(p.parse_args())
