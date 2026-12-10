"""Produce grid-transfer evaluation inputs using Mini6 on the prefix and Small on a fixed eighth."""

import argparse
import os
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

import torch

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_periodic_aux import capture, positions
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_retrieval_probe import allocate, close_link
from kvt_vllm.inkling_transfer import atomic_write, digest
from scripts.inkling_official_inventory import read, sha


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    assert os.environ["INKLING_DONOR_VISITS"] == "6"
    plan = read(a.plan)
    check_plan(plan)
    w = read(a.weights / "index.json")
    path = a.weights / "weights.pt"
    assert w["format"] == "inkling-compact-grid-readout-v1" and w["complete"] and sha(path) == w["weights_sha256"]
    projection = torch.load(path, mmap=True, weights_only=True, map_location="cpu")["projection"]
    mini, small = Client(a.mini_port), Client(a.small_port)
    assert mini.metadata["role"] == "mini" and small.metadata["role"] == "small"
    assert not any(client.metadata["settings"]["enable_prefix_caching"] for client in (mini, small))
    contract = dict(
        plan_sha256=plan["plan_sha256"],
        checkpoint_index_sha256=sha(a.weights / "index.json"),
        source_visit_limit=6,
        small_full_original_prefill=False,
        code_sha256=sha(Path(__file__)),
        source_evaluation_only=True,
    )
    a.output.mkdir(parents=True, exist_ok=True)
    geometry = {k: small.metadata[k] for k in ("identity", "signature")}
    geometry_path = a.output / "small" / "engine.json"
    geometry_path.parent.mkdir(exist_ok=True)
    if geometry_path.exists():
        assert read(geometry_path) == geometry
    else:
        atomic_write(geometry_path, geometry)
    contract["small_geometry_sha256"] = sha(geometry_path)
    receipt = a.output / "summary.json"
    history = (
        read(receipt)
        if receipt.exists()
        else dict(**contract, records=[], complete=False, mini=mini.metadata, small=small.metadata)
    )
    assert all(history[k] == v for k, v in contract.items())
    if history["complete"]:
        assert [row["uid"] for row in history["records"]] == [j["uid"] for j in plan["items"]]
        return
    seen = {r["uid"]: r for r in history["records"]}
    try:
        for j in plan["items"]:
            if getattr(a, "stop_at", None) and time.time() >= a.stop_at:
                break
            uid = j["uid"]
            ids = j["boundary"]["input_ids"]
            n = j["prefix_length"]
            h = j["boundary"]["native_head_tokens"]
            assert digest(ids) == j["boundary"]["input_ids_sha256"]
            pos = positions(n, h)
            assert h < len(pos) < n, "submit only genuine nonempty compressed transfer rows"
            folder = a.output / digest(uid)
            folder.mkdir(exist_ok=True)
            if uid in seen:
                old = seen[uid]
                aux = old["periodic_auxiliary"]
                assert (
                    old["input_ids_sha256"] == digest(ids)
                    and sha(Path(old["projected_mini"]["path"])) == old["projected_mini"]["sha256"]
                )
                for f in [aux, *aux["native_ranks"]]:
                    assert sha(folder / f["file"]) == f["sha256"]
                continue
            tag = uuid.uuid4().hex
            artifact = digest([tag, uid])
            with ExitStack() as life:
                arena = allocate(a.directory / "small" / artifact, mini, small, ids[:n], life)
                close_link(a.directory / "mini" / artifact, arena.directory, life)
                donor = mini.call("/capture", dict(nonce=tag, artifact=artifact, input_ids=ids[:n]))
                trace = donor["donor_step_trace"]
                assert len(trace) == 8 and all(
                    sum(s["tokens"] for s in seq) == n and all(s["visits"] == 6 for s in seq) for seq in trace
                )
                cols = [
                    arena.tensor(f"source/{rank}/5/{state}").flatten(1)
                    for state in ("cached_k", "cached_v")
                    for rank in range(8)
                ]
                cols.append(arena.tensor("embeddings").flatten(1))
                assert all(len(t) == n for t in cols)
                cols = [t.cpu() for t in cols]
                z = torch.cat([torch.cat([t[i : i + 512] for t in cols], 1) @ projection for i in range(0, n, 512)])
            file = folder / "mini-projected.pt"
            atomic_write(
                file,
                dict(
                    projected=z,
                    uid=uid,
                    prefix_sha256=digest(ids[:n]),
                    checkpoint_index_sha256=contract["checkpoint_index_sha256"],
                ),
                tensor=True,
            )
            # This endpoint records the actual native state of the compressed input.
            # Only these predeclared original positions are passed to Small.
            compact = capture(small, a.directory, j, folder / "periodic.pt", "oracle", save_native=True)
            assert compact["compressed_sha256"] == digest([ids[k] for k in pos]) and len(compact["native_ranks"]) == 8
            history["records"].append(
                dict(
                    uid=uid,
                    input_ids_sha256=digest(ids),
                    periodic_auxiliary=compact,
                    projected_mini=dict(path=str(file.resolve()), sha256=sha(file)),
                    donor_capture=donor,
                )
            )
            atomic_write(receipt, history)
            print(uid, n, len(pos), flush=True)
        history["complete"] = len(history["records"]) == len(plan["items"])
        assert history["complete"] or getattr(a, "stop_at", None) and time.time() >= a.stop_at
        atomic_write(receipt, history)
    finally:
        POOL.clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "weights", "output", "directory"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("small-port", "mini-port"):
        p.add_argument("--" + key, type=int, required=True)
    p.add_argument("--stop-at", type=float)
    p.add_argument("--threads", type=int, default=8)
    run(p.parse_args())
