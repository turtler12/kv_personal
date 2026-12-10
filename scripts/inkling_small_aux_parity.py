"""Compare every first-bank KV byte against untruncated native Small."""

import argparse
import json
import uuid
from pathlib import Path

import torch

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_transfer import atomic_write, file_digest


def run(a):
    service = Client(a.port)
    plan = json.loads(a.plan.read_text())
    source = max(plan["items"], key=lambda j: len(j["boundary"]["input_ids"]))["boundary"]["input_ids"]
    records = []
    a.output.mkdir(parents=True, exist_ok=False)
    for length in a.lengths:
        assert length <= len(source)
        ids = source[:length]
        replies = []
        for truncated in (False, True):
            reply = service.call(
                "/aux-capture",
                dict(
                    nonce=uuid.uuid4().hex,
                    purpose="auxiliary",
                    input_ids=ids,
                    truncate=truncated,
                    capture=True,
                    anchor_visit=a.anchor_visit,
                    capture_early=a.early_states,
                ),
            )
            replies.append(reply)
        checked = 0
        for rank in range(8):
            objs = []
            for reply in replies:
                ref = next(r for r in reply["ranks"] if r["rank"] == rank)
                p = a.result_root / Path(ref["path"]).relative_to("/result")
                assert file_digest(p) == ref["sha256"]
                objs.append(torch.load(p, weights_only=True, map_location="cpu"))
            for visit in range(5, a.anchor_visit + 1, 6):
                for group in ("k", "v"):
                    left, right = [o.get("global_banks", {5: {"k": o["k"], "v": o["v"]}})[visit][group] for o in objs]
                    assert left.shape == right.shape == (length, 1, 128)
                    assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
                    checked += left.numel() * left.element_size()
            if a.early_states:
                left, right = [o["early_states"] for o in objs]
                assert left["signature"] == right["signature"] and len(left["states"]) == a.anchor_visit
                for x, y in zip(left["states"], right["states"], strict=True):
                    assert x["kv_start"] == y["kv_start"] and x["conv_start"] == y["conv_start"]
                    for group in x["groups"]:
                        v, w = x["groups"][group], y["groups"][group]
                        assert torch.equal(v.contiguous().view(torch.uint8), w.contiguous().view(torch.uint8))
                        checked += v.numel() * v.element_size()
        records.append(dict(length=length, equal_bytes=checked, replies=replies))
        atomic_write(a.output / "summary.json", dict(complete=False, records=records))
        print(length, checked, "all native first-bank bytes match", flush=True)
    atomic_write(
        a.output / "summary.json",
        dict(
            complete=True,
            records=records,
            scope="all positions, all8 TP ranks, exact declared native global K/V and optional completed early states; no later-state equivalence claim",
            anchor_visit=a.anchor_visit,
            early_states=a.early_states,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "output", "result-root"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--anchor-visit", type=int, choices=[5, 11, 17], default=5)
    p.add_argument("--early-states", action="store_true")
    p.add_argument("--port", type=int, default=19631)
    p.add_argument("--lengths", nargs="+", type=int, default=[2047, 2049, 8189])
    run(p.parse_args())
