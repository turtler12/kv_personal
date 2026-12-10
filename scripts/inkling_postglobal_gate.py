"""Compare an early global cut with full Small on identical prompt IDs and prefill chunks."""

import argparse
import json
import uuid
from pathlib import Path

import torch

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_postglobal_aux import capture_route
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


def read_rank(ref, kind, root):
    path_key, sha_key = ("path", "sha256") if kind == "banks" else ("post_path", "post_sha256")
    path = root / Path(ref[path_key]).relative_to("/result")
    _require(file_digest(path) == ref[sha_key], "capture artifact changed")
    return torch.load(path, weights_only=True, mmap=True)


def compare_ranks(left, right, anchor, ids_hash, root):
    _require(left["rank"] == right["rank"], "rank differs")
    banks = [read_rank(r, "banks", root) for r in (left, right)]
    posts = [read_rank(r, "post", root) for r in (left, right)]
    _require(all(r["input_sha256"] == ids_hash and r["anchor"] == anchor for r in posts), "postglobal ID mismatch")
    _require(all(r["input_ids_sha256"] == ids_hash for r in banks), "global bank ID mismatch")

    def same(a, b, name):
        _require(a.dtype == b.dtype and torch.equal(a, b), f"native mismatch at {name}")
        return a.numel()

    elements = 0
    count = 0
    for v in range(5, anchor + 1, 6):
        for s in ("k", "v"):
            elements += same(banks[0]["global_banks"][v][s], banks[1]["global_banks"][v][s], (v, s))
            count += 1
    for s in ("k", "v"):
        elements += same(posts[0][s], posts[1][s], ("projection", s))
        count += 1
    for v, (a, b) in enumerate(zip(*(p["early"]["states"] for p in posts), strict=True)):
        _require(a["groups"].keys() == b["groups"].keys() and len(a["groups"]) == 6, "missing native state")
        for s in a["groups"]:
            elements += same(a["groups"][s], b["groups"][s], (v, s))
            count += 1
    _require(count == 6 * (anchor + 1) + 2 + 2 * ((anchor + 1) // 6), "incomplete native state comparison")
    return dict(rank=left["rank"], tensors=count, elements=elements)


def gate(a):
    client = Client(a.port)
    ids = max((j["boundary"]["input_ids"] for j in json.loads(a.plan.read_text())["items"]), key=len)
    _require(max(a.lengths) <= len(ids) and min(a.lengths) > 0, "plan lacks requested token span")
    _require(not a.output.exists(), "gate already exists")
    rows = []
    for anchor in a.anchors:
        for n in a.lengths:
            prompt = ids[:n]
            pin = digest(prompt)
            refs = []
            for truncate in (False, True):
                refs.append(
                    client.call(
                        capture_route,
                        dict(
                            nonce=uuid.uuid4().hex,
                            purpose="auxiliary",
                            input_ids=prompt,
                            anchor_visit=anchor,
                            capture_early=True,
                            truncate=truncate,
                        ),
                    )
                )
            _require(
                all(
                    v["prompt_sha256"] == pin and v["tokens"] == n and v["complete_blocks"] == anchor + 1 for v in refs
                ),
                "capture provenance differs",
            )
            full, cut = (sorted(v["ranks"], key=lambda r: r["rank"]) for v in refs)
            _require([r["rank"] for r in full] == [r["rank"] for r in cut] == list(range(8)), "missing ranks")
            matched = [compare_ranks(x, y, anchor, pin, a.result_root) for x, y in zip(full, cut, strict=True)]
            rows.append(dict(length=n, anchor=anchor, prompt_sha256=pin, matched=matched, full=refs[0], cut=refs[1]))
            atomic_write(a.output, dict(complete=False, rows=rows))
    atomic_write(a.output, dict(complete=True, rows=rows, deployment=client.metadata))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--result-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--port", type=int, default=19631)
    p.add_argument("--anchors", type=int, choices=(5, 11), nargs="+", default=[5, 11])
    p.add_argument("--lengths", type=int, nargs="+", default=[2047, 2049])
    gate(p.parse_args())
