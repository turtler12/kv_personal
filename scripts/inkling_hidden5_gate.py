"""Check the native Small hidden stream across two chunked capture routes on one training prefix."""

import argparse
import json
import uuid
from contextlib import ExitStack
from pathlib import Path

from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_retrieval_probe import allocate
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest


def gate(a):
    small = Client(a.small_port)
    p = json.loads(a.plan.read_text())
    job = next(j for j in p["items"] if j["prefix_length"] >= 2049)
    ids = job["boundary"]["input_ids"][:2049]
    refs = []
    with ExitStack() as s:
        for route in ("/teacher-capture", "/aux-capture"):
            tag = uuid.uuid4().hex
            body = dict(nonce=tag, input_ids=ids, capture_local_hidden=True)
            if route == "/teacher-capture":
                allocate(a.directory / "small" / tag, small, small, ids, s)
                body.update(artifact=tag, purpose="train")
            else:
                body.update(purpose="auxiliary", truncate=True, capture=True, anchor_visit=17, capture_early=True)
            ref = small.call(route, body)["local_hidden"]
            assert ref["tokens"] == 2049 and ref["input_ids_sha256"] == digest(ids) and ref["extra_model_forwards"] == 0
            assert ref["logical_visit"] == 5 and ref["shape"][:2] == [2049, 3] and len(ref["trace"]) >= 2
            assert ref["trace"][0]["start"] == 0 and ref["trace"][-1]["stop"] == 2049
            assert sorted(r["rank"] for r in ref["rank_receipts"]) == list(range(8))
            assert file_digest(Path(ref["path"])) == ref["sha256"]
            refs.append(ref)
    assert refs[0]["tensor_sha256"] == refs[1]["tensor_sha256"]
    atomic_write(
        a.output,
        dict(
            complete=True,
            training_uid=job["uid"],
            prefix_sha256=digest(ids),
            tensor_sha256=refs[0]["tensor_sha256"],
            routes=refs,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("plan", "directory", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--small-port", type=int, required=True)
    gate(p.parse_args())
