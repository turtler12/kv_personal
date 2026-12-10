"""Export source and opening state for saved exact-prompt auxiliary development rows."""

import argparse
import json
import os
import shutil
import uuid
from pathlib import Path

import torch

from kvt_vllm import inkling_depth_transfer as transport
from kvt_vllm.inkling_compact_timing import Client
from kvt_vllm.inkling_retrieval_run import cpu_snapshot
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest


@torch.inference_mode()
def run(a):
    os.environ["INKLING_DONOR_VISITS"] = str(a.source_visits)
    plan = json.loads(a.plan.read_text())
    if not a.fresh_aux and not a.answers:
        raise ValueError("saved answers or fresh auxiliary capture required")
    records = {v["uid"]: v for v in json.loads(a.answers.read_text())["records"]} if a.answers else {}
    mini, small = Client(a.mini_port), Client(a.small_port)
    assert (
        mini.metadata["implementation_sha256"]
        == small.metadata["implementation_sha256"]
        == transport.implementation_digest()
    )
    a.output.mkdir(parents=True, exist_ok=False)
    result = []
    for job in plan["items"]:
        if a.uid and job["uid"] not in a.uid:
            continue
        previous = records[job["uid"]] if a.answers else None
        if previous:
            assert previous["status"] == "ok" and previous["input_ids_sha256"] == digest(job["boundary"]["input_ids"])
        ids, end, head = job["boundary"]["input_ids"], job["prefix_length"], job["boundary"]["native_head_tokens"]
        nonce = uuid.uuid4().hex
        artifact, h_artifact = digest([nonce, "source"]), digest([nonce, "head"])
        arena = transport.create_arena(a.directory / "small" / artifact, mini.metadata, small.metadata, ids[:end])
        h_arena = transport.create_arena(a.directory / "small" / h_artifact, small.metadata, small.metadata, ids[:head])
        link = a.directory / "mini" / artifact
        link.symlink_to(arena.directory)
        try:
            if a.fresh_aux:
                auxiliary_capture = small.call(
                    "/aux-capture",
                    dict(
                        nonce=nonce,
                        input_ids=ids[:end],
                        purpose="auxiliary",
                        truncate=True,
                        capture=True,
                        anchor_visit=17,
                        capture_early=True,
                        capture_local_hidden=a.capture_hidden,
                        deployment_sha256=small.metadata["deployment_sha256"],
                    ),
                )
            else:
                auxiliary_capture = previous["auxiliary_capture"]
            assert auxiliary_capture["prompt_sha256"] == digest(ids[:end])
            head_capture = small.call("/head-capture", dict(nonce=nonce, input_ids=ids[:head], artifact=h_artifact))
            donor_capture = mini.call("/capture", dict(nonce=nonce, input_ids=ids[:end], artifact=artifact))
            folder = a.output / digest(job["uid"])
            folder.mkdir()
            snapshots = {}
            for role, envelopes in (("source", arena.envelopes("source")), ("head", h_arena.envelopes("source"))):
                refs = []
                for rank, envelope in enumerate(envelopes):
                    path = folder / f"{role}.rank{rank}.pt"
                    atomic_write(path, cpu_snapshot(envelope), tensor=True)
                    refs.append(dict(rank=rank, path=str(path), sha256=file_digest(path), bytes=path.stat().st_size))
                snapshots[role] = refs
            path = folder / "embeddings.pt"
            atomic_write(
                path,
                dict(embeddings=cpu_snapshot(arena.tensor("embeddings")), prefix_sha256=arena.config["prefix_sha256"]),
                tensor=True,
            )
            snapshots["embeddings"] = dict(path=str(path), sha256=file_digest(path), bytes=path.stat().st_size)
            periodic = None
            if a.periodic_aux:
                from kvt_vllm.inkling_periodic_aux import capture

                periodic = capture(small, a.directory, job, folder / "periodic.pt", "oracle", save_native=True)
            result.append(
                dict(
                    uid=job["uid"],
                    input_ids_sha256=digest(ids),
                    state_snapshots=snapshots,
                    donor_capture=donor_capture,
                    head_capture=head_capture,
                    auxiliary_capture=auxiliary_capture,
                    periodic_auxiliary=periodic,
                    original_answer_file=str(a.answers) if a.answers else None,
                    original_answer_file_sha256=file_digest(a.answers) if a.answers else None,
                )
            )
            atomic_write(
                a.output / "summary.json",
                dict(
                    complete=False,
                    plan_sha256=plan["plan_sha256"],
                    records=result,
                    source_visit_limit=a.source_visits,
                    fresh_auxiliary_capture=a.fresh_aux,
                ),
            )
            print(job["uid"], flush=True)
        finally:
            for obj in (arena, h_arena):
                path = obj.directory
                obj.close()
                shutil.rmtree(path)
            link.unlink(missing_ok=True)
    atomic_write(
        a.output / "summary.json",
        dict(
            complete=True,
            plan_sha256=plan["plan_sha256"],
            records=result,
            mini=mini.metadata,
            small=small.metadata,
            source_visit_limit=a.source_visits,
            fresh_auxiliary_capture=a.fresh_aux,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "directory", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--mini-port", type=int, default=19630)
    p.add_argument("--small-port", type=int, default=19631)
    p.add_argument("--answers", type=Path)
    p.add_argument("--capture-hidden", action="store_true")
    p.add_argument("--periodic-aux", action="store_true")
    p.add_argument("--fresh-aux", action="store_true")
    p.add_argument("--source-visits", type=int, choices=[6, 48], default=48)
    p.add_argument("--uid", nargs="+")
    run(p.parse_args())
