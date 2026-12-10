"""Check a new native auxiliary capture against the frozen disk-route target bytes."""

import argparse
import json
import shutil
import uuid
from contextlib import ExitStack
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm.inkling_aux_device import AuxArena, apply_auxiliary
from kvt_vllm.inkling_small_aux_map import AuxWeights
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


def read_ref(ref, proofdir):
    # Historical machine paths may differ. Basenames and all reference hashes remain pinned.
    p = proofdir / Path(ref["path"]).name
    _require(file_digest(p) == ref["sha256"], "frozen parity artifact changed")
    return torch.load(p, weights_only=True, mmap=True, map_location="cpu")


@torch.inference_mode()
def gate(a):
    from kvt_vllm.inkling_cuda_arena import POOL, DeviceArena

    plan = json.loads(a.plan.read_text())
    refs = json.loads((a.proof / "summary.json").read_text())
    _require(refs["complete"], "incomplete frozen proof")
    refs = {r["uid"]: r for r in refs["records"]}
    weights = AuxWeights(a.checkpoint, a.device)
    mini, small = base.Client(a.mini_port), base.Client(a.small_port)
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    try:
        for job in plan["items"]:
            uid = job["uid"]
            r = refs[uid]
            ids = job["boundary"]["input_ids"][: job["prefix_length"]]
            h = job["boundary"]["native_head_tokens"]
            early = r["auxiliary_capture"]["capture_early"]
            _require(
                r["auxiliary_capture"]["prompt_sha256"] == digest(ids)
                and r["translation"]["auxiliary"]["checkpoint_index_sha256"] == weights.sha256,
                "different frozen proof recipe",
            )
            ref_dir = a.proof / ("transfer-" + digest(uid))
            nonce = uuid.uuid4().hex
            with ExitStack() as lifetime:

                def hold(obj):
                    lifetime.callback(shutil.rmtree, obj.directory)
                    lifetime.callback(obj.close)
                    return obj

                tag = digest([nonce, "device"])
                aux = hold(AuxArena.create(a.directory / "small" / tag, small.metadata, ids, weights.anchor, early))
                target = hold(
                    DeviceArena.from_deployments(
                        a.directory / "small" / digest([nonce, "target"]), mini.metadata, small.metadata, ids
                    )
                )
                reply = small.call("/aux-device-capture", dict(nonce=nonce, artifact=tag, input_ids=ids))
                frozen = [read_ref(e, ref_dir)["snapshot"] for e in r["state_snapshots"]["target"]]
                _require([e["rank"] for e in frozen] == list(range(8)), "frozen rank ordering differs")
                for rank, e in enumerate(frozen):
                    for v, s in aux.slots:
                        expected = e["states"][v]["groups"][s]
                        _require(
                            torch.equal(aux.tensor(rank, v, s).cpu(), expected),
                            f"native auxiliary differs at {rank}/{v}/{s}",
                        )
                    for v, saved in enumerate(e["states"]):
                        for s, t in saved["groups"].items():
                            dest = target.tensor(f"target/{rank}/{v}/{s}")
                            dest.copy_(t)
                            # Poison every element the overlay is responsible for.
                            if (v, s) in aux.slots:
                                dest.fill_(float("nan"))
                            elif v % 6 == 5 and v > weights.anchor and s in ("cached_k", "cached_v"):
                                dest[h:].fill_(float("nan"))
                emb = read_ref(r["state_snapshots"]["embeddings"], ref_dir)
                _require(emb["prefix_sha256"] == digest(ids), "embedding evidence from another prefix")
                target.tensor("embeddings").copy_(emb["embeddings"])
                overlay = apply_auxiliary
                if a.fast:
                    from kvt_vllm.inkling_aux_fast import apply_auxiliary_fast

                    overlay = apply_auxiliary_fast
                receipt = overlay(target, aux, weights, h, reply)
                count, total = 0, 0
                for rank, e in enumerate(frozen):
                    for v, saved in enumerate(e["states"]):
                        for s, t in saved["groups"].items():
                            _require(
                                torch.equal(target.tensor(f"target/{rank}/{v}/{s}").cpu(), t),
                                f"final overlay differs at {rank}/{v}/{s}",
                            )
                            count += 1
                            total += t.numel() * t.element_size()
                _require(count == 2304, "incomplete target proof")
                rows.append(
                    dict(
                        uid=uid,
                        prefix_sha256=digest(ids),
                        prefix_length=len(ids),
                        anchor=weights.anchor,
                        early=early,
                        native_groups_per_rank=len(aux.slots),
                        all_target_tensors_equal=count,
                        equal_target_bytes=total,
                        frozen_snapshot_sha256=[s["sha256"] for s in r["state_snapshots"]["target"]],
                        device_capture=reply,
                        overlay=receipt,
                    )
                )
                atomic_write(a.output / "proof.json", dict(complete=False, items=rows))
    finally:
        POOL.clear()
    atomic_write(a.output / "proof.json", dict(complete=True, items=rows, code_sha256=file_digest(Path(__file__))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for s in ("plan", "checkpoint", "proof", "directory", "output"):
        p.add_argument("--" + s, type=Path, required=True)
    p.add_argument("--mini-port", type=int, default=19630)
    p.add_argument("--small-port", type=int, default=19631)
    p.add_argument("--device", default="cuda:4")
    p.add_argument("--fast", action="store_true")
    gate(p.parse_args())
