"""Capture and validate a fixed sequence of genuine-only Small grid and Mini source groups."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_dev_grid_memory import full_mini_projection
from scripts.inkling_grid_eval_capture import run as capture
from scripts.inkling_official_dev_screen import checked_load


def gate(reference, new, weights):
    prior = {r["uid"]: r for r in json.loads(reference.read_text())["records"]}
    actual = json.loads(new.read_text())
    assert actual["complete"] and len(actual["records"]) == 2
    proj = torch.load(weights / "weights.pt", weights_only=True, mmap=True)["projection"]
    cells = []
    for row in actual["records"]:
        old = prior[row["uid"]]
        z = checked_load(row["projected_mini"], Path("/"), Path("/"))
        emb = checked_load(old["state_snapshots"]["embeddings"], Path("/"), Path("/"))
        target = full_mini_projection(old, emb, proj, len(z["projected"]))
        assert z["prefix_sha256"] == emb["prefix_sha256"] and torch.equal(z["projected"], target)
        count = 0
        for a, b in zip(
            old["periodic_auxiliary"]["native_ranks"], row["periodic_auxiliary"]["native_ranks"], strict=True
        ):
            refs = [
                dict(path=str(Path(anchor["path"]).parent / entry["file"]), sha256=entry["sha256"])
                for anchor, entry in [(old["state_snapshots"]["embeddings"], a), (row["projected_mini"], b)]
            ]
            oa, ob = (checked_load(ref, Path("/"), Path("/")) for ref in refs)
            assert oa["prefix_sha256"] == ob["prefix_sha256"] and oa["identity"] == ob["identity"]
            for sa, sb in zip(oa["snapshot"]["states"], ob["snapshot"]["states"], strict=True):
                assert (
                    sa["groups"].keys() == sb["groups"].keys()
                    and sa["kv_start"] == sb["kv_start"]
                    and sa["conv_start"] == sb["conv_start"]
                )
                for name, val in sa["groups"].items():
                    assert torch.equal(val, sb["groups"][name])
                    count += 1
        assert count == 2304
        cells.append(
            dict(
                uid=row["uid"],
                projected_shape=list(target.shape),
                mini_projection_bitwise=True,
                native_compact_tensor_equal=count,
                original_prefix_sha256=z["prefix_sha256"],
            )
        )
    return dict(complete=True, records=cells, reference_sha256=file_digest(reference), source_sha256=file_digest(new))


def run(a):
    r = a.root
    contract = json.loads((r / "ready.json").read_text())
    w = Path(contract["weights"])

    def collect(plan, output):
        capture(
            SimpleNamespace(
                plan=plan,
                weights=w,
                output=output,
                directory=a.directory,
                threads=8,
                small_port=a.small_port,
                mini_port=a.mini_port,
                stop_at=a.stop_at,
            )
        )

    probe = r / "gate-capture"
    collect(r / "gate-plan.json", probe)
    p = gate(Path(contract["dev_export"]), probe / "summary.json", w)
    atomic_write(r / "feature-gate.json", p)
    completed = []
    for j in contract["groups"]:
        if time.time() >= a.stop_at:
            break
        stem = r / "inputs" / j["root"]
        plan = stem / "capture-plan.json"
        assert (
            file_digest(plan) == j["capture_file_sha256"]
            and json.loads(plan.read_text())["plan_sha256"] == j["capture_plan_sha256"]
        )
        folder = r / "captures" / j["root"]
        collect(plan, folder)
        index = json.loads((folder / "summary.json").read_text())
        completed.append(
            dict(
                root=j["root"],
                n=len(index["records"]),
                complete=index["complete"],
                sha256=file_digest(folder / "summary.json"),
            )
        )
        atomic_write(
            r / "progress.json", dict(groups=completed, n=sum(x["n"] for x in completed), receipt=digest(completed))
        )
        if not index["complete"]:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "directory"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--small-port", type=int, required=True)
    p.add_argument("--mini-port", type=int, required=True)
    p.add_argument("--stop-at", type=float, required=True)
    run(p.parse_args())
