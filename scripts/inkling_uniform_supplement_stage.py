"""CPU-stage two positive development candidates; never launch a GPU job."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from scripts.inkling_dev_decoder_queue import matched_evaluation, stage
from scripts.inkling_official_inventory import read, save


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(a):
    payload = a.root / "payload"
    original = read(payload / "replication-dev12/tail1024-plan.json")
    variants = [("anchor-refresh-matched", a.anchor), ("grid-genuine-uniform", a.genuine)]
    cases = []
    for name, source in variants:
        plan = read(source / "plan.json")
        matched_evaluation(original, plan)
        assert len(plan["items"]) == 12 and all(j["generation"]["max_tokens"] == 2048 for j in plan["items"])
        cases.append(
            dict(
                name=name,
                kind="mapped",
                plan=str(source / "plan.json"),
                plan_sha256=plan["plan_sha256"],
                variant=str(source),
                receiver=str(source.parent / "small"),
            )
        )
    # Existing shared decoder treats its first case as the full original plan.
    assert "compact_memory_route" not in read(a.anchor / "plan.json")
    save(payload / "cases.json", dict(cases=cases))
    stage(SimpleNamespace(config=payload / "cases.json", output=payload / "queue"))
    evidence = payload / "evidence"
    evidence.mkdir()
    proof = read(a.proof)
    assert proof["complete"] and proof["n"] == 12
    shutil.copy2(a.proof, evidence / "genuine-uniform-state-proof.json")
    shutil.copytree(a.genuine_weights, evidence / "genuine-uniform-weights")
    files = []
    for tensor in sorted((payload / "queue/small").glob("*.pt")):
        receipt = tensor.with_suffix(".json")
        r = read(receipt)
        assert sha(tensor) == r["sha256"]
        files.append(
            dict(
                path=str(tensor.relative_to(payload)),
                sha256=r["sha256"],
                bytes=tensor.stat().st_size,
                receipt=str(receipt.relative_to(payload)),
                receipt_sha256=sha(receipt),
            )
        )
    assert len(files) == 192
    contract = dict(
        complete=True,
        cases=[c["name"] for c in cases],
        n_per_case=12,
        files=files,
        queue_sha256=sha(payload / "queue/queue.json"),
        original_plan_sha256=original["plan_sha256"],
        source_mappings={name: sha(source / "mapping.json") for name, source in variants},
        genuine_weights_index_sha256=sha(a.genuine_weights / "index.json"),
        genuine_state_proof_sha256=sha(a.proof),
        gpu_calls=0,
        excluded="Distilled residual failed calibration and is not included",
        controls="Existing paired native Mini/Small answers; no extra native generation in this queue",
    )
    save(payload / "ready-data.json", contract)
    print(json.dumps({k: v for k, v in contract.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "anchor", "genuine", "genuine-weights", "proof"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
