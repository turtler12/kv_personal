"""Prove a folded V residual changes only non-opening global values in dev caches."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def exact(a, b):
    assert a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def run(a):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()

    def read(p):
        return json.loads(p.read_text())

    parent, candidate = read(a.parent / "mapping.json"), read(a.candidate / "mapping.json")
    p, c = read(a.parent / "plan.json"), read(a.candidate / "plan.json")
    assert parent["plan_sha256"] == p["plan_sha256"] and candidate["plan_sha256"] == c["plan_sha256"]
    pp, cc = [json.loads(json.dumps(plan)) for plan in (p, c)]
    for plan in (pp, cc):
        del plan["plan_sha256"]
        assert plan["quality"]["ledger"].pop("n", len(plan["items"])) == len(plan["items"])
    assert pp == cc, "Only the explicit ledger item count may differ"
    assert len(p["items"]) == len(candidate["items"]) == len(parent["items"]) == 12
    records = []
    for job in p["items"]:
        uid, head = job["uid"], job["boundary"]["native_head_tokens"]
        old, new = parent["items"][uid], candidate["items"][uid]
        count, opening, changed = 0, 0, 0
        for rank in range(8):
            op = a.parent.parent / "small" / f"{old['artifact']}.rank{rank}.pt"
            np = a.candidate.parent / "small" / f"{new['artifact']}.rank{rank}.pt"
            for path in (op, np):
                receipt = read(path.with_suffix(".json"))
                assert receipt["sha256"] == sha(path)
            x, y = [torch.load(path, weights_only=True, mmap=True, map_location="cpu") for path in (op, np)]
            assert x["identity"] == y["identity"] and x["prefix_sha256"] == y["prefix_sha256"]
            assert len(x["snapshot"]["states"]) == len(y["snapshot"]["states"]) == 48
            for visit, (before, after) in enumerate(zip(x["snapshot"]["states"], y["snapshot"]["states"], strict=True)):
                assert {k: v for k, v in before.items() if k != "groups"} == {
                    k: v for k, v in after.items() if k != "groups"
                }
                for group, val in before["groups"].items():
                    other = after["groups"][group]
                    if visit % 6 == 5 and group == "cached_v":
                        assert exact(val[:head], other[:head])
                        opening += 1
                        changed += int(not exact(val[head:], other[head:]))
                    else:
                        assert exact(val, other), (uid, rank, visit, group)
                        count += 1
        records.append(
            dict(
                uid=uid, unchanged_groups=count, unchanged_global_openings=opening, changed_global_value_groups=changed
            )
        )
    proof = dict(
        complete=True,
        n=12,
        original_plan_sha256=p["parent_plan_sha256"],
        parent_plan_sha256=p["plan_sha256"],
        candidate_plan_sha256=c["plan_sha256"],
        metadata_difference="optional explicit ledger n; all inputs and budgets identical",
        parent_mapping_sha256=sha(a.parent / "mapping.json"),
        candidate_mapping_sha256=sha(a.candidate / "mapping.json"),
        unchanged_groups=sum(r["unchanged_groups"] for r in records),
        unchanged_global_openings=sum(r["unchanged_global_openings"] for r in records),
        changed_global_value_groups=sum(r["changed_global_value_groups"] for r in records),
        records=records,
        scope="Signed-BF16 bit equality for all local/convolution/key states and native global V openings; only translated global V differs",
    )
    a.output.write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps({k: v for k, v in proof.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "candidate", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
