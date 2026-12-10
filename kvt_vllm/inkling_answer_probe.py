"""Measure paired native/transfer gold-token likelihoods and actual mapped-suffix queries."""

import argparse
import json
import os
import uuid
from contextlib import ExitStack
from pathlib import Path

from tokenizers import Tokenizer

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_retrieval_probe import allocate, close_link
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_retrieval_panel import correct


def digits(output_ids, tokenizer, gold):
    gold_ids = tokenizer.encode(gold, add_special_tokens=False).ids
    for start in range(len(output_ids) - len(gold_ids) + 1):
        if output_ids[start : start + len(gold_ids)] == gold_ids:
            return list(range(start, start + len(gold_ids)))
    return []


def collect(a):
    plan = json.loads(a.plan.read_text())
    check_plan(plan)
    assert plan["synthetic"] and plan["split"] == "fit"
    gold = {row["uid"]: row for row in (json.loads(s) for s in a.gold.read_text().splitlines())}
    mini, small = base.Client(a.mini_port), base.Client(a.small_port)
    assert (
        mini.metadata["implementation_sha256"]
        == small.metadata["implementation_sha256"]
        == depth.implementation_digest()
    )
    assert all(c.metadata["hostname"] == os.uname().nodename for c in (mini, small))
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    ck = json.loads((a.checkpoint / "index.json").read_text())
    contract = dict(
        checkpoint_sha256=file_digest(a.checkpoint / "index.json"),
        plan_sha256=plan["plan_sha256"],
        donor_visits=ck["source_visit_limit"],
        exact_original_ids=True,
        source_sha256=file_digest(Path(__file__)),
    )
    a.output.mkdir(parents=True, exist_ok=True)
    m = a.output / "manifest.json"
    index = json.loads(m.read_text()) if m.exists() else dict(design=contract, rows=[])
    assert index["design"] == contract
    try:
        with depth.resident_class(a.checkpoint, ck["run"]["provenance"], device=a.device) as ridge:
            for job in plan["items"][: a.limit]:
                uid = job["uid"]
                original = job["boundary"]["input_ids"]
                end = job["prefix_length"]
                if any(r["uid"] == uid for r in index["rows"]):
                    continue
                q = gold[uid]
                with ExitStack() as keep:
                    n, h, tag = [digest([uid, uuid.uuid4().hex]) for _ in range(3)]
                    bank = allocate(a.directory / "small" / n, mini, small, original[:end], keep)
                    close_link(a.directory / "mini" / n, bank.directory, keep)
                    head = job["boundary"]["native_head_tokens"]
                    opening = allocate(a.directory / "small" / h, small, small, original[:head], keep)
                    small.call("/head-capture", dict(artifact=h, input_ids=original[:head], nonce=h))
                    donor = mini.call("/capture", dict(artifact=n, input_ids=original[:end], nonce=tag))
                    mapper = depth.FastMapper(ridge, bank, provenance=ck["run"]["provenance"], batch_rows=4096)
                    tr = mapper.run_head(n, opening.envelopes("source"), head)
                    teacher = small.call("/quality", dict(job=job, nonce=tag, max_tokens=0))
                    gen = teacher["response"]["raw_output_ids"]
                    found = digits(gen, tokenizer, q["gold"])
                    yes = correct(teacher["response"]["text"], q["gold"])
                    answer = tokenizer.encode(q["gold"], add_special_tokens=False).ids
                    positions = list(range(max(end, len(original) - 32), len(original)))
                    record = dict(
                        uid=uid,
                        gold=q["gold"],
                        teacher_correct=yes,
                        teacher=teacher,
                        doc=job["item_id"],
                        original_sha256=digest(original),
                        prefix=end,
                        donor=donor,
                        translation=tr,
                        teacher_digit_indices=found,
                        measurements=[],
                    )

                    def measure(ids, wanted, arm, positions, uid=uid, n=n, end=end):
                        body = dict(
                            uid=uid,
                            purpose="train",
                            input_ids=ids,
                            requested_ids=wanted,
                            nonce=uuid.uuid4().hex,
                            query_positions=positions,
                        )
                        if arm == "mapped":
                            body.update(artifact=n, prefix_length=end)
                        r = small.call("/training-readout", body)
                        assert r["input_ids_sha256"] == digest(ids) and {int(t) for t in r["logprobs"]} == set(wanted)
                        assert len(r["load_receipts"]) == (8 if arm == "mapped" else 0)
                        if positions:
                            assert len(r["query_ranks"]) == 8
                        return r

                    # At the original boundary, real student Q and native suffix state
                    # come from the actual restored prefix; the matching native Q is in the dense corpus.
                    record["student_questions"] = measure(original, sorted(set(answer + [gen[0]])), "mapped", positions)
                    if yes:
                        for p in found:
                            ids = original + gen[:p]
                            wanted = [gen[p]]
                            record["measurements"].append(
                                dict(
                                    index=p,
                                    target=gen[p],
                                    native=measure(ids, wanted, "native", []),
                                    mapped=measure(ids, wanted, "mapped", []),
                                )
                            )
                    path = a.output / (digest(uid) + ".json")
                    atomic_write(path, record)
                    index["rows"].append(
                        dict(
                            uid=uid,
                            file=path.name,
                            sha256=file_digest(path),
                            native_correct=yes,
                            numeric_tokens=len(record["measurements"]),
                        )
                    )
                index["complete"] = len(index["rows"]) == len(plan["items"])
                atomic_write(m, index)
                print(uid, yes, len(found), flush=True)
    finally:
        POOL.clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "gold", "tokenizer", "checkpoint", "directory", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--limit", type=int, default=48)
    p.add_argument("--mini-port", type=int, default=19630)
    p.add_argument("--small-port", type=int, default=19631)
    p.add_argument("--device", default="cuda:4")
    collect(p.parse_args())
