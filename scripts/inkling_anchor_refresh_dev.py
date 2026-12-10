"""Place fixed compact Small anchor corrections into the full-position Mini cache."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_periodic_aux import positions
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save, sha


def run(a):
    torch.set_num_threads(8)
    assert not torch.cuda.is_available()
    index = read(a.fit / "index.json")
    parent = read(a.parent / "mini-matched-readout-values/mapping.json")
    plan = read(a.parent / "plan.json")
    check_plan(plan)
    source = read(a.exports)
    records = {r["uid"]: r for r in source["records"]}
    assert source["complete"] and len(records) == 12 and parent["plan_sha256"] == plan["plan_sha256"]
    assert index["complete"] and sha(a.fit / "weights.pt") == index["weights"]
    assert sha(a.fit / "contract.json") == index["contract"]
    assert read(a.fit / "contract.json")["values"] == parent["recipe"]["weights"]
    weights = torch.load(a.fit / "weights.pt", weights_only=True)
    choices, gains = weights["choice"], weights["gains"]
    assert choices.shape == (8, 8) and gains.tolist() == [0.0, 0.5, 1.0]
    label = "anchor-refresh-matched"
    recipe = dict(
        name=label,
        parent=sha(a.parent / "mini-matched-readout-values/mapping.json"),
        weights=index["weights"],
        fit=index["contract"],
        source=sha(Path(__file__)),
        layout="fixed eight of each 64, original positions",
        changed="only global K/V at compact Small anchor positions, separate gains per KV head",
        selector=False,
        uses_question=False,
    )
    result = dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(recipe), recipe=recipe, items={})
    a.output.mkdir(exist_ok=False, parents=True)
    save(a.output / "plan.json", plan)
    save(a.output / label / "plan.json", plan)
    save(a.output / label / "variant.json", dict(recipe=recipe))
    for item in plan["items"]:
        uid = item["uid"]
        n, h = item["prefix_length"], item["boundary"]["native_head_tokens"]
        ids = item["boundary"]["input_ids"][:n]
        row = records[uid]
        ref = row["periodic_auxiliary"]
        path = Path(row["state_snapshots"]["embeddings"]["path"]).parent / ref["file"]
        assert sha(path) == ref["sha256"] and row["input_ids_sha256"] == digest(item["boundary"]["input_ids"])
        compact = torch.load(path, weights_only=True, mmap=True)
        p = compact["positions"]
        assert p.tolist() == positions(n, h) and compact["compressed_input_ids"] == [ids[j] for j in p]
        assert compact["uid"] == uid and compact["original_prefix_sha256"] == digest(ids)
        p = p[h:]
        cm = compact["y"][h:].reshape(len(p), 8, 2, 8, 128)
        before = parent["items"][uid]
        tr = before["translation"]
        assert source["small"]["identity"] == tr["target_identity"] and tr["original_prefix_sha256"] == digest(ids)
        target = read_envelopes(a.parent / "small", before["artifact"], tr["target_identity"], ids)
        for rank, env in enumerate(target):
            for b in range(8):
                mix = choices[b, rank].item()
                for ch, (kind, gain) in enumerate((("cached_k", gains[mix // 3]), ("cached_v", gains[mix % 3]))):
                    matrix = env["snapshot"]["states"][6 * b + 5]["groups"][kind].flatten(1)
                    selected = torch.lerp(matrix[p].float(), cm[:, b, ch, rank].float(), gain).bfloat16()
                    matrix[p] = selected
        art = "anchor-refresh-" + digest([uid, result["mapper_digest"]])
        result["items"][uid] = dict(
            artifact=art,
            **save_translated(a.output / "small", art, target),
            translation={
                **tr,
                "parent": before["artifact"],
                "compact_sha256": ref["sha256"],
                "native_compact_input_tokens": h + len(p),
                "native_anchor_positions": len(p),
            },
        )
        print("mapped", uid, flush=True)
    save(a.output / label / "mapping.json", result)
    save(a.output / "mapping-complete.json", dict(n=len(result["items"]), variants=[label]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "fit", "exports", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
