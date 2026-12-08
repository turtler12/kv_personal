"""Score frozen lexical adapters against native K/V on independently captured documents."""

import argparse
import json
from pathlib import Path

import torch

from scripts.inkling_lexical_adapter import gather_features, read
from scripts.inkling_ridge_fit import aligned_rows, atomic_save, file_digest, load_shard, validate_manifest


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(4)
    root = args.manifest.parent
    manifest = read(args.manifest)
    validate_manifest(manifest, shard_split="selection")
    index = read(args.checkpoint / "index.json")
    candidates = [(p, read(p / "index.json")) for p in args.adapters]
    docs = {d["id"]: d for d in manifest["documents"] if d.get("shared")}
    for _, candidate in candidates:
        design = candidate["design"]
        assert set(docs).isdisjoint(design["fit"] + design["hold"]) and design["source_checkpoint"] == file_digest(
            args.checkpoint / "index.json"
        )
    assert len(docs) == 6
    shared = {d: load_shard(root, doc["shared"], {}) for d, doc in docs.items()}
    design = candidates[0][1]["design"]
    assert all(c["design"]["table_sha256"] == design["table_sha256"] for _, c in candidates)
    table = torch.load(candidates[0][0] / "token-table.pt", weights_only=True, mmap=True).cuda()
    lex = {
        d: gather_features(table, s["small_input_ids"].cuda(), s["positions"].cuda(), design["width"])
        for d, s in shared.items()
    }
    scores = {}
    for spec in manifest["maps"]:
        if spec["state"] not in ("cached_k", "cached_v"):
            continue
        key = spec["id"]
        base = load_shard(args.checkpoint, index["maps"][key], {})["W"].cuda()
        weights = []
        for directory, candidate in candidates:
            path = directory / (key + ".weights.pt")
            assert file_digest(path) == candidate["maps"][key]["sha256"]
            weights.append(torch.load(path, weights_only=True, mmap=True).cuda())
        scores[key] = {}
        for ref in spec["shards"]:
            uid = ref["document_id"]
            pair = load_shard(root, ref, {})
            v, y, e = aligned_rows(shared[uid], pair, docs[uid], spec)
            x = torch.cat((v.flatten(1), e.flatten(1)), 1).cuda().float()
            y = y.cuda().float()
            prediction = x @ base
            values = {"ridge": (prediction - y).square().sum(dtype=torch.double).item()}
            for (directory, candidate), w in zip(candidates, weights, strict=True):
                if candidate["design"]["format"] == "inkling-joint-lexical-kv-v1":
                    updated = torch.cat((x, lex[uid]), 1) @ w
                else:
                    updated = prediction + lex[uid] @ w
                values[directory.name] = (updated - y).square().sum(dtype=torch.double).item()
            scores[key][uid] = values
    totals = {name: sum(record[name] for per_doc in scores.values() for record in per_doc.values()) for name in values}
    result = dict(
        manifest_sha256=file_digest(args.manifest),
        documents=list(docs),
        map_document_sse=scores,
        ratio_to_ridge={k: v / totals["ridge"] for k, v in totals.items()},
        checkpoint_sha256={str(p): file_digest(p / "index.json") for p, _ in candidates},
    )
    atomic_save(args.output, result)
    print(json.dumps(result["ratio_to_ridge"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapters", type=Path, nargs="+", required=True)
    evaluate(parser.parse_args())
