"""Train low-rank corrections from genuine Mini hidden streams to Small's sliding K/V cache."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_hidden_anchor import features
from scripts.inkling_hidden_anchor_fit import dual_fit, read, selected_indices
from scripts.inkling_lexical_adapter import gather_features
from scripts.inkling_ridge_fit import aligned_rows, atomic_save, file_digest, load_shard, validate_manifest


def factors(x, residual, rank, penalty):
    # Reduced-rank regression: project onto the leading output directions of the fitted response.
    w, _ = dual_fit(x, residual, penalty)
    pred = x @ w
    _, basis = torch.linalg.eigh((pred.T @ pred).double())
    right = basis[:, -rank:].float().T.contiguous()
    return (w @ right.T).contiguous(), right


def stack_rows(rows, uids):
    return [torch.cat([rows[u][i] for u in uids]) for i in range(3)]


def residual_gain(pred, base, target):
    # Select the coefficient on disjoint tuning documents; zero reproduces the native-format prior.
    numerator = (pred * (target - base)).sum(dtype=torch.double)
    denominator = pred.square().sum(dtype=torch.double).clamp_min(1e-10)
    return float((numerator / denominator).clamp(0, 1))


@torch.inference_mode()
def fit(a):
    torch.set_num_threads(a.threads)
    train, hold = read(a.train), read(a.hold)
    validate_manifest(train)
    validate_manifest(hold, shard_split="selection")
    idx = read(a.hidden / "index.json")
    joint = read(a.joint / "index.json")
    design = joint["design"]
    assert idx["complete"] and joint["complete"] and idx["revision"] == train["provenance"]["mini"]["revision"]
    assert train["provenance"]["small"] == hold["provenance"]["small"] == design["target"]
    records = {r["uid"]: r for r in idx["records"]}
    training, tuning = design["fit"], design["hold"]
    evaluation = sorted(set(records) - set(training) - set(tuning))
    assert [len(z) for z in (training, tuning, evaluation)] == [18, 6, 6]
    assert set(evaluation) == {d["id"] for d in hold["documents"] if d.get("shared")}
    assert file_digest(a.joint / "token-table.pt") == design["table_sha256"]
    table = torch.load(a.joint / "token-table.pt", weights_only=True, mmap=True)
    docs = {}
    seen = {}
    for spec, root in [(train, a.train.parent), (hold, a.hold.parent)]:
        maps = {m["id"]: m for m in spec["maps"]}
        for doc in spec["documents"]:
            if not doc.get("shared"):
                continue
            uid = doc["id"]
            record = load_shard(a.hidden, records[uid], seen)
            assert record["uid"] == uid and record["identity"]["model_revision"] == idx["revision"]
            shared = load_shard(root, doc["shared"], seen)
            pos, ix = selected_indices(shared, record)
            lex = gather_features(table, shared["small_input_ids"], pos, design["width"])
            docs[uid] = (doc, root, maps, record, shared, pos, ix, lex)
    visits = [
        i
        for i, v in enumerate(train["provenance"]["capture"]["settings"]["visits"]["small"])
        if v["type"] == "sliding_attention"
    ]
    assert len(visits) == 40 and all(set(v[3]["captured_visits"]) == set(visits) for v in docs.values())
    a.output.mkdir(exist_ok=True, parents=True)
    spec = dict(
        format="inkling-hidden-residual-local-v1",
        joint_sha256=file_digest(a.joint / "index.json"),
        hidden_index_sha256=file_digest(a.hidden / "index.json"),
        source=idx["revision"],
        target=design["target"],
        training=training,
        tuning=tuning,
        unseen=evaluation,
        rank=a.rank,
        penalty=a.penalty,
        target_visits=visits,
        lags=4,
    )
    manifest = a.output / "design.json"
    if manifest.exists():
        assert read(manifest) == spec
    else:
        atomic_save(manifest, spec)
    outputs = {}
    totals = [0.0, 0.0]
    for visit in visits:
        for stream in ("k", "v"):
            state = "cached_" + stream
            key = f"{visit}.{state}"
            receipt = a.output / (key + ".json")
            if receipt.exists():
                result = read(receipt)
                assert file_digest(a.output / result["path"]) == result["sha256"]
            else:
                jw = load_shard(a.joint, dict(path=key + ".weights.pt", sha256=joint["maps"][key]["sha256"]), seen)
                rows = {}
                for uid, (doc, root, maps, hidden, shared, pos, ix, lex) in docs.items():
                    m = maps[key]
                    ref = next(r for r in m["shards"] if r["document_id"] == uid)
                    src, target, emb = aligned_rows(shared, load_shard(root, ref, seen), doc, m)
                    base = (torch.cat((src[ix].flatten(1), emb[ix].flatten(1), lex), 1).float() @ jw).bfloat16().float()
                    rows[uid] = (features(hidden, visit, stream, pos).float(), base, target[ix].float())

                x, b, y = stack_rows(rows, training)
                l, r = factors(x, y - b, a.rank, a.penalty)
                x, b, y = stack_rows(rows, tuning)
                gain = residual_gain((x @ l) @ r, b, y)
                by = {}
                for uid in evaluation:
                    x, b, y = rows[uid]
                    z = (b + ((x @ l) @ r) * gain).bfloat16().float()
                    by[uid] = [
                        float((b - y).square().sum(dtype=torch.double)),
                        float((z - y).square().sum(dtype=torch.double)),
                    ]
                path = a.output / (key + ".pt")
                atomic_save(path, dict(left=l, right=r, gain=gain), tensor=True)
                result = dict(path=path.name, sha256=file_digest(path), gain=gain, unseen_sse=by)
                atomic_save(receipt, result)
            outputs[key] = result
            for pair in result["unseen_sse"].values():
                totals = [t + v for t, v in zip(totals, pair, strict=True)]
            print(key, result["gain"], totals[1] / totals[0], flush=True)
    atomic_save(a.output / "index.json", dict(complete=True, design=spec, maps=outputs, unseen_sse=totals))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("train", "hold", "hidden", "joint", "output"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--penalty", type=float, default=0.1)
    fit(p.parse_args())
