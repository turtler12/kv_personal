"""Score shipped BF16 K/V matrices on native queries and isolate key and value errors."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from scripts.inkling_fold_readout_calibration import layout, load_shard
from scripts.inkling_query_grounded_fit import attention, query_data, read
from scripts.inkling_ridge_fit import atomic_save, file_digest
from scripts.inkling_small_aux_fit import features


def metrics(native, truth, pred, head, end):
    pos = native["positions"]
    qi = torch.linspace(0, len(pos) - 1, min(8, len(pos))).round().long().unique()
    q, bias, sinks, target = query_data(native, torch.arange(len(truth)), qi)
    teacher, oracle = attention(q, truth[:, 0], truth[:, 1], bias, sinks)
    energy = target.square().sum(-1).clamp_min(1e-4)

    def mse(out):
        return ((out - target).square().sum(-1) / energy).mean().item()

    spliced = truth.clone()
    spliced[head:end] = pred[head:end]
    fitted, output = attention(q, spliced[:, 0], spliced[:, 1], bias, sinks)
    weight = fitted[..., :-1].exp()
    teach = teacher[..., :-1].exp()
    from_keys = torch.einsum("qht,td->qhd", weight, truth[:, 1])
    from_values = torch.einsum("qht,td->qhd", teach, spliced[:, 1])
    return dict(
        native_replay=mse(oracle),
        key_only_readout=mse(from_keys),
        value_only_readout=mse(from_values),
        both_readout=mse(output),
        key_kl=(teacher.exp() * (teacher - fitted).masked_fill(~teacher.isfinite(), 0)).sum(-1).mean().item(),
        teacher_prefix_mass=teach[..., head:end].sum(-1).mean().item(),
        mapped_prefix_mass=weight[..., head:end].sum(-1).mean().item(),
    )


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    manifest = read(a.data / "manifest.json")
    assert manifest["complete"]
    docs = manifest["docs"]
    split = layout(docs)
    docs = [d for d in docs if split[d["id"]] == 1]
    nets = {}
    info = {}
    for folder in a.checkpoints:
        idx = read(folder / "index.json")
        file = idx["selected"]["path"]
        net = load_shard(folder, dict(file=file, sha256=idx["selected"]["sha256"]))
        info[folder.name] = dict(
            index_sha256=file_digest(folder / "index.json"),
            weight_sha256=idx["selected"]["sha256"],
            anchor=idx["exact_global_visit"],
            trained_corpus=idx.get("readout_calibration", {}).get("data_sha256"),
        )
        nets[folder.name] = (net["W"].bfloat16(), net["bias"].bfloat16())
    anchors = {i["anchor"] for i in info.values()}
    assert len(anchors) == 1 and len(info) == len(a.checkpoints)
    anchor = anchors.pop()
    rows = []
    a.output.mkdir(parents=True, exist_ok=False)
    for d in docs:
        path = a.data / (Path(d["file"]).stem + ".receipts.json")
        if "receipts" in d:
            assert file_digest(path) == d["receipts"]["sha256"]
        receipt = read(path)
        kv = load_shard(a.data, d["dense"] if "dense" in d else receipt["dense"])
        qr = receipt["queries"]
        assert kv["uid"] == receipt["uid"] == d["id"] == qr.get("original_uid", qr["uid"])
        assert qr["prompt_sha256"] == kv["prompt_sha256"]
        h, n = kv["head_length"], kv["prefix_length"]
        x = features(kv["x"], kv["y"][:n], anchor)
        predictions = {
            name: torch.cat([x[i : i + 512] @ w + b for i in range(0, n, 512)]).reshape(n, -1, 1024)
            for name, (w, b) in nets.items()
        }
        for ref in qr["ranks"]:
            rank = ref["rank"]
            qs = load_shard(a.queries / Path(qr["directory"]).name, ref)
            assert (
                qs["uid"] == qr["uid"] and qs["rank"] == rank and qs["input_ids_sha256"] in (None, kv["prompt_sha256"])
            )
            c = slice(rank * 128, (rank + 1) * 128)
            for j, visit in enumerate(range(anchor + 6, 48, 6)):
                group = visit // 6
                truth = kv["y"][:, 2 * group : 2 * group + 2, c].float()
                for name, pred in predictions.items():
                    m = metrics(qs["visits"][visit], truth, pred[:, 2 * j : 2 * j + 2, c].float(), h, n)
                    assert m["native_replay"] < 0.005
                    rows.append(dict(uid=d["id"], family=d.get("family"), visit=visit, rank=rank, name=name, metrics=m))
        print("evaluated", d["id"], flush=True)
        atomic_save(a.output / "rows.json", rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["name"]].append(r["metrics"])
    averages = {name: {k: sum(m[k] for m in ms) / len(ms) for k in ms[0]} for name, ms in groups.items()}
    atomic_save(
        a.output / "summary.json",
        dict(
            complete=True,
            heldout_documents=len(docs),
            cells=len(rows),
            checkpoints=info,
            data_sha256=file_digest(a.data / "manifest.json"),
            source_sha256=file_digest(Path(__file__)),
            fixed_queries_per_rank_per_global=8,
            metrics=averages,
        ),
    )
    print(averages, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "queries", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--threads", type=int, default=24)
    run(p.parse_args())
