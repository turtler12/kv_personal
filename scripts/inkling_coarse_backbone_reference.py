"""Score the stronger frozen S11 parent on precisely the S5 residual calibration cells."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_small_aux_map import AuxWeights
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_coarse_backbone_fit import parent_prediction
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_query_grounded_fit import attention, query_data
from scripts.inkling_question_film_fit import chosen_queries


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    manifest = json.loads((a.data / "manifest.json").read_text())
    assert manifest["complete"] and len(manifest["docs"]) == 160
    side = {r["uid"]: r for r in json.loads(a.sidecar.read_text())["rows"]}
    cal = [d for d in manifest["docs"] if d["split"] == "calibration"]
    assert len(cal) == 32
    w = AuxWeights(a.parent, "cpu")
    assert w.anchor == 11
    checked = set()
    results = []
    for i, doc in enumerate(cal):
        dense = load(a.data, doc["dense"], checked)
        n, h = dense["prefix_length"], dense["head_length"]
        parent = parent_prediction(dense, w)
        score = dict(readout=0.0, key_nmse=0.0, value_nmse=0.0, top_position=0.0, top64=0.0)
        ranks = set()
        for ref in doc["query_shards"]:
            state = load(a.data, ref, checked)
            rank = state["rank"]
            assert rank not in ranks and state["input_ids_sha256"] in (None, dense["prompt_sha256"])
            ranks.add(rank)
            col = slice(rank * 128, (rank + 1) * 128)
            for bank in range(1, 8):
                true = dense["y"][:, 2 * bank : 2 * bank + 2, col].float()
                pred = torch.cat([parent[:, 2 * bank : 2 * bank + 2, col].float(), true[n:]])
                for kv, label in enumerate(("key_nmse", "value_nmse")):
                    score[label] += (
                        float(
                            (pred[h:n, kv] - true[h:n, kv]).square().sum()
                            / true[h:n, kv].square().sum().clamp_min(1e-6)
                        )
                        / 56
                    )
                capture = state["visits"][6 * bank + 5]
                selected = chosen_queries(capture, side[doc["id"]])
                assert selected
                for _, idx in selected:
                    q, bias, sinks, target = query_data(capture, torch.arange(len(true)), idx)
                    teacher, _ = attention(q, true[:, 0], true[:, 1], bias, sinks)
                    lp, out = attention(q, pred[:, 0], pred[:, 1], bias, sinks)
                    top = teacher[..., :n].argmax(-1)
                    got = lp[..., :n].argmax(-1)
                    factor = 1 / (56 * len(selected))
                    score["readout"] += (
                        float(((out - target).square().sum(-1) / target.square().sum(-1).clamp_min(1e-4)).mean())
                        * factor
                    )
                    score["top_position"] += float((top == got).float().mean()) * factor
                    score["top64"] += float((top // 64 == got // 64).float().mean()) * factor
        assert ranks == set(range(8))
        results.append(dict(uid=doc["id"], family=doc["family"], metrics=score))
        atomic_write(a.output, dict(complete=False, records=results))
        print("S11 reference", i + 1, flush=True)
    atomic_write(
        a.output,
        dict(
            complete=True,
            records=results,
            scores={k: sum(r["metrics"][k] for r in results) / len(results) for k in results[0]["metrics"]},
            parent_index_sha256=w.sha256,
            scored_banks=list(range(1, 8)),
            data_manifest_sha256=file_digest(a.data / "manifest.json"),
            sidecar_sha256=file_digest(a.sidecar),
            source_sha256=file_digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "sidecar", "parent", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    run(p.parse_args())
