"""Compare hidden-input students and the matched KV control on native query readouts."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_hidden5_map import AuxWeights as HiddenWeights
from kvt_vllm.inkling_small_aux_map import AuxWeights
from kvt_vllm.inkling_transfer import file_digest
from scripts.inkling_hidden5_fit import assemble_features, load_hidden, predict_reduced
from scripts.inkling_hybrid_anchor_fit import split_docs
from scripts.inkling_pooled_readout_fit import readout_loss
from scripts.inkling_realtext_data import load_doc
from scripts.inkling_ridge_fit import atomic_save
from scripts.inkling_small_aux_fit import features


class ZeroResidual:
    def encode(self, x):
        return x

    def correction(self, hidden, group, rank):
        return hidden.new_zeros((len(hidden), 2, 128))


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    manifest = json.loads((a.data / "manifest.json").read_text())
    assert manifest["complete"]
    _, calibration = split_docs(manifest["docs"])
    variants = {"kv-control": AuxWeights(a.base, "cpu")}
    for label, path in ((a.affine_label, a.affine), (a.reduced_label, a.reduced)):
        if path:
            assert label not in variants and label != "native-reference"
            variants[label] = HiddenWeights(path, "cpu")
            assert variants[label].sha256 == variants["kv-control"].sha256
    rows = {name: [] for name in ("native-reference", *variants)}
    for i, doc in enumerate(calibration):
        kv, q0 = load_doc(a, doc, 0)
        end = kv["prefix_length"]
        slots = [8 + (i * 7 + j * 13) % 56 for j in range(4)]
        queries = {0: q0}
        for rank in {s % 8 for s in slots} - {0}:
            _, queries[rank] = load_doc(a, doc, rank)
        x = features(kv["x"], kv["y"][:end], 5)
        hidden = load_hidden(a, doc, kv).flatten(1) if a.affine or a.reduced else None
        for name in rows:
            prior = kv["y"][:end].clone()
            if name != "native-reference":
                w = variants[name]
                for start in range(0, end, 512):
                    stop = min(start + 512, end)
                    if name == "kv-control":
                        values = x[start:stop] @ w.w + w.bias
                    else:
                        inputs = assemble_features(
                            w.hidden_feature_source,
                            kv["y"][start:stop, :2].flatten(1),
                            hidden[start:stop],
                            kv["x"][start:stop, 4096:],
                        )
                        if w.hidden_kind == "affine":
                            values = inputs @ w.hidden_weights["W"] + w.hidden_weights["bias"]
                        else:
                            values = predict_reduced(inputs, w.hidden_weights)
                    prior[start:stop, 2:] = values.reshape(-1, 14, 1024)
            _, metrics = readout_loss(
                ZeroResidual(),
                dict(kv=kv, x=x, queries=queries, prior=prior),
                slots,
                query_positions=a.query_positions,
            )
            row = dict(uid=doc["id"], prompt_sha256=doc["input_ids_sha256"], slots=slots, metrics=metrics.tolist())
            rows[name].append(row)
            print(name, json.dumps(row), flush=True)
    report = dict(
        format="inkling-hidden5-native-query-calibration-v1",
        manifest_sha256=file_digest(a.data / "manifest.json"),
        native_queries=True,
        metric_order=["attention_kl", "relative_readout_error", "state_error"],
        objective_weights=[0.6, 1.0, 0.12],
        actual_answer_quality=False,
        selection_changed=False,
        variants={},
    )
    for name, values in rows.items():
        average = torch.tensor([r["metrics"] for r in values]).mean(0)
        report["variants"][name] = dict(
            rows=values,
            mean=average.tolist(),
            objective=float(average @ torch.tensor([0.6, 1.0, 0.12])),
            index_sha256=(
                getattr(variants[name], "hidden_sha256", variants[name].sha256) if name != "native-reference" else None
            ),
            feature_source=(
                getattr(variants[name], "hidden_feature_source", "kv-embedding") if name != "native-reference" else None
            ),
        )
    atomic_save(a.output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "queries", "artifact-root", "base", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--affine", type=Path)
    p.add_argument("--reduced", type=Path)
    p.add_argument("--affine-label", default="hidden-affine")
    p.add_argument("--reduced-label", default="hidden-rrr-selected")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--query-positions", type=int, default=8)
    run(p.parse_args())
