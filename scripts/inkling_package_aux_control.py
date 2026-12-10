"""Package a matched Small5 affine fit using the existing auxiliary checkpoint ABI."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_small_aux_map import AuxWeights
from kvt_vllm.inkling_transfer import file_digest
from scripts.inkling_ridge_fit import atomic_save
from scripts.inkling_small_aux_fit import FORMAT


def package(source, output):
    index = json.loads((source / "index.json").read_text())
    assert index["complete"] and index["recipe"]["feature_source"] == "kv-embedding"
    ref = index["selected_affine"]
    path = source / ref["path"]
    assert file_digest(path) == ref["sha256"]
    obj = torch.load(path, weights_only=True, mmap=True)
    assert obj["W"].shape == (6656, 14336) and obj["bias"].shape == (14336,)
    output.mkdir(parents=True, exist_ok=False)
    weight = output / "weights.pt"
    atomic_save(
        weight,
        dict(
            W=obj["W"],
            bias=obj["bias"],
            format=FORMAT,
            output_order=obj["output_order"],
            feature_order=["native_small5K", "native_small5V", "mini_embedding_t", "mini_embedding_t_minus1"],
        ),
        tensor=True,
    )
    selected = dict(ref, path=weight.name, sha256=file_digest(weight))
    recipe = dict(
        complete=True,
        format=FORMAT,
        selected=selected,
        variants=[selected],
        exact_global_visit=5,
        exact_global_visits=[5],
        predicted_global_visits=list(range(11, 48, 6)),
        source_visit_limit=6,
        fit_docs=index["recipe"]["fit_docs"],
        calibration_docs=index["recipe"]["calibration_docs"],
        inference_dtype="bfloat16",
        source_fit_index_sha256=file_digest(source / "index.json"),
        training_recipe=index["recipe"],
        parameters=obj["W"].numel() + obj["bias"].numel(),
        actual_answer_validation="pending",
        latency="pending",
    )
    atomic_save(output / "index.json", recipe)
    loaded = AuxWeights(output, torch.device("cpu"))
    assert torch.equal(loaded.w, obj["W"].bfloat16()) and torch.equal(loaded.bias, obj["bias"].bfloat16())
    atomic_save(
        output / "runtime-proof.json",
        dict(
            index_sha256=loaded.sha256,
            same_bf16_weights=True,
            source_fit_index_sha256=recipe["source_fit_index_sha256"],
        ),
    )
    print("packaged", loaded.sha256, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    package(a.source, a.output)
