"""Freeze separately named affine and calibration-selected reduced-rank students."""

import argparse
import json
import shutil
from pathlib import Path

from kvt_vllm.inkling_hidden5_map import AuxWeights
from kvt_vllm.inkling_transfer import file_digest
from scripts.inkling_ridge_fit import atomic_save


def package(source, base, output, kind):
    index = json.loads((source / "index.json").read_text())
    assert index["complete"] and index["recipe"]["feature_source"] in (
        "qkv",
        "qkv-embedding",
        "kv-qkv-embedding",
        "kv-embedding",
    )
    choices = [v for v in index["variants"] if v["kind"] == kind]
    assert choices
    selected = min(choices, key=lambda v: v["calibration"]["mean"])
    weight = source / selected["path"]
    assert file_digest(weight) == selected["sha256"]
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(base, output / "native-anchor-base")
    shutil.copy2(weight, output / weight.name)
    frozen = dict(
        complete=True,
        recipe=index["recipe"],
        selected=selected,
        selection="minimum held-calibration state NMSE within the named architecture family",
        native_anchor_base_sha256=file_digest(base / "index.json"),
        source_fit_index_sha256=file_digest(source / "index.json"),
        downstream_quality="pending",
        latency="pending",
    )
    atomic_save(output / "index.json", frozen)
    loaded = AuxWeights(output, "cpu")
    assert loaded.hidden_kind == kind
    atomic_save(output / "runtime-proof.json", dict(index_sha256=loaded.hidden_sha256, kind=kind, loaded=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--kind", choices=("affine", "reduced_rank"), required=True)
    a = p.parse_args()
    package(a.source, a.base, a.output, a.kind)
