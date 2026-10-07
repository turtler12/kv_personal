#!/usr/bin/env python3
"""Pipeline control: an EXACT identity mapper for a model onto itself (A == B), recorded in the mapper store
as if it had been learned, under calibration preset ``identity-control``.

Each target layer L maps from source layer L only; each head's weights select that head's own 128 dims (identity),
with zero means. Run through the normal transfer path (``evaluate-benchmark --prefill M --decode M
--calibration identity-control``), it must reproduce the native model's accuracy up to bf16/RoPE round-off.
That isolates the transfer machinery (context hand-off, RoPE strip/re-apply, scoring) from mapping fidelity.

Usage:  python tools/identity_mapper.py 8B
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kvt import store  # noqa: E402
from kvt.artifacts import sha256_file  # noqa: E402
from kvt.calibration import CALIBRATIONS  # noqa: E402
from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact, save_mapper_artifact  # noqa: E402
from kvt.registry import resolve  # noqa: E402

PRESET = "identity-control"


def identity_artifact(model_id: str, revision: str, layers: int, heads: int, head_dim: int) -> TransferMapArtifact:
    maps = []
    for layer in range(layers):
        per_kind = {}
        for kind in ("key", "value"):
            hm = []
            for h in range(heads):
                w = np.zeros((heads * head_dim, head_dim), dtype=np.float32)
                w[h * head_dim:(h + 1) * head_dim, :] = np.eye(head_dim, dtype=np.float32)
                hm.append(LinearHeadMap(weights=w, x_mean=np.zeros(heads * head_dim, dtype=np.float32),
                                        y_mean=np.zeros(head_dim, dtype=np.float32), source_layers=(layer,),
                                        target_layer=layer, target_head=h, kind=kind))
            per_kind[kind] = tuple(hm)
        maps.append(TargetLayerMap(target_layer=layer, source_layers=(layer,), key_maps=per_kind["key"],
                                   value_maps=per_kind["value"]))
    return TransferMapArtifact(source_model_id=model_id, source_revision=revision, target_model_id=model_id,
                               target_revision=revision, layer_maps=tuple(maps), source_kv_heads=heads,
                               head_dim=head_dim, metadata={"method": "identity-control"})


def main(model: str) -> None:
    pin = resolve(model)
    spec = CALIBRATIONS[PRESET]
    art = identity_artifact(pin.model_id, pin.revision, pin.expected_layers, pin.expected_kv_heads,
                            pin.expected_head_dim)
    find_kw = dict(lam=0.01, stride=spec.capture_stride, standardize=False, calib_key=spec.key(), method="ridge")
    path = store.mapper_path(model, model, k=1, **find_kw)
    save_mapper_artifact(art, path)
    store.record(store.MapperRecord(
        prefill=model, decode=model, k=1, nrmse=0.0, ridge_lambda=0.01, capture_stride=spec.capture_stride,
        standardize=False, calib_key=spec.key(), source_model_id=pin.model_id, source_revision=pin.revision,
        target_model_id=pin.model_id, target_revision=pin.revision, path=str(path), sha256=sha256_file(path),
        digest=art.digest(), method="ridge"))
    sel = store.selection_path(model, model, **find_kw)
    sel.parent.mkdir(parents=True, exist_ok=True)
    sel.write_text(json.dumps({"selection_rule": "identity-control (pipeline check, not learned)",
                               "calibration": spec.key(), "selected_k": 1, "selected_path": str(path),
                               "selected_digest": art.digest()}, indent=1))
    print(f"identity mapper {model}->{model}: {path} digest {art.digest()[:12]}")


if __name__ == "__main__":
    main(sys.argv[1])
