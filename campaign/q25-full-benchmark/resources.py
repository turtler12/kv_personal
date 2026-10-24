"""Load the exact Qwen2.5 models and frozen mapper selected for one campaign invocation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from kvt import store
from kvt.mapper import load_mapper_artifact
from kvt.registry import load_model
from kvt.modeling import QwenRotaryAdapter
from kvt.runconfig import RunConfig, register


def _device(kind: str) -> str:
    return os.environ.get(f"Q25_FULL_{kind.upper()}_DEVICE", os.environ.get("Q25_FULL_DEVICE", "cuda:0"))


def load_resources(*, arms: Sequence[Any], sweep_path: Path, provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Load only the models required by the selected arm, so 72B can truly run last."""
    del provenance
    names = []
    for arm in arms:
        if arm.source_model and arm.source_model not in names:
            names.append(arm.source_model)
        if arm.model not in names:
            names.append(arm.model)
    models: dict[str, Any] = {}
    tokenizers: dict[str, Any] = {}
    for name in names:
        device = _device("source" if name == "q25-3B" and any(a.kind == "transfer" for a in arms) else "target")
        bundle = load_model(name, device=device, dtype="bfloat16")
        models[name], tokenizers[name] = bundle.model.eval(), bundle.tokenizer

    resources: dict[str, Any] = {
        "models": models,
        "tokenizers": tokenizers,
        "max_new_tokens": int(os.environ.get("Q25_FULL_MAX_NEW_TOKENS", "512")),
    }
    transfer = next((arm for arm in arms if arm.kind == "transfer"), None)
    if transfer is None:
        return resources

    rc = RunConfig.from_dict(json.loads(Path(sweep_path).read_text()))
    calibration = rc.calibration_spec()
    register(rc)
    record = store.find(
        transfer.source_model, transfer.model, lam=rc.ridge_lambda,
        stride=calibration.capture_stride, standardize=False,
        calib_key=calibration.key(), method=rc.method, k=None,
    )
    if record is None:
        raise FileNotFoundError(
            f"missing frozen mapper for {transfer.source_model}->{transfer.model} @ {calibration.key()} ({rc.method})"
        )
    resources.update(
        mapper=load_mapper_artifact(record.path, device=_device("target")),
        mapper_path=record.path,
        mapper_digest=record.digest,
        source_rope=QwenRotaryAdapter(models[transfer.source_model]),
        target_rope=QwenRotaryAdapter(models[transfer.model]),
    )
    return resources
