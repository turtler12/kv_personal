"""Compare independently fitted V7/V9 step-zero mappers on the original host.

The supervisor holds the campaign lock and passes its open descriptor through
this CPU-only child. No state from the parent is used for training or copied
into V9; both completed checkpoint files are inspected in place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def compare_states(old: dict, new: dict, *, geometry=(32, 2048, 80, 2048)) -> dict:
    import torch
    from router.research.real_kv_transfer.cross_family_prefill import CacheTranslator

    source_layers, source_width, target_layers, target_width = geometry
    assert set(old) == set(new)
    static = ("selected", "x_mean", "x_scale", "y_mean", "y_scale", "weight", "bias")
    assert set(old) == set(static) | {"down", "up"}
    for field in static:
        assert torch.equal(old[field], new[field]), f"step0 invariant differs: {field}"
    for state, rank in ((old, 64), (new, 128)):
        assert tuple(state["weight"].shape) == (target_layers, source_width * 2, target_width)
        assert tuple(state["down"].shape) == (target_layers, source_width * 2, rank)
        assert tuple(state["up"].shape) == (target_layers, rank, target_width)
        assert torch.count_nonzero(state["up"]).item() == 0
        for field, value in state.items():
            if value.is_floating_point():
                # Validate one layer at a time to bound temporary CPU storage.
                assert all(bool(torch.isfinite(layer).all()) for layer in value), field
    generator = torch.Generator(device="cpu").manual_seed(202610038)
    features = torch.randn(source_layers, 3, source_width, generator=generator)
    predictions = []
    with torch.no_grad():
        for state, rank in ((old, 64), (new, 128)):
            mapper = CacheTranslator(source_layers, source_width, target_layers, target_width, rank=rank)
            mapper.load_state_dict(state, strict=True)
            assert all(parameter.requires_grad for parameter in mapper.parameters())
            output = mapper(features)
            assert bool(torch.isfinite(output).all())
            predictions.append(output)
            del mapper
    assert torch.equal(predictions[0], predictions[1]), "initial mapper function changed"
    return {
        "static_fields_compared": list(static),
        "static_and_affine_bit_identical": True,
        "both_up_zero": True,
        "prediction_bit_identical": True,
        "prediction_max_abs_difference": float((predictions[0] - predictions[1]).abs().max()),
        "prediction_shape": list(predictions[0].shape),
        "synthetic_feature_seed": 202610038,
        "all_floating_state_finite": True,
        "full_affine_and_residual_trainability_unchanged": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only validation required"
    assert not args.output.exists(), "never overwrite a step0 audit"
    import torch
    import router.research.real_kv_transfer.cross_family_prefill as prefill

    root = args.root.resolve()
    source = root / "src-v8"
    manifest = read(source / "deployment-manifest.json")
    prefill_path = source / "research/router/research/real_kv_transfer/cross_family_prefill.py"
    assert prefill.__file__ is not None
    assert Path(prefill.__file__).resolve() == prefill_path
    source_sha = sha(prefill_path)
    assert manifest["files"][str(prefill_path.relative_to(source))] == source_sha
    states, hashes, configs = [], {}, {}
    for campaign, rank in (("campaign-v7", 64), ("campaign-v9", 128)):
        path = root / campaign / "train/checkpoints/step-00000.pt"
        config = read(root / campaign / "config.json")
        done = read(root / campaign / "train/DONE.json")
        digest = sha(path)
        assert digest == done["checkpoint_sha256"][path.name]
        payload = torch.load(path, map_location="cpu", weights_only=True)
        assert payload["step"] == 0 and payload["rank"] == config["rank"] == rank
        assert payload["config"] == config
        assert payload["source"] == config["source"] and payload["target"] == config["target"]
        states.append(payload["state_dict"])
        hashes[campaign] = digest
        configs[campaign] = sha(root / campaign / "config.json")
    result = compare_states(*states)
    assert not torch.cuda.is_initialized()
    report = {
        "schema_version": "scale72-rank128-step0-equivalence/v1",
        "validation_passed": True,
        "old_rank": 64,
        "new_rank": 128,
        "checkpoint_sha256": hashes,
        "config_sha256": configs,
        "script_sha256": sha(Path(__file__)),
        "prefill_source_sha256": source_sha,
        "cpu_only": True,
        "checkpoint_payloads_remain_in_place": True,
        "models_captures_or_evaluation_loaded": False,
        "scope": "Initial affine/static equality plus production-forward equivalence on fixed synthetic features; no quality claim.",
        **result,
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "sha256": sha(args.output), "validation_passed": True}))


if __name__ == "__main__":
    main()
