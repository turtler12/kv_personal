"""Run isolated held-out interventions for per-target adaptive-k selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .artifacts import write_artifact_json
from .cache_adapter import LegacyCache, load_cache_safetensors, slice_cache, to_legacy_cache
from .config import load_config
from .mapper import load_mapper_artifact, map_source_cache_to_target_cache
from .modeling import QwenRotaryAdapter
from .pipeline import (
    RealKvTransferPipeline,
    attention_cosines,
    capture_attention_outputs,
    decode_boundary,
    empty_cuda,
    model_device,
    runtime_dtype,
    torch_module,
)


def run_target_layer_interventions(
    config_path: Path,
    run_dir: Path,
    output_path: Path,
    *,
    baseline_k: int = 1,
) -> dict[str, Any]:
    """Hold all cache layers at baseline k while varying one target layer at a time."""

    torch = torch_module()
    config = load_config(config_path)
    candidate_ks = list(config.transfer.k_candidates)
    if baseline_k not in candidate_ks:
        raise ValueError("baseline_k must be one of transfer.k_candidates")
    pipeline = RealKvTransferPipeline(config, run_dir)
    loaded = pipeline.load_model(config.target)
    model = loaded.model
    model.eval()
    device = model_device(model)
    rotary = QwenRotaryAdapter(model)
    artifacts = {
        k: load_mapper_artifact(
            run_dir / "fit" / f"mapper-k{k}.safetensors",
            device=str(device),
            dtype=runtime_dtype(config),
        )
        for k in candidate_ks
    }
    manifest = json.loads((run_dir / "sample_ids.json").read_text(encoding="utf-8"))
    samples = manifest["selection"]
    candidate_samples: dict[int, list[dict[str, Any]]] = {k: [] for k in candidate_ks}

    for sample_index, sample in enumerate(samples):
        tokens = torch.tensor([sample["token_ids"]], device=device, dtype=torch.long)
        loaded_source = load_cache_safetensors(
            run_dir / "captures" / "source" / "selection" / f"{sample_index:05d}.safetensors"
        )
        source_content: LegacyCache = tuple(
            (key.to(device=device), value.to(device=device))
            for key, value in to_legacy_cache(loaded_source)
        )
        prefix_content = to_legacy_cache(
            slice_cache(source_content, end=tokens.shape[1] - 2, preserve_type=False)
        )
        positions = torch.arange(tokens.shape[1] - 2, device=device)
        mapped_by_k = {
            k: map_source_cache_to_target_cache(
                prefix_content,
                artifact,
                positions=positions,
                source_rope=None,
                target_rope=rotary,
            )
            for k, artifact in artifacts.items()
        }
        with capture_attention_outputs(model) as oracle_attention, torch.inference_mode():
            model(input_ids=tokens[:, :-1], use_cache=False)
        baseline_layers = mapped_by_k[baseline_k]
        layer_count = len(baseline_layers)

        for k in candidate_ks:
            layer_cosines: list[float] = []
            layer_nlls: list[float] = []
            for target_layer in range(layer_count):
                hybrid = tuple(
                    mapped_by_k[k][index] if index == target_layer else baseline_layers[index]
                    for index in range(layer_count)
                )
                legacy = tuple((layer.keys, layer.values) for layer in hybrid)
                with capture_attention_outputs(model) as candidate_attention:
                    decoded = decode_boundary(model, tokens[:, -2:-1], legacy)
                cosines = attention_cosines(oracle_attention, candidate_attention)
                layer_cosines.append(float(cosines[target_layer]))
                nll = torch.nn.functional.cross_entropy(decoded.logits[:, -1, :], tokens[:, -1])
                layer_nlls.append(float(nll.item()))
                del hybrid, legacy, decoded
            candidate_samples[k].append(
                {
                    "sample_index": sample_index,
                    "exact_id": sample.get("exact_id"),
                    "token_hash": sample.get("token_hash"),
                    "per_layer_attention_output_cosine": layer_cosines,
                    "per_target_intervention_next_token_nll": layer_nlls,
                }
            )
        progress = {
            "schema_version": "kv-transfer-adaptive-k-interventions/v1",
            "status": "in_progress",
            "baseline_k": baseline_k,
            "candidate_ks": candidate_ks,
            "completed_samples": sample_index + 1,
            "expected_samples": len(samples),
            "candidates": [{"k": k, "samples": candidate_samples[k]} for k in candidate_ks],
        }
        write_artifact_json(output_path, progress)
        del tokens, source_content, prefix_content, mapped_by_k, oracle_attention
        empty_cuda()

    result = {
        "schema_version": "kv-transfer-adaptive-k-interventions/v1",
        "status": "complete",
        "method": (
            "For each held-out prompt and target layer, replace only that layer's baseline-k "
            "mapped cache with the candidate-k cache; keep every other target cache layer at "
            "baseline k. Measure that target layer's attention-output cosine."
        ),
        "baseline_k": baseline_k,
        "candidate_ks": candidate_ks,
        "completed_samples": len(samples),
        "candidates": [{"k": k, "samples": candidate_samples[k]} for k in candidate_ks],
    }
    write_artifact_json(output_path, result)
    del model, loaded, artifacts
    empty_cuda()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-k", type=int, default=1)
    args = parser.parse_args()
    run_target_layer_interventions(
        args.config,
        args.run_dir,
        args.output,
        baseline_k=args.baseline_k,
    )


if __name__ == "__main__":
    main()
