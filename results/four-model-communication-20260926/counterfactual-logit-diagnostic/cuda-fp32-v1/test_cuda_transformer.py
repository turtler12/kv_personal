from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
DIAGNOSTIC = HERE.parent


def _probe() -> None:
    import importlib
    import importlib.util
    import json
    from types import SimpleNamespace
    from typing import Any

    import torch
    transformers = importlib.import_module("transformers")

    def load(name: str, path: Path) -> Any:
        if name in sys.modules:
            raise AssertionError(f"canonical module collision: {name}")
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        module_file = getattr(module, "__file__", None)
        assert isinstance(module_file, str)
        assert Path(module_file).resolve() == path.resolve()
        return module

    runtime_cache = load("runtime_cache", DIAGNOSTIC / "runtime_cache.py")
    runtime_validate = load("runtime_validate", DIAGNOSTIC / "runtime_validate.py")
    runtime_measure = load("runtime_measure", DIAGNOSTIC / "runtime_measure.py")
    cuda_device = load("test_cuda_device_real_transformer", HERE / "cuda_device.py")

    torch.set_num_threads(1)
    torch.manual_seed(20260928)
    config = transformers.Phi3Config(
        vocab_size=32064,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        max_position_embeddings=512,
        original_max_position_embeddings=512,
        bos_token_id=1,
        eos_token_id=32007,
        pad_token_id=32000,
        use_cache=True,
    )
    model = transformers.Phi3ForCausalLM(config).float().eval()
    runtime = SimpleNamespace(
        model=model,
        device="cpu",
        identity=runtime_cache.TARGET_IDENTITY,
        source_identity=runtime_cache.SOURCE_IDENTITY,
        model_artifacts_sha256="a" * 64,
        checkpoint_sha256="7" * 64,
        process_artifact_id="tiny-real-phi3-fp32",
        process_artifact_sha256="b" * 64,
        cleanup_callback=lambda: None,
    )
    prefix = [11, 12, 13, 14]
    suffix = [21, 22]
    content = [31, 32]
    geometry_sha = "c" * 64

    fp32_artifact = cuda_device.float32_cache_artifact_class(runtime_cache)
    proof = cuda_device.cache_dtype_only_ast_proof(runtime_cache, fp32_artifact)
    assert proof and all(proof.values())
    frozen_artifact = runtime_cache.CacheArtifact
    runtime_cache.CacheArtifact = fp32_artifact
    try:
        artifact, prefill = runtime_measure.capture_native(
            runtime,
            prefix,
            "tiny-real-phi3-prefix",
            "tiny-real-phi3-case",
            "original",
            geometry_sha,
        )
        assert isinstance(artifact, fp32_artifact)
        assert artifact.descriptor["dtype"] == "torch.float32"
        assert prefill["forward_calls"][0]["input_ids"] == prefix
        assert prefill["forward_calls"][0]["cache_present_before"] is False
        assert prefill["forward_calls"][0]["cache_present_after"] is True

        split, split_execution = runtime_measure._teacher_score(
            runtime,
            arm="split_native",
            prefix_ids=prefix,
            suffix_ids=suffix,
            content_ids=content,
            cache_artifact=artifact,
        )
        full, _ = runtime_measure._teacher_score(
            runtime,
            arm="full_native",
            prefix_ids=prefix,
            suffix_ids=suffix,
            content_ids=content,
            cache_artifact=None,
        )
        maximum_logp_difference = max(
            abs(a - b)
            for a, b in zip(split["token_logps"], full["token_logps"], strict=True)
        )
        assert maximum_logp_difference <= 1e-5
        assert split_execution["trace"]["initial_cache_length"] == len(prefix)
        assert split_execution["trace"]["prefix_tokens_forwarded"] == 0
        assert split_execution["trace"]["forward_calls"][0]["input_ids"] == [
            *suffix,
            *content,
        ]

        first_id, first = artifact.new_cache()
        second_id, second = artifact.new_cache()
        assert first_id != second_id
        first_before = artifact.cache_snapshot(first)
        second_before = artifact.cache_snapshot(second)
        second_keys = second.layers[0].keys.clone()
        with torch.no_grad():
            appended = model(
                input_ids=torch.tensor([suffix]),
                past_key_values=first,
                use_cache=True,
                logits_to_keep=0,
                return_dict=True,
            ).past_key_values
        artifact.verify_instance_prefix(appended)
        first_after = artifact.cache_snapshot(appended)
        assert first_after["observed_prefix_sha256"] == first_before["prefix_sha256"]
        assert first_after["sequence_length"] == len(prefix) + len(suffix)
        assert second_before["sequence_length"] == len(prefix)
        assert torch.equal(second.layers[0].keys, second_keys)
        artifact.verify_instance_prefix(second)

        def side(sha: str) -> dict[str, Any]:
            return {
                "prefix_ids": prefix,
                "prefix_token_count": len(prefix),
                "cache_shape": [2, 2, 1, 4, len(prefix), 8],
                "content_shape": [2, len(prefix), 32],
                "dtype": "float16",
                "content_dtype": "float32",
                "token_positions": list(range(len(prefix))),
                "token_positions_sha256": "positions",
                "semantic_coordinates_sha256": "semantic",
                "geometry_sha256": sha,
            }

        token_case = {
            "case_id": "tiny-real-phi3-case",
            "category": "lookup",
            "gold": {
                "original": {"content_ids": [31]},
                "counterfactual": {"content_ids": [32, 33]},
            },
            "suffix": {"ids": suffix, "count": len(suffix), "sha256": "suffix"},
            "no_context_suffix": {
                "ids": [22],
                "count": 1,
                "sha256": "empty",
            },
            "geometry": {
                "original": {
                    "source": side("d" * 64),
                    "target": side(geometry_sha),
                },
                "counterfactual": {
                    "source": side("e" * 64),
                    "target": side("f" * 64),
                },
            },
        }

        def norm_block(
            domain: str,
            model_identity: str,
            side_name: str,
            method: str,
            file_sha: str,
            content_sha: str,
        ) -> dict[str, Any]:
            derivation: dict[str, Any] = {"method": method}
            if domain != "source":
                derivation.update(
                    {
                        "source_file_sha256": "1" * 64,
                        "source_content_sha256": "2" * 64,
                        "checkpoint_sha256": runtime.checkpoint_sha256,
                    }
                )
            return {
                "model": model_identity,
                "layer_count": 2,
                "accumulation_dtype": "float32",
                "ordered_layers": [],
                "aggregate": {
                    "diff_norm": 0.0,
                    "a_norm": 1.0,
                    "b_norm": 1.0,
                    "r": 0.0,
                },
                "provenance": {
                    "case_id": token_case["case_id"],
                    "domain": domain,
                    "model": model_identity,
                    "geometry": {
                        variant: token_case["geometry"][variant][side_name][
                            "geometry_sha256"
                        ]
                        for variant in ("original", "counterfactual")
                    },
                    "inputs": {
                        variant: {
                            "path": f"/{domain}-{variant}.pt",
                            "file_sha256": file_sha,
                            "content_sha256": content_sha,
                            "derivation": derivation,
                        }
                        for variant in ("original", "counterfactual")
                    },
                },
            }

        norms = {
            "source": norm_block(
                "source",
                runtime.source_identity,
                "source",
                "source-prefill-content",
                "1" * 64,
                "2" * 64,
            ),
            "mapped": norm_block(
                "mapped",
                runtime.identity,
                "target",
                "adapter-map-content",
                "3" * 64,
                "4" * 64,
            ),
            "zero": norm_block(
                "zero",
                runtime.identity,
                "target",
                "zero-source-adapter-map-content",
                "5" * 64,
                "6" * 64,
            ),
        }

        class EosHead(torch.nn.Module):
            def forward(self, hidden: torch.Tensor) -> torch.Tensor:
                logits = torch.zeros(
                    (*hidden.shape[:-1], 32064),
                    dtype=hidden.dtype,
                    device=hidden.device,
                )
                logits[..., 32007] = 1.0
                return logits

        model.lm_head = EosHead()
        row = runtime_measure.measure_row(
            runtime,
            token_case,
            "split_native",
            "original",
            cache_artifact=artifact,
            native_prefill_trace=prefill,
            perturbation_norms=norms,
        )
        runtime_validate.validate_runtime_row(row, token_case)
        cache_ids = [
            execution["fresh_cache_id"] for execution in row["executions"].values()
        ]
        assert len(cache_ids) == len(set(cache_ids)) == 3
        assert all(
            execution["cache_evidence"]["observed_prefix_sha256_after"]
            == artifact.descriptor["prefix_sha256"]
            for execution in row["executions"].values()
        )
        assert row["generation"]["actual_stop_token_id"] == 32007

        print(
            json.dumps(
                {
                    "artifact_dtype": artifact.descriptor["dtype"],
                    "cache_ids": len(set(cache_ids)),
                    "maximum_split_full_logp_abs": maximum_logp_difference,
                    "prefix_sha256": artifact.descriptor["prefix_sha256"],
                    "validated_row": True,
                },
                sort_keys=True,
            )
        )
    finally:
        runtime_cache.CacheArtifact = frozen_artifact


def test_real_tiny_phi3_fp32_cache_and_causal_measurement() -> None:
    environment = dict(os.environ)
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "USE_TF": "0",
            "USE_FLAX": "0",
        }
    )
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--probe"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env=environment,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert '"validated_row": true' in completed.stdout
    assert '"artifact_dtype": "torch.float32"' in completed.stdout


if __name__ == "__main__" and sys.argv[1:] == ["--probe"]:
    _probe()
