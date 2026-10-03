from __future__ import annotations

import os
import importlib
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def _probe() -> None:
    import json
    import math
    from types import SimpleNamespace

    import torch

    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(ROOT / "research/router/research/real_kv_transfer"))
    transformers = importlib.import_module("transformers")
    mesh_architectures = importlib.import_module("mesh_architectures")
    runtime_cache = importlib.import_module("runtime_cache")
    runtime_measure = importlib.import_module("runtime_measure")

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
    model = transformers.Phi3ForCausalLM(config).half().eval()
    cleanup_calls = []
    runtime = SimpleNamespace(
        model=model,
        device="cpu",
        identity=runtime_cache.TARGET_IDENTITY,
        source_identity=runtime_cache.SOURCE_IDENTITY,
        model_artifacts_sha256="a" * 64,
        process_artifact_id="tiny-transformer-probe",
        process_artifact_sha256="b" * 64,
        cleanup_callback=lambda: cleanup_calls.append(True),
    )
    prefix = [11, 12, 13, 14]
    suffix = [21, 22]
    golds = ([31], [32, 33, 34])

    artifact, prefill_trace = runtime_measure.capture_native(
        runtime,
        prefix,
        "tiny-native-prefix",
        "tiny-transformer-case",
        "original",
        "c" * 64,
    )
    assert prefill_trace["forward_calls"][0]["input_ids"] == prefix
    assert prefill_trace["forward_calls"][0]["cache_present_before"] is False
    assert prefill_trace["forward_calls"][0]["cache_present_after"] is True
    assert prefill_trace["prefix_tokens_forwarded"] == len(prefix)

    max_split_full = 0.0
    max_full_manual = 0.0
    full_scores = []
    for content in golds:
        split, split_execution = runtime_measure._teacher_score(
            runtime,
            arm="split_native",
            prefix_ids=prefix,
            suffix_ids=suffix,
            content_ids=content,
            cache_artifact=artifact,
        )
        full, full_execution = runtime_measure._teacher_score(
            runtime,
            arm="full_native",
            prefix_ids=prefix,
            suffix_ids=suffix,
            content_ids=content,
            cache_artifact=None,
        )
        full_scores.append(full)
        assert split_execution["trace"]["forward_calls"][0]["input_ids"] == [
            *suffix,
            *content,
        ]
        assert split_execution["trace"]["initial_cache_length"] == len(prefix)
        assert split_execution["trace"]["prefix_tokens_forwarded"] == 0
        assert full_execution["trace"]["forward_calls"][0]["input_ids"] == [
            *prefix,
            *suffix,
            *content,
        ]
        labels = [*content, 32007]
        with torch.no_grad():
            reference = model(
                input_ids=torch.tensor([[*prefix, *suffix, *content]]),
                use_cache=True,
                logits_to_keep=0,
                return_dict=True,
            )
        start = len(prefix) + len(suffix) - 1
        reference_logits = reference.logits[0, start : start + len(labels)].float()
        reference_logps = torch.log_softmax(reference_logits, dim=-1).gather(
            -1, torch.tensor(labels)[:, None]
        )[:, 0]
        expected = [float(value) for value in reference_logps.tolist()]
        max_split_full = max(
            max_split_full,
            max(abs(a - b) for a, b in zip(split["token_logps"], full["token_logps"])),
        )
        max_full_manual = max(
            max_full_manual,
            max(abs(a - b) for a, b in zip(full["token_logps"], expected)),
        )
        assert math.isclose(full["sum_logp"], math.fsum(full["token_logps"]), abs_tol=0.0)
    assert max_split_full <= 0.01
    assert max_full_manual <= 1e-6

    with torch.no_grad():
        native = model(
            input_ids=torch.tensor([prefix]),
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        ).past_key_values
    content = mesh_architectures.cache_to_content(native, model)
    rebuilt = mesh_architectures.content_to_cache(content, model)
    rebuilt_pairs = list(mesh_architectures.cache_pairs(rebuilt))
    rebuilt_artifact = runtime_cache.CacheArtifact.from_pairs(
        rebuilt_pairs,
        artifact_id="tiny-rope-roundtrip",
        provenance={
            "case_id": "tiny-transformer-case",
            "variant": "original",
            "kind": "split_native",
            "target_identity": runtime_cache.TARGET_IDENTITY,
            "geometry_sha256": "c" * 64,
            "prefix_ids_sha256": runtime_measure.token_ids_sha256(prefix),
            "derivation": {
                "method": "native-prefill-kv",
                "model_artifacts_sha256": "a" * 64,
            },
        },
    )
    converted_score, _ = runtime_measure._teacher_score(
        runtime,
        arm="split_native",
        prefix_ids=prefix,
        suffix_ids=suffix,
        content_ids=golds[1],
        cache_artifact=rebuilt_artifact,
    )
    max_roundtrip = max(
        abs(a - b)
        for a, b in zip(converted_score["token_logps"], full_scores[1]["token_logps"])
    )
    assert max_roundtrip <= 0.01

    _, first = artifact.new_cache()
    _, second = artifact.new_cache()
    second_before = second.layers[0].keys.clone()
    first.layers[0].keys[0, 0, 0, 0].add_(1)
    try:
        artifact.verify_instance_prefix(first)
    except runtime_cache.RuntimeEvidenceError:
        pass
    else:
        raise AssertionError("mutated query cache unexpectedly retained artifact identity")
    artifact.verify_instance_prefix(second)
    assert torch.equal(second.layers[0].keys, second_before)
    _, third = artifact.new_cache()
    assert torch.equal(third.layers[0].keys, second_before)

    class EosHead(torch.nn.Module):
        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            logits = torch.zeros(
                (*hidden.shape[:-1], 32064), dtype=hidden.dtype, device=hidden.device
            )
            logits[..., 32007] = 1
            return logits

    model.lm_head = EosHead()
    generation, generation_execution = runtime_measure._greedy_generation(
        runtime,
        arm="split_native",
        prefix_ids=prefix,
        suffix_ids=suffix,
        expected_content=[],
        cache_artifact=artifact,
    )
    assert generation["content_ids"] == []
    assert generation["actual_stop_token_id"] == 32007
    assert generation["recorded_eos"] is True
    generation_calls = generation_execution["trace"]["forward_calls"]
    assert len(generation_calls) == 1
    assert generation_calls[0]["input_ids"] == suffix
    assert generation_calls[0]["cache_present_before"] is True
    assert generation_calls[0]["prefix_tokens_forwarded"] == 0

    print(
        json.dumps(
            {
                "max_split_full_logp_abs": max_split_full,
                "max_full_manual_logp_abs": max_full_manual,
                "max_roundtrip_logp_abs": max_roundtrip,
                "cleanup_calls": len(cleanup_calls),
            },
            sort_keys=True,
        )
    )


def test_random_tiny_phi3_cache_and_causal_measurement_in_isolated_process() -> None:
    environment = dict(os.environ)
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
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
    assert '"max_split_full_logp_abs"' in completed.stdout


if __name__ == "__main__" and sys.argv[1:] == ["--probe"]:
    _probe()
