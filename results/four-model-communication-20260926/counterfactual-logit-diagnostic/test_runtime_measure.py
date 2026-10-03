from __future__ import annotations

import copy
import importlib.util
import importlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import pytest


DynamicCache: Any = importlib.import_module("transformers").DynamicCache


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


runtime_measure = load("runtime_measure")
runtime_cache = load("runtime_cache")
scorer = load("scorer")
runtime_validate = load("runtime_validate")
SOURCE_IDENTITY = runtime_cache.SOURCE_IDENTITY
TARGET_IDENTITY = runtime_cache.TARGET_IDENTITY
MODEL_HASH = "a" * 64
CHECKPOINT_HASH = "7" * 64


class TinyCacheModel(torch.nn.Module):
    def __init__(self, *, capped: bool = False) -> None:
        super().__init__()
        self.vocab_size = 32064
        self.capped = capped

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        use_cache: bool,
        logits_to_keep: int,
        return_dict: bool = True,
        past_key_values: Any | None = None,
    ) -> SimpleNamespace:
        assert use_cache is True
        assert return_dict is True
        cache = DynamicCache() if past_key_values is None else past_key_values
        token_values = input_ids.to(dtype=torch.float16)[None, :, :, None]
        for layer in range(2):
            keys = token_values + layer
            values = token_values + layer + 0.5
            cache.update(keys, values, layer)
        logits = torch.full(
            (1, input_ids.shape[1], self.vocab_size), -9.0, dtype=torch.float32
        )
        for position, token in enumerate(input_ids[0].tolist()):
            if self.capped:
                next_token = 4
            else:
                next_token = {8: 4, 4: 5, 5: 32007}.get(int(token), (int(token) + 1) % 32)
            logits[0, position, next_token] = 9.0
        return SimpleNamespace(
            logits=logits[:, -logits_to_keep:, :], past_key_values=cache
        )


class Runtime:
    def __init__(self, model: TinyCacheModel) -> None:
        self.model = model
        self.device = "cpu"
        self.identity = TARGET_IDENTITY
        self.source_identity = SOURCE_IDENTITY
        self.model_artifacts_sha256 = MODEL_HASH
        self.checkpoint_sha256 = CHECKPOINT_HASH
        self.process_artifact_id = "tiny-process"
        self.process_artifact_sha256 = "b" * 64
        self.cleanup_count = 0
        self.cleanup_callback = self.cleanup

    def cleanup(self) -> None:
        self.cleanup_count += 1


def norm_block(
    model: str,
    count: int,
    case: dict,
    domain: str,
    side: str,
    method: str,
) -> dict:
    layers = [
        {"layer": index, "diff_norm": 0.0, "a_norm": 1.0, "b_norm": 1.0, "r": 0.0}
        for index in range(count)
    ]
    root = count**0.5
    block = {
        "model": model,
        "layer_count": count,
        "accumulation_dtype": "float32",
        "ordered_layers": layers,
        "aggregate": {"diff_norm": 0.0, "a_norm": root, "b_norm": root, "r": 0.0},
    }
    hashes = {
        "source": ("c" * 64, "d" * 64),
        "mapped": ("e" * 64, "f" * 64),
        "zero": ("8" * 64, "9" * 64),
    }
    file_hash, content_hash = hashes[domain]
    derivation = {"method": method}
    if domain in {"mapped", "zero"}:
        derivation.update(
            {
                "source_file_sha256": "c" * 64,
                "source_content_sha256": "d" * 64,
                "checkpoint_sha256": CHECKPOINT_HASH,
            }
        )
    block["provenance"] = {
        "case_id": case["case_id"],
        "domain": domain,
        "model": model,
        "geometry": {
            variant: case["geometry"][variant][side]["geometry_sha256"]
            for variant in ("original", "counterfactual")
        },
        "inputs": {
            variant: {
                "path": f"/{domain}-{variant}.pt",
                "file_sha256": file_hash,
                "content_sha256": content_hash,
                "geometry_sha256": case["geometry"][variant][side]["geometry_sha256"],
                "derivation": derivation,
            }
            for variant in ("original", "counterfactual")
        },
    }
    return block


def norms_for_case(case: dict) -> dict:
    return {
        "source": norm_block(
            SOURCE_IDENTITY, 36, case, "source", "source", "source-prefill-content"
        ),
        "mapped": norm_block(
            TARGET_IDENTITY, 32, case, "mapped", "target", "adapter-map-content"
        ),
        "zero": norm_block(
            TARGET_IDENTITY,
            32,
            case,
            "zero",
            "target",
            "zero-source-adapter-map-content",
        ),
    }


def expected_runtime_for(row: dict) -> dict:
    return {
        key: row["runtime_provenance"][key]
        for key in (
            "model_identity",
            "source_identity",
            "model_artifacts_sha256",
            "checkpoint_sha256",
            "process_artifact_id",
            "process_artifact_sha256",
        )
    }


def token_case() -> dict:
    def side(prefix: list[int], geometry_sha256: str) -> dict:
        return {
            "prefix_ids": prefix,
            "prefix_token_count": len(prefix),
            "cache_shape": [2, 2, 1, 1, len(prefix), 1],
            "content_shape": [2, len(prefix), 2],
            "dtype": "float16",
            "content_dtype": "float32",
            "token_positions": list(range(len(prefix))),
            "token_positions_sha256": "positions",
            "semantic_coordinates_sha256": "semantic",
            "geometry_sha256": geometry_sha256,
        }

    return {
        "case_id": "tiny-case",
        "category": "lookup",
        "gold": {
            "original": {"content_ids": [4, 5]},
            "counterfactual": {"content_ids": [6]},
        },
        "suffix": {"ids": [7, 8], "count": 2, "sha256": "suffix"},
        "no_context_suffix": {"ids": [3, 8], "count": 2, "sha256": "empty"},
        "geometry": {
            "original": {
                "source": side([1, 2, 3], "1" * 64),
                "target": side([1, 2, 3], "2" * 64),
            },
            "counterfactual": {
                "source": side([1, 2, 3], "3" * 64),
                "target": side([1, 2, 3], "4" * 64),
            },
        },
    }


def manual_teacher(model: TinyCacheModel, prompt: list[int], content: list[int]) -> list[float]:
    labels = content + [32007]
    output = model(
        torch.tensor([prompt + content]),
        use_cache=True,
        logits_to_keep=len(labels),
        return_dict=True,
    )
    selected = torch.log_softmax(output.logits[0].float(), dim=-1).gather(
        -1, torch.tensor(labels)[:, None]
    )[:, 0]
    return [float(value) for value in selected.tolist()]


def test_no_context_teacher_is_causal_and_generation_halts_on_accepted_eos() -> None:
    runtime = Runtime(TinyCacheModel())
    case = token_case()
    expected = manual_teacher(runtime.model, [3, 8], [4, 5])
    row = runtime_measure.measure_row(runtime, case, "no_context", "original")
    observed = row["teacher_scores"]["original"]["token_logps"]
    assert len(observed) == 3
    assert all(math.isclose(a, b, rel_tol=0.0, abs_tol=1e-7) for a, b in zip(observed, expected))
    assert row["teacher_scores"]["original"]["sum_logp"] == math.fsum(observed)
    assert row["generation"]["content_ids"] == [4, 5]
    assert row["generation"]["actual_stop_token_id"] == 32007
    assert row["generation"]["recorded_exact"] is True
    assert row["generation"]["recorded_eos"] is True
    assert runtime.cleanup_count == 3


def test_native_capture_and_cached_measurements_use_fresh_actual_dynamic_caches() -> None:
    runtime = Runtime(TinyCacheModel())
    case = token_case()
    artifact, prefill = runtime_measure.capture_native(
        runtime,
        [1, 2, 3],
        "tiny-native",
        case["case_id"],
        "original",
        case["geometry"]["original"]["target"]["geometry_sha256"],
    )
    assert prefill["forward_calls"][0]["input_ids"] == [1, 2, 3]
    assert prefill["used_native_prefix"] is True
    row = runtime_measure.measure_row(
        runtime,
        case,
        "split_native",
        "original",
        cache_artifact=artifact,
        native_prefill_trace=prefill,
        perturbation_norms=norms_for_case(case),
    )
    runtime_validate.validate_runtime_row(
        row, case, expected_runtime=expected_runtime_for(row)
    )
    cache_ids = [execution["fresh_cache_id"] for execution in row["executions"].values()]
    assert len(set(cache_ids)) == 3
    assert row["row_cache_artifact"] == artifact.row_descriptor
    for execution in row["executions"].values():
        trace = execution["trace"]
        assert trace["cache_present"] is True
        assert trace["initial_cache_length"] == 3
        assert trace["prefix_tokens_forwarded"] == 0
        assert trace["forward_calls"][0]["input_ids"][:2] == [7, 8]
        assert execution["cache_evidence"]["sequence_length_after"] > 3
    fresh_id, untouched = artifact.new_cache()
    assert fresh_id not in cache_ids
    assert untouched.get_seq_length() == 3
    artifact.verify_instance_prefix(untouched)
    scorer._validate_execution_records(row, [], [], [], {})
    scorer._validate_gold(
        row["teacher_scores"]["original"],
        case["gold"]["original"]["content_ids"],
        {
            "primary_eos_id": 32007,
            "generation_stop_ids": [32007, 32001, 32000],
            "vocab_size": 32064,
        },
        1e-7,
        "tiny/original",
    )
    exact, eos = scorer._validate_generation(
        row["generation"],
        case["gold"]["original"]["content_ids"],
        {
            "generation_stop_ids": [32007, 32001, 32000],
            "accepted_stop_ids": [32007, 32001],
            "pad_token_id": 32000,
            "vocab_size": 32064,
        },
        "tiny/generation",
    )
    assert (exact, eos) == (True, True)
    runtime_validate.validate_runtime_row(row, case)


def test_mapped_trace_has_no_prefix_leak_and_capped_generation_records_no_stop() -> None:
    capture_runtime = Runtime(TinyCacheModel())
    case = token_case()
    native, _ = runtime_measure.capture_native(
        capture_runtime,
        [1, 2, 3],
        "tiny-native-mapped-source",
        case["case_id"],
        "original",
        case["geometry"]["original"]["target"]["geometry_sha256"],
    )
    mapped_provenance = dict(native.provenance)
    mapped_provenance["kind"] = "mapped"
    mapped_provenance["derivation"] = {
        "method": "mapped-content-to-cache",
        "source_file_sha256": "c" * 64,
        "source_content_sha256": "d" * 64,
        "checkpoint_sha256": CHECKPOINT_HASH,
        "content_file_sha256": "e" * 64,
        "content_sha256": "f" * 64,
    }
    pairs = native.new_cache()[1].to_legacy_cache()
    artifact = runtime_cache.CacheArtifact.from_pairs(
        list(pairs), artifact_id="tiny-mapped", provenance=mapped_provenance
    )
    runtime = Runtime(TinyCacheModel(capped=True))
    row = runtime_measure.measure_row(
        runtime,
        case,
        "mapped",
        "original",
        cache_artifact=artifact,
        perturbation_norms=norms_for_case(case),
    )
    generation = row["generation"]
    assert generation["actual_stop_token_id"] is None
    assert generation["content_ids"] == [4] * 32
    calls = row["executions"]["generation"]["trace"]["forward_calls"]
    assert calls[0]["input_ids"] == [7, 8]
    assert all(call["input_ids"] == [4] for call in calls[1:])
    assert len(calls) == 32
    assert all(call["source_only"] is True for call in calls)
    assert all(call["prefix_tokens_forwarded"] == 0 for call in calls)


def test_full_native_hook_observes_prefix_on_each_fresh_physical_call() -> None:
    runtime = Runtime(TinyCacheModel())
    row = runtime_measure.measure_row(runtime, token_case(), "full_native", "original")
    for execution in row["executions"].values():
        trace = execution["trace"]
        assert trace["cache_present"] is False
        assert trace["prefix_tokens_forwarded"] == 3
        assert trace["used_native_prefix"] is True
        assert trace["forward_calls"][0]["input_ids"][:3] == [1, 2, 3]


def test_runtime_provenance_rejects_substitution_swaps_and_forgery() -> None:
    runtime = Runtime(TinyCacheModel())
    case = token_case()
    artifact, prefill = runtime_measure.capture_native(
        runtime,
        [1, 2, 3],
        "provenance-native",
        case["case_id"],
        "original",
        case["geometry"]["original"]["target"]["geometry_sha256"],
    )
    with pytest.raises(ValueError, match="kind"):
        runtime_measure.measure_row(
            runtime,
            case,
            "mapped",
            "original",
            cache_artifact=artifact,
            perturbation_norms=norms_for_case(case),
        )

    pairs = list(artifact.new_cache()[1].to_legacy_cache())
    for key, value in (
        ("case_id", "other-case"),
        ("variant", "counterfactual"),
        ("geometry_sha256", "9" * 64),
        ("prefix_ids_sha256", "8" * 64),
    ):
        provenance = artifact.provenance
        provenance[key] = value
        wrong = runtime_cache.CacheArtifact.from_pairs(
            pairs, artifact_id=f"wrong-{key}", provenance=provenance
        )
        with pytest.raises(ValueError, match=key):
            runtime_measure.measure_row(
                runtime,
                case,
                "split_native",
                "original",
                cache_artifact=wrong,
                native_prefill_trace=prefill,
                perturbation_norms=norms_for_case(case),
            )

    swapped_bundle = norms_for_case(case)
    swapped_bundle["mapped"], swapped_bundle["zero"] = (
        swapped_bundle["zero"],
        swapped_bundle["mapped"],
    )
    with pytest.raises(runtime_validate.RuntimeValidationError, match="identity"):
        runtime_measure.measure_row(
            runtime,
            case,
            "split_native",
            "original",
            cache_artifact=artifact,
            native_prefill_trace=prefill,
            perturbation_norms=swapped_bundle,
        )

    row = runtime_measure.measure_row(
        runtime,
        case,
        "split_native",
        "original",
        cache_artifact=artifact,
        native_prefill_trace=prefill,
        perturbation_norms=norms_for_case(case),
    )
    swapped = copy.deepcopy(row)
    swapped["perturbation_norms"]["mapped"], swapped["perturbation_norms"]["zero"] = (
        swapped["perturbation_norms"]["zero"],
        swapped["perturbation_norms"]["mapped"],
    )
    with pytest.raises(runtime_validate.RuntimeValidationError, match="identity"):
        runtime_validate.validate_runtime_row(swapped, case)
    forged = copy.deepcopy(row)
    forged["executions"]["generation"]["cache_evidence"][
        "observed_prefix_sha256_after"
    ] = "0" * 64
    with pytest.raises(runtime_validate.RuntimeValidationError, match="observed prefix"):
        runtime_validate.validate_runtime_row(forged, case)
    wrong_process = copy.deepcopy(row)
    wrong_process["runtime_provenance"]["process_artifact_sha256"] = "f" * 64
    with pytest.raises(runtime_validate.RuntimeValidationError, match="process_artifact_sha256"):
        runtime_validate.validate_runtime_row(
            wrong_process, case, expected_runtime=expected_runtime_for(row)
        )
    wrong_norm_source = copy.deepcopy(row)
    wrong_norm_source["perturbation_norms"]["mapped"]["provenance"]["inputs"][
        "original"
    ]["derivation"]["source_content_sha256"] = "0" * 64
    with pytest.raises(runtime_validate.RuntimeValidationError, match="norm source"):
        runtime_validate.validate_runtime_row(wrong_norm_source, case)
    wrong_length = copy.deepcopy(row)
    wrong_length["executions"]["teacher-original"]["trace"]["forward_calls"][0][
        "cache_length_after"
    ] += 1
    with pytest.raises(runtime_validate.RuntimeValidationError, match="cache/source"):
        runtime_validate.validate_runtime_row(wrong_length, case)

    mapped_provenance = artifact.provenance
    mapped_provenance["kind"] = "mapped"
    mapped_provenance["derivation"] = {
        "method": "mapped-content-to-cache",
        "source_file_sha256": "c" * 64,
        "source_content_sha256": "d" * 64,
        "checkpoint_sha256": CHECKPOINT_HASH,
        "content_file_sha256": "e" * 64,
        "content_sha256": "f" * 64,
    }
    mapped_artifact = runtime_cache.CacheArtifact.from_pairs(
        list(artifact.new_cache()[1].to_legacy_cache()),
        artifact_id="crosslink-mapped",
        provenance=mapped_provenance,
    )
    mapped_row = runtime_measure.measure_row(
        runtime,
        case,
        "mapped",
        "original",
        cache_artifact=mapped_artifact,
        perturbation_norms=norms_for_case(case),
    )
    wrong_content = copy.deepcopy(mapped_row)
    wrong_content["cache_provenance"]["derivation"]["content_sha256"] = "0" * 64
    with pytest.raises(runtime_validate.RuntimeValidationError, match="cache/norm"):
        runtime_validate.validate_runtime_row(wrong_content, case)

    wrong_checkpoint = copy.deepcopy(mapped_row)
    wrong_checkpoint["cache_provenance"]["derivation"]["checkpoint_sha256"] = "0" * 64
    with pytest.raises(runtime_validate.RuntimeValidationError, match="cache/norm"):
        runtime_validate.validate_runtime_row(wrong_checkpoint, case)

    wrong_same_case_source = copy.deepcopy(mapped_row)
    wrong_same_case_source["cache_provenance"]["derivation"][
        "source_content_sha256"
    ] = "0" * 64
    with pytest.raises(runtime_validate.RuntimeValidationError, match="cache/norm"):
        runtime_validate.validate_runtime_row(wrong_same_case_source, case)
