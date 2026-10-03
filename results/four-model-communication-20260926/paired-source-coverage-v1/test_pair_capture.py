from __future__ import annotations

import importlib
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("paired_pair_capture", HERE / "pair_capture.py")
assert SPEC is not None and SPEC.loader is not None
capture = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(capture)


def _geometry(
    prefix: list[int],
    suffix: list[int],
    empty: list[int],
    layers: int,
    width: int,
    *,
    counterfactual: bool,
) -> dict:
    value = {
        "attention_mask": {"count": len(prefix), "sha256": capture.canonical_sha256([1] * len(prefix))},
        "content_dtype": "float32",
        "content_shape": [layers, len(prefix), width],
        "empty_ids": {"count": len(empty), "sha256": capture.canonical_sha256(empty)},
        "native_execution_dtype": "float16" if layers == 36 else "float32",
        "prefix_ids": {"count": len(prefix), "sha256": capture.canonical_sha256(prefix)},
        "semantic_coordinates_sha256": capture.canonical_sha256(
            {"token_count": len(prefix), "counterfactual": counterfactual}
        ),
        "suffix_ids": {"count": len(suffix), "sha256": capture.canonical_sha256(suffix)},
        "token_positions": {"count": len(prefix), "sha256": capture.canonical_sha256(list(range(len(prefix))))},
    }
    value["geometry_sha256"] = capture.canonical_sha256(value)
    return value


def _prepared() -> dict:
    pairs = []
    category_counts = (7, 4, 7, 11)
    categories = [
        category
        for category, count in zip(("comparison", "lookup", "prose", "relation"), category_counts, strict=True)
        for _ in range(count)
    ]
    for index in range(29):
        original = [10 + index, 20]
        counter = [30 + index, 20]
        variants = {}
        for name, prefix in (("original", original), ("counterfactual", counter)):
            variants[name] = {
                "counterfactual": name == "counterfactual",
                "answer": f"answer-{name}-{index}",
                "answer_boundary": {"count": 1, "sha256": "a" * 64},
                "source_geometry": _geometry(
                    prefix, [7], [8], 36, 2048, counterfactual=name == "counterfactual"
                ),
                "target_geometry": _geometry(
                    [value + 100 for value in prefix],
                    [9],
                    [6],
                    32,
                    6144,
                    counterfactual=name == "counterfactual",
                ),
            }
        pairs.append(
            {
                "case_id": f"case-{index:02d}",
                "category": categories[index],
                "question": "same question",
                "case_sha256": f"{index:064x}",
                "case": {"id": f"case-{index:02d}", "question": "same question"},
                "variants": variants,
            }
        )
    body = {
        "schema": capture.PREPARED_SCHEMA,
        "selection": {
            "broad_case_ids": [row["case_id"] for row in pairs],
            "broad_case_ids_sha256": capture.canonical_sha256([row["case_id"] for row in pairs]),
        },
        "pairs": pairs,
    }
    return {**body, "prepared_sha256": capture.canonical_sha256(body)}


class Renderer:
    @staticmethod
    def render_case(tokenizer, case, *, counterfactual=False):
        index = int(case["id"].split("-")[-1])
        if tokenizer == "source":
            prefix = [30 + index, 20] if counterfactual else [10 + index, 20]
            suffix, empty = [7], [8]
        else:
            base = [30 + index, 20] if counterfactual else [10 + index, 20]
            prefix, suffix, empty = [value + 100 for value in base], [9], [6]
        return {
            "prefix_ids": prefix,
            "suffix_ids": suffix,
            "empty_ids": empty,
            "geometry": {"token_count": len(prefix), "counterfactual": counterfactual},
        }


def _execution() -> dict:
    return {
        "plan_sha256": "1" * 64,
        "base_plan_sha256": "2" * 64,
        "device": "cuda:0",
        "source_dtype": "float16",
        "attention": "eager",
        "source_process_id": 1234,
        "source_identity": capture.SOURCE_IDENTITY,
        "model_artifacts_sha256": "3" * 64,
    }


def test_capture_inventory_metadata_and_exclusive_publication(tmp_path: Path, monkeypatch) -> None:
    calls = []

    def capture_one(runtime, rendered, expected, destination, metadata, campaign, *, committed_bytes=0):
        destination.write_bytes(b"tensor")
        calls.append((id(runtime), metadata["case_id"], metadata["variant"], expected, committed_bytes))
        return {
            "schema": capture.ARTIFACT_SCHEMA,
            "path": str(destination.resolve()),
            "file_sha256": capture.file_sha256(destination),
            "content_sha256": "4" * 64,
            "shape": expected["content_shape"],
            "dtype": "torch.float32",
            "bytes": 1,
            "serialized_bytes": destination.stat().st_size,
            "committed_bytes": committed_bytes + destination.stat().st_size,
            "metadata": {
                **metadata,
                "source_forward_trace": [{"model_id": "qwen3"}],
            },
        }

    runtime = SimpleNamespace(
        identity=capture.SOURCE_IDENTITY,
        device="cuda:0",
        model_artifacts_sha256="3" * 64,
        tokenizer="source",
    )
    prepared = _prepared()
    monkeypatch.setattr(capture, "RAW_CONTENT_BYTES", 58)
    monkeypatch.setattr(capture, "LARGEST_SOURCE_TENSOR_BYTES", 1)
    output = tmp_path / "capture"
    manifest = capture.capture_pairs(
        prepared=prepared,
        output=output,
        runtime=runtime,
        target_tokenizer="target",
        campaign=object(),
        renderer=Renderer,
        capture_one=capture_one,
        execution=_execution(),
    )

    assert manifest["capture_count"] == 58
    assert len(calls) == 58 and len({row[0] for row in calls}) == 1
    assert [row[4] for row in calls[:4]] == [0, 6, 0, 6]
    assert [row["variant"] for row in manifest["captures"][:2]] == ["original", "counterfactual"]
    assert manifest["captures"][0]["artifact"]["metadata"]["execution"]["source_dtype"] == "float16"
    assert capture.validate_capture_manifest(
        output / "capture-manifest.json", prepared=prepared
    ) == manifest
    with pytest.raises(capture.CaptureError, match="refusing to reuse"):
        capture.capture_pairs(
            prepared=prepared,
            output=output,
            runtime=runtime,
            target_tokenizer="target",
            campaign=object(),
            renderer=Renderer,
            capture_one=capture_one,
            execution=_execution(),
        )


def test_capture_rejects_rendering_drift_before_artifact(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(capture, "RAW_CONTENT_BYTES", 58)
    monkeypatch.setattr(capture, "LARGEST_SOURCE_TENSOR_BYTES", 1)
    prepared = _prepared()
    prepared["pairs"][0]["variants"]["original"]["source_geometry"]["prefix_ids"]["sha256"] = "f" * 64
    body = {key: value for key, value in prepared.items() if key != "prepared_sha256"}
    prepared["prepared_sha256"] = capture.canonical_sha256(body)
    runtime = SimpleNamespace(
        identity=capture.SOURCE_IDENTITY,
        device="cuda:0",
        model_artifacts_sha256="3" * 64,
        tokenizer="source",
    )
    with pytest.raises(capture.CaptureError, match="prefix_ids"):
        capture.capture_pairs(
            prepared=prepared,
            output=tmp_path / "capture",
            runtime=runtime,
            target_tokenizer="target",
            campaign=object(),
            renderer=Renderer,
            capture_one=lambda *args, **kwargs: pytest.fail("capture must not run"),
            execution=_execution(),
        )


def test_capture_rejects_semantic_geometry_drift_with_same_ids(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(capture, "RAW_CONTENT_BYTES", 58)
    monkeypatch.setattr(capture, "LARGEST_SOURCE_TENSOR_BYTES", 1)
    class DriftRenderer(Renderer):
        @staticmethod
        def render_case(tokenizer, case, *, counterfactual=False):
            rendered = Renderer.render_case(
                tokenizer, case, counterfactual=counterfactual
            )
            if tokenizer == "source" and case["id"] == "case-00" and not counterfactual:
                rendered["geometry"] = {
                    "token_count": len(rendered["prefix_ids"]),
                    "counterfactual": False,
                    "drift": True,
                }
            return rendered

    runtime = SimpleNamespace(
        identity=capture.SOURCE_IDENTITY,
        device="cuda:0",
        model_artifacts_sha256="3" * 64,
        tokenizer="source",
    )
    with pytest.raises(capture.CaptureError, match="semantic geometry drift"):
        capture.capture_pairs(
            prepared=_prepared(),
            output=tmp_path / "capture-semantic-drift",
            runtime=runtime,
            target_tokenizer="target",
            campaign=object(),
            renderer=DriftRenderer,
            capture_one=lambda *args, **kwargs: pytest.fail("capture must not run"),
            execution=_execution(),
        )


def test_real_frozen_capture_helper_accepts_augmented_trace(tmp_path: Path) -> None:
    import torch

    diagnostic = HERE.parent / "counterfactual-logit-diagnostic"
    sys.path.insert(0, str(diagnostic))
    try:
        runtime_stages = importlib.import_module("runtime_stages")
    finally:
        sys.path.pop(0)

    class Campaign:
        @staticmethod
        def digest(value):
            return hashlib.sha256(
                json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()

    class Runtime:
        identity = capture.SOURCE_IDENTITY
        device = torch.device("cpu")
        model_artifacts_sha256 = "3" * 64

        def __init__(self):
            self.trace = []
            self._forward_purpose = None
            self.cleaned = 0

        def capture(self, rendered):
            prefix = rendered["prefix_ids"]
            self.trace.append(
                {
                    "model_id": "qwen3",
                    "cache_present": False,
                    "prefix_tokens_forwarded": len(prefix),
                    "input_tokens": len(prefix),
                    "input_ids_sha256": Campaign.digest([prefix]),
                }
            )
            return torch.zeros((1, len(prefix), 2), dtype=torch.float32)

        def cleanup_callback(self):
            self.cleaned += 1

    runtime = Runtime()
    metadata = {
        "case_id": "case-real-helper",
        "variant": "original",
        "domain": "source",
        "model_identity": capture.SOURCE_IDENTITY,
        "geometry_sha256": "5" * 64,
        "derivation": {
            "kind": "source_prefill",
            "method": "source-prefill-content",
            "prefix_ids_sha256": "6" * 64,
            "model_artifacts_sha256": "3" * 64,
        },
    }
    record = runtime_stages._capture_source(
        runtime,
        {"prefix_ids": [1, 2]},
        {"content_shape": [1, 2, 2], "prefix_token_count": 2},
        tmp_path / "real.pt",
        metadata,
        Campaign,
    )
    checked = capture._artifact_record(
        record,
        {"content_shape": [1, 2, 2]},
        metadata,
    )
    assert checked["metadata"]["source_forward_trace"][0]["model_id"] == "qwen3"
    assert runtime.cleaned == 1
