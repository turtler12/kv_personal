from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


api = load("new_routing_capture", HERE / "routing_capture.py")
old = load("routing_bound_capture_helpers", HERE.parent / "paired-source-coverage-v1/pair_capture.py")
fixture = load("routing_bound_capture_fixtures", HERE.parent / "paired-source-coverage-v1/test_pair_capture.py")


def prepared():
    pairs = []
    for index in range(64):
        case = {"id": f"case-{index:02d}", "question": "same question"}
        variants = {}
        for variant in api.VARIANTS:
            flag = variant == "counterfactual"
            source_prefix = [30 + index, 20] if flag else [10 + index, 20]
            variants[variant] = {
                "counterfactual": flag, "answer": "azure" if flag else "amber",
                "answer_boundary": {"count": 1, "sha256": "a" * 64},
                "source_geometry": fixture._geometry(source_prefix, [7], [8], 36, 2048, counterfactual=flag),
                "target_geometry": fixture._geometry([v+100 for v in source_prefix], [9], [6], 32, 6144, counterfactual=flag),
            }
        pairs.append({"case": case, "case_id": case["id"], "question": case["question"],
                      "case_sha256": api.canonical_sha256(case),
                      "category": api.CATEGORIES[(index % 32) // 8],
                      "split": api.SPLITS[index // 32], "variants": variants})
    result = {"schema": api.PREPARED_SCHEMA, "pairs": pairs,
              "selection": {"all_case_ids": [p["case_id"] for p in pairs],
                            "optimization_case_ids": [p["case_id"] for p in pairs[:32]],
                            "internal_validation_case_ids": [p["case_id"] for p in pairs[32:]]}}
    return rehash(result)


def rehash(value):
    value["prepared_sha256"] = api.canonical_sha256({k:v for k,v in value.items() if k != "prepared_sha256"})
    return value


def capture(tmp_path, data=None, corrupt=False):
    calls = []

    def one(runtime, rendered, expected, destination, metadata, campaign, *, committed_bytes):
        destination.write_bytes(b"fixture")
        calls.append(committed_bytes)
        raw = 36 * len(rendered["prefix_ids"]) * 2048 * 4
        return {"schema": old.ARTIFACT_SCHEMA, "path": str(destination.resolve()),
                "file_sha256": ("0" * 64 if corrupt else old.file_sha256(destination)),
                "content_sha256": "4" * 64, "shape": expected["content_shape"],
                "dtype": "torch.float32", "bytes": raw, "serialized_bytes": 7,
                "committed_bytes": committed_bytes + 7,
                "metadata": {**metadata, "source_forward_trace": [{"model_id": "qwen3"}]}}

    runtime = SimpleNamespace(identity=old.SOURCE_IDENTITY, device="cuda:0",
                              tokenizer="source", model_artifacts_sha256="3" * 64)
    result = api.capture_pairs(prepared=data or prepared(), output=tmp_path / "capture",
        runtime=runtime, target_tokenizer="target", campaign=None, renderer=fixture.Renderer,
        capture_one=one, execution=fixture._execution(), coverage_capture=old)
    return result, calls


def test_capture_both_splits_exactly_and_reject_existing_output(tmp_path):
    manifest, calls = capture(tmp_path)
    assert len(calls) == 128 and calls == [0, 7] * 64
    assert manifest["raw_content_bytes"] == api.raw_content_bytes(prepared())
    assert manifest["serialized_tensor_bytes"] == 128 * 7
    assert api.validate_capture_manifest(tmp_path / "capture/capture-manifest.json", prepared=prepared()) == manifest
    with pytest.raises(api.CaptureError, match="already exists"):
        capture(tmp_path)


@pytest.mark.parametrize("kind", ("duplicate", "split", "question", "geometry", "order"))
def test_rehashed_inventory_drift_rejected_before_capture(tmp_path, kind):
    value = deepcopy(prepared())
    if kind == "duplicate":
        value["pairs"][1]["case_id"] = value["pairs"][0]["case_id"]
    if kind == "split":
        value["pairs"][0]["split"] = api.SPLITS[1]
    if kind == "question":
        value["pairs"][0]["case"]["question"] = "changed"
    if kind == "geometry":
        value["pairs"][0]["variants"]["original"]["source_geometry"]["content_shape"][0] = 32
    if kind == "order":
        value["selection"]["all_case_ids"].reverse()
    with pytest.raises(api.CaptureError):
        capture(tmp_path, rehash(value))
    assert not (tmp_path / "capture").exists()


def test_actual_serialized_hash_checked(tmp_path):
    with pytest.raises(api.CaptureError, match="artifact bytes, path or hash"):
        capture(tmp_path, corrupt=True)
    assert not (tmp_path / "capture/capture-manifest.json").exists()


def test_rehashed_manifest_split_drift_rejected(tmp_path):
    value, _ = capture(tmp_path)
    value["captures"][0]["split"] = api.SPLITS[1]
    value["manifest_sha256"] = api.canonical_sha256({k:v for k,v in value.items() if k != "manifest_sha256"})
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(value))
    with pytest.raises(api.CaptureError, match="split/category"):
        api.validate_capture_manifest(path, prepared=prepared())


def test_actual_frozen_prepared_inventory():
    path = HERE / "prepared-v4.json"
    if not path.exists():
        pytest.skip("new cohort being frozen by independent author")
    value = json.loads(path.read_text())
    assert len(api.validate_inventory(value)) == 64
    assert api.raw_content_bytes(value) == value["source_capture_contract"]["raw_source_capture_bytes"]
