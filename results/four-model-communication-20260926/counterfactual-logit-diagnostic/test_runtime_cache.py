from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch


torch.set_num_threads(1)
MODULE = Path(__file__).with_name("runtime_cache.py")
SPEC = importlib.util.spec_from_file_location("diagnostic_runtime_cache", MODULE)
assert SPEC and SPEC.loader
runtime_cache = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime_cache)
HASH = "a" * 64


def content_metadata(
    variant="original", domain="mapped", case_id="case-1", geometry=HASH
):
    model = (
        runtime_cache.SOURCE_IDENTITY
        if domain == "source"
        else runtime_cache.TARGET_IDENTITY
    )
    derivation = {"method": runtime_cache.CONTENT_DERIVATION_METHODS[domain]}
    if domain == "source":
        derivation.update(prefix_ids_sha256=HASH, model_artifacts_sha256=HASH)
    else:
        derivation.update(
            source_file_sha256=HASH,
            source_content_sha256=HASH,
            checkpoint_sha256=HASH,
        )
    return {
        "case_id": case_id,
        "variant": variant,
        "domain": domain,
        "model_identity": model,
        "geometry_sha256": geometry,
        "derivation": derivation,
    }


def cache_provenance(kind="mapped", variant="original"):
    derivation = {"method": runtime_cache.CACHE_DERIVATION_METHODS[kind]}
    if kind == "split_native":
        derivation["model_artifacts_sha256"] = HASH
    elif kind in {"mapped", "source_zero"}:
        derivation.update(
            source_file_sha256=HASH,
            source_content_sha256=HASH,
            checkpoint_sha256=HASH,
            content_sha256=HASH,
        )
    else:
        derivation["parent_content_sha256"] = HASH
    return {
        "case_id": "case-1",
        "variant": variant,
        "kind": kind,
        "target_identity": runtime_cache.TARGET_IDENTITY,
        "geometry_sha256": HASH,
        "prefix_ids_sha256": HASH,
        "derivation": derivation,
    }


def test_tensor_digest_shape_dtype_values_and_nonfinite():
    tensor = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    assert runtime_cache.tensor_digest(tensor) == runtime_cache.tensor_digest(
        tensor.clone()
    )
    changed = tensor.clone()
    changed[0, 0, 0] = 99
    assert runtime_cache.tensor_digest(tensor) != runtime_cache.tensor_digest(changed)
    assert runtime_cache.tensor_digest(tensor) != runtime_cache.tensor_digest(
        tensor.to(torch.float16)
    )
    broken = tensor.clone()
    broken[0, 0, 0] = float("nan")
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="nonfinite"):
        runtime_cache.tensor_digest(broken)


def test_budget_checks_fail_from_shape_before_allocation():
    predicted = runtime_cache.predict_nbytes([2, 3, 4], torch.float32)
    assert predicted == 96
    assert runtime_cache.check_resident_budget(40, 50, limit=100) == 90
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="before allocation"):
        runtime_cache.check_spool_budget(predicted, limit=95)
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="positive integer"):
        runtime_cache.predict_nbytes([2, 0, 4], torch.float32)


def test_content_save_load_mmap_and_record_verification(tmp_path):
    tensor = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    path = tmp_path / "content.pt"
    record = runtime_cache.save_content(path, tensor, content_metadata())
    loaded = runtime_cache.load_content(path, record)
    assert torch.equal(loaded, tensor)
    assert record["content_sha256"] == runtime_cache.tensor_digest(tensor)
    assert json.loads((tmp_path / "content.pt.json").read_text()) == record
    assert record["committed_bytes"] == (
        record["serialized_bytes"] + (tmp_path / "content.pt.json").stat().st_size
    )
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="already exists"):
        runtime_cache.save_content(path, tensor, content_metadata())
    tampered = dict(record)
    tampered["content_sha256"] = "0" * 64
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="tensor hash"):
        runtime_cache.load_content(path, tampered)
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="float32"):
        runtime_cache.save_content(
            tmp_path / "bad.pt", tensor.half(), content_metadata()
        )


def test_content_committed_bytes_accumulate_case_scope_and_fail_closed(tmp_path):
    tensor = torch.ones(2, 3, 4, dtype=torch.float32)
    first = runtime_cache.save_content(
        tmp_path / "first.pt", tensor, content_metadata()
    )
    second = runtime_cache.save_content(
        tmp_path / "second.pt",
        tensor,
        content_metadata(variant="counterfactual"),
        committed_bytes=first["committed_bytes"],
    )
    own_second = second["serialized_bytes"] + (
        tmp_path / "second.pt.json"
    ).stat().st_size
    assert second["committed_bytes"] == first["committed_bytes"] + own_second
    refused = tmp_path / "refused.pt"
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="before allocation"):
        runtime_cache.save_content(
            refused,
            tensor,
            content_metadata(),
            committed_bytes=second["committed_bytes"],
            spool_limit=second["committed_bytes"] + tensor.numel() * 4,
        )
    assert not refused.exists() and not (tmp_path / "refused.pt.json").exists()


def test_content_publish_fsyncs_tensor_sidecar_and_directory(tmp_path, monkeypatch):
    calls = []
    original_fsync = runtime_cache.os.fsync

    def observed(descriptor):
        calls.append(descriptor)
        return original_fsync(descriptor)

    monkeypatch.setattr(runtime_cache.os, "fsync", observed)
    runtime_cache.save_content(
        tmp_path / "durable.pt",
        torch.ones(2, 3, 4, dtype=torch.float32),
        content_metadata(),
    )
    # Tensor data, tensor directory entry, sidecar data, sidecar directory entry.
    assert len(calls) >= 4
    assert not list(tmp_path.glob("*.tmp"))


def test_zero_content_records_exact_fp32_intervention():
    tensor = torch.randn(2, 3, 4, dtype=torch.float32)
    zero, evidence = runtime_cache.zero_content(tensor)
    assert torch.count_nonzero(zero).item() == 0
    assert evidence == {
        "applied": True,
        "accumulation_dtype": "float32",
        "post_zero_frobenius_norm": 0.0,
        "frobenius_norm": 0.0,
        "max_abs": 0.0,
        "nonzero_count": 0,
    }
    assert torch.count_nonzero(tensor).item() > 0


def test_layer_streamed_norm_block_matches_scorer_contract(tmp_path):
    a = torch.tensor(
        [[[1.0, 0.0], [0.0, 0.0]], [[0.0, 2.0], [0.0, 0.0]]],
        dtype=torch.float32,
    )
    b = torch.tensor(
        [[[0.0, 1.0], [0.0, 0.0]], [[0.0, 1.0], [0.0, 0.0]]],
        dtype=torch.float32,
    )
    a_path, b_path = tmp_path / "a.pt", tmp_path / "b.pt"
    runtime_cache.save_content(a_path, a, content_metadata())
    runtime_cache.save_content(
        b_path, b, content_metadata(variant="counterfactual")
    )
    block = runtime_cache.norm_block(
        a_path,
        b_path,
        "mapped",
        _test_layer_count_override=2,
        _test_width_override=2,
    )
    assert block["model"] == runtime_cache.TARGET_IDENTITY
    assert block["layer_count"] == 2
    assert block["accumulation_dtype"] == "float32"
    assert [layer["layer"] for layer in block["ordered_layers"]] == [0, 1]
    expected_diff = float(torch.linalg.vector_norm(a - b).item())
    assert block["aggregate"]["diff_norm"] == pytest.approx(expected_diff)
    assert block["aggregate"]["a_norm"] == pytest.approx(
        float(torch.linalg.vector_norm(a).item())
    )
    assert block["aggregate"]["b_norm"] == pytest.approx(
        float(torch.linalg.vector_norm(b).item())
    )
    assert block["provenance"]["case_id"] == "case-1"
    assert block["provenance"]["inputs"]["original"]["content_sha256"]


def cache_pairs(layers: int = 2, tokens: int = 3):
    return [
        (
            torch.full((1, 2, tokens, 4), float(index), dtype=torch.float16),
            torch.full((1, 2, tokens, 4), float(index + 1), dtype=torch.float16),
        )
        for index in range(layers)
    ]


def test_cache_artifact_clones_are_isolated_and_prefix_survives_append():
    source = cache_pairs()
    artifact = runtime_cache.CacheArtifact.from_pairs(
        source, provenance=cache_provenance(), artifact_id="artifact-test"
    )
    descriptor = artifact.descriptor
    assert descriptor["prefix_length"] == 3
    assert descriptor["layer_count"] == 2
    assert descriptor["provenance"] == cache_provenance()
    assert artifact.provenance == cache_provenance()
    assert artifact.row_descriptor == {
        "artifact_id": descriptor["artifact_id"],
        "artifact_sha256": descriptor["artifact_sha256"],
        "prefix_sha256": descriptor["prefix_sha256"],
    }
    first_id, first = artifact.new_cache()
    second_id, second = artifact.new_cache()
    assert first_id != second_id
    assert first.layers[0].keys.data_ptr() != second.layers[0].keys.data_ptr()
    source[0][0].fill_(99)
    artifact.verify_instance_prefix(second)
    first.layers[0].keys[0, 0, 0, 0] = 77
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="prefix differs"):
        artifact.verify_instance_prefix(first)
    artifact.verify_instance_prefix(second)
    before = artifact.cache_snapshot(second)
    for layer_index in range(2):
        second.update(
            torch.zeros((1, 2, 1, 4), dtype=torch.float16),
            torch.zeros((1, 2, 1, 4), dtype=torch.float16),
            layer_index,
        )
    assert second.get_seq_length() == 4
    artifact.verify_instance_prefix(second)
    evidence = artifact.evidence(second, before)
    assert evidence["prefix_sha256_before"] == evidence["prefix_sha256_after"]
    assert evidence["sequence_length_before"] == 3
    assert evidence["sequence_length_after"] == 4
    third_id, third = artifact.new_cache()
    assert third_id not in {first_id, second_id}
    artifact.verify_instance_prefix(third)


def test_cache_prefix_hash_ignores_equivalent_singleton_strides_after_append():
    pairs = [
        (
            torch.arange(12, dtype=torch.float16).reshape(1, 1, 3, 4),
            torch.arange(12, dtype=torch.float16).reshape(1, 1, 3, 4) + 1,
        )
    ]
    artifact = runtime_cache.CacheArtifact.from_pairs(
        pairs, provenance=cache_provenance()
    )
    _, cache = artifact.new_cache()
    before_keys = cache.layers[0].keys.clone()
    cache.update(
        torch.zeros((1, 1, 1, 4), dtype=torch.float16),
        torch.zeros((1, 1, 1, 4), dtype=torch.float16),
        0,
    )
    assert torch.equal(cache.layers[0].keys[..., :3, :], before_keys)
    artifact.verify_instance_prefix(cache)


def test_cache_artifact_rejects_dtype_geometry_and_budget_before_clone():
    pairs = cache_pairs()
    pairs[0] = (pairs[0][0].float(), pairs[0][1])
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="float16"):
        runtime_cache.CacheArtifact.from_pairs(pairs, provenance=cache_provenance())
    pairs = cache_pairs()
    pairs[1] = (
        torch.zeros(1, 2, 2, 4, dtype=torch.float16),
        torch.zeros(1, 2, 2, 4, dtype=torch.float16),
    )
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="prefix token length"):
        runtime_cache.CacheArtifact.from_pairs(pairs, provenance=cache_provenance())
    pairs = cache_pairs()
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="before allocation"):
        runtime_cache.CacheArtifact.from_pairs(
            pairs, provenance=cache_provenance(), resident_limit=1
        )


def test_norm_rejects_production_wrong_width_domain_and_case_swap(tmp_path):
    tensor = torch.ones(2, 2, 3, dtype=torch.float32)
    original = tmp_path / "original.pt"
    counterfactual = tmp_path / "counterfactual.pt"
    runtime_cache.save_content(original, tensor, content_metadata())
    runtime_cache.save_content(
        counterfactual, tensor, content_metadata(variant="counterfactual")
    )
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="width 6144"):
        runtime_cache.norm_block(
            original,
            counterfactual,
            "mapped",
            _test_layer_count_override=2,
        )
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="domain/model"):
        runtime_cache.norm_block(
            original,
            counterfactual,
            "zero",
            _test_layer_count_override=2,
            _test_width_override=3,
        )
    swapped = tmp_path / "swapped.pt"
    runtime_cache.save_content(
        swapped,
        tensor,
        content_metadata(variant="counterfactual", case_id="case-2"),
    )
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="different cases"):
        runtime_cache.norm_block(
            original,
            swapped,
            "mapped",
            _test_layer_count_override=2,
            _test_width_override=3,
        )


def test_cache_provenance_is_required_validated_and_changes_artifact_hash():
    pairs = cache_pairs()
    with pytest.raises(TypeError):
        runtime_cache.CacheArtifact.from_pairs(pairs)
    first = runtime_cache.CacheArtifact.from_pairs(
        pairs, provenance=cache_provenance(), artifact_id="same-id"
    )
    changed = cache_provenance(variant="counterfactual")
    second = runtime_cache.CacheArtifact.from_pairs(
        pairs, provenance=changed, artifact_id="same-id"
    )
    assert first.descriptor["artifact_sha256"] != second.descriptor["artifact_sha256"]
    broken = cache_provenance()
    broken["kind"] = "native"
    with pytest.raises(runtime_cache.RuntimeEvidenceError, match="kind"):
        runtime_cache.CacheArtifact.from_pairs(pairs, provenance=broken)


@pytest.mark.parametrize(
    "kind", ["split_native", "mapped", "source_zero", "zero_target"]
)
def test_all_declared_cache_derivations_are_accepted(kind):
    artifact = runtime_cache.CacheArtifact.from_pairs(
        cache_pairs(), provenance=cache_provenance(kind)
    )
    assert artifact.provenance["kind"] == kind
    assert (
        artifact.provenance["derivation"]["method"]
        == runtime_cache.CACHE_DERIVATION_METHODS[kind]
    )
