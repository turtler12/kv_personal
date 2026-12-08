import pytest
import torch
from test_vllm_map import arguments, worker
from test_vllm_map import trained as trained

from kvt_vllm import inkling_compact_bulk as bulk
from kvt_vllm import inkling_compact_fast_timing as fast
from kvt_vllm.inkling_compact_memory import pool
from kvt_vllm.inkling_compact_shared import PooledArena, pool_native_cache
from kvt_vllm.inkling_compact_target import TargetArena, restore_packed
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest


@pytest.mark.parametrize("head", [0, 2])
def test_bulk_projection_and_target_only_storage_are_bitwise_equal_all_states_ranks(trained, tmp_path, head):
    directory, sources, kwargs = arguments(trained, head=head)
    mini = dict(identity=sources[0]["identity"], signature=sources[0]["snapshot"]["signature"])
    small = dict(identity=kwargs["target_identity"], signature=kwargs["target_signature"])
    original = list(range(9))
    bins = [[head, 4], [4, 8]]
    ids = original[:head] + [3, 7, 8]
    job = dict(
        boundary=dict(input_ids=ids, native_head_tokens=head),
        prefix_length=head + 2,
        replay=dict(original_boundary=dict(input_ids=original)),
        memory=dict(bins=bins),
    )
    source = PooledArena.create(tmp_path / "source", mini["identity"], mini["signature"], original, bins)
    for rank in range(mini["identity"]["world"]):
        bridge, tables = worker(rank, mini["identity"]["world"], mini=True)
        pool_native_cache(bridge, tables, source, "actual")
    source.claim("embeddings")
    source.tensor("embeddings").copy_(pool(kwargs["embedding_bundle"]["embeddings"].flatten(1), bins))
    source.publish("embeddings", 0, "embed")
    if head:
        kwargs["heads"][0]["snapshot"]["states"][1]["groups"]["cached_k"][0, 0, 0] = -0.0
    baseline = fast.ResidentPooled(directory, mini, small, "cpu")
    optimized = bulk.ResidentBulk(directory, mini, small, "cpu")
    reference, _ = baseline.translate_pooled(job, source, kwargs.get("heads"), tmp_path / "reference")
    actual, receipt = optimized.translate_pooled(job, source, kwargs.get("heads"), tmp_path / "actual")
    assert actual.config["bytes"] < reference.config["bytes"]
    assert all(k.startswith("target/") for k in actual.slots)
    comparisons = 0
    for rank in range(small["identity"]["world"]):
        for visit in range(len(small["signature"])):
            for state in STATES:
                left, right = (
                    reference.tensor(f"target/{rank}/{visit}/{state}"),
                    actual.tensor(f"target/{rank}/{visit}/{state}"),
                )
                assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
                comparisons += 1
    assert comparisons == len(small["signature"]) * 6 * small["identity"]["world"]
    assert receipt["cold_bulk"]["gemm_unchanged"]
    with pytest.raises(FileExistsError):
        TargetArena.create(
            tmp_path / "actual", small["identity"], small["signature"], head + 2, digest(ids[: head + 2])
        )
    del left, right
    actual.close()
    reference.close()
    source.close()


@pytest.mark.parametrize("fault", [None, "nan", "null-block", "short-table"])
def test_packed_restore_matches_existing_native_restore_and_validates_before_write(trained, tmp_path, fault):
    _, _, kwargs = arguments(trained, head=2)
    small = dict(identity=kwargs["target_identity"], signature=kwargs["target_signature"])
    ids = [0, 1, 3, 7]
    arena = TargetArena.create(tmp_path / "target", small["identity"], small["signature"], len(ids), digest(ids))
    generator = torch.Generator().manual_seed(19)
    for key in arena.slots:
        value = arena.tensor(key)
        value.copy_(torch.randn(value.shape, generator=generator).bfloat16())
    del value
    for rank in range(small["identity"]["world"]):
        actual, tables = worker(rank, small["identity"]["world"], mini=False)
        reference, other_tables = worker(rank, small["identity"]["world"], mini=False)
        before = [(v.kv.clone(), v.conv.clone()) for v in actual.visits]
        if fault == "nan":
            arena.packed_rank(rank)[-1] = float("nan")
        elif fault in {"null-block", "short-table"}:
            last = actual.visits[-1]
            tables[last.convolution_name] = tables[last.convolution_name].clone()
            tables[last.convolution_name][0] = 0 if fault == "null-block" else 1
            if fault == "short-table":
                tables[last.convolution_name] = tables[last.convolution_name][:0]
        if fault:
            with pytest.raises((ValueError, IndexError)):
                restore_packed(actual, arena, tables, "mapped")
            assert all(
                torch.equal(v.kv, k) and torch.equal(v.conv, c) for v, (k, c) in zip(actual.visits, before, strict=True)
            )
        else:
            snapshot = arena.snapshot("target", rank, "mapped")
            reference.restore_request(snapshot, other_tables)
            receipt = restore_packed(actual, arena, tables, "mapped")
            assert receipt["all_owners_validated_before_write"]
            for a, b in zip(actual.visits, reference.visits, strict=True):
                assert torch.equal(a.kv.view(torch.uint8), b.kv.view(torch.uint8))
                assert torch.equal(a.conv.view(torch.uint8), b.conv.view(torch.uint8))
            del snapshot
    arena.close()


def test_selective_wrapper_audits_first_real_features_without_extra_model_request(trained, tmp_path):
    from test_selective_donor import Tokenizer

    from kvt_vllm.inkling_pilot import _job
    from kvt_vllm.inkling_selective_donor import selective_job

    directory, sources, kwargs = arguments(trained, head=2)
    mini = dict(identity=sources[0]["identity"], signature=sources[0]["snapshot"]["signature"])
    small = dict(identity=kwargs["target_identity"], signature=kwargs["target_signature"])
    ids = list(range(1030))
    boundary = dict(
        input_ids=ids,
        input_ids_sha256=digest(ids),
        native_head_tokens=2,
        mapped_context_tokens=1024,
        native_suffix_tokens=4,
        prompt_tokens=1030,
        prompt_sha256="original",
    )
    job = selective_job(_job("fixture", boundary, dict(max_tokens=1), item_id="fixture", messages=[]), Tokenizer())
    donor = job["selective"]["donor_input_ids"]
    source = PooledArena.create(tmp_path / "source", mini["identity"], mini["signature"], donor, job["memory"]["bins"])
    for key in source.slots:
        value = source.tensor(key)
        value.fill_(0.125)
    del value
    for rank in range(mini["identity"]["world"]):
        source.claim("source", rank)
        source.publish("source", rank, "real")
    source.claim("embeddings")
    source.publish("embeddings", 0, "real")
    mapper = bulk.ResidentSelectiveBulk(directory, mini, small, "cpu")
    actual, receipt = mapper.translate_pooled(job, source, kwargs["heads"], tmp_path / "target")
    audit = receipt["cold_bulk"]["first_actual_transfer_parity"]
    assert audit["all_states_all_ranks_bitwise_equal"] and audit["additional_model_requests"] == 0
    assert audit["checked_state_tensors"] == 6 * len(small["signature"]) * small["identity"]["world"]
    assert receipt["source_actual_input_ids_sha256"] == digest(donor)
    assert receipt["source_total_forward_tokens"] == len(donor) <= 2048
    actual.close()
    source.close()
