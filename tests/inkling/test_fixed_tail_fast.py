"""Prove staged inputs and native opening survive the fast full-state mapping."""

import pytest
import torch
from test_vllm_live import prepared
from test_vllm_map import arguments
from test_vllm_map import trained as trained

from kvt_vllm import inkling_map as mapping
from kvt_vllm.inkling_fixed_tail_fast import FastMapper
from kvt_vllm.inkling_training import STATES
from scripts.inkling_ridge_apply import ResidentRidge


@pytest.mark.parametrize("head", [0, 2, 8])
@pytest.mark.parametrize("batch_rows", [2, 32])
def test_fast_mapping_preserves_native_head_and_all_six_states(trained, tmp_path, head, batch_rows):
    directory, sources, kwargs, arena = prepared(tmp_path, trained, length=9)
    _, _, kwargs = arguments(trained, length=9, head=head)
    expected, _ = mapping.translate(directory, sources, **kwargs)
    with ResidentRidge(directory, kwargs["provenance"]) as resident:
        mapper = FastMapper(resident, arena, provenance=kwargs["provenance"], batch_rows=batch_rows)
        mapper.run_head("mapped", kwargs["heads"], head)
    for left, right in zip(expected, arena.envelopes("target"), strict=True):
        for a, b in zip(left["snapshot"]["states"], right["snapshot"]["states"], strict=True):
            assert a["kv_start"] == b["kv_start"]
            assert a["conv_start"] == b["conv_start"]
            for name in STATES:
                torch.testing.assert_close(a["groups"][name], b["groups"][name], rtol=0, atol=0)


def test_fast_embedding_preserves_previous_token_at_chunk_boundary(trained, tmp_path, monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    from kvt_vllm.inkling_fixed_tail_fast_rpc import FastEmbeddingWorker
    from kvt_vllm.inkling_live import Arena
    from kvt_vllm.inkling_transfer import digest

    _, sources, kwargs = arguments(trained)
    ids = list(range(8195))
    arena = Arena.create(
        tmp_path / "embedding-test",
        source_identity=sources[0]["identity"],
        source_signature=sources[0]["snapshot"]["signature"],
        target_identity=kwargs["target_identity"],
        target_signature=kwargs["target_signature"],
        length=len(ids),
        prefix_sha256=digest(ids),
    )
    calls = []

    def embeddings(tokens):
        calls.append(len(tokens))
        return tokens[:, None].expand(-1, 8).to(torch.bfloat16)

    model = SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.empty(1)), embed_input_ids=embeddings)
    worker = FastEmbeddingWorker()
    worker.model_runner = SimpleNamespace(get_model=lambda: SimpleNamespace(model=model))
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(get_tensor_model_parallel_rank=lambda: 0))
    monkeypatch.setitem(sys.modules, "vllm.utils.gpu_sync_debug", SimpleNamespace(gpu_sync_allowed=nullcontext))
    reply = worker.inkling_live_embeddings(ids, str(tmp_path), "embedding-test")
    actual = arena.tensor("embeddings").clone()
    expected = torch.tensor(ids).to(torch.bfloat16)[:, None].expand(-1, 8)
    torch.testing.assert_close(actual[:, 0], expected, rtol=0, atol=0)
    torch.testing.assert_close(actual[1:, 1], expected[:-1], rtol=0, atol=0)
    assert not actual[0, 1].any()
    assert calls == [8192, 3]
    assert reply["generation"] == arena.config["generation"]
    assert arena.ready("embeddings")["prefix_length"] == len(ids)
    arena.close()


def test_reference_audit_accepts_json_normalized_arena_signature(trained, tmp_path):
    from kvt_vllm.inkling_fixed_tail_fast import reference_check

    directory, _, kwargs, arena = prepared(tmp_path, trained, length=9)
    _, _, kwargs = arguments(trained, length=9, head=2)
    with ResidentRidge(directory, kwargs["provenance"]) as resident:
        FastMapper(resident, arena, provenance=kwargs["provenance"], batch_rows=2).run_head("mapped", kwargs["heads"], 2)
        receipt = reference_check(resident, arena, kwargs["heads"], list(range(9)), 2)
    assert receipt["relative_rmse"] == 0
    assert receipt["differing_elements"] == 0


def test_native_mini_control_uses_original_prompt_without_capture(monkeypatch):
    from types import SimpleNamespace

    from kvt_vllm.inkling_fixed_tail_fast import Service, pilot
    from kvt_vllm.inkling_transfer import digest

    service = Service.__new__(Service)
    service.role = "mini"
    service.maximum = 32769
    service.metadata = {"deployment_sha256": "deployment"}
    service.llm = object()
    ids = [2, 3, 7]

    def generate(llm, original_ids, generation, **kwargs):
        assert llm is service.llm
        assert original_ids == ids
        assert generation == dict(temperature=0, seed=42, max_tokens=1)
        assert not kwargs
        return SimpleNamespace(outputs=[SimpleNamespace(token_ids=[42])])

    monkeypatch.setattr(pilot, "native_generate", generate)
    result = service.request("/native-mini", dict(deployment_sha256="deployment", input_ids=ids), None)
    assert result["original_input_ids_sha256"] == digest(ids)
    assert result["token_ids"] == [42]
    assert result["capture_performed"] is False
    service.role = "small"
    with pytest.raises(ValueError, match="deployment"):
        service.request("/native-mini", dict(deployment_sha256="deployment", input_ids=ids), None)


def test_bfloat16_weight_variant_retains_geometry_and_records_precision(trained, tmp_path):
    directory, sources, kwargs, arena = prepared(tmp_path, trained, length=9)
    expected, _ = mapping.translate(directory, sources, **kwargs)
    with ResidentRidge(directory, kwargs["provenance"], dtype=torch.bfloat16) as resident:
        receipt = FastMapper(resident, arena, provenance=kwargs["provenance"], batch_rows=2).run_head("mapped", None, 0)
    assert receipt["weight_dtypes"] == ["torch.bfloat16"]
    squared_error = squared_reference = 0.0
    for left, right in zip(expected, arena.envelopes("target"), strict=True):
        for a, b in zip(left["snapshot"]["states"], right["snapshot"]["states"], strict=True):
            for name in STATES:
                x, y = a["groups"][name].float(), b["groups"][name].float()
                assert x.shape == y.shape
                assert y.isfinite().all()
                squared_error += float((x - y).square().sum())
                squared_reference += float(x.square().sum())
    assert (squared_error / squared_reference) ** 0.5 < 0.02
