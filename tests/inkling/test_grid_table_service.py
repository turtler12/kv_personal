from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_grid_table_service as serving
from kvt_vllm.inkling_transfer import digest


@pytest.mark.parametrize("omit", [True, False])
def test_native_table_service_captures_only_real_source_and_checks_storage(tmp_path, monkeypatch, omit):
    ids = [0, 200001, 200057]
    artifact = "test-table"
    path = tmp_path / artifact
    path.mkdir()
    for rank in range(8):
        (path / f"source.{rank}.ready.json").touch()
    identity = {"world": 8, "model_revision": "pinned"}
    calls, closed = [], []
    arena = SimpleNamespace(directory=path, config=dict(omit_embeddings=omit, embedding_source="native-table",
        source=dict(identity=identity), length=len(ids), prefix_sha256=digest(ids), generation="generation"),
        ready=lambda role, rank: dict(role=role, rank=rank), close=lambda: closed.append(True))

    def rpc(name, args):
        calls.append((name, args))
        if name == "inkling_grid_raw_end":
            return [dict(prefix_tokens=len(ids), reference=False) for _ in range(8)]
        return []

    service = serving.Service.__new__(serving.Service)
    service.role, service.maximum, service.root = "mini", 4096, tmp_path
    service.metadata = dict(deployment_sha256="deployment", settings=dict(max_num_batched_tokens=8192))
    service.info, service.arena_class = dict(identity=identity), lambda directory: arena
    service.llm = SimpleNamespace(collective_rpc=rpc)
    forwards = []

    def generate(llm, actual, settings, **kwargs):
        forwards.append((actual, kwargs))
        return SimpleNamespace(prompt_token_ids=actual, finished=True, request_id="fresh")

    monkeypatch.setattr(serving.pilot, "native_generate", generate)
    body = dict(deployment_sha256="deployment", artifact=artifact, input_ids=ids)
    if not omit:
        with pytest.raises(ValueError, match="allocation differs"):
            service.request("/grid-mini-table-capture", body, None)
        assert not calls and not forwards
    else:
        reply = service.request("/grid-mini-table-capture", body, None)
        assert [name for name, _ in calls] == ["inkling_grid_raw_begin", "inkling_grid_raw_end"]
        assert forwards == [(ids, dict(capture=True, transfer=dict(inkling_action="capture", inkling_artifact=artifact)))]
        assert reply["embedding_capture"] is False and len(reply["rank_receipts"]) == 8
        assert all(t["retained_groups"] == ["5.cached_k", "5.cached_v"] for t in reply["grid_feature_trace"])
    assert closed == [True]
