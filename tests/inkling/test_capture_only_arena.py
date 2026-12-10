from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_capture_only_arena as capture


def test_capture_only_keeps_real_source_identity_and_has_no_target_signature(tmp_path, monkeypatch):
    source = dict(
        role="mini", identity={"world": 8}, signature=[{"visit": i} for i in range(48)], placement=[{"rank": 0}]
    )
    observed = {}

    def factory(directory, actual, unused, ids, **kwargs):
        observed.update(source=actual, unused=unused, ids=ids)
        return SimpleNamespace(directory=directory, slots={"source/0/5/cached_k": {}}, config={"length": len(ids)})

    monkeypatch.setattr(capture.DeviceArena, "from_deployments", factory)
    arena = capture.create(tmp_path, source, [1, 2, 3])
    assert observed["source"] is source and observed["unused"]["signature"] == []
    assert observed["unused"]["identity"] is source["identity"]
    assert arena.config["capture_only"] and (tmp_path / "arena.json").exists()


def test_capture_only_rejects_small(tmp_path):
    with pytest.raises(ValueError, match="Mini"):
        capture.create(tmp_path, {"role": "small"}, [1])


def test_capture_only_layout_preserves_every_source_slot_and_embedding_shape():
    from kvt_vllm.inkling_live import _slots

    signature = [
        dict(visit=i, heads=1, head_dim=2, hidden_size=8, kernel_size=4, window=None if i % 6 == 5 else 10)
        for i in range(48)
    ]
    source = dict(identity={"world": 2}, signature=signature)
    full, total = _slots(dict(length=17, source_visit_limit=6, source=source, target=source))
    lean, reduced = _slots(
        dict(length=17, source_visit_limit=6, source=source, target=dict(identity={"world": 2}, signature=[]))
    )
    assert {k: v for k, v in full.items() if k.startswith("source/")} == {
        k: v for k, v in lean.items() if k.startswith("source/")
    }
    assert lean["embeddings"]["shape"] == full["embeddings"]["shape"]
    assert not any(k.startswith("target/") for k in lean) and reduced < total
    without, smallest = _slots(dict(length=17, source_visit_limit=6, source=source,
                                   target=dict(identity={"world": 2}, signature=[]), omit_embeddings=True))
    assert "embeddings" not in without
    assert {k: v for k, v in lean.items() if k != "embeddings"} == without
    assert smallest < reduced


def test_native_table_capture_explicitly_omits_embedding_allocation(tmp_path, monkeypatch):
    source = dict(role="mini", identity={"world": 8}, signature=[], placement=[])
    def factory(directory, actual, unused, ids, *, omit_embeddings):
        assert omit_embeddings is True
        return SimpleNamespace(directory=directory, slots={}, config={"length": len(ids), "omit_embeddings": True})
    monkeypatch.setattr(capture.DeviceArena, "from_deployments", factory)
    arena = capture.create(tmp_path, source, [0, 1], embedding_source="native-table")
    assert arena.config["embedding_source"] == "native-table"
