"""Regression cases where using a word index as a token index gives the wrong score."""
from scripts.inkling_token_ui import Captures


def fixture_captures():
    # Bank occurs twice. The second occurrence splits in two and only its last piece was captured.
    caps = Captures.__new__(Captures)
    caps.docs = {"doc": dict(index=0, text="Bank bank banked.", ids=[1, 2, 3, 4, 5],
                             pieces=["Bank", "Ġba", "nk", "Ġbanked", "."],
                             offsets=[(0, 4), (4, 7), (7, 9), (9, 16), (16, 17)],
                             ends=[4, 7, 9, 16, 17], sampled={0: 0, 2: 1, 4: 2})}
    caps.coordinate_rows = {}
    caps.full_coordinates = {}
    caps.visits = [30]
    caps.fields = ["angle_degrees", "norm_ratio"]
    caps.layers = {"30": {name: {"rows": [[[1, 1], [angle, 0.8], [9, 1]]]}
                          for name, angle in [("cached_k", 12), ("cached_v", 35)]}}
    return caps


def test_search_preserves_which_subword_was_measured():
    caps = fixture_captures()
    found = caps.search("bank")
    assert found["occurrences"] == found["measured"] == 2
    assert [row["pos"] for row in found["rows"]] == [0, 2]
    row = found["rows"][1]
    assert (row["before"], row["hit"], row["after"]) == ("Bank ba", "nk", " banked.")
    assert caps.search("#3")["rows"] == [row]
    assert caps.search("banked") == dict(occurrences=1, measured=0, rows=[], truncated=False)
    result = caps.score(row["doc"], row["pos"], 30)
    assert result["token"] == {"doc": "doc", "position": 2, "id": 3, "has_3d_sample": False}
    assert result["states"]["cached_k"]["angle_degrees"] == 12
    assert result["states"]["cached_v"]["angle_degrees"] == 35
    assert result["states"]["cached_v"]["rms_ratio"] == 0.8


def test_score_returns_real_coordinate_arrays_only_for_saved_occurrences():
    import numpy as np

    caps = fixture_captures()
    caps.coordinate_rows = {("doc", 2): 0}
    caps.coordinate_vectors = {30: (np.full((1, 2, 1024), 0x3F00, dtype=np.uint16),
                                    np.full((1, 1024), 0xBF80, dtype=np.uint16))}
    assert [hit["has_coordinates"] for hit in caps.search("bank")["rows"]] == [False, True]
    score = caps.score("doc", 2, 30)
    assert score["states"]["cached_v"]["small"] == [0.5] * 1024
    assert score["states"]["cached_v"]["mini"] == [-1.0] * 1024
    assert "small" not in score["states"]["cached_k"]
    assert "small" not in caps.score("doc", 0, 30)["states"]["cached_v"]
    assert score["profile"] == [dict(visit=30, key_angle=12, value_angle=35)]



def test_full_coordinates_validate_identity_and_document_offsets(tmp_path):
    import hashlib
    import json

    import numpy as np
    import pytest

    from scripts.inkling_token_ui import CHECKPOINT

    caps = fixture_captures()
    documents = [{"id": "doc", "positions": [0, 2, 4]}]
    metadata = dict(checkpoint_sha256=CHECKPOINT, features_sha256="feature-digest", documents=documents,
                    shape=[3, 3, 1024], order=["mini", "small", "mapped"], dtype="little-endian-bfloat16",
                    file_sha256={})
    vectors = np.zeros((3, 3, 1024), dtype="<u2")
    vectors[1] = np.array([0x3F80, 0x4000, 0xBF80], dtype="<u2")[:, None]
    for state in ("cached_k", "cached_v"):
        name = f"30.{state}.bin"
        payload = vectors.tobytes()
        (tmp_path / name).write_bytes(payload)
        metadata["file_sha256"][name] = hashlib.sha256(payload).hexdigest()
    manifest = tmp_path / "metadata.json"
    manifest.write_text(json.dumps(metadata))
    archive = dict(documents=documents, features_sha256="feature-digest")
    caps.full_coordinates = caps.load_full_coordinates(tmp_path, archive)
    score = caps.score("doc", 2, 30)
    for state in ("cached_k", "cached_v"):
        assert score["states"][state]["mini"] == [1.0] * 1024
        assert score["states"][state]["small"] == [2.0] * 1024
        assert score["states"][state]["mapped"] == [-1.0] * 1024
    assert all(hit["has_coordinates"] for hit in caps.search("bank")["rows"])
    assert score["token"]["has_3d_sample"] is False
    metadata["documents"][0]["positions"] = [2, 0, 4]
    manifest.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="identity or layout"):
        caps.load_full_coordinates(tmp_path, dict(documents=[dict(id="doc", positions=[0, 2, 4])],
                                                 features_sha256="feature-digest"))

    metadata["documents"][0]["positions"] = [0, 2, 4]
    manifest.write_text(json.dumps(metadata))
    (tmp_path / "30.cached_k.bin").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="Incomplete coordinate capture"):
        caps.load_full_coordinates(tmp_path, archive)
