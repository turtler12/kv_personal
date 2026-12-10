import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from scripts.inkling_official_uid_artifacts import ArtifactDigest


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def jobs():
    return [dict(uid=uid, boundary=dict(input_ids=[1, 2, suffix]), prefix_length=2)
            for uid, suffix in [("question-a", 3), ("question-b", 4)]]


def test_identical_prefixes_get_distinct_stable_names_without_changing_other_hashes():
    identity = dict(model="Small", revision="frozen")
    mapper = ArtifactDigest(digest, jobs(), "recipe", identity)
    value = ["recipe", [1, 2], identity]
    a, b = mapper(value), mapper(value)
    assert a != b
    assert a == digest([*value, {"item_uid": "question-a"}])
    assert b == digest([*value, {"item_uid": "question-b"}])
    for unchanged in ["uid", [1, 2], dict(weights="frozen"), ["other", [1, 2], identity]]:
        assert mapper(unchanged) == digest(unchanged)
    assert mapper.count == 2


def test_unexpected_order_or_extra_artifact_is_rejected():
    mapper = ArtifactDigest(digest, jobs(), "recipe", {})
    with pytest.raises(ValueError, match="order"):
        mapper(["recipe", [7, 8], {}])
    mapper(["recipe", [1, 2], {}])
    mapper(["recipe", [1, 2], {}])
    with pytest.raises(ValueError, match="extra"):
        mapper(["recipe", [1, 2], {}])


def test_complete_frozen_affine_entrypoint_without_new_attention_flag(tmp_path, monkeypatch):
    import kvt_vllm
    from scripts.inkling_official_uid_artifacts import main

    identity = {"model": "Small"}
    (tmp_path / "small").mkdir()
    (tmp_path / "small/engine.json").write_text(json.dumps({"identity": identity}))
    source = tmp_path / "frozen.py"
    source.write_text("# frozen affine-only API\n")
    args = SimpleNamespace(checkpoint="base", aux_checkpoint="aux", aux_early_states=True,
                           document_tail=1024, batch_rows=8192)
    plan = {"items": jobs()}
    base = SimpleNamespace(__file__=str(source), digest=digest)

    def recipe(base, auxiliary, *, capture_early, document_tail, base_map_batch_rows):
        assert (base, auxiliary, capture_early, document_tail, base_map_batch_rows) == (
            "base", "aux", True, 1024, 8192)
        return {"recipe_digest": "recipe"}

    def frozen_map(args, plan, root):
        result = {"items": {}}
        for job in plan["items"]:
            name = "mapped-" + base.digest(["recipe", [1, 2], identity])
            result["items"][job["uid"]] = {
                "artifact": name, "translation": {}, "tensor_bits": [123, 456],
                "auxiliary_capture": {"uid": job["uid"]},
            }
        (root / "mapping.json").write_text(json.dumps(result))

    base.recipe, base.map_stage = recipe, frozen_map
    base.main = lambda: base.map_stage(args, plan, tmp_path)
    base.atomic_write = lambda path, value: path.write_text(json.dumps(value))
    monkeypatch.setitem(sys.modules, "kvt_vllm.inkling_official_auxiliary", base)
    monkeypatch.setattr(kvt_vllm, "inkling_official_auxiliary", base, raising=False)
    main()
    result = json.loads((tmp_path / "mapping.json").read_text())
    a, b = result["items"].values()
    assert a["artifact"] != b["artifact"]
    assert a["tensor_bits"] == b["tensor_bits"] == [123, 456]
    assert a["auxiliary_capture"]["uid"] != b["auxiliary_capture"]["uid"]
    assert a["translation"]["artifact_identity_execution"] == result["artifact_identity_execution"]
    assert base.digest is digest
