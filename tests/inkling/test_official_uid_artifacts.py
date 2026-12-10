import hashlib
import json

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
