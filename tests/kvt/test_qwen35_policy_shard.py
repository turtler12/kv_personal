from __future__ import annotations

import pytest

from tools.build_qwen35_policy_shard import shard_rows, subshard_rows


def test_policy_shards_are_disjoint_and_cover_every_row() -> None:
    shards = [set(shard_rows(23, index, 7)) for index in range(7)]
    assert set().union(*shards) == set(range(23))
    for left, first in enumerate(shards):
        for second in shards[left + 1 :]:
            assert not (first & second)


def test_policy_shard_arguments_fail_closed() -> None:
    with pytest.raises(ValueError, match="shard index"):
        shard_rows(10, -1, 4)
    with pytest.raises(ValueError, match="shard index"):
        shard_rows(10, 4, 4)
    with pytest.raises(ValueError, match="shard index"):
        shard_rows(10, 0, 0)


def test_policy_subshards_are_disjoint_and_preserve_canonical_shard() -> None:
    canonical = shard_rows(1380, 16, 17)
    pieces = [set(subshard_rows(canonical, index, 8)) for index in range(8)]
    assert set().union(*pieces) == set(canonical)
    for left, first in enumerate(pieces):
        for second in pieces[left + 1 :]:
            assert not (first & second)


def test_policy_subshard_arguments_fail_closed() -> None:
    rows = shard_rows(23, 2, 7)
    with pytest.raises(ValueError, match="subshard index"):
        subshard_rows(rows, -1, 4)
    with pytest.raises(ValueError, match="subshard index"):
        subshard_rows(rows, 4, 4)
    with pytest.raises(ValueError, match="subshard index"):
        subshard_rows(rows, 0, 0)
