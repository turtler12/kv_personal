"""Provider result curation: exact-one selection, complete shards, strict RowLogs, and scores."""

from __future__ import annotations

from pathlib import Path

import pytest

from kvt.analysis.curate import CurateError, ResultRequest, curate_results
from kvt.store.rowlog import RowLog, shard_path


def _result(root: Path, provider_cell: str, key: str, *, shard: int | None = None, n_shards: int = 1) -> Path:
    base = root / "results" / "eval@on" / provider_cell / f"{key}.jsonl"
    path = base if shard is None else shard_path(base, shard)
    header = {"format": "kvt-results-v1", "result_key": key, "eval_id": "eval@on", "shard": shard, "n_shards": n_shards}
    with RowLog(path, header) as log:
        log.append({"rid": f"item-{shard}", "id": f"item-{shard}"})
    return base


def _score(base: Path, scorer: str = "letter@v1") -> Path:
    path = base.parent / f"{base.stem}.scores" / f"{scorer}.jsonl"
    with RowLog(path, {"format": "kvt-scores-v1", "result_key": base.stem, "scorer": scorer}) as log:
        log.append({"rid": "item|first|sha", "score": 1.0})
    return path


def test_curates_one_complete_provider_and_preserves_shards_and_scores(tmp_path: Path) -> None:
    lambda_root, runpod_root = tmp_path / "lambda", tmp_path / "runpod"
    native = _result(lambda_root, "native/source", "native-key")
    _score(native)
    mapped = _result(runpod_root, "mapped/sup1k", "mapped-key", shard=0, n_shards=2)
    _result(runpod_root, "mapped/sup1k", "mapped-key", shard=1, n_shards=2)
    _score(mapped, "ruler@v2")

    out = tmp_path / "curated"
    got = curate_results(
        [runpod_root, lambda_root],
        [
            ResultRequest("eval@on", "mapped/sup1k", ("ruler@v2",)),
            ResultRequest("eval@on", "native/source", ("letter@v1",)),
        ],
        out,
    )

    assert [x.request.arm_segment for x in got] == ["mapped/sup1k", "native/source"]
    assert (out / "results/eval@on/native/source/native-key.jsonl").is_file()
    assert (out / "results/eval@on/native/source/native-key.scores/letter@v1.jsonl").is_file()
    assert (out / "results/eval@on/mapped/sup1k/mapped-key.shard0.jsonl").is_file()
    assert (out / "results/eval@on/mapped/sup1k/mapped-key.shard1.jsonl").is_file()
    assert (out / "results/eval@on/mapped/sup1k/mapped-key.scores/ruler@v2.jsonl").is_file()
    assert native.is_file() and mapped.with_name("mapped-key.shard0.jsonl").is_file()  # sources untouched


def test_rejects_provider_overlap_before_creating_output(tmp_path: Path) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    _result(one, "native/source", "same-key")
    _result(two, "native/source", "same-key")
    out = tmp_path / "curated"

    with pytest.raises(CurateError, match="ambiguous complete result artifacts"):
        curate_results([one, two], [ResultRequest("eval@on", "native/source")], out)
    assert not out.exists()


def test_rejects_missing_shard_and_torn_result(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    _result(missing, "mapped/sup1k", "key", shard=0, n_shards=2)
    with pytest.raises(CurateError, match=r"shards \[0\] != expected \[0, 1\]"):
        curate_results([missing], [ResultRequest("eval@on", "mapped/sup1k")], tmp_path / "out-missing")

    torn = tmp_path / "torn"
    base = _result(torn, "native/source", "key")
    base.write_bytes(base.read_bytes()[:-1])
    with pytest.raises(CurateError, match="empty or torn"):
        curate_results([torn], [ResultRequest("eval@on", "native/source")], tmp_path / "out-torn")


def test_incomplete_candidate_does_not_create_false_ambiguity(tmp_path: Path) -> None:
    complete, partial = tmp_path / "complete", tmp_path / "partial"
    _result(complete, "mapped/sup1k", "key", shard=0, n_shards=2)
    _result(complete, "mapped/sup1k", "key", shard=1, n_shards=2)
    _result(partial, "mapped/sup1k", "key", shard=0, n_shards=2)

    out = tmp_path / "curated"
    got = curate_results([partial, complete], [ResultRequest("eval@on", "mapped/sup1k")], out)
    assert got[0].source_root == complete.resolve()


def test_rejects_missing_required_score_and_existing_destination(tmp_path: Path) -> None:
    root = tmp_path / "provider"
    _result(root, "native/source", "key")
    with pytest.raises(CurateError, match="missing required score files"):
        curate_results([root], [ResultRequest("eval@on", "native/source", ("letter@v1",))], tmp_path / "out")

    out = tmp_path / "exists"
    out.mkdir()
    with pytest.raises(CurateError, match="curated root already exists"):
        curate_results([root], [ResultRequest("eval@on", "native/source")], out)
