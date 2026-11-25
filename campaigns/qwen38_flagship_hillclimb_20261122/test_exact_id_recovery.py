from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.exact_id_recovery import (
    RecoveryError,
    _split_placement,
    _validate_execution_base,
    load_locked_ids,
    partition_needs,
    prompt_digest,
    select_explicit_missing_ids,
    select_pending_ids,
)
from kvt.models.placement import Gpus
from kvt.pipeline import steps
from kvt.pipeline.steps import EvalBody


def _lock(path: Path, *, schema: int = 2, kind: str = "pair_items_of") -> Path:
    path.write_text(json.dumps({
        "schema_version": schema,
        "selection": {"kind": kind, "pair": "pair"},
        "evals": {"eval@off": {"n": 2, "items": [
            {"id": "b", "prompt_sha256": "b" * 64},
            {"id": "a", "prompt_sha256": "a" * 64},
        ]}},
    }))
    return path


def test_lock_preserves_canonical_order(tmp_path: Path) -> None:
    ids, digests = load_locked_ids(_lock(tmp_path / "lock.json"), "eval@off")
    assert ids == ("b", "a")
    assert digests == {"b": "b" * 64, "a": "a" * 64}


@pytest.mark.parametrize("schema,kind", [(1, "pair_items_of"), (2, "first_n")])
def test_lock_must_be_executable_schema_v2(tmp_path: Path, schema: int, kind: str) -> None:
    with pytest.raises(RecoveryError):
        load_locked_ids(_lock(tmp_path / "lock.json", schema=schema, kind=kind), "eval@off")


def test_partition_is_deterministic_and_uses_actual_maxima() -> None:
    chunks = partition_needs(("z", "a", "m", "b"), {"z": 9, "a": 3, "m": 9, "b": 5}, 2)
    assert [(chunk.ids, chunk.max_tokens) for chunk in chunks] == [(("a", "b"), 5), (("z", "m"), 9)]


def test_partition_rejects_nonpositive_width() -> None:
    with pytest.raises(RecoveryError):
        partition_needs(("a",), {"a": 1}, 0)


def test_prompt_digest_matches_materializer_shape() -> None:
    item = SimpleNamespace(
        context="ctx",
        question="q",
        options=("x", "y"),
        history=(SimpleNamespace(role="user", content="hello"),),
    )
    expected = __import__("hashlib").sha256(json.dumps({
        "context": "ctx", "question": "q", "options": ["x", "y"],
        "history": [{"role": "user", "content": "hello"}],
    }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert prompt_digest(item) == expected


def test_explicit_missing_selection_supports_absent_base_and_lock_order() -> None:
    pending, missing = select_explicit_missing_ids(("b", "a", "c"), {}, ("c", "b"), ())
    assert pending == ("b", "c")
    assert missing == ("b", "c")


def test_explicit_missing_selection_combines_retries_and_fails_closed() -> None:
    rows = {"a|first": {"finish": "length"}}
    assert select_explicit_missing_ids(("a", "b", "c"), rows, ("c",), ("a",)) == (("a", "c"), ("c",))
    assert select_explicit_missing_ids(("a", "b", "c"), rows, (), ("a",)) == (("a",), ())
    for requested in (("c", "c"), ("unknown",), ("a",)):
        with pytest.raises(RecoveryError):
            select_explicit_missing_ids(("a", "b", "c"), rows, requested, ())


def test_retry_selection_is_explicit_and_canonical_without_complete_rows() -> None:
    rows = {
        "complete|first": {"id": "complete", "finish": "stop", "looped": False},
        "retry-me|first": {"id": "retry-me", "finish": "length", "looped": False},
        "unselected|first": {"id": "unselected", "finish": "length", "looped": False},
    }
    pending, missing, retries = select_pending_ids(
        ("complete", "missing", "retry-me", "unselected"), rows, ("retry-me",),
        budget_first=16, budget_retry=48, retry_max_new=None,
    )
    assert pending == ("missing", "retry-me")
    assert missing == ("missing",)
    assert retries == ("retry-me",)


def test_retry_selection_uses_lock_order_not_argument_order() -> None:
    rows = {
        "a|first": {"finish": "length", "looped": False},
        "b|first": {"finish": "length", "looped": False},
    }
    pending, _, retries = select_pending_ids(
        ("a", "b"), rows, ("b", "a"), budget_first=16, budget_retry=48, retry_max_new=None,
    )
    assert pending == ("a", "b")
    assert retries == ("a", "b")


def test_retry_selection_filters_stale_and_noneligible_live_rows() -> None:
    rows = {
        "complete|first": {"finish": "length", "looped": False},
        "complete|retry": {"finish": "stop"},
        "stopped|first": {"finish": "stop", "looped": False},
        "looped|first": {"finish": "length", "looped": True},
        "eligible|first": {"finish": "length", "looped": False},
    }
    pending, missing, retries = select_pending_ids(
        ("complete", "absent", "stopped", "eligible", "looped"), rows,
        ("looped", "complete", "eligible", "absent", "stopped"),
        budget_first=16, budget_retry=48, retry_max_new=None,
    )
    assert pending == ("absent", "eligible")
    assert missing == ("absent",)
    assert retries == ("eligible",)


def test_retry_selection_treats_three_already_completed_retries_as_resumed() -> None:
    rows = {
        f"{item_id}|first": {"finish": "length", "looped": False}
        for item_id in ("a", "b", "c")
    }
    rows.update({f"{item_id}|retry": {"finish": "stop"} for item_id in ("a", "b", "c")})
    assert select_pending_ids(
        ("a", "b", "c"), rows, ("c", "a", "b"),
        budget_first=16, budget_retry=48, retry_max_new=None,
    ) == ((), (), ())


@pytest.mark.parametrize(
    ("rows", "retry_ids", "budget_retry", "retry_max_new"),
    [
        ({}, ("unknown",), 48, None),
        ({"a|first": {"finish": "length", "looped": False}}, ("a", "a"), 48, None),
        ({"a|first": {"finish": "length", "looped": False}}, ("a",), None, None),
        ({"a|first": {"finish": "length", "looped": False}}, ("a",), None, 15),
        ({"a|first": {"finish": "length", "looped": False}}, (), None, 32),
    ],
)
def test_retry_selection_fails_closed(
    rows: dict[str, dict[str, object]], retry_ids: tuple[str, ...], budget_retry: int | None,
    retry_max_new: int | None,
) -> None:
    with pytest.raises(RecoveryError):
        select_pending_ids(
            ("a",), rows, retry_ids, budget_first=16, budget_retry=budget_retry, retry_max_new=retry_max_new,
        )


def test_no_default_retry_accepts_explicit_budget() -> None:
    rows = {"a|first": {"finish": "length", "looped": False}}
    assert select_pending_ids(
        ("a",), rows, ("a",), budget_first=16, budget_retry=None, retry_max_new=16,
    ) == (("a",), (), ("a",))


def test_execution_requires_selected_canonical_result_path(tmp_path: Path) -> None:
    canonical = tmp_path / "canonical.jsonl"
    _validate_execution_base(canonical, canonical)
    with pytest.raises(RecoveryError, match="did not resolve"):
        _validate_execution_base(canonical, None)
    with pytest.raises(RecoveryError, match="selected result path"):
        _validate_execution_base(tmp_path / "wrong.jsonl", canonical)


def test_exact_recovery_splits_only_mapped_arms() -> None:
    assert _split_placement("mapped", Gpus.parse("2x80")) == {
        "source_devices": ("cpu",),
        "receiver_devices": ("cuda:0",),
    }
    assert _split_placement("mapped", Gpus.parse("2x80"), receiver_device_count=2) == {
        "source_devices": ("cpu",),
        "receiver_devices": ("cuda:0", "cuda:1"),
    }
    assert _split_placement("mapped", Gpus.parse("2x80"), receiver_devices="cuda:0, cuda:1") == {
        "source_devices": ("cpu",),
        "receiver_devices": ("cuda:0", "cuda:1"),
    }
    assert _split_placement("mapped", Gpus.parse("1x80"), receiver_cpu_offload=True) == {
        "source_devices": ("cpu",),
        "receiver_devices": ("cuda:0", "cpu"),
    }
    assert _split_placement(
        "mapped", Gpus.parse("1x80"), receiver_cpu_offload=True, mapped_source_device="cuda:0",
    ) == {
        "source_devices": ("cuda:0",),
        "receiver_devices": ("cuda:0", "cpu"),
    }
    assert _split_placement("native", Gpus.parse("2x80")) == {}
    assert _split_placement("native", Gpus.parse("1x80"), native_cpu_offload=True) == {
        "devices": ("cuda:0", "cpu"),
    }
    assert _split_placement("control", Gpus.parse("2x80")) == {}


def test_exact_recovery_cpu_offload_is_explicit_and_mutually_exclusive() -> None:
    with pytest.raises(RecoveryError, match="explicit --receiver-cpu-offload"):
        _split_placement("mapped", Gpus.parse("1x80"), receiver_devices="cuda:0,cpu")
    with pytest.raises(RecoveryError, match="choose only one"):
        _split_placement(
            "mapped", Gpus.parse("2x80"), receiver_devices="cuda:0,cuda:1", receiver_cpu_offload=True
        )
    with pytest.raises(RecoveryError, match="mapped arms"):
        _split_placement("native", Gpus.parse("1x80"), receiver_cpu_offload=True)
    assert _split_placement(
        "mapped", Gpus.parse("1x80"), mapped_source_device="cuda:0",
    ) == {
        "source_devices": ("cuda:0",),
        "receiver_devices": ("cuda:0",),
    }
    with pytest.raises(RecoveryError, match="must be exactly cuda:0"):
        _split_placement(
            "mapped", Gpus.parse("2x80"), receiver_cpu_offload=True, mapped_source_device="cuda:1",
        )
    with pytest.raises(RecoveryError, match="mapped arms"):
        _split_placement(
            "native", Gpus.parse("1x80"), native_cpu_offload=True, mapped_source_device="cuda:0",
        )
    with pytest.raises(RecoveryError, match="requires --gpus 1x"):
        _split_placement("native", Gpus.parse("2x80"), native_cpu_offload=True)
    with pytest.raises(RecoveryError, match="native arms"):
        _split_placement("control", Gpus.parse("1x80"), native_cpu_offload=True)


@pytest.mark.parametrize(
    ("arm_kind", "count", "devices"),
    [
        ("mapped", 0, None),
        ("mapped", 3, None),
        ("mapped", 2, "cuda:0,cuda:1"),
        ("mapped", None, ""),
        ("mapped", None, "cuda:0,"),
        ("mapped", None, "cuda:0,cuda:0"),
        ("mapped", None, "cpu,cuda:0"),
        ("mapped", None, "cuda:2"),
        ("native", 2, None),
        ("control", None, "cuda:0"),
    ],
)
def test_exact_recovery_receiver_placement_fails_closed(
    arm_kind: str, count: int | None, devices: str | None,
) -> None:
    with pytest.raises(RecoveryError):
        _split_placement(
            arm_kind,
            Gpus.parse("2x80"),
            receiver_device_count=count,
            receiver_devices=devices,
        )


def test_exact_recovery_split_load_keeps_normal_pipeline_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []
    loaded = SimpleNamespace(generator=None, decoder=None)

    def fake_load_arm(*args: object, **kwargs: object) -> object:
        calls.append(kwargs)
        return loaded

    monkeypatch.setattr("kvt.evals.run.load_arm", fake_load_arm)
    monkeypatch.setattr(steps, "local_devices", lambda: ("cuda:7",))
    monkeypatch.setattr(steps, "release_arm", lambda: steps._HELD.clear())
    body = object.__new__(EvalBody)
    body.spec = SimpleNamespace(mode="choice")
    body.pair = object()
    body.ctx = SimpleNamespace(rules=object())
    body.node = SimpleNamespace(spec=SimpleNamespace(args={"tokens": 17}))
    body.exported = lambda: None
    body.models = lambda: {"source": object(), "receiver": object()}

    steps._HELD.clear()
    EvalBody.loaded(body, "arm", "speed")
    assert calls[-1]["devices"] == ("cuda:7",)
    assert calls[-1]["source_devices"] is None
    assert calls[-1]["receiver_devices"] is None

    EvalBody.loaded(
        body, "arm", "speed", source_devices=("cpu",), receiver_devices=("cuda:0",),
    )
    assert calls[-1]["devices"] is None
    assert calls[-1]["source_devices"] == ("cpu",)
    assert calls[-1]["receiver_devices"] == ("cuda:0",)

    EvalBody.loaded(body, "arm", "speed", devices=("cuda:0", "cpu"))
    assert calls[-1]["devices"] == ("cuda:0", "cpu")
    assert calls[-1]["source_devices"] is None
    assert calls[-1]["receiver_devices"] is None
    assert len(calls) == 3
    steps._HELD.clear()
