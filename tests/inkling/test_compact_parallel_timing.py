import threading
import time

import pytest
import torch
from test_compact_head_timing import make_arena
from test_vllm_map import worker

from kvt_vllm import inkling_compact_parallel_timing as parallel
from kvt_vllm.inkling_training import STATES


def test_packed_head_matches_native_snapshot_every_state_rank_and_byte(tmp_path):
    arena = make_arena(tmp_path / "head")
    for rank in range(2):
        native, tables = worker(rank, 2)
        # Byte equality includes signed zero, unlike floating equality.
        native.visits[1].kv[tables[native.visits[1].attention_name][0], 0, 0, 0] = -0.0
        expected = native.export_request(tables, 12, request_id="native")
        receipt = parallel.capture_packed_head(native, tables, arena, "native")
        actual = arena.snapshot("source", rank, "native")
        assert receipt["host_tensor_transfers"] == receipt["verification_device_transfers"] == 1
        assert receipt["all_states_bitwise_equal"] and receipt["checked_state_tensors"] == 24
        for left, right in zip(expected["states"], actual["states"], strict=True):
            assert (left["kv_start"], left["conv_start"]) == (right["kv_start"], right["conv_start"])
            for state in STATES:
                assert torch.equal(
                    left["groups"][state].contiguous().view(torch.uint8),
                    right["groups"][state].contiguous().view(torch.uint8),
                )
        del actual, right
    arena.close()


def test_packed_head_rejects_changed_extent_before_publish(tmp_path):
    arena = make_arena(tmp_path / "head", world=1)
    native, tables = worker(0, 1)
    arena.slots["source/0/0/cached_k"]["shape"][0] += 1
    with pytest.raises(ValueError, match="extent"):
        parallel.capture_packed_head(native, tables, arena, "native")
    assert not (arena.directory / "source.0.ready.json").exists()
    arena.close()


def test_overlap_runs_independent_services_and_joins_head_before_return():
    head_started, donor_started = threading.Event(), threading.Event()

    class Small:
        def call(self, route, body):
            assert route == "/head-capture" and body["input_ids"] == list(range(12))
            head_started.set()
            assert donor_started.wait(1)
            return dict(artifact="fresh", reused=False)

    class Mini:
        def call(self, route, body):
            donor_started.set()
            assert head_started.wait(1)
            return dict(artifact="actual-source")

    small = Small()
    overlap = parallel.Overlap(small, time.perf_counter)
    placeholder = overlap.head_receipt(small, "nonce", list(range(12)), None)
    result = overlap.capture(Mini(), dict(nonce="nonce", input_ids=list(range(32))), None)
    assert result["artifact"] == "actual-source" and placeholder["artifact"] == "fresh"
    assert overlap.intervals["joined_wall_ms"] >= max(
        overlap.intervals["donor_capture"][1], overlap.intervals["fresh_native_head"][1]
    )


def test_donor_failure_still_joins_charged_native_head():
    finished = threading.Event()

    class Small:
        def call(self, *args):
            finished.set()
            return dict(artifact="fresh")

    class Mini:
        def call(self, *args):
            raise ValueError("donor failed")

    overlap = parallel.Overlap(Small(), time.perf_counter)
    with pytest.raises(ValueError, match="donor failed"):
        overlap.capture(Mini(), dict(nonce="n", input_ids=list(range(12))), None)
    assert finished.is_set() and overlap.head["artifact"] == "fresh"


def test_native_short_path_has_no_speculative_head_or_donor(monkeypatch, tmp_path):
    def native(*args, **kwargs):
        assert args[1] == "native-small"
        assert "capture_fn" not in kwargs and "head_context" not in kwargs
        return dict(status="ok")

    monkeypatch.setattr(parallel.fast, "measure_one", native)
    assert parallel.measure_one({}, "native-small", None, None, None, None, tmp_path)["status"] == "ok"


def test_conditional_fallback_keeps_speculative_head_charged(monkeypatch, tmp_path):
    class Small:
        def call(self, *args):
            return dict(artifact="fresh", reused=False)

    class Mini:
        def call(self, *args):
            return dict(artifact="source")

    small, mini = Small(), Mini()

    def fallback(*args, **kwargs):
        kwargs["capture_fn"](mini, dict(nonce="n", input_ids=list(range(32))), None)
        return dict(status="ok", route="native_fallback", stage_wall_ms={"donor_capture": 1})

    monkeypatch.setattr(parallel.fast, "measure_one", fallback)
    result = parallel.measure_one({}, "compact-wide", mini, small, None, None, tmp_path, route_after_capture=lambda *_: None)
    assert result["native_head_unused"] and result["native_head_speculative"]
    assert result["native_head_capture"]["artifact"] == "fresh"
    assert not result["native_head_amortized"]
    assert "source_and_fresh_head_overlap" in result["stage_wall_ms"]
    assert result["concurrent_work"]["joined_wall_ms"] > 0
