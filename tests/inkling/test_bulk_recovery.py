import json

import pytest

from scripts.inkling_bulk_recovery import GIB, capacity_audit, donor_finished, priorities_ready


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    failed, good = tmp_path / "failed", tmp_path / "good"
    config = dict(
        image="pinned",
        revisions={"small": "s", "mini": "m"},
        models="/models",
        checkpoint="/ridge",
        small_memory_utilization=0.9,
        mini_memory_utilization=0.15,
    )
    for r in (failed, good):
        put(r / "config.json", config)
    bad = failed / "profiles/32768"
    prev = good / "profiles/32768"
    put(bad / "outcome.json", dict(status="error", all_primary_gpus_idle_after_cleanup=True))
    (bad / "small.log").write_text("max seq len (32769), (12.32 GiB KV cache is needed, available (6.0 GiB)")
    put(
        prev / "outcome.json",
        dict(
            status="complete",
            summary={"complete_pairs": 64},
            profile=dict(length=32768, small_kv_bytes=13 * GIB, mini_kv_bytes=6 * GIB),
        ),
    )
    for role, tp, maximum, chunk, cache, capacity, concurrency in [
        ("small", 8, 32769, 8192, 13, 34582, 1.06),
        ("mini", 4, 2049, 2048, 6, 7659, 3.74),
    ]:
        settings = dict(
            tensor_parallel_size=tp,
            max_model_len=maximum,
            max_num_batched_tokens=chunk,
            kv_cache_memory_bytes=cache * GIB,
            enforce_eager=True,
            enable_prefix_caching=False,
            max_num_seqs=1,
            revision=config["revisions"][role],
        )
        put(prev / (role + "-ready.json"), dict(settings=settings))
        (prev / (role + ".log")).write_text(
            f"Model loading took 4.52 GiB memory\nInitial free memory 13.44 GiB\n"
            f"GPU KV cache size: {capacity:,} tokens, Maximum concurrency for {maximum:,} tokens per request: {concurrency}x"
        )
    return failed, good


def test_capacity_is_measured_at_actual_full_small_and_bounded_mini_limits(tmp_path):
    failed, good = fixture(tmp_path)
    report = capacity_audit(failed, good)
    assert report["corrected_spec"]["small_kv_bytes"] == 13 * GIB
    assert report["roles"]["small"]["cache_capacity_tokens"] == 34582
    assert report["mini_engine_limit"] == 2049 and report["mini_actual_input_limit"] == 2048
    assert report["eager_control"] and not report["compiled_native_claim"]
    assert report["zero_failed_bulk_requests"]


@pytest.mark.parametrize("kind", ["attempt", "launched", "different-capacity", "incomplete", "wrong-revision"])
def test_recovery_refuses_partial_attempts_or_nonmatching_predecessor(tmp_path, kind):
    failed, good = fixture(tmp_path)
    if kind == "attempt":
        put(failed / "profiles/32768/measurements/a.intent.json", {"uid": "already-attempted"})
    if kind == "launched":
        put(failed / "profiles/32768/measurement-launch.json", {"container_id": "started"})
    if kind in ("different-capacity", "wrong-revision"):
        p = good / "profiles/32768/mini-ready.json"
        d = json.loads(p.read_text())
        d["settings"]["max_model_len" if kind == "different-capacity" else "revision"] = (
            32769 if kind == "different-capacity" else "other"
        )
        put(p, d)
    if kind == "incomplete":
        p = good / "profiles/32768/outcome.json"
        d = json.loads(p.read_text())
        d["summary"]["complete_pairs"] = 63
        put(p, d)
    with pytest.raises(ValueError):
        capacity_audit(failed, good)


def test_donor_must_have_real_complete30_not_merely_passed_trigger(tmp_path):
    assert not donor_finished(tmp_path)
    put(tmp_path / "donor-outcome.json", {"exit_code": 0})
    put(tmp_path / "results/mini/capture.json", dict(complete=False, records={}))
    with pytest.raises(ValueError):
        donor_finished(tmp_path)
    put(
        tmp_path / "results/mini/capture.json",
        dict(
            complete=True,
            records={str(i): {} for i in range(30)},
            plan_sha256="9c3f36bd231d6695d8849689cbf825e104444a8bcfe58bc1e92187d28ccf0b51",
        ),
    )
    assert donor_finished(tmp_path)
    priority = tmp_path / "natural/status.json"
    config = dict(rank16_root=str(tmp_path), priority_gates=[dict(path=str(priority), allowed_stages=["complete"])])
    assert not priorities_ready(config)
    put(priority, {"stage": "running"})
    assert not priorities_ready(config)
    put(priority, {"stage": "complete"})
    assert priorities_ready(config)
    put(tmp_path / "donor-outcome.json", {"exit_code": 1})
    with pytest.raises(ValueError, match="retention"):
        donor_finished(tmp_path)
