import json

import pytest

from scripts.inkling_latency_report import collect, digest, normalize, reduce, write_report


def sample(arm, *, deployment="d", value=10, basis="receiver_monotonic_start_to_synchronized_logits", token_hash="h", status="ok"):
    raw = {"uid": "realtext-0-1024", "prompt_tokens": 1024, "input_ids_sha256": token_hash,
           "status": status, "client_ttft_ms": value, "prefill_to_logits_ms": value / 2,
           "receipt": {"deployment_sha256": deployment, "input_ids_sha256": token_hash,
                       "terminal": {"prefill_timing": {"basis": basis}}}}
    return normalize(raw, run="daytime-1024", arm=arm, deployment=deployment, source="fixture")


def test_matched_metrics_and_counts():
    rows = [sample("mapped"), sample("native-small", value=20)]
    expected = [{"run": "daytime-1024", "arm": "mapped", "id": f"realtext-{i}-1024", "context_tokens": 1024} for i in range(3)]
    report = reduce(rows, {}, expected)
    assert [r["native_over_mapped"] for r in report["comparisons"]] == [2, 2]
    mapped = next(r for r in report["per_length"] if r["arm"] == "mapped")
    assert (mapped["attempts"], mapped["successful"], mapped["unattempted"]) == (1, 1, 2)
    assert mapped["engine_prefill_ms_count"] == 0
    assert report["paired_ratios"][0]["pairs"] == 1


@pytest.mark.parametrize("override", [{"deployment": "other"}, {"token_hash": "wrong"}])
def test_no_ratio_across_deployment_or_tokens(override):
    report = reduce([sample("mapped"), sample("native-small", **override)], {}, [])
    assert all(r["native_over_mapped"] is None for r in report["comparisons"])


def test_no_prefill_ratio_across_basis():
    report = reduce([sample("mapped"), sample("native-small", basis="engine_counter")], {}, [])
    assert report["comparisons"][0]["native_over_mapped"] == 1
    assert report["comparisons"][1]["native_over_mapped"] is None


def test_failed_observation_not_success_and_duplicates_fail():
    row = sample("mapped", status="error")
    report = reduce([row], {}, [])
    assert report["per_length"][0]["failed"] == 1
    assert report["per_length"][0]["client_ttft_ms_median"] is None
    with pytest.raises(ValueError, match="Duplicate"):
        reduce([row, row], {}, [])


def test_native_counter_requires_verification():
    raw = {"item_id": "realtext-0-1024", "context_tokens": 1024, "input_ids_sha256": "h", "status": "ok",
           "ttft_ms": 3, "metrics": {"verified": False, "engine_prefill_ms": 1}}
    row = normalize(raw, run="native", arm="small-native", deployment="x", source="fixture", native=True)
    assert row["engine_prefill_ms"] is None
    assert row["prefill_to_logits_ms"] is None
    raw["metrics"]["verified"] = True
    assert normalize(raw, run="native", arm="small-native", deployment="x", source="fixture", native=True)["engine_prefill_ms"] == 1


def test_collect_future_windows_and_partial_jsonl(tmp_path):
    native = tmp_path / "native"
    native.mkdir()
    (native / "config.json").write_text(json.dumps({"schedule_ids": ["realtext-0-1024"]}))
    (native / "attempts.jsonl").write_text('{"incomplete":')
    report = reduce(*collect({"native": [{"path": str(native), "name": "native", "arm": "small-native"}], "online_root": str(tmp_path / "online")}))
    assert not report["samples"]
    assert sum(r["unattempted"] for r in report["per_length"] if r["arm"] == "mapped") == 30
    assert {r["window"] for r in report["per_length"]} == {"daytime", "overnight"}
    manifest = write_report(report, tmp_path / "out")
    assert len(manifest["files"]) == 4


def test_online_plan_hash_and_receipt_validation(tmp_path):
    directory = tmp_path / "profiles/daytime-1024/mapped-results"
    directory.mkdir(parents=True)
    (directory / "deployment.json").write_text(json.dumps({"deployment_sha256": "d"}))
    ids = [1] * 1024
    (directory / "plan.json").write_text(json.dumps({"items": [{"uid": "realtext-0-1024", "boundary": {"input_ids": ids}}]}))
    raw = {"uid": "realtext-0-1024", "arm": "mapped", "prompt_tokens": 1024, "input_ids_sha256": digest(ids),
           "status": "error"}
    (directory / "request.json").write_text(json.dumps(raw))
    assert len(collect({"online_root": str(tmp_path)})[0]) == 1
    raw["input_ids_sha256"] = "bad"
    (directory / "request.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Frozen plan"):
        collect({"online_root": str(tmp_path)})
    with pytest.raises(ValueError, match="Receipt identity"):
        normalize({**raw, "status": "ok"}, run="r", arm="mapped", deployment="d", source="x")


def test_archive_extract_ignores_links_traversal_and_tensors(tmp_path):
    import io
    import tarfile

    from scripts.inkling_latency_report import extract_native_archive

    archive = tmp_path / "native.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for name in ("small/config.json", "../config.json", "small/large.pt"):
            member = tarfile.TarInfo(name)
            member.size = 2
            bundle.addfile(member, io.BytesIO(b"{}"))
        link = tarfile.TarInfo("small/attempts.jsonl")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        bundle.addfile(link)
    extract_native_archive(archive, tmp_path / "out")
    assert (tmp_path / "out/small/config.json").read_text() == "{}"
    assert not (tmp_path / "config.json").exists()
    assert not (tmp_path / "out/small/large.pt").exists()
    assert not (tmp_path / "out/small/attempts.jsonl").exists()


def test_predeclared_paired_control_is_unattempted_before_service_start(tmp_path):
    (tmp_path / "plans").mkdir()
    (tmp_path / "plans/daytime-1024.json").write_text(json.dumps({"items": [
        {"uid": "realtext-2-1024", "boundary": {"input_ids": [1] * 1024}}]}))
    report = reduce(*collect({"online_root": str(tmp_path), "paired_profiles": ["daytime-1024"]}))
    control = next(row for row in report["per_length"] if row["arm"] == "native-small")
    assert control["unattempted_ids"] == ["realtext-2-1024"]
    assert control["attempts"] == 0
