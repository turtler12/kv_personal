import json
from pathlib import Path

import pytest

from scripts import inkling_compact_timing_publish as p


def run(tmp_path, backend, status="complete"):
    root = tmp_path / backend
    profile = root / "profiles/32768"
    profile.mkdir(parents=True)
    p.save(root / "config.json", {"profiles": [{"length": 32768}, {"length": 65536}]})
    p.save(profile / "outcome.json", {"status": status, "error": "capacity" if status == "error" else None})
    return root, profile


def sample(profile, uid, arm, *, ttft=10, token=7, deployment="same", prompt="same"):
    row = dict(uid=uid, arm=arm, status="ok", nonce=uid + arm, client_ttft_ms=ttft,
               original_input_ids_sha256=prompt, compact_input_ids_sha256="compact",
               deployment_sha256=deployment, prefill_to_logits_ms=8, pure_engine_prefill_ms=None,
               token_ids=[token], memory={"bins": [[12, 32767]], "native_evidence_spans": [[20, 40]]})
    p.save(profile / "measurements" / (uid + arm + ".json"), row)


def test_export_excludes_tensor_and_credentials_and_verifies_hashes(tmp_path):
    root, profile = run(tmp_path, "file-staged")
    (profile / "store").mkdir()
    (profile / "store/huge.pt").write_bytes(b"never-export")
    (profile / "credential.key").write_text("never-export")
    (profile / "mini.log").write_text("measured startup")
    config = dict(export=str(tmp_path / "export"), runs={"file-staged": str(root)})
    result = p.export_completed(config)
    manifest = p.verify_export(Path(result[0]))
    assert set(manifest["files"]) == {"config.json", "profile/outcome.json", "profile/mini.log"}
    assert result == p.export_completed(config)
    (Path(result[0]) / "profile/mini.log").write_text("changed")
    with pytest.raises(ValueError, match="bytes differ"):
        p.verify_export(Path(result[0]))


def test_failed_baseline_still_reports_real_fast_sample_and_missing_comparison(tmp_path):
    old, _ = run(tmp_path, "file-staged", "error")
    new, profile = run(tmp_path, "gpu-pooled")
    sample(profile, "realtext-0-32768", "native-small", ttft=2)
    sample(profile, "realtext-0-32768", "compact-wide", ttft=10)
    roots = p.export_completed(dict(export=str(tmp_path / "export"), runs={"file-staged": str(old), "gpu-pooled": str(new)}))
    report = p.reduce_profiles(roots)
    assert len(report["samples"]) == 2
    assert report["paired"][0]["native_over_compact_client_ttft"] == 0.2
    assert report["backend_comparison"][0]["file_staged_client_ttft_ms"] is None
    assert report["backend_comparison"][0]["gpu_pooled_client_ttft_ms"] == 10
    assert report["backend_comparison"][0]["ratio"] is None
    arms = next(r for r in report["profiles"] if r["backend"] == "file-staged")["arms"]
    assert len(arms["compact-wide"]["unattempted_ids"]) == 3
    assert arms["compact-wide"]["metrics"]["pure_engine_prefill_ms"]["median"] is None
    assert len(report["uncompleted_profiles"]) == 2


def test_pair_refuses_different_prompt_or_deployment_and_reports_token_agreement(tmp_path):
    runs = {}
    for backend in ("file-staged", "gpu-pooled"):
        root, profile = run(tmp_path, backend)
        sample(profile, "realtext-0-32768", "native-small", deployment="other")
        sample(profile, "realtext-0-32768", "compact-wide")
        runs[backend] = str(root)
    roots = p.export_completed(dict(export=str(tmp_path / "export"), runs=runs))
    report = p.reduce_profiles(roots)
    assert all(row["native_over_compact_client_ttft"] is None for row in report["paired"])
    assert report["backend_comparison"][0]["first_token_agree"]
    assert report["backend_comparison"][0]["exact_prompt_and_evidence_agree"]


def test_completed_source_change_and_symlink_are_rejected(tmp_path):
    root, profile = run(tmp_path, "gpu-pooled")
    config = dict(export=str(tmp_path / "export"), runs={"gpu-pooled": str(root)})
    p.export_completed(config)
    p.save(profile / "outcome.json", {"status": "changed"})
    with pytest.raises(ValueError, match="outcome changed"):
        p.export_completed(config)
    other, profile = run(tmp_path, "file-staged")
    (profile / "secret.log").symlink_to(other / "config.json")
    with pytest.raises(ValueError, match="regular files"):
        p.export_completed(dict(export=str(tmp_path / "other-export"), runs={"file-staged": str(other)}))


def test_publisher_complete_marker_last_and_no_duplicate_upload(tmp_path, monkeypatch):
    root, profile = run(tmp_path, "gpu-pooled")
    sample(profile, "realtext-0-32768", "compact-wide")
    cache = tmp_path / "cache"
    p.export_completed(dict(export=str(cache), runs={"gpu-pooled": str(root)}))
    uploaded = []
    monkeypatch.setattr(p.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(p, "copy_and_verify", lambda source, remote: uploaded.append((str(source), remote)))
    config = dict(cache=str(cache), receipts=str(tmp_path / "receipts"), rsync_ssh="restricted-ssh",
                  primary="ubuntu@fixture", r2="r2:fixture/timing")
    assert p.publish_once(config) == 1
    profile_uploads = [r for r in uploaded if "/profiles/" in r[1]]
    assert profile_uploads[-1][1].endswith("/complete.json")
    assert uploaded[-1][1].endswith("/verified.json")
    uploaded.clear()
    p.publish_once(config)
    assert not uploaded
    receipt = json.loads((tmp_path / "receipts/latest.json").read_text())
    assert receipt["full_readback_verified"]


def test_export_combines_existing_32k_with_new_remaining_sweep(tmp_path):
    first, _ = run(tmp_path, "first")
    second, profile = run(tmp_path, "remaining")
    profile.rename(profile.with_name("65536"))
    config = dict(export=str(tmp_path / "export"), runs={"gpu-pooled": [str(first), str(second)]})
    roots = p.export_completed(config)
    assert {Path(path).name for path in roots} == {"32768", "65536"}
    report = p.reduce_profiles(roots)
    assert len(report["profiles"]) == 2 and not report["uncompleted_profiles"]


@pytest.mark.parametrize("backend", ["routed-questions", "parallel-head-routed", "bounded-selective-panel"])
def test_routed_development_is_not_forced_into_three_32k_ids(tmp_path, backend):
    root, profile = run(tmp_path, "routed")
    uids = [f"task{i}@first" for i in range(8)]
    p.save(profile / "measurements/deployment.json", {"ordered_uids": uids, "plan_sha256": "frozen-dev"})
    for uid in uids:
        sample(profile, uid, "native-small", ttft=20)
        sample(profile, uid, "routed", ttft=10)
        for arm in ("native-small", "routed"):
            path = profile / "measurements" / (uid + arm + ".json")
            row = json.loads(path.read_text())
            row["prompt_tokens"] = 777
            p.save(path, row)
    p.save(profile / "measurements/summary.json", {"complete_pairs": 8, "pairs": []})
    roots = p.export_completed(dict(export=str(tmp_path / "export"), runs={backend: str(root)}))
    report = p.reduce_profiles(roots)
    assert len(report["paired"]) == 8 and len(report["samples"]) == 16
    assert all(row["length"] == 777 and row["profile_capacity_tokens"] == 32768 for row in report["samples"])
    assert report["profiles"][0]["arms"]["routed"]["successful"] == 8
    assert report["profiles"][0]["arms"]["routed"]["metrics"]["client_ttft_ms"]["mean"] == 10
    assert all(not pair["production_speedup_claim_supported"] for pair in report["paired"])


def test_invalid_custom_routed_schema_preserves_raw_evidence(tmp_path):
    root, profile = run(tmp_path, "routed")
    sample(profile, "unexpected-development-id", "routed")
    roots = p.export_completed(dict(export=str(tmp_path / "export"), runs={"routed-questions": str(root)}))
    report = p.reduce_profiles(roots)
    assert len(report["samples"]) == 1 and not report["samples"][0]["validation_passed"]
    assert report["profiles"][0]["validation_errors"] and not report["paired"]


def test_stronger_standalone_reference_prevents_production_speedup_claim(tmp_path):
    root, profile = run(tmp_path, "gpu-pooled")
    sample(profile, "realtext-0-32768", "native-small", ttft=2000)
    sample(profile, "realtext-0-32768", "compact-wide", ttft=1000)
    roots = p.export_completed(dict(export=str(tmp_path / "export"), runs={"gpu-pooled": str(root)}))
    report = p.reduce_profiles(roots)
    reference = tmp_path / "native.jsonl"
    reference.write_text(json.dumps(dict(item_id="realtext-0-32768", input_ids_sha256="same", status="ok", ttft_ms=800,
                                        metrics={"engine_prefill_ms": 700})) + "\n")
    p.add_standalone(report, reference, expected_sha256=p.sha(reference))
    assert report["paired"][0]["native_over_compact_client_ttft"] == 2
    assert report["paired"][0]["native_control_scope"] == "co-resident native Small"
    external = report["standalone_native_reference"]["matched"][0]
    assert not external["beats_archived_standalone"] and not external["production_speedup_claim_supported"]
    assert external["archived_standalone_over_candidate_client_ttft"] == 0.8


def test_interrupted_reserved_case_is_not_claimed_unattempted(tmp_path):
    root, profile = run(tmp_path, "gpu-pooled", "error")
    p.save(profile / "measurements/case.intent.json", {"uid": "realtext-0-32768", "arm": "compact-wide"})
    roots = p.export_completed(dict(export=str(tmp_path / "export"), runs={"gpu-pooled": str(root)}))
    arm = p.reduce_profiles(roots)["profiles"][0]["arms"]["compact-wide"]
    assert arm["reserved_without_result_ids"] == ["realtext-0-32768"]
    assert arm["unattempted_count"] == 2 and arm["unrecorded_count"] == 3


def test_fresh_head_arena_publication_is_separate(tmp_path):
    root, profile = run(tmp_path, "fresh-head-arena")
    sample(profile, "realtext-0-32768", "native-small", ttft=2)
    sample(profile, "realtext-0-32768", "compact-wide", ttft=3)
    roots = p.export_completed(dict(export=str(tmp_path / "export"), runs={"fresh-head-arena": str(root)}))
    report = p.reduce_profiles(roots)
    assert report["profiles"][0]["backend"] == "fresh-head-arena"
    assert report["paired"][0]["native_over_compact_client_ttft"] == 2 / 3


def test_parallel_runtime_parity_does_not_invent_missing_baseline(tmp_path):
    root, profile = run(tmp_path, "parallel-head-wide")
    sample(profile, "realtext-0-32768", "compact-wide", ttft=3)
    roots = p.export_completed(dict(export=str(tmp_path / "export"), runs={"parallel-head-wide": str(root)}))
    parity = p.reduce_profiles(roots)["runtime_parity"][0]
    assert not parity["baseline_available"]
    assert parity["first_token_agree"] is None
    assert parity["all_reported_head_audits_bitwise_equal"] is None
