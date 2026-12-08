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
