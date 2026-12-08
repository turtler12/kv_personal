import io
import json

import pytest

from scripts import inkling_linked_screen as screen


def test_runtime_bundle_has_only_original_inputs_and_predicted_geometry(monkeypatch):
    from kvt_vllm import inkling_linked_evidence as linked

    job = dict(uid="original", boundary=dict(input_ids=[1, 2, 3]))
    plan = dict(items=[job])
    monkeypatch.setattr(screen, "jobs", lambda p, window: {"original": job})
    seen = []

    def select(value, tokenizer):
        seen.append(value)
        return dict(
            selective=dict(donor_input_ids=[1, 3]),
            boundary=dict(input_ids=[1, 9, 3]),
            replay=dict(compressed_input_ids=[1, 3]),
            memory=dict(native_evidence_spans=[[1, 2]]),
        )

    monkeypatch.setattr(linked, "select", select)
    bundle = screen.freeze_bundle(dict(plan=plan, references="must never reach selector"), object())
    assert seen == [job] and bundle["plan"] is plan
    assert set(bundle) == {"plan", "freeze", "windows"} and bundle["windows"] == [65536]
    assert bundle["freeze"]["original"] == dict(
        donor=screen.digest([1, 3]), receiver=screen.digest([1, 9, 3]), control=screen.digest([1, 3]), spans=[[1, 2]]
    )


def test_baseline_copy_rejects_mutated_source_before_any_model_work(tmp_path, monkeypatch):
    preliminary, original, output = [tmp_path / n for n in ("preliminary", "original", "output")]
    preliminary.mkdir()
    original.mkdir()
    (original / "native.json").write_text('{"immutable":true}')
    screen.save(preliminary / "source-hashes.json", {"native.json": screen.sha(original / "native.json")})
    screen.save(preliminary / "paired.jsonl", {"fixture": True})
    receipt = dict(
        readback_verified=True,
        preliminary=True,
        files={n: screen.sha(preliminary / n) for n in ("source-hashes.json", "paired.jsonl")},
    )
    screen.save(preliminary / "verified.json", receipt)
    receipt_sha = screen.sha(preliminary / "verified.json")
    screen.copy_baseline(preliminary, original, output, receipt_sha)
    assert screen.sha(output / "source/native.json") == screen.sha(original / "native.json")
    (original / "native.json").write_text('{"immutable":false}')
    with pytest.raises(ValueError, match="original native evidence"):
        screen.copy_baseline(preliminary, original, output, receipt_sha)


def test_failed_cpu_audit_never_acquires_gpu_or_launches(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "cpu_stage", lambda *a: (_ for _ in ()).throw(ValueError("audit")))
    monkeypatch.setattr(screen, "acquire", lambda *a: pytest.fail("lease before valid native controls"))
    monkeypatch.setattr(screen, "run_profile", lambda *a: pytest.fail("model before valid native controls"))
    with pytest.raises(ValueError, match="audit"):
        screen.run(dict(output=str(tmp_path)))


def test_private_archive_keeps_baseline_receipt_and_raw_metrics(tmp_path, monkeypatch):
    import tarfile

    (tmp_path / "baseline").mkdir()
    screen.save(tmp_path / "baseline/verified.json", dict(readback_verified=True))
    (tmp_path / "baseline/raw.metrics.gz").write_bytes(b"fixture-compressed-bytes")
    (tmp_path / "code").mkdir()
    screen.save(tmp_path / "code/not-evidence.json", dict(code=True))
    calls = []
    monkeypatch.setattr(screen.sp, "run", lambda command, **kwargs: calls.append(command))

    class Download:
        def __enter__(self):
            self.stdout = io.BytesIO((tmp_path / "linked-evidence.tar.gz").read_bytes())
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(screen.sp, "Popen", lambda *a, **k: Download())
    screen.publish(dict(archive="r2:private/linked", source_revision="pin", profiles=[{"length": 65536}]), tmp_path)
    with tarfile.open(tmp_path / "linked-evidence.tar.gz") as tf:
        assert set(tf.getnames()) == {"baseline/verified.json", "baseline/raw.metrics.gz"}
    receipt = json.loads((tmp_path / "verified.json").read_text())
    assert receipt["readback_verified"] and not receipt["confirmation_release_authority"]
    assert calls[-1][-1] == "r2:private/linked/verified.json"


def test_timing_uses_actual_rank_load_identities_without_inventing_raw_fields():
    identity = dict(model_revision="real-small", world=8)
    deployment = dict(small=dict(identity=identity, deployment_sha256="service"))
    raw = dict(terminal=dict(load_receipts=[dict(rank=r, identity=identity) for r in range(8)]))
    view = screen.receiver_proof_view(raw, deployment, timing=True)
    assert view["terminal"]["identity"] == identity
    assert "identity" not in raw["terminal"] and "deployment_sha256" not in raw["terminal"]
    raw["terminal"]["load_receipts"][3]["identity"] = dict(identity, model_revision="foreign")
    with pytest.raises(ValueError, match="load identity"):
        screen.receiver_proof_view(raw, deployment, timing=True)
