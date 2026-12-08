import hashlib
import io
import tarfile

import pytest

from scripts import inkling_anchor_speed_run as runner
from scripts import inkling_anchor_speed_verify as verifier


def archive_fixture(root, name="native.json", data=b"real-receipt", link=False):
    reference = root / "reference"
    raw = reference / "raw-evidence"
    raw.mkdir(parents=True)
    archive = raw / "evidence.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        entry = tarfile.TarInfo(name)
        entry.size = len(data)
        if link:
            entry.type = tarfile.SYMTYPE
            entry.linkname = "/outside"
        stream.addfile(entry, io.BytesIO(data))
    pin = hashlib.sha256(data).hexdigest()
    runner.save(reference / "source-hashes.json", {name: pin})
    runner.save(raw / "verified.json", dict(readback_verified=True, sha256=runner.sha(archive), files={name: pin}))
    return reference


def test_only_pinned_regular_reference_members_are_extracted(tmp_path):
    reference = archive_fixture(tmp_path)
    runner.extract_reference(reference, tmp_path / "out")
    assert (tmp_path / "out/native.json").read_bytes() == b"real-receipt"


@pytest.mark.parametrize("name,link", [("../escape", False), ("/absolute", False), ("native.json", True)])
def test_archive_paths_and_links_rejected(tmp_path, name, link):
    reference = archive_fixture(tmp_path, name=name, link=link)
    with pytest.raises(ValueError, match="unsafe"):
        runner.extract_reference(reference, tmp_path / "out")


def test_reference_byte_mutation_is_rejected(tmp_path):
    reference = archive_fixture(tmp_path)
    (reference / "raw-evidence/evidence.tar.gz").write_bytes(b"mutated")
    with pytest.raises(ValueError, match="unverified"):
        runner.extract_reference(reference, tmp_path / "out")


def test_failed_preparation_never_gets_gpu_lease(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "cpu", lambda *a: (_ for _ in ()).throw(ValueError("bad provenance")))
    monkeypatch.setattr(runner, "acquire", lambda *a: pytest.fail("GPU before preparation"))
    with pytest.raises(ValueError, match="provenance"):
        runner.run(dict(output=str(tmp_path)))


def test_phase_preserves_success_and_does_not_repeat_failed_requests(tmp_path, monkeypatch):
    runner.save(tmp_path / "preflight.json", {"frozen": True})
    leases = []

    def acquire(*args):
        lease = (tmp_path / "test.lock").open("a")
        leases.append(lease)
        return lease

    monkeypatch.setattr(runner, "acquire", acquire)
    calls = []
    runner.phase({}, tmp_path, "stock", lambda: calls.append(1))
    runner.phase({}, tmp_path, "stock", lambda: pytest.fail("duplicate successful request"))
    assert calls == [1] and leases[0].closed
    intent = runner.read(tmp_path / "stock-phase-intent.json")
    assert intent["preflight_sha256"] == runner.sha(tmp_path / "preflight.json")
    with pytest.raises(ValueError):
        runner.phase({}, tmp_path, "mapped", lambda: (_ for _ in ()).throw(ValueError("failed request")))
    with pytest.raises(RuntimeError, match="no repeat"):
        runner.phase({}, tmp_path, "mapped", lambda: pytest.fail("failed request repeated"))
    assert leases[-1].closed


def test_stock64_changes_only_scheduling_metadata():
    bundle = dict(
        plan=dict(
            plan_sha256="pin", items=[dict(uid="x", boundary=dict(input_ids=[1, 2], input_ids_sha256="original"))]
        )
    )
    adapted = runner.stock_bundle(bundle, 32768)
    assert "declared_window" not in bundle["plan"]["items"][0]
    assert adapted["plan"]["plan_sha256"] == "pin"
    assert adapted["plan"]["items"][0]["boundary"] == bundle["plan"]["items"][0]["boundary"]


def test_freeze_contains_only_actual_selector_geometry(monkeypatch):
    from kvt_vllm import inkling_linked_anchors as selector

    job = dict(uid="x", boundary=dict(input_ids=[1, 2]))
    monkeypatch.setattr(verifier, "jobs", lambda p, w: {"x": job})
    monkeypatch.setattr(
        selector,
        "select",
        lambda j, t: dict(
            selective=dict(donor_input_ids=[1]),
            boundary=dict(input_ids=[1, 9]),
            replay=dict(compressed_input_ids=[1, 2]),
            memory=dict(native_evidence_spans=[[1, 2]]),
        ),
    )
    frozen = verifier.freeze(dict(items=[job]), None, 131072)
    assert frozen["freeze"]["x"]["donor"] == verifier.digest([1])
    assert frozen["windows"] == [131072]


def test_original_dispatch_and_anchor_selector_are_charged_together(monkeypatch):
    from kvt_vllm import inkling_linked_anchor_runtime as runtime

    seen = []
    monkeypatch.setattr(runtime, "lexical_evidence", lambda *args: dict(ranking=[], ranges=[]))
    monkeypatch.setattr(runtime, "route", lambda *args: dict(route="transfer", reason="input-only"))
    monkeypatch.setattr(runtime, "select", lambda j, t: seen.append(j) or dict(selected=True))
    receipt = {}
    job = dict(boundary=dict(native_head_tokens=12, input_ids=list(range(20))), prefix_length=19)
    assert runtime.routed_selection(job, None, receipt) == dict(selected=True)
    assert seen == [job] and receipt["route"] == "transfer" and receipt["full_original_cpu_routing_ms"] >= 0


def test_atomic_freeze_rejects_changed_predeclaration(tmp_path):
    runner.save_frozen(tmp_path / "freeze.json", dict(ids=[1, 2]))
    runner.save_frozen(tmp_path / "freeze.json", dict(ids=[1, 2]))
    with pytest.raises(ValueError, match="immutable"):
        runner.save_frozen(tmp_path / "freeze.json", dict(ids=[2, 1]))


def test_publisher_checks_all_members_and_publishes_receipt_last(tmp_path, monkeypatch):
    from scripts import inkling_anchor_speed_publish as publisher

    payload = b'{"actual":true}'
    archive = tmp_path / "evidence.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        entry = tarfile.TarInfo("quality/summary.json")
        entry.size = len(payload)
        stream.addfile(entry, io.BytesIO(payload))
    runner.save(
        tmp_path / "export-complete.json",
        dict(
            files={"quality/summary.json": hashlib.sha256(payload).hexdigest()},
            archive_sha256=runner.sha(archive),
            window=131072,
        ),
    )
    calls = []
    monkeypatch.setattr(publisher, "copy_readback", lambda source, target: calls.append((source.name, target)))
    result = publisher.publish_cell(tmp_path, "r2:private/cell")
    assert result["readback_verified"] is True and result["window"] == 131072
    assert [c[0] for c in calls] == ["evidence.tar.gz", "complete.json"]
    assert (tmp_path / "publication.json").is_file()


def test_export_preserves_pinned_baseline_inspection_but_omits_live_environment(tmp_path):
    out = tmp_path / "131072"
    for name, value in [
        ("baseline/source/standalone/131072/mini/measurement-inspect.json", {"pinned_reference": True}),
        ("profiles/131072/measurement-inspect.json", {"live_environment": "omit"}),
        ("preflight.json", {"frozen": True}),
        ("status.json", {"stage": "complete"}),
    ]:
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        runner.save(path, value)
    (tmp_path / "code.tar.gz").write_bytes(b"code-pin")
    code = tmp_path / "code/scripts"
    code.mkdir(parents=True)
    (code / "inkling_anchor_speed_verify.py").write_text("verifier")
    runner.export(dict(output=str(tmp_path), export=str(tmp_path / "exports"), code=str(tmp_path / "code")), out)
    with tarfile.open(tmp_path / "exports/131072/evidence.tar.gz") as stream:
        assert "baseline/source/standalone/131072/mini/measurement-inspect.json" in stream.getnames()
        assert "profiles/131072/measurement-inspect.json" not in stream.getnames()
