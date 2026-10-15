"""Local synthetic operator tests; no SSH, GPU, model weights or NQ corpus."""

import fcntl
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import operate_native_lily as op
import test_harness as fixtures

HERE = Path(__file__).parent


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return op.sha(path)


@pytest.fixture
def deployed(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    root.mkdir()
    (root / "runs").mkdir()
    monkeypatch.setattr(op, "ROOT", str(root))
    archive = tmp_path / "package.tar"
    prepared = op.package(HERE, archive)
    bundle = root / op.DEPLOYMENT_NAME
    op.install(
        archive, prepared["archive_sha256"], prepared["deployment_sha256"], bundle
    )
    return root, bundle, prepared


def binding(root, deployment_sha):
    return dict(
        version=op.VERSION,
        root=str(root),
        production_dir=str(root / "src-v007"),
        source_path=op.SOURCE,
        target_path=op.TARGET,
        deployment_sha256=deployment_sha,
        hard_seconds=2700,
        max_rss=64 * 1024**3,
        target_device="cuda:1",
        cuda_visible_devices="0,1",
        case_count=48,
        source_weights_loaded=False,
        manifest_sha256=op.MANIFEST_SHA,
        native_development_plan_sha256=op.PLAN_SHA,
    )


def cpu_rows():
    return [
        dict(id=f"{b}:{i}", budget=b, token_sha256="a" * 64)
        for b in (16384, 32768)
        for i in range(24)
    ]


def cpu_receipts(
    directory, binding_sha="b" * 64, deployment_sha="d" * 64, manifest_sha="m" * 64
):
    values = dict(
        bindings_sha256=binding_sha,
        deployment_sha256=deployment_sha,
        manifest_sha256=manifest_sha,
        native_development_plan_sha256=op.PLAN_SHA,
    )
    save(directory / "supervisor-status.json", dict(stage="completed", returncode=0))
    save(
        directory / "result/worker-receipt.json",
        dict(status="completed", mode="cpu-preflight", **values),
    )
    path = directory / "result/cpu-preflight.json"
    save(
        path,
        dict(
            passed=True,
            models_loaded=False,
            source_weights_loaded=False,
            cuda_initialized=False,
            rows=cpu_rows(),
            **values,
        ),
    )
    return path


def test_packaging_exact_reviewed_reuse_and_fresh_install(deployed, tmp_path):
    root, bundle, prepared = deployed
    assert (
        op.verify_deployment(bundle, prepared["deployment_sha256"])
        == prepared["manifest"]
    )
    gradient, base, metadata = op.helpers(bundle)
    assert op.sha(bundle / "reviewed_gradient.py") == op.GRADIENT_SHA
    assert (
        gradient.HARD_SECONDS == 1800
    )  # Original unchanged; our invocation explicitly supplies2700.
    assert metadata["base_sha256"] == op.BASE_SHA and callable(base["acquire_locks"])
    assert metadata["native_binding_sha256"] == op.FINGERPRINT_SHA
    with pytest.raises(FileExistsError):
        op.install(
            tmp_path / "package.tar",
            prepared["archive_sha256"],
            prepared["deployment_sha256"],
            bundle,
        )
    (bundle / "harness.py").write_text("changed")
    with pytest.raises(ValueError, match="deployed file changed"):
        op.verify_deployment(bundle, prepared["deployment_sha256"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_device", "cuda:0"),
        ("cuda_visible_devices", "1,0"),
        ("hard_seconds", 2701),
        ("max_rss", 65 * 1024**3),
        ("case_count", 47),
        ("source_weights_loaded", True),
        ("source_path", "different"),
        ("deployment_sha256", "different"),
    ],
)
def test_binding_placement_caps_and_identity_refused(deployed, field, value):
    root, _, prepared = deployed
    row = binding(root, prepared["deployment_sha256"])
    row[field] = value
    with pytest.raises(ValueError, match="identity/placement/limits"):
        op.validate_binding_shape(row, prepared["deployment_sha256"])


@pytest.mark.parametrize(
    "damage",
    [
        "pending",
        "wrong_binding",
        "wrong_deployment",
        "wrong_manifest",
        "weights",
        "cuda",
        "missing_case",
        "duplicate_case",
        "bad_budget",
        "failed_worker",
        "changed_bytes",
    ],
)
def test_cpu_gate_rejects_incomplete_or_unbound_evidence(tmp_path, damage):
    path = cpu_receipts(tmp_path)
    expected = op.sha(path)
    if damage == "pending":
        save(
            tmp_path / "supervisor-status.json", dict(stage="running", returncode=None)
        )
    elif damage == "failed_worker":
        row = json.loads((tmp_path / "result/worker-receipt.json").read_text())
        row["status"] = "failed"
        save(tmp_path / "result/worker-receipt.json", row)
    else:
        row = json.loads(path.read_text())
        if damage == "wrong_binding":
            row["bindings_sha256"] = "wrong"
        elif damage == "wrong_deployment":
            row["deployment_sha256"] = "wrong"
        elif damage == "wrong_manifest":
            row["manifest_sha256"] = "wrong"
        elif damage == "weights":
            row["models_loaded"] = True
        elif damage == "cuda":
            row["cuda_initialized"] = True
        elif damage == "missing_case":
            row["rows"].pop()
        elif damage == "duplicate_case":
            row["rows"][-1] = row["rows"][0]
        elif damage == "bad_budget":
            row["rows"][0]["budget"] = 2048
        else:
            row["unbound_extra"] = "changed"
        save(path, row)
    with pytest.raises(ValueError):
        op.validate_cpu_receipt(
            tmp_path,
            "b" * 64,
            "d" * 64,
            "m" * 64,
            expected if damage == "changed_bytes" else None,
        )


def fake_admission(deployed, monkeypatch, busy=False, held=False):
    root, bundle, prepared = deployed
    gradient, base, metadata = op.helpers(bundle)
    calls = []
    descriptors = []

    def acquire(paths):
        calls.append(("locks", list(map(str, paths))))
        if held:
            raise BlockingIOError("shared lock held")
        for i in range(4):
            p = root / f"fixture-lock-{i}"
            p.touch()
            descriptors.append(os.open(p, os.O_RDWR))
        return descriptors[:]

    def idle():
        calls.append(("idle",))
        if busy:
            raise RuntimeError("GPU compute processes present; refusing admission")
        return dict(gpus={0: "fixed0", 1: "fixed1"}, compute_processes=[])

    def spawn(command, **kwargs):
        calls.append(("spawn", command, kwargs))
        for fd in kwargs["pass_fds"]:
            os.fstat(fd)
        return SimpleNamespace(pid=54321)

    monkeypatch.setattr(
        op,
        "helpers",
        lambda _: (
            gradient,
            dict(acquire_locks=acquire, verify_empty_gpus=idle),
            metadata,
        ),
    )
    monkeypatch.setattr(gradient, "mem_available", lambda: 64 * 1024**3)
    monkeypatch.setattr(op.subprocess, "Popen", spawn)
    row = binding(root, prepared["deployment_sha256"])
    path = root / "binding.json"
    digest = save(path, row)
    cpu = root / "cpu"
    cpu_receipts(cpu, digest, prepared["deployment_sha256"], row["manifest_sha256"])
    return path, digest, cpu, calls, descriptors


def test_gpu_admission_inherits_four_locks_and_fixed_visibility(deployed, monkeypatch):
    root, bundle, prepared = deployed
    path, digest, cpu, calls, descriptors = fake_admission(deployed, monkeypatch)
    receipt = op.admit(
        bundle,
        prepared["deployment_sha256"],
        "gpu",
        path,
        digest,
        "nq-native-v001-lily-gpu-fixture",
        cpu,
    )
    assert (
        receipt["stage"] == "supervisor-started" and receipt["supervisor_pid"] == 54321
    )
    assert calls[0][1] == [
        str(root / "campaign-supervisor.lock"),
        str(root / "source64-resource.lock"),
        "/tmp/onetriangle-gpu-0.lock",
        "/tmp/onetriangle-gpu-1.lock",
    ]
    assert calls[1] == ("idle",)
    assert (
        calls[2][2]["pass_fds"] == tuple(descriptors)
        and calls[2][2]["start_new_session"] is True
    )
    assert receipt["hard_seconds"] == 2700 and receipt["max_rss"] == 64 * 1024**3
    assert "--cpu-sha256" in receipt["worker_command"]
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)
    with pytest.raises(FileExistsError):
        op.admit(
            bundle,
            prepared["deployment_sha256"],
            "gpu",
            path,
            digest,
            "nq-native-v001-lily-gpu-second",
            cpu,
        )
    assert sum(c[0] == "spawn" for c in calls) == 1


@pytest.mark.parametrize("busy,held", [(True, False), (False, True)])
def test_busy_gpu_or_held_lock_refuses_without_queue_or_spawn(
    deployed, monkeypatch, busy, held
):
    root, bundle, prepared = deployed
    path, digest, cpu, calls, descriptors = fake_admission(
        deployed, monkeypatch, busy, held
    )
    with pytest.raises((RuntimeError, BlockingIOError)):
        op.admit(
            bundle,
            prepared["deployment_sha256"],
            "gpu",
            path,
            digest,
            "nq-native-v001-lily-gpu-refused",
            cpu,
        )
    assert not any(c[0] == "spawn" for c in calls)
    assert (root / (op.DEPLOYMENT_NAME + "-gpu-intent.json")).exists()
    receipt = json.loads(
        (root / "runs/nq-native-v001-lily-gpu-refused/launch-receipt.json").read_text()
    )
    assert receipt["stage"] == "admission-failed"
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_cpu_admission_does_not_touch_gpu_and_has_separate_intent(
    deployed, monkeypatch
):
    root, bundle, prepared = deployed
    path, digest, _, calls, _ = fake_admission(deployed, monkeypatch)
    receipt = op.admit(
        bundle,
        prepared["deployment_sha256"],
        "cpu-preflight",
        path,
        digest,
        "nq-native-v001-lily-cpu-preflight-fixture",
    )
    assert [c[0] for c in calls] == ["spawn"]
    assert receipt["stage"] == "supervisor-started"
    assert (root / (op.DEPLOYMENT_NAME + "-cpu-preflight-intent.json")).exists()
    assert not (root / (op.DEPLOYMENT_NAME + "-gpu-intent.json")).exists()


def test_actual_reviewed_helpers_refuse_busy_uuid_and_held_lock(deployed, tmp_path):
    _, bundle, _ = deployed
    _, base, _ = op.helpers(bundle)
    uuids = base["UUIDS"]

    def output(command, **kwargs):
        if "--query-gpu=index,uuid" in command:
            return "\n".join(f"{i}, {v}" for i, v in enumerate(uuids))
        return uuids[0] + ",12345\n"

    with pytest.raises(RuntimeError, match="compute processes"):
        base["verify_empty_gpus"](output)
    with pytest.raises(RuntimeError, match="identity"):
        base["verify_empty_gpus"](lambda *a, **k: "0, wrong-uuid\n")
    lock = tmp_path / "held.lock"
    lock.touch()
    with lock.open("r+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            base["acquire_locks"]([lock])


@pytest.mark.parametrize("kind", ["complete", "timeout", "rss"])
def test_reviewed_external_supervisor_preserves_partial_artifacts(
    deployed, tmp_path, kind
):
    _, bundle, _ = deployed
    gradient, _, _ = op.helpers(bundle)
    output = tmp_path / kind
    output.mkdir()
    code = (
        'import os,time; from pathlib import Path; assert os.environ["CUDA_VISIBLE_DEVICES"]==""; Path("'
        + str(output / "partial")
        + '").write_text("kept"); '
        + ('print("completed")' if kind == "complete" else "time.sleep(10)")
    )
    seconds = 2 if kind != "timeout" else 0.3

    def rss(_):
        return op.MAX_RSS + 1 if kind == "rss" and (output / "partial").exists() else 0

    status = gradient.supervise(
        output,
        [],
        [sys.executable, "-c", code],
        "cpu-preflight",
        seconds=seconds,
        rss_limit=op.MAX_RSS,
        poll=0.02,
        rss_reader=rss,
    )
    assert (output / "partial").read_text() == "kept"
    assert status["stage"] == ("completed" if kind == "complete" else "failed")
    if kind != "complete":
        assert status["reason"] == (
            "hard-wall-timeout" if kind == "timeout" else "worker-group-rss-limit"
        )


def export_fixture(root):
    directory = root / "export/bundle"
    directory.mkdir(parents=True)
    path, digest = fixtures.bundle(directory)
    status = dict(
        status="complete",
        manifest_sha256=digest,
        cases=48,
        split="dev",
        cohort="strict_support",
        input_unchanged_verified=True,
        final_model_cases_emitted=False,
        model_outcomes_seen=False,
        approval_synthesized=False,
    )
    save(directory / "export-status.json", status)
    save(
        directory.parent / "worker-status.json",
        dict(status, protocol_sha256="p", inputs_sha256="i"),
    )
    save(
        directory.parent / "supervisor-status.json",
        dict(status="complete", returncode=0, protocol_sha256="p", inputs_sha256="i"),
    )
    return path, digest


def test_cpu_worker_end_to_end_synthetic_48_with_real_harness_framing(
    deployed, monkeypatch
):
    import harness
    import transformers

    root, bundle, prepared = deployed
    manifest_path, manifest_sha = export_fixture(root)
    target_dir = root / "target-snapshot" / op.TARGET_REVISION
    target_dir.mkdir(parents=True)
    (target_dir / "tekken.json").write_text("synthetic tokenizer fixture")
    monkeypatch.setattr(op, "TARGET", str(target_dir))
    monkeypatch.setattr(op, "MANIFEST_SHA", manifest_sha)
    row = binding(root, prepared["deployment_sha256"])
    _, _, receipts = op.exported_manifest(manifest_path, manifest_sha, fixtures.bound)
    row.update(
        manifest_path=str(manifest_path),
        manifest_sha256=manifest_sha,
        export_receipts=receipts,
        source_files_sha256=fixtures.bound.SOURCE_FILES,
        scoring_files_sha256=fixtures.bound.SCORING_FILES,
        target_files={"tekken.json": op.sha(target_dir / "tekken.json")},
    )
    path = root / "binding.json"
    digest = save(path, row)
    models = []

    class Loader:
        @staticmethod
        def from_pretrained(path, **kwargs):
            value = fixtures.Tokenizer()
            value.name_or_path = "" if path == op.TARGET else path
            if path == op.TARGET:
                value._tokenizer_path = Path(path) / "tekken.json"
            return value

    monkeypatch.setattr(transformers, "AutoTokenizer", Loader)
    monkeypatch.setattr(transformers, "MistralCommonBackend", Loader, raising=False)
    monkeypatch.setattr(
        transformers,
        "AutoConfig",
        SimpleNamespace(
            from_pretrained=lambda *a, **k: SimpleNamespace(
                max_position_embeddings=40960
            )
        ),
    )
    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText,
        "from_pretrained",
        lambda *a, **k: models.append("forbidden"),
    )
    runtime = fixtures.runtime()
    monkeypatch.setattr(
        harness,
        "components",
        lambda *a: dict(
            chat_protocol=SimpleNamespace(
                ChatProtocol=SimpleNamespace(build=lambda t: fixtures.Protocol())
            ),
            tokenization=SimpleNamespace(encode_with_offsets=runtime["encode"]),
            prompt=runtime["prompt"],
            projection=fixtures.projection,
            fixed_decision=fixtures.scoring,
        ),
    )
    verification = []
    monkeypatch.setattr(
        op, "verify_assets", lambda *a: verification.append("assets-before-tokenizer")
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    output = root / "cpu/result"
    output.parent.mkdir()
    result = op.run_worker(
        bundle, prepared["deployment_sha256"], "cpu-preflight", path, digest, output
    )
    assert result["status"] == "completed" and result["models_loaded"] is False
    assert verification == ["assets-before-tokenizer"] and models == []
    preflight = json.loads((output / "cpu-preflight.json").read_text())
    assert len(preflight["rows"]) == 48 and preflight["cuda_initialized"] is False
    save(
        output.parent / "supervisor-status.json", dict(stage="completed", returncode=0)
    )
    op.validate_cpu_receipt(
        output.parent, digest, prepared["deployment_sha256"], manifest_sha
    )
    save(manifest_path.parent.parent / "supervisor-status.json", dict(status="failed"))
    with pytest.raises(ValueError, match="did not complete"):
        op.exported_manifest(manifest_path, manifest_sha, fixtures.bound)


def test_worker_failure_receipt_precedes_model_loading(deployed, monkeypatch):
    root, bundle, prepared = deployed
    path = root / "binding.json"
    digest = save(path, binding(root, prepared["deployment_sha256"]))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def changed(*args):
        raise ValueError("target asset changed")

    monkeypatch.setattr(op, "verify_assets", changed)
    with pytest.raises(ValueError, match="target asset changed"):
        op.run_worker(
            bundle,
            prepared["deployment_sha256"],
            "cpu-preflight",
            path,
            digest,
            root / "result",
        )
    receipt = json.loads((root / "result/worker-receipt.json").read_text())
    assert receipt["status"] == "failed" and receipt["models_loaded"] is False


@pytest.mark.parametrize(
    "damage", [None, "prior", "runtime", "source", "target", "code"]
)
def test_actual_asset_byte_checks_before_any_model_load(deployed, monkeypatch, damage):
    import torch
    import transformers

    root, bundle, _ = deployed
    gradient, base, metadata = op.helpers(bundle)
    metadata = dict(
        metadata,
        fingerprint_source="def runtime_fingerprint(): return {'fixture': True}",
    )
    monkeypatch.setattr(op, "helpers", lambda _: (gradient, base, metadata))
    interpreter = root / "runtime/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    for name in ("source", "target"):
        folder = root / name
        folder.mkdir()
        save(folder / "config.json", {})
        (folder / "model.safetensors").write_bytes(
            b"synthetic bytes; never parsed as model weights"
        )
    monkeypatch.setattr(op, "SOURCE", str(root / "source"))
    monkeypatch.setattr(op, "TARGET", str(root / "target"))
    runtime_file = root / "fixture_runtime.py"
    runtime_file.write_text("# fixture")
    code = root / "src-v007"
    code.mkdir()
    (code / "modeling.py").write_text("# fixture")
    target_receipt = root / "target-path.json"
    save(target_receipt, dict(path=op.TARGET, revision=op.TARGET_REVISION))
    row = dict(
        source_path=op.SOURCE,
        target_path=op.TARGET,
        source_files=gradient.snapshot_files(op.SOURCE),
        target_files=gradient.snapshot_files(op.TARGET),
        python_sha256=op.sha(sys.executable),
        torch_version=str(torch.__version__),
        transformers_version=transformers.__version__,
        runtime_files={str(runtime_file): op.sha(runtime_file)},
        runtime_fingerprint=dict(fixture=True),
        target_path_json_sha256=op.sha(target_receipt),
        production_dir=str(code),
        source_files_sha256={"modeling.py": op.sha(code / "modeling.py")},
    )
    prior = root / "prior.json"
    digest = save(prior, row)
    row["prior_asset_binding"] = dict(path=str(prior), sha256=digest)
    if damage == "prior":
        row["torch_version"] = "changed"
    elif damage == "runtime":
        runtime_file.write_text("changed")
    elif damage == "source":
        (root / "source/model.safetensors").write_text("changed")
    elif damage == "target":
        (root / "target/config.json").write_text("changed")
    elif damage == "code":
        (code / "modeling.py").write_text("changed")
    if damage:
        with pytest.raises(ValueError):
            op.verify_assets(row, bundle)
    else:
        op.verify_assets(row, bundle)


def test_supervisor_entry_explicitly_passes_45minute_and_64gib_caps(
    monkeypatch, tmp_path
):
    captured = {}
    monkeypatch.setattr(op, "verify_deployment", lambda *a: None)

    def run(*args, **kwargs):
        captured.update(kwargs)
        return dict(stage="completed")

    monkeypatch.setattr(
        op, "helpers", lambda *a: (SimpleNamespace(supervise=run), {}, {})
    )
    op.main(
        [
            "_supervise",
            "--directory",
            str(tmp_path),
            "--descriptors",
            "[]",
            "--command",
            '["fixture"]',
            "--mode",
            "cpu-preflight",
            "--deployment-sha256",
            "fixture",
        ]
    )
    assert captured == dict(seconds=2700, rss_limit=64 * 1024**3)


@pytest.mark.parametrize("original_name", ["", "pinned"])
def test_missing_mistral_metadata_filled_only_after_selected_asset_proof(
    tmp_path, monkeypatch, original_name
):
    target_dir = tmp_path / op.TARGET_REVISION
    target_dir.mkdir()
    asset = target_dir / "tekken.json"
    asset.write_bytes(b"exact pinned asset")
    monkeypatch.setattr(op, "TARGET", str(target_dir))
    source = SimpleNamespace(name_or_path=op.SOURCE)
    target = SimpleNamespace(
        name_or_path="" if not original_name else op.TARGET, _tokenizer_path=asset
    )
    binding = dict(
        source_path=op.SOURCE,
        target_path=op.TARGET,
        target_files={"tekken.json": op.sha(asset)},
    )
    receipt = op.certify_tokenizer_identity(source, target, binding)
    assert target.name_or_path == op.TARGET and target._tokenizer_path == asset
    assert asset.read_bytes() == b"exact pinned asset"
    assert (
        receipt["target_loaded_file_sha256"] == binding["target_files"]["tekken.json"]
    )
    assert receipt["target_original_name_or_path"] == (
        "" if not original_name else op.TARGET
    )
    assert receipt["metadata_only_annotation"] == (not original_name)


@pytest.mark.parametrize(
    "damage",
    [
        "source_wrong_parent",
        "source_wrong_revision",
        "target_wrong_revision",
        "target_other_file",
        "target_conflicting_metadata",
        "target_missing_provenance",
        "binding_wrong_path",
        "missing_asset_hash",
        "changed_bytes",
    ],
)
def test_tokenizer_snapshot_identity_rejects_wrong_paths_revisions_or_bytes(
    tmp_path, monkeypatch, damage
):
    target_dir = tmp_path / op.TARGET_REVISION
    target_dir.mkdir()
    asset = target_dir / "tekken.json"
    asset.write_bytes(b"exact pinned asset")
    monkeypatch.setattr(op, "TARGET", str(target_dir))
    source = SimpleNamespace(name_or_path=op.SOURCE)
    target = SimpleNamespace(name_or_path="", _tokenizer_path=asset)
    binding = dict(
        source_path=op.SOURCE,
        target_path=op.TARGET,
        target_files={"tekken.json": op.sha(asset)},
    )
    if damage == "source_wrong_parent":
        source.name_or_path = "/another/snapshot/" + op.SOURCE_REVISION
    elif damage == "source_wrong_revision":
        source.name_or_path = op.SOURCE.replace(op.SOURCE_REVISION, "wrong")
    elif damage == "target_wrong_revision":
        target._tokenizer_path = tmp_path / "wrong" / "tekken.json"
    elif damage == "target_other_file":
        target._tokenizer_path = target_dir / "tokenizer.json"
    elif damage == "target_conflicting_metadata":
        target.name_or_path = "/another/" + op.TARGET_REVISION
    elif damage == "target_missing_provenance":
        del target._tokenizer_path
    elif damage == "binding_wrong_path":
        binding["target_path"] = "/another/" + op.TARGET_REVISION
    elif damage == "missing_asset_hash":
        binding["target_files"] = {}
    else:
        asset.write_bytes(b"changed bytes")
    original_name = target.name_or_path
    with pytest.raises(ValueError):
        op.certify_tokenizer_identity(source, target, binding)
    assert target.name_or_path == original_name


def test_v002_cpu_stage_preserves_v001_deployment_and_failed_intent(
    deployed, monkeypatch
):
    root, bundle, prepared = deployed
    assert op.DEPLOYMENT_NAME == "nq-native-operator-v002"
    assert op.VERSION == "nq-native-candidate-v001"
    old_directory = root / "nq-native-operator-v001"
    old_directory.mkdir()
    old_payload = old_directory / "unchanged"
    old_payload.write_bytes(b"old immutable deployment")
    old_intent = root / (op.VERSION + "-cpu-preflight-intent.json")
    save(old_intent, dict(stage="admission-failed", deployment_sha256="old"))
    prior = {str(p): op.sha(p) for p in (old_payload, old_intent)}
    path, digest, _, calls, _ = fake_admission(deployed, monkeypatch)
    result = op.admit(
        bundle,
        prepared["deployment_sha256"],
        "cpu-preflight",
        path,
        digest,
        "nq-native-v001-lily-cpu-preflight-v002-fixture",
    )
    assert result["stage"] == "supervisor-started"
    new_intent = root / (op.DEPLOYMENT_NAME + "-cpu-preflight-intent.json")
    assert (
        json.loads(new_intent.read_text())["deployment_sha256"]
        == prepared["deployment_sha256"]
    )
    assert {str(p): op.sha(p) for p in (old_payload, old_intent)} == prior
    assert len(calls) == 1 and calls[0][0] == "spawn"


@pytest.mark.parametrize("old_evidence", ["binding", "cpu_receipt"])
def test_v002_refuses_cross_deployment_bindings_and_cpu_receipts(
    deployed, monkeypatch, old_evidence
):
    root, bundle, prepared = deployed
    path, digest, cpu, calls, _ = fake_admission(deployed, monkeypatch)
    if old_evidence == "binding":
        row = json.loads(path.read_text())
        row["deployment_sha256"] = "old-v001-deployment"
        digest = save(path, row)
    else:
        for file in (
            cpu / "result/worker-receipt.json",
            cpu / "result/cpu-preflight.json",
        ):
            row = json.loads(file.read_text())
            row["deployment_sha256"] = "old-v001-deployment"
            save(file, row)
    with pytest.raises(ValueError):
        op.admit(
            bundle,
            prepared["deployment_sha256"],
            "gpu",
            path,
            digest,
            "nq-native-v001-lily-gpu-v002-cross-version",
            cpu,
        )
    assert calls == []  # Refuse before touching GPU locks or processes.
