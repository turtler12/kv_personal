import json

import pytest

from kvt_vllm.inkling_linked_evidence import POLICY
from scripts import inkling_linked_natural as n


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def gate_fixture(root, monkeypatch, scores=(1.0, 1.0, 1.0), native=(1.0, 1.0, 1.0), ratio=2.0):
    window = 131072
    bundle = dict(plan=dict(items=[dict(uid=str(i), declared_window=window) for i in range(3)]))
    monkeypatch.setattr(n, "verify_followup", lambda *a: None)
    monkeypatch.setattr(n, "ruler_jobs", lambda *a: {str(i): {} for i in range(3)})
    write(root / "runtime-only.json", bundle)
    write(root / "long6-freeze.json", {})
    write(
        root / "quality/summary.json",
        dict(
            n=3,
            declared_window=window,
            plan_sha256=n.RULER_PLAN,
            mapper_sha256=n.digest([POLICY, n.CHECKPOINT]),
            policy=POLICY,
        ),
    )
    rows = [
        dict(
            uid=str(i),
            answers=dict(small=dict(score=a), linked_mapped=dict(score=b)),
            stock_client_ttft_ms=100 * ratio,
            timing=dict(client_ttft_ms=100),
        )
        for i, (a, b) in enumerate(zip(native, scores, strict=True))
    ]
    (root / "quality/paired.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    names = ["runtime-only.json", "long6-freeze.json", "quality/summary.json", "quality/paired.jsonl"]
    write(
        root / "verified.json",
        dict(readback_verified=True, quality_complete=True, files={k: n.sha(root / k) for k in names}),
    )


@pytest.mark.parametrize(
    "scores,native,ratio,passed",
    [
        ((1, 1, 1), (1, 1, 1), 1.5, True),
        ((1, 1, 0.9), (1, 1, 1), 2, False),
        ((1, 1, 1), (1, 1, 1), 1.49, False),
        ((0.8, 0.8, 0.8), (0.8, 0.8, 0.8), 2, False),
        ((1, 0.5, 0.5), (1, 0.6, 0.6), 2, False),
    ],
)
def test_real_window_quality_and_optimized_speed_gate(tmp_path, monkeypatch, scores, native, ratio, passed):
    gate_fixture(tmp_path, monkeypatch, scores, native, ratio)
    result = n.gate(tmp_path, 131072)
    assert result["qualified"] is passed
    assert result["confirmation_release_authority"] is False


def test_unpublished_or_corrupt_qualification_never_releases(tmp_path, monkeypatch):
    assert n.gate(tmp_path, 131072) is None
    gate_fixture(tmp_path, monkeypatch)
    (tmp_path / "quality/paired.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="physical evidence"):
        n.gate(tmp_path, 131072)


@pytest.mark.parametrize("prior", ["intent", "failed", "complete"])
def test_reference_phase_never_repeats_attempt(tmp_path, prior):
    assert n.reference_state(tmp_path) == "missing"
    if prior == "intent":
        write(tmp_path / "intent.json", {})
    else:
        write(tmp_path / "outcome.json", dict(status="complete" if prior == "complete" else "error"))
    if prior == "complete":
        assert n.reference_state(tmp_path) == "complete"
    else:
        with pytest.raises(ValueError, match="no repeat"):
            n.reference_state(tmp_path)


def test_snapshot_is_immutable_and_keeps_stock_metrics(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    write(source / "deployment.json", dict(identity="actual"))
    (source / "before.metrics.gz").write_bytes(b"physical metrics")
    hashes = n.snapshot(source, target)
    assert set(hashes) == {"deployment.json", "before.metrics.gz"}
    assert hashes == n.snapshot(source, target)
    write(source / "deployment.json", dict(identity="changed"))
    with pytest.raises(ValueError, match="snapshot changed"):
        n.snapshot(source, target)


def test_failed_length_gates_launch_no_native_or_candidate_requests(tmp_path, monkeypatch):
    root, original = tmp_path / "linked", tmp_path / "original"
    root.mkdir()
    original.mkdir()
    bundle = dict(natural={}, freeze={}, windows=[131072, 262144])
    declaration = dict(runtime_sha256=n.digest(bundle))
    write(root / "runtime-only.json", bundle)
    write(root / "predeclaration.json", declaration)
    write(original / "status.json", dict(stage="complete"))
    monkeypatch.setattr(n, "gate", lambda directory, window: dict(qualified=False, declared_window=window))
    monkeypatch.setattr(n.common, "acquire", lambda *a: pytest.fail("unqualified GPU lease"))
    monkeypatch.setattr(n, "publish", lambda *a: None)
    n.run(
        dict(
            output=str(root),
            original_natural_root=str(original),
            declaration_sha256=n.digest(declaration),
            linked_followup_root="unused",
        )
    )
    assert json.loads((root / "status.json").read_text())["stage"] == "complete"
    assert not (original / "linked-reference-claims").exists()


def test_actual_runtime_uses_forced_linked_and_matched_controls(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from kvt_vllm import inkling_linked_natural_runtime as r

    jobs = [
        dict(uid=str(i), boundary=dict(input_ids=[1, 2, i + 3], input_ids_sha256=n.digest([1, 2, i + 3])))
        for i in range(2)
    ]
    actual = dict(
        selective=dict(donor_input_ids=[1, 3]),
        boundary=dict(input_ids=[1, 9, 3]),
        replay=dict(compressed_input_ids=[1, 3]),
        memory=dict(native_evidence_spans=[[1, 2]]),
    )
    frozen = dict(donor=n.digest([1, 3]), receiver=n.digest([1, 9, 3]), control=n.digest([1, 3]), spans=[[1, 2]])
    bundle = dict(
        natural=dict(plan=dict(plan_sha256="native")),
        freeze={str(i): frozen for i in range(4)},
        windows=[131072, 262144],
    )
    write(tmp_path / "inputs.json", bundle)
    monkeypatch.setattr(r, "validate_natural", lambda *args: (jobs, {}))
    monkeypatch.setattr(r, "implementation", lambda: "implementation")
    calls = []

    class Client:
        def __init__(self, port):
            role = "mini" if port == 1 else "small"
            self.metadata = dict(
                hostname=os.uname().nodename,
                identity=dict(model_revision=r.MODEL_PINS[role]),
                implementation_sha256="implementation",
            )

        def call(self, path, body):
            assert path == "/answer" and body["input_ids"] == [1, 3]
            calls.append("control")
            return dict(actual_input_ids=body["input_ids"], load_receipts=[])

    monkeypatch.setattr(r.base, "Client", Client)
    monkeypatch.setattr(r.selective, "ResidentSelective", lambda *a: SimpleNamespace(checkpoint_sha256=r.CHECKPOINT))
    monkeypatch.setattr(
        r,
        "Tokenizer",
        SimpleNamespace(from_file=lambda *a: SimpleNamespace(no_padding=lambda: None, no_truncation=lambda: None)),
    )
    monkeypatch.setattr(r, "select", lambda *a: actual)
    monkeypatch.setattr(r.long, "AnswerClient", lambda client, job: client)
    monkeypatch.setattr(r.long, "answer_record", lambda result, **kw: result)

    def measured(job, arm, *args, prepare_job, parallel_head):
        assert prepare_job(job, None) == actual and parallel_head
        calls.append("real-transfer")
        return dict(
            uid=job["uid"],
            status="ok",
            selective=dict(donor_input_ids_sha256=frozen["donor"]),
            compact_input_ids_sha256=frozen["receiver"],
            memory=dict(native_evidence_spans=frozen["spans"]),
        )

    monkeypatch.setattr(r.selective, "measure_one", measured)
    args = SimpleNamespace(
        inputs=tmp_path / "inputs.json",
        length=131072,
        mini_port=1,
        small_port=2,
        checkpoint="weights",
        device="fixture",
        tokenizer="tokenizer",
        output=tmp_path / "measurements",
        directory="shared",
    )
    r.measure(args)
    assert calls == ["real-transfer", "real-transfer", "control"] * 2
    summary = json.loads((args.output / "summary.json").read_text())
    assert summary["service_transfer_n"] == 0 and summary["forced_intervention_n"] == 2
    for row in summary["records"]:
        record = json.loads((args.output / row["file"]).read_text())
        assert record["forced_intervention"] and not record["qualifies_router_policy"]
    with pytest.raises(FileExistsError):
        r.measure(args)
    assert len(calls) == 6


def test_scoring_manifest_staged_before_live_window_completion(tmp_path):
    frozen, root = tmp_path / "frozen", tmp_path / "run"
    write(frozen / "references.json", dict(original="gold never mounted into model"))
    write(frozen / "manifest.json", dict(files={"references.json": n.sha(frozen / "references.json")}))
    n.stage_offline(frozen, root)
    assert n.sha(root / "offline-scoring/input-manifest.json") == n.sha(frozen / "manifest.json")
    n.stage_offline(frozen, root)
    write(root / "offline-scoring/references.json", dict(changed=True))
    with pytest.raises(ValueError, match="previous scorer"):
        n.stage_offline(frozen, root)


def test_live_scoring_inputs_archived_once(tmp_path, monkeypatch):
    import tarfile

    write(tmp_path / "offline-scoring/input-manifest.json", dict(files={}))
    write(tmp_path / "offline-scoring/references.json", [])
    monkeypatch.setattr(n.common, "publish", lambda *a: None)
    n.publish({}, tmp_path)
    with tarfile.open(tmp_path / "long9-evidence.tar.gz") as archive:
        names = archive.getnames()
    assert len(names) == len(set(names)) == 2


def test_profile_gate_binds_frozen_qualifications_and_rejects_changes(tmp_path):
    decisions = {w: dict(qualified=w == 262144, declared_window=w, verified_sha256=str(w)) for w in n.WINDOWS}
    bundle = dict(natural=dict(plan=dict(items=[])))
    declaration = dict(format='natural-linked-forced-long4-v1')
    saved = n.write_profile_gate(tmp_path, bundle, declaration, decisions)
    assert saved['qualifications']['262144']['qualified']
    assert saved['runtime_sha256'] == n.digest(bundle)
    assert n.write_profile_gate(tmp_path, bundle, declaration, decisions) == saved
    decisions[262144]['verified_sha256'] = 'changed'
    with pytest.raises(ValueError, match='gate changed'):
        n.write_profile_gate(tmp_path, bundle, declaration, decisions)


def test_profile_intent_counts_timing_answers_and_exact_natural_ids():
    bundle = dict(natural=dict(plan=dict(items=[dict(uid=f'natural-{i}', declared_window=262144) for i in range(2)])))
    decision = dict(qualified=True, declared_window=262144)
    intent = n.profile_intent(bundle, 262144, decision)
    assert intent['planned_prompt_ids'] == ['natural-0', 'natural-1']
    assert intent['planned_timing_requests'] == intent['planned_mapped_answers'] == intent['planned_evidence_only_answers'] == 2
    assert intent['bounded_donor_forwards'] == intent['planned_selective_requests'] == 4
    assert intent['max_donor_tokens'] == 1024
    with pytest.raises(ValueError, match='qualified exact'):
        n.profile_intent(bundle, 262144, dict(qualified=False))
