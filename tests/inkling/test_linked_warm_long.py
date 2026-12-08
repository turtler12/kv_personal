import json
from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_linked_warm as warm
from kvt_vllm.inkling_transfer import digest
from scripts import inkling_linked_warm_run as host


def bundle(monkeypatch, long=True):
    jobs = [
        dict(
            uid=f"{window}-{family}",
            declared_window=window,
            source_task=family,
            boundary=dict(input_ids=[2, window, index], input_ids_sha256=digest([2, window, index])),
        )
        for window in (65536, 131072, 262144)
        for index, family in enumerate(("niah_single_1", "vt", "fwe"))
    ]
    windows = [131072, 262144] if long else [65536]
    result = dict(
        plan=dict(plan_sha256=warm.PLAN, items=jobs),
        windows=windows,
        freeze={j["uid"]: {} for j in jobs if j["declared_window"] in windows},
    )
    monkeypatch.setattr(warm, "check_plan", lambda p: None)
    return result


def test_long_order_exact_and_64k_default_preserved(monkeypatch):
    b = bundle(monkeypatch)
    jobs, order, implementation = warm.protocol(b, 262144)
    assert [j["uid"] for j in jobs] == [
        f"{w}-{task}" for task in ("niah_single_1", "vt", "fwe") for w in (131072, 262144)
    ]
    assert order == ((0, 1, 2, 3, 4, 5), (3, 2, 5, 4, 1, 0), (4, 5, 0, 1, 2, 3))
    assert implementation == host.LONG_IMPLEMENTATION
    old, order, implementation = warm.protocol(bundle(monkeypatch, False), 65536)
    assert len(old) == 3 and order == warm.ORDER and implementation == warm.IMPLEMENTATION
    b["freeze"].pop(jobs[0]["uid"])
    with pytest.raises(ValueError):
        warm.protocol(b, 262144)
    assert (
        warm.warm_job()["boundary"]["input_ids_sha256"]
        == "dea1d0459864eefbab9c90f4f4b830dc5d2a2bad4427a8e5df2eb51e0f44d215"
    )


def proof(number=0):
    def rows(role, n):
        return [dict(rank=i, request_id=f"{role}-{number}") for i in range(n)]

    return dict(
        capture=dict(rank_receipts=rows("source", 4)),
        terminal=dict(load_receipts=rows("target", 8)),
        native_head_capture=dict(
            rank_receipts=rows("head", 8),
            audits=[dict(rank=i, request_id=f"head-{number}", all_states_bitwise_equal=True) for i in range(8)],
        ),
    )


@pytest.mark.parametrize("fault", ["source", "head", "target", "missing_rank", "head_parity"])
def test_cold_native_requests_cannot_be_reused(fault):
    seen = {role: set() for role in ("source", "head", "target")}
    warm.fresh_native_requests(proof(), seen)
    next = proof(1)
    if fault == "source":
        next["capture"]["rank_receipts"] = proof()["capture"]["rank_receipts"]
    elif fault == "head":
        next["native_head_capture"] = proof()["native_head_capture"]
    elif fault == "target":
        next["terminal"] = proof()["terminal"]
    elif fault == "missing_rank":
        next["capture"]["rank_receipts"].pop()
    else:
        next["native_head_capture"]["audits"][0]["all_states_bitwise_equal"] = False
    with pytest.raises(ValueError):
        warm.fresh_native_requests(next, seen)


def test_long_runtime_dispatch_is_inside_each_real_measurement(tmp_path, monkeypatch):
    b = bundle(monkeypatch)
    for key in b["freeze"]:
        b["freeze"][key] = dict(donor="donor", receiver="receiver", spans=[[12, 20]])
    (tmp_path / "input.json").write_text(json.dumps(b))
    monkeypatch.setattr(warm.linked, "implementation", lambda: host.LONG_IMPLEMENTATION)
    import os

    class Client:
        def __init__(self, port):
            role = "mini" if port == 1 else "small"
            self.metadata = dict(
                implementation_sha256=host.LONG_IMPLEMENTATION,
                identity=dict(model_revision=warm.MODEL_PINS[role]),
                settings=dict(enable_prefix_caching=False),
                hostname=os.uname().nodename,
            )

    monkeypatch.setattr(warm.base, "Client", Client)
    monkeypatch.setattr(
        warm.selective, "ResidentSelective", lambda *a: SimpleNamespace(checkpoint_sha256=warm.CHECKPOINT)
    )
    monkeypatch.setattr(
        warm,
        "Tokenizer",
        SimpleNamespace(from_file=lambda *a: SimpleNamespace(no_padding=lambda: None, no_truncation=lambda: None)),
    )
    monkeypatch.setattr(warm, "receiver_proof_view", lambda r, *a, **k: r)
    monkeypatch.setattr(warm, "verify_mapped_answer", lambda *a: None)
    actual = dict(
        selective=dict(donor_input_ids=[2, 3]),
        boundary=dict(input_ids=[2, 9, 3]),
        memory=dict(native_evidence_spans=[[12, 20]]),
    )
    dispatch_calls = []

    def route(job, tok, receipt):
        dispatch_calls.append(job["uid"])
        receipt.update(route="transfer", reason="frozen", full_original_cpu_routing_ms=1.0)
        return actual

    monkeypatch.setattr(warm.linked, "routed_selection", route)
    monkeypatch.setattr(warm, "select", lambda *a: actual)
    measured = []

    def measure(job, *args, prepare_job, **kwargs):
        # The real measure_one invokes prepare_job after starting its clock.
        prepared = prepare_job(job, None)
        i = len(measured)
        measured.append(job["uid"])
        r = proof(i)
        r["capture"].update(artifact=f"source-{i}", actual_qkv_proofs=[{}] * 4)
        r["native_head_capture"].update(artifact=f"head-{i}", native_head_tokens=12, reused=False)
        return dict(
            r,
            status="ok",
            client_ttft_ms=10.0,
            nonce=str(i),
            native_head_amortized=False,
            selective=prepared["selective"],
        )

    monkeypatch.setattr(warm.selective, "measure_one", measure)
    args = SimpleNamespace(
        inputs=tmp_path / "input.json",
        length=262144,
        mini_port=1,
        small_port=2,
        checkpoint="weights",
        device="cpu",
        tokenizer="tokenizer",
        output=tmp_path / "output",
        directory="shared",
    )
    warm.measure(args)
    summary = json.loads((args.output / "summary.json").read_text())
    assert len(measured) == 19 and len(dispatch_calls) == 18
    assert summary["measured_requests"] == 18 and summary["requests_per_cycle"] == 6
    assert all(
        json.loads((args.output / f"cycle{c}-position{p}.json").read_text())["original_router"]["route"] == "transfer"
        for c in range(3)
        for p in range(6)
    )
    with pytest.raises(FileExistsError):
        warm.measure(args)
    assert len(measured) == 19


def test_cold_receipts_and_both_original_windows_physically_pinned(tmp_path, monkeypatch):
    from scripts import inkling_linked_screen as screen

    root, parent = tmp_path / "warm", tmp_path / "cold"
    root.mkdir()
    parent.mkdir()

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    write(parent / "long6-freeze.json", dict(fixture="shapes"))
    monkeypatch.setattr(screen, "FOLLOWUP_SHA", host.physical_sha(parent / "long6-freeze.json"))
    monkeypatch.setattr(screen, "verify_followup", lambda *a: None)
    monkeypatch.setattr(screen, "jobs", lambda *a: None)
    for window in (131072, 262144):
        directory = parent / str(window)
        write(
            directory / "runtime-only.json",
            dict(plan={"original": "same"}, freeze={f"{window}-{i}": {} for i in range(3)}),
        )
        write(directory / "long6-freeze.json", dict(fixture="shapes"))
        write(directory / "quality/summary.json", dict(n=3))
        write(directory / "quality/paired.jsonl", {})
        write(
            directory / f"profiles/{window}/measurements/deployment.json",
            dict(implementation_sha256=host.LONG_IMPLEMENTATION),
        )
        files = {str(p.relative_to(directory)): host.physical_sha(p) for p in directory.rglob("*") if p.is_file()}
        write(directory / "verified.json", dict(readback_verified=True, quality_complete=True, files=files))
    receipts = host.long_inputs(root, parent)
    gate = json.loads((root / "quality-gate.json").read_text())
    assert gate["prior_quality_receipts"] == receipts and set(receipts) == {"131072", "262144"}
    assert len(json.loads((root / "runtime-only.json").read_text())["freeze"]) == 6
    (parent / "131072/quality/summary.json").write_text("changed")
    with pytest.raises(ValueError, match="evidence changed"):
        host.long_inputs(root, parent)


def test_code_copy_mutation_blocks_before_gpu(tmp_path, monkeypatch):
    code = tmp_path / "code"
    code.mkdir()
    (code / "original.py").write_text("pinned")
    (tmp_path / "source-copy.json").write_text(
        json.dumps(dict(files={"original.py": host.physical_sha(code / "original.py")}, warm_overlay={}))
    )
    host.check_source_copy(tmp_path)
    (code / "original.py").write_text("changed")
    monkeypatch.setattr(host, "acquire", lambda *a: pytest.fail("GPU lease before source verification"))
    with pytest.raises(ValueError, match="implementation changed"):
        host.run_long(tmp_path, tmp_path, [])
