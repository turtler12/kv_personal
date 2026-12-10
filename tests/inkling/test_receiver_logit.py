import sys
from types import SimpleNamespace

import pytest
import torch

from kvt_vllm.inkling_grid_memory import apply_weights, features
from kvt_vllm.inkling_receiver_logit_service import Service
from scripts.inkling_receiver_logit_fit import summarized, update
from scripts.inkling_receiver_logit_prepare import combine, corrections, terminals


def test_terminal_histories_preserve_full_question_and_known_answer_history():
    ids = list(range(40))
    assert terminals(ids, dict(continuation_positions=[]), 20) == [dict(kind="question", length=40, next_gold_id=None)]
    rows = terminals(ids, dict(continuation_positions=list(range(32, 40))), 20)
    assert rows == [
        dict(kind="question", length=32, next_gold_id=32),
        dict(kind="teacher_forced_answer", length=36, next_gold_id=36),
    ]
    with pytest.raises(AssertionError):
        terminals(ids, dict(continuation_positions=[20]), 20)


def test_actual_logit_nomination_requires_audited_improvement_over_both_controls():
    from copy import deepcopy

    from scripts.inkling_receiver_logit_overlay import nomination

    audit = dict(
        verified=True,
        all_eight_load_receipts_verified=True,
        all_original_and_physical_histories_verified=True,
        calibration_untouched_during_fitting=True,
        calibration={
            "compressed-control": dict(documents=32, document_mean_kl=1.0),
            "frozen-map": dict(documents=32, document_mean_kl=0.8),
            "calibrated": dict(documents=32, document_mean_kl=0.7),
        },
    )
    assert nomination(audit)
    changed = deepcopy(audit)
    changed["calibration"]["compressed-control"]["document_mean_kl"] = 0.6
    assert not nomination(changed)
    changed = deepcopy(audit)
    changed["all_eight_load_receipts_verified"] = False
    with pytest.raises(AssertionError):
        nomination(changed)


def test_gains_zero_and_one_reproduce_native_and_frozen_exact_arithmetic():
    torch.manual_seed(5)
    tokens = torch.randn(7, 128)
    native = torch.randn(7, 16, 1024).bfloat16()
    delta = torch.empty_like(native, dtype=torch.float32)
    expected = native.clone()
    for cell in range(64):
        bank, rank = divmod(cell, 8)
        kv = native[:, 2 * bank : 2 * bank + 2, rank * 128 : (rank + 1) * 128]
        key, value = torch.randn(2, 385, 128)
        x = features(tokens, kv)
        delta[:, 2 * bank, rank * 128 : (rank + 1) * 128] = x @ key
        delta[:, 2 * bank + 1, rank * 128 : (rank + 1) * 128] = x @ value
        expected[:, 2 * bank : 2 * bank + 2, rank * 128 : (rank + 1) * 128] = apply_weights(tokens, kv, 2, key, value)
    assert torch.equal(combine(native, delta, torch.zeros(8, 2), 2), native)
    assert torch.equal(combine(native, delta, torch.ones(8, 2), 2), expected)
    assert torch.equal(combine(native, delta, torch.full((8, 2), 1.3), 2)[:2], native[:2])
    with pytest.raises(AssertionError):
        combine(native, delta, torch.full((8, 2), float("nan")), 2)


def test_spsa_projection_and_document_balanced_scoring():
    gain = torch.ones(8, 2)
    zero = torch.zeros_like(gain)
    value, first, second = update(gain, zero, zero, torch.ones_like(gain), 1)
    assert (
        torch.allclose(value, torch.full_like(gain, 0.97))
        and torch.isfinite(first).all()
        and torch.isfinite(second).all()
    )
    records = [
        dict(uid="a", variant="x", kind="question", kl=0),
        dict(uid="a", variant="x", kind="teacher_forced_answer", kl=2),
        dict(uid="b", variant="x", kind="question", kl=3),
    ]
    assert summarized(records)["x"]["document_mean_kl"] == 2


def test_precompute_uses_the_exact_head_excluded_gemm_shapes():
    torch.manual_seed(18)
    native = torch.randn(21, 16, 1024).bfloat16()
    token = torch.randn(21, 128)
    cells = native.reshape(21, 8, 2, 8, 128).permute(1, 3, 0, 2, 4).reshape(64, 21, 2, 128)
    phi = torch.stack([features(token, cell) for cell in cells])
    weight = {name: torch.randn(64, 385, 128).bfloat16() for name in ("key", "value")}
    delta = corrections(phi, weight, 12)
    assert delta[:12].count_nonzero() == 0
    actual = combine(native, delta, torch.ones(8, 2), 12)
    for cell in range(64):
        bank, rank = divmod(cell, 8)
        expected = apply_weights(token, cells[cell], 12, weight["key"][cell], weight["value"][cell])
        assert torch.equal(actual[:, 2 * bank : 2 * bank + 2, rank * 128 : (rank + 1) * 128], expected)


def test_service_explicitly_requests_teacher_support_in_raw_sampler(monkeypatch):
    params = []
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: params.append(kw) or kw))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=lambda **kw: kw))
    support = list(reversed(range(128)))
    raw = {i: SimpleNamespace(logprob=-10.0) for i in range(128)}
    result = SimpleNamespace(
        prompt_token_ids=[1, 2],
        finished=True,
        request_id="test",
        outputs=[SimpleNamespace(token_ids=[0], logprobs=[raw])],
    )
    service = Service.__new__(Service)
    service.role = "small"
    service.maximum = 20
    service.metadata = dict(deployment_sha256="pin")
    service.llm = SimpleNamespace(generate=lambda *a, **kw: [result])
    service.implementation_digest = lambda: "source"
    out = service.request(
        "/training-logits",
        dict(uid="train", input_ids=[1, 2], purpose="train", deployment_sha256="pin", support_ids=support),
        None,
    )
    assert params[0]["logprob_token_ids"] == support and "logprobs" not in params[0]
    assert params[0]["temperature"] == 1 and params[0]["ignore_eos"]
    assert out["support_ids"] == support and out["logprobs_mode"] == "raw_logprobs"
    assert out["load_receipts"] == []


def test_lease_rejects_unarchived_unowned_stale_or_extended_gpu_windows():
    import datetime

    from scripts.inkling_receiver_logit_window import OWNER, lease_deadline

    now = datetime.datetime.fromisoformat("2026-12-10T13:45:00+00:00").timestamp()
    permit = dict(
        owner=OWNER,
        host="inkling",
        upstream_archived=True,
        granted_at="2026-12-10T13:45:00Z",
        deadline_utc="2026-12-10T14:00:00Z",
    )
    assert lease_deadline(permit, now) == now + 900
    for changed in (
        dict(permit, owner="other"),
        dict(permit, upstream_archived=False),
        dict(permit, deadline_utc="2026-12-10T14:01:00Z"),
    ):
        with pytest.raises(AssertionError):
            lease_deadline(changed, now)
    with pytest.raises(AssertionError):
        lease_deadline(permit, now + 800)


def test_release_is_bound_to_the_granted_lease(monkeypatch, tmp_path):
    import hashlib
    import json

    from scripts import inkling_receiver_logit_window as window

    raw = b'{"owner":"receiver-logit-20261210","deadline_utc":"2026-12-10T14:00:00Z"}'
    (tmp_path / "LEASE_GRANTED.json").write_bytes(raw)
    monkeypatch.setattr(window, "ROOT", tmp_path)
    monkeypatch.setattr(window, "owned", lambda: [])
    monkeypatch.setattr(window, "command", lambda *a, **kw: SimpleNamespace(stdout=""))
    window.release("unit")
    result = json.loads((tmp_path / "RELEASED.json").read_text())
    assert result["lease_sha256"] == hashlib.sha256(raw).hexdigest() and result["lease"] == json.loads(raw)
    assert result["gpu_empty"] and result["owned_containers_remaining"] == []


def test_runtime_scales_unrounded_correction_and_preserves_control():
    from kvt_vllm.inkling_receiver_logit_map import apply_gains

    torch.manual_seed(12)
    tokens = torch.randn(41, 128)
    kv = torch.randn(41, 2, 128).bfloat16()
    key, value = torch.randn(2, 385, 128).bfloat16()
    assert torch.equal(
        apply_gains(tokens, kv, 12, key, value, torch.ones(2)), apply_weights(tokens, kv, 12, key, value)
    )
    assert torch.equal(apply_gains(tokens, kv, 12, key, value, torch.zeros(2)), kv)
    gain = torch.tensor([0.7, 1.2])
    expected = kv.float().clone()
    x = features(tokens, kv)
    expected[12:, 0] += (x[12:] @ key.float()) * 0.7
    expected[12:, 1] += (x[12:] @ value.float()) * 1.2
    assert torch.equal(apply_gains(tokens, kv, 12, key, value, gain), expected.bfloat16())


def test_terminal_audit_requires_original_teacher_support_and_all_physical_loads():
    from copy import deepcopy

    from kvt_vllm.inkling_transfer import digest
    from scripts.inkling_receiver_logit_report import audit_terminal

    ids = [1, 2, 3]
    teacher = dict(support_ids=list(range(128)), logprobs=[-10.0] * 128)
    result = dict(
        input_ids_sha256=digest(ids),
        prompt_tokens=3,
        prefix_length=2,
        logprobs_mode="raw_logprobs",
        sampled_ids=[1],
        **teacher,
    )
    result["load_receipts"] = [
        dict(
            rank=i,
            prefill_complete=True,
            prefix_length=2,
            prompt_length=3,
            prefix_sha256=digest(ids[:2]),
            native_tokens_expected=1,
            native_tokens_scheduled=1,
            native_tokens_observed=1,
        )
        for i in range(8)
    ]
    assert audit_terminal(result, ids, teacher, 2) == 0
    for bad in ("support", "rank", "tokens"):
        changed = deepcopy(result)
        if bad == "support":
            changed["support_ids"].reverse()
        elif bad == "rank":
            changed["load_receipts"].pop()
        else:
            changed["load_receipts"][0]["native_tokens_observed"] = 2
        with pytest.raises(AssertionError):
            audit_terminal(changed, ids, teacher, 2)


def test_first_actual_response_is_durably_recorded_in_fresh_output(tmp_path, monkeypatch):
    import json
    import time

    from scripts import inkling_receiver_logit_fit as module
    from scripts.inkling_receiver_logit_prepare import FORMAT

    metadata = dict(
        role="small", settings=dict(max_logprobs=128, logprobs_mode="raw_logprobs", enable_prefix_caching=False)
    )
    monkeypatch.setattr(
        module,
        "Client",
        lambda port: SimpleNamespace(metadata=metadata, call=lambda route, body: dict(received=body["uid"])),
    )
    data = tmp_path / "prepared"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps(dict(complete=True, contract=dict(format=FORMAT))))
    args = SimpleNamespace(
        small_port=1, data=data, output=tmp_path / "new-fit", steps=32, seed=42, deadline_utc=time.time() + 60
    )
    experiment = module.Experiment(args)
    result = experiment.call("/training-logits", dict(uid="canary"), dict(phase="reload"))
    saved = json.loads((args.output / "calls/00001.json").read_text())
    assert saved["response"] == result == dict(received="canary")
    assert json.loads((args.output / "progress.json").read_text())["calls"] == 1
