import copy
import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from test_selective_donor import original

from kvt_vllm import inkling_logit_distillation as d
from kvt_vllm.inkling_transfer import digest


def job():
    value = original(2000)
    value["distillation"] = dict(
        teacher_ids=list(range(4160)),
        continuation_extension=list(range(4096, 4160)),
        boundaries=[12288, 12352],
        document_input_ids_sha256="source",
        split="fit",
    )
    return value


def test_two_boundaries_share_exact_memory_and_real_continuation():
    first = job()
    second = d.boundary_job(first, 1)
    n = first["prefix_length"]
    assert second["boundary"]["input_ids"][:n] == first["boundary"]["input_ids"][:n]
    assert second["boundary"]["input_ids"] == first["boundary"]["input_ids"] + list(range(4096, 4160))
    assert second["boundary"]["native_suffix_tokens"] == first["boundary"]["native_suffix_tokens"] + 64
    assert second["boundary"]["input_ids_sha256"] == digest(second["boundary"]["input_ids"])
    assert second["prefix_length"] == n and first != second


def test_kl_is_explicit_normalized_teacher_support_plus_other():
    p = [math.log(0.004)] * 128
    q = [math.log(0.002)] * 128
    expected = 0.512 * math.log(2) + 0.488 * math.log(0.488 / 0.744)
    assert d.partition_kl(p, q) == pytest.approx(expected)
    assert d.partition_kl(p, p) == 0
    assert math.fsum(d.probabilities(q)) == pytest.approx(1)
    for invalid in ([0.0] * 128, [-2] * 127, [float("nan")] * 128):
        with pytest.raises(ValueError):
            d.probabilities(invalid)


def test_gate_preserves_all_native_head_and_other_stream_bits():
    head = 12
    states = []
    for _ in range(2):
        states.append(
            dict(
                kv_start=0,
                groups={
                    name: torch.randn(44, 4).bfloat16()
                    for name in ("cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp")
                },
            )
        )
    snapshot = dict(prefix_length=44, signature=[dict(window=None), dict(window=128)], states=states)
    before = copy.deepcopy(snapshot)
    changed = d.gated_snapshot(snapshot, head, 0.5)
    for i in range(2):
        for name in states[i]["groups"]:
            old = before["states"][i]["groups"][name]
            new = changed["states"][i]["groups"][name]
            assert torch.equal(snapshot["states"][i]["groups"][name], old)
            assert torch.equal(old[:head], new[:head])
            if i == 0 and name == "cached_v":
                assert torch.equal(new[head:], (old[head:].float() * 0.5).bfloat16())
            else:
                assert torch.equal(new, old)
    parity = d.gated_snapshot(snapshot, head, 1.0)
    for i in range(2):
        for name in states[i]["groups"]:
            assert torch.equal(parity["states"][i]["groups"][name], states[i]["groups"][name])


@pytest.mark.parametrize("missing", [False, True])
def test_student_explicitly_requests_all_teacher_ids_and_fails_missing(tmp_path, monkeypatch, missing):
    module = ModuleType("vllm")
    module.SamplingParams = lambda **kw: SimpleNamespace(**kw)
    inputs = ModuleType("vllm.inputs")
    inputs.TokensPrompt = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)
    teacher = dict(token_ids=list(range(127)) + [999999], logprobs=[math.log(0.003)] * 128)
    value = job()

    class Engine:
        def generate(self, prompts, params, **kwargs):
            assert params[0].logprob_token_ids == teacher["token_ids"]
            assert not hasattr(params[0], "logprobs")  # not student top128 truncation
            ids = teacher["token_ids"][:-1] if missing else teacher["token_ids"]
            probs = {i: SimpleNamespace(logprob=math.log(0.002)) for i in ids}
            return [
                SimpleNamespace(
                    prompt_token_ids=prompts[0]["prompt_token_ids"],
                    finished=True,
                    request_id="actual",
                    outputs=[SimpleNamespace(token_ids=[3], logprobs=[probs])],
                )
            ]

    args = (Engine(), dict(identity={}), tmp_path, dict(plan_sha256="plan"), value, 0, "student")
    if missing:
        with pytest.raises(ValueError, match="missing exact teacher"):
            d.request(*args, teacher=teacher, alpha=1.0)
    else:
        record = d.request(*args, teacher=teacher, alpha=1.0)
        assert record["token_ids"] == teacher["token_ids"] and record["terminal_count"] == 1
        assert record["other_probability"] == pytest.approx(0.744)
    with pytest.raises(ValueError, match="already attempted"):
        d.request(*args, teacher=teacher, alpha=1.0)


def test_roundoff_correction_is_bounded_and_low_rank_support_can_underflow():
    almost = [math.log((1 + 1e-7) / 128)] * 128
    assert math.fsum(d.probabilities(almost)) == pytest.approx(1)
    assert d.partition_kl(almost, almost) == pytest.approx(0)
    assert math.isfinite(d.partition_kl([math.log(0.004)] * 128, [-1000.0] * 128))
    with pytest.raises(ValueError):
        d.probabilities([math.log((1 + 1e-4) / 128)] * 128)


@pytest.mark.parametrize("resume", [False, True])
def test_fit_tune_excluded_are_sequential_and_excluded_cannot_change_gate(tmp_path, monkeypatch, resume):
    jobs = []
    for i in range(30):
        value = job()
        value["uid"] = str(i)
        value["head_artifact"] = "head" + str(i)
        value["distillation"]["split"] = "fit" if i < 18 else "tune" if i < 24 else "excluded"
        jobs.append(value)
    plan = dict(items=jobs, plan_sha256="frozen", declaration={})
    info = dict(identity={})
    (tmp_path / "small").mkdir()
    monkeypatch.setattr(d, "file_digest", lambda p: d.RIDGE_SHA)
    monkeypatch.setattr(d.pilot, "open_engine", lambda *a: (object(), info))
    monkeypatch.setattr(
        d.pilot, "native_generate", lambda *a, **kw: pytest.fail("repeated native head") if resume else None
    )
    monkeypatch.setattr(d, "wait_capture_receipts", lambda *a: None)
    monkeypatch.setattr(d, "verify_ranks", lambda *a: [])

    def mapping(*args, **kw):
        d.atomic_write(tmp_path / "mapping.json", dict(plan_sha256="frozen", items={j["uid"]: {} for j in jobs}))

    if resume:
        mapping()
        monkeypatch.setattr(d, "verify_captured_heads", lambda *a: [dict(uid=j["uid"]) for j in jobs])
    monkeypatch.setattr(
        d.bounded,
        "map_memory",
        lambda *a, **kw: pytest.fail("repeated completed mapping") if resume else mapping(*a, **kw),
    )
    monkeypatch.setattr(d, "gate_artifact", lambda *args: ("artifact", []))
    calls = []

    def request(llm, info, root, plan, job, boundary, role, **kw):
        calls.append((job["distillation"]["split"], role, kw.get("alpha")))
        if role == "teacher":
            return dict(logprobs=[-6.0] * 128)
        split = job["distillation"]["split"]
        alpha = kw["alpha"]
        if split == "tune":
            assert (tmp_path / "frozen-fit-choice.json").exists()
        if split == "excluded":
            assert (tmp_path / "frozen-tune-decision.json").exists()
        # Excluded wants a different gate; it must not be used to refit.
        loss = (alpha - 0.5) ** 2 if split != "excluded" else (alpha - 1.5) ** 2
        return dict(kl=loss)

    monkeypatch.setattr(d, "request", request)
    (tmp_path / "engine.json").write_text('{"max_logprobs":128}')
    result = d.small_stage(
        SimpleNamespace(checkpoint=tmp_path, tp=8, engine_config=tmp_path / "engine.json", resume_captures=resume),
        plan,
        tmp_path,
    )
    assert result["alpha"] == 0.5 and result["tune_accepted"] and not result["excluded_improves"]
    assert result["native_teacher_terminals"] == 60 and result["student_terminals"] == 192
    assert result["current_process_native_head_terminals"] == (0 if resume else 30)
    assert len([x for x in calls if x[0] == "excluded" and x[1] == "student"]) == 24
    assert {x[2] for x in calls if x[0] == "excluded" and x[1] == "student"} == {1.0, 0.5}
