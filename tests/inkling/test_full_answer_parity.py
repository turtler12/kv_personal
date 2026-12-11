"""Native three-route diagnostics distinguish chunking from cache corruption."""

import json

import pytest
import torch

from kvt_vllm.inkling_full_answer_parity import (
    NativeParityError,
    _fidelity_failures,
    logit_diagnostics,
    native_cache_parity,
)
from kvt_vllm.inkling_full_answer_receiver import NativeAnswerReceiver
from tests.inkling.test_full_answer_receiver import native_model


def test_native_three_routes_use_all_tokens_and_identical_suffix_kwargs(tmp_path):
    receiver = NativeAnswerReceiver(native_model(), prefill_chunk_size=4)
    calls = []

    def record(module, args, kwargs):
        ids = args[0] if args else kwargs["input_ids"]
        calls.append(dict(ids=ids.clone(), mask=kwargs["attention_mask"].clone(),
                          positions=kwargs["position_ids"].clone(), keep=kwargs["logits_to_keep"]))

    hook = receiver.model.register_forward_pre_hook(record, with_kwargs=True)
    prefix, suffix = [1, 2, 3, 4, 5, 6], [7, 8, 9]
    try:
        report = native_cache_parity(receiver, prefix, suffix, report_path=tmp_path / "parity.json")
    finally:
        hook.remove()
    assert report["passed"] and report["prefix_ids"] == prefix and report["suffix_ids"] == suffix
    assert report["schedules"]["configured"]["prefix_chunks"] == [4, 2]
    assert report["schedules"]["legacy_forced_split"]["prefix_chunks"] == [3, 3]
    assert receiver.prefill_chunk_size == 4
    assert len(calls) == 5 and calls[0]["ids"].tolist() == [prefix + suffix]
    for left, right in ((calls[1], calls[2]), (calls[3], calls[4])):
        for key in ("ids", "mask", "positions"):
            assert torch.equal(left[key], right[key])
        assert left["ids"].tolist() == [suffix]
        assert left["positions"].tolist() == [[6, 7, 8]] and left["keep"] == right["keep"] == 0
    for schedule in report["schedules"].values():
        metrics = schedule["comparisons"]
        assert metrics["live_to_restored"]["exact_equal"]
        assert metrics["live_to_restored"]["max_absolute_error"] == 0
        assert metrics["direct_to_live"]["mean_kl_nats"] < 1e-8
        assert len(metrics["direct_to_live"]["teacher_top1_margin_nats"]) == len(suffix)
    assert json.loads((tmp_path / "parity.json").read_text()) == report


def test_real_bridge_corruption_is_reported_before_raising(tmp_path, monkeypatch, capsys):
    receiver = NativeAnswerReceiver(native_model(), prefill_chunk_size=2)
    restore = receiver.restored

    def corrupted(snapshot, global_kv=None):
        cache = restore(snapshot, global_kv)
        cache.layers[receiver.globals[0]].values.add_(1)
        return cache

    monkeypatch.setattr(receiver, "restored", corrupted)
    path = tmp_path / "failed.json"
    with pytest.raises(NativeParityError) as caught:
        native_cache_parity(receiver, [1, 2, 3, 4, 5, 6], [7, 8, 9], report_path=path)
    report = json.loads(path.read_text())
    assert report == caught.value.report and not report["passed"]
    assert any("export/restore" in reason for reason in report["failures"])
    assert '"passed": false' in capsys.readouterr().out
    assert report["schedules"]["configured"]["comparisons"]["live_to_restored"]["max_absolute_error"] > 0


def test_distribution_gate_is_offset_invariant_but_rejects_confident_flips():
    teacher = torch.tensor([[5.0, 0.0, -1.0]], dtype=torch.float64)
    shifted = logit_diagnostics(teacher, teacher + 10)
    assert shifted["max_absolute_error"] == 10
    assert shifted["centered_max_absolute_error"] == 0
    assert abs(shifted["mean_kl_nats"]) < 1e-12
    assert not _fidelity_failures("native", shifted)
    wrong = logit_diagnostics(teacher, torch.tensor([[0.0, 5.0, -1.0]]))
    assert wrong["confident_flip_positions"] == [0]
    assert wrong["teacher_top1_margin_nats"] == [5]
    assert len(_fidelity_failures("native", wrong)) == 3
    near_tie = logit_diagnostics(torch.tensor([[0.05, 0.0, -2.0]]), torch.tensor([[0.0, 0.05, -2.0]]))
    assert near_tie["flipped_positions"] == [0] and not near_tie["confident_flip_positions"]
    assert not _fidelity_failures("native", near_tie)


def test_parity_rejects_unbounded_input_without_cropping():
    receiver = NativeAnswerReceiver(native_model())
    with pytest.raises(ValueError, match="bounded"):
        native_cache_parity(receiver, [1] * 129, [2])


def test_packed_bf16_native_three_route_parity(tmp_path):
    from kvt_vllm.inkling_full_answer_receiver import load_receiver
    from tests.inkling.test_checkpoint_convert import backend
    from tests.inkling.test_full_answer_packed import packed_source

    backend()
    receiver = load_receiver(packed_source(tmp_path / "packed"), devices=("cpu",),
                             expert_storage="device", prefill_chunk_size=4)
    report = native_cache_parity(receiver, [1, 3, 4, 5, 6, 7], [8, 9])
    assert report["passed"]
    assert all(value["comparisons"]["live_to_restored"]["exact_equal"] for value in report["schedules"].values())
