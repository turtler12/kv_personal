from types import SimpleNamespace

from kvt_vllm.inkling_content_logit import QUOTAS, content_terminals, select_rows


def test_selection_is_fixed_by_split_family_and_uid_not_output_or_order():
    rows = [
        dict(uid=f"{split}/{family}/{i}", split=split, family=family)
        for split, quotas in QUOTAS.items()
        for family, n in quotas.items()
        for i in range(n + 5)
    ]
    a = select_rows(rows)
    b = select_rows([dict(r, fake_quality=999) for r in reversed(rows)])
    assert [r["uid"] for r in a] == [r["uid"] for r in b]
    assert len(a) == 48
    assert sum(r["split"] == "fit" for r in a) == 32


def test_content_positions_exclude_markers_and_keep_actual_native_channels():
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: " " if ids[0] == 0 else str(ids[0]))
    prompt = [7, 8, 200010]
    output = [200001, 200008, 0, *range(11, 51), 200004, *range(51, 81), 200006]
    result = content_terminals(prompt, output, tokenizer, {200001, 200004, 200006, 200008})
    assert result["eligible"]
    assert [t["next_gold_id"] for t in result["terminals"]] == [11, 18, 42, 74]
    assert [t["channel"] for t in result["terminals"]] == ["reasoning"] * 3 + ["answer"]
    for term in result["terminals"]:
        assert (prompt + output)[term["length"]] == term["next_gold_id"]
        assert (prompt + output)[: term["length"]] == prompt + output[: term["generated_offset"]]


def test_short_native_answers_are_not_padded_and_unknown_controls_reject():
    tok = SimpleNamespace(decode=lambda ids, **kw: str(ids[0]))
    short = content_terminals([200010], [200001, 200004, 9, 200006], tok, {200006})
    assert len(short["terminals"]) == 1 and short["missing_ordinals"] == [8, 32, 64]
    unknown = content_terminals([200010], [200001, 200003, 9], tok, {200003})
    assert not unknown["eligible"] and not unknown["terminals"]


def test_native_content_capture_uses_fixed_budget_and_exact_original_ids(monkeypatch):
    import sys

    from kvt_vllm.inkling_content_logit_service import Service

    parameters = []
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: parameters.append(kw) or kw))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=lambda **kw: kw))
    ids = [7, 8, 200010]
    result = SimpleNamespace(
        finished=True,
        prompt_token_ids=ids,
        request_id="native",
        outputs=[SimpleNamespace(token_ids=[200001, 200004, 91], finish_reason="stop")],
    )
    service = Service.__new__(Service)
    service.role = "small"
    service.maximum = 100
    service.metadata = dict(deployment_sha256="pin")
    service.implementation_digest = lambda: "source"
    service.llm = SimpleNamespace(generate=lambda *a, **kw: [result])
    out = service.request(
        "/training-continuation", dict(uid="fit/doc", purpose="train", input_ids=ids, deployment_sha256="pin"), None
    )
    assert parameters == [dict(max_tokens=96, temperature=0.0, seed=42, detokenize=False)]
    assert out["generated_ids"] == [200001, 200004, 91] and out["cache_injection"] is False


def test_content_calibration_balances_documents_and_isolates_key_value_changes():
    import torch

    from scripts.inkling_content_logit_fit import diagnostic_gains, summarize

    gains = torch.arange(16, dtype=torch.float32).reshape(8, 2) / 16
    arms = dict(diagnostic_gains(gains))
    assert torch.equal(arms["key-only"][:, 0], gains[:, 0])
    assert torch.equal(arms["key-only"][:, 1], torch.ones(8))
    assert torch.equal(arms["value-only"][:, 0], torch.ones(8))
    assert torch.equal(arms["value-only"][:, 1], gains[:, 1])
    records = [dict(uid="long", variant="a", kind=f"native_answer_{i}", kl=1.0) for i in (1, 4, 8)]
    records += [dict(uid="short", variant="a", kind="native_answer_1", kl=3.0)]
    result = summarize(records)["a"]
    assert result["document_mean_kl"] == 2 and result["terminals"] == 4 and result["documents"] == 2
    assert result["by_kind"]["native_answer_1"]["n"] == 2


def test_content_fit_freezes_training_checkpoint_before_any_heldout_call(tmp_path):
    import json
    import time
    from contextlib import nullcontext

    import torch

    from scripts.inkling_content_logit_fit import ContentExperiment

    experiment = ContentExperiment.__new__(ContentExperiment)
    rows = [dict(uid=f"fit/{i}", split="fit", terminals=[dict(kind="native_answer_1", length=2)]) for i in range(32)]
    rows += [
        dict(uid=f"cal/{i}", split="calibration", terminals=[dict(kind="native_answer_1", length=2)]) for i in range(16)
    ]
    experiment.manifest = dict(
        records=rows, contract=dict(protocol="fixed-native-content-v3b", checkpoint_index_sha256="pin")
    )
    experiment.a = SimpleNamespace(output=tmp_path, seed=42)
    experiment.contract = {}
    experiment.began = time.monotonic()
    experiment.calls, experiment.calibration = [], []
    experiment.remaining = lambda: 1000
    experiment.load = lambda row: dict(row, compact_ids=[1], original_ids=[1, 2, 3], prefix_length=1)
    experiment.captured = lambda obj: nullcontext(None)
    experiment.call = lambda *args: {}
    teacher_order = []

    def teacher(obj, terminal):
        if obj["split"] == "calibration":
            checkpoint = json.loads((tmp_path / "gains.json").read_text())
            assert checkpoint["steps"] == 16 and checkpoint["fit_only"]
        teacher_order.append(obj["split"])
        return {}

    def trial(obj, source, gains, variant, references=None):
        if variant.startswith("fit-"):
            assert obj["split"] == "fit"
        value = 0.0 if variant == "reload-canary" else float((gains - 0.8).square().mean())
        return [
            dict(
                uid=obj["uid"],
                split=obj["split"],
                kind="native_answer_1",
                variant=variant,
                kl=value,
                gains=gains.tolist(),
            )
        ]

    experiment.teacher, experiment.trial = teacher, trial
    experiment.run()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["complete"] and summary["steps"] == 16 and summary["fit_documents"] == 32
    assert teacher_order == ["fit"] * 32 + ["calibration"] * 16
    assert set(summary["calibration"]) == {"compressed-control", "frozen-map", "key-only", "value-only", "calibrated"}
    assert all(value["documents"] == 16 for value in summary["calibration"].values())
    assert torch.tensor(json.loads((tmp_path / "gains.json").read_text())["gains"]).shape == (8, 2)


def test_content_development_gate_requires_verified_real_content_positions():
    from copy import deepcopy

    import pytest

    from scripts.inkling_receiver_logit_overlay import nomination

    audit = dict(
        verified=True,
        all_eight_load_receipts_verified=True,
        all_original_and_physical_histories_verified=True,
        calibration_untouched_during_fitting=True,
        protocol="fixed-native-content-v3b",
        native_content_positions_reconstructed_from_actual_generated_ids=True,
        structural_marker_targets=0,
        calibration={
            k: dict(documents=16, document_mean_kl=v)
            for k, v in [("compressed-control", 1.0), ("frozen-map", 0.8), ("calibrated", 0.7)]
        },
    )
    assert nomination(audit, "content-v3b")
    changed = deepcopy(audit)
    changed["structural_marker_targets"] = 1
    with pytest.raises(AssertionError):
        nomination(changed, "content-v3b")
    changed = deepcopy(audit)
    changed["calibration"]["calibrated"]["document_mean_kl"] = 0.799
    assert not nomination(changed, "content-v3b")
