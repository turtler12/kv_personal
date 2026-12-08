import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

from kvt_vllm import inkling_routed_timing as routed
from kvt_vllm import inkling_selective_panel_timing as bounded


def test_original_panel_averages_actual_lengths_and_preserves_four_short_bypasses(tmp_path, monkeypatch):
    lengths = [88, 458, 14282, 30067, 67, 5044, 8142, 316]
    jobs = [
        dict(uid=f"task{i}@original", boundary=dict(input_ids=[1] * n, mapped_context_tokens=n - 20))
        for i, n in enumerate(lengths)
    ]
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(plan_sha256=routed.DEV, items=jobs)))
    monkeypatch.setattr(routed, "Path", lambda p: plan if str(p) == "/development.json" else Path(p))
    monkeypatch.setattr(routed.base.pilot, "check_plan", lambda p: None)
    import tokenizers

    monkeypatch.setattr(tokenizers, "Tokenizer", NS(from_file=lambda p: None))
    metadata = dict(hostname=os.uname().nodename, directory=str(tmp_path / "store"), implementation_sha256="pin")
    monkeypatch.setattr(routed.base, "Client", lambda p: NS(metadata=metadata))
    calls = []

    def measured(job, arm, *args, **kwargs):
        calls.append((job["uid"], arm))
        n = len(job["boundary"]["input_ids"])
        return dict(
            status="ok",
            nonce=str(len(calls)),
            uid=job["uid"],
            prompt_tokens=n,
            route="transfer",
            donor_prefill_performed=True,
            client_ttft_ms=float(n),
            prefill_to_logits_ms=float(n),
        )

    args = NS(
        mini_port=1,
        small_port=2,
        directory=tmp_path / "store",
        output=tmp_path / "out",
        checkpoint=None,
        device="cpu",
        tokenizer="fixture",
    )
    routed.measure(
        args,
        measure_one_fn=measured,
        scope="panel",
        implementation=lambda: "pin",
        mapper_class=lambda *args: NS(checkpoint_sha256="checkpoint", resident_bytes=1),
    )
    summary = json.loads((args.output / "summary.json").read_text())
    assert summary["complete_pairs"] == 8
    assert summary["mean_actual_prompt_tokens"] == 7308
    assert summary["mean_service_client_ttft_ms"] == 7308
    assert sum(arm == "compact-wide" for _, arm in calls) == 4
    assert sum(arm == "native-small" for _, arm in calls) == 12
    assert sum(p["donor"] for p in summary["pairs"]) == 4


def test_bounded_panel_calls_existing_selective_policy_not_wide_router(monkeypatch, tmp_path):
    calls = []

    def measured(job, arm, *args):
        calls.append(arm)
        return dict(status="ok")

    monkeypatch.setattr(bounded.selective, "measure_one", measured)
    result = bounded.measure_one(
        {},
        "compact-wide",
        None,
        None,
        None,
        None,
        tmp_path,
        route_after_capture=lambda *a: (_ for _ in ()).throw(AssertionError("no wide salience")),
    )
    assert calls == ["selective-transfer"] and result["route"] == "transfer"
    result = bounded.measure_one({}, "native-small", None, None, None, None, tmp_path)
    assert calls[-1] == "native-small" and not result["donor_prefill_performed"]
