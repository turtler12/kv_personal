import copy
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "generalization_comparator_tested", HERE / "compare_generalization.py"
)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def examples():
    out = {candidate: [] for candidate in module.CANDIDATES}
    for bucket in module.BUCKETS:
        for index in range(32):
            for candidate in module.CANDIDATES:
                kl = 0.6 if candidate == "starting_checkpoint" else 0.4
                arms = {"mapped_correct_source": {"kl": kl, "nll_delta": 0.3}}
                arms.update(
                    {
                        control: {"kl": 1.0, "nll_delta": 0.9}
                        for control in module.CONTROLS
                    }
                )
                out[candidate].append(
                    {
                        "case_id": f"{bucket}-{index}",
                        "bucket": bucket,
                        "arms": arms,
                        "parity": {"passed": True},
                    }
                )
    return out


def test_relative_improvement_does_not_certify_absolute_quality():
    result = module.summarize(examples())
    assert result["classification"] == "DURATION_GENERALIZATION_SUPPORTED"
    assert not result["quality_certified"] and not result["promotion_allowed"]
    assert not result["route_qualified"]
    assert all(
        not row["absolute_endpoint_references"]["mean_kl_at_most_0_02"]
        for row in result["buckets"].values()
    )


def test_one_failed_bucket_cannot_be_hidden_by_pooled_improvement():
    rows = examples()
    for row in rows["duration_endpoint"][32:]:
        row["arms"]["mapped_correct_source"]["kl"] = 0.59
    result = module.summarize(rows)
    assert result["classification"] == "DURATION_GENERALIZATION_NOT_SUPPORTED"
    assert result["buckets"][module.BUCKETS[0]]["all_gates_passed"]
    assert not result["buckets"][module.BUCKETS[1]]["gates"]["mean_kl_gain"]


def test_harmful_nll_tradeoff_is_separate():
    rows = examples()
    for row in rows["duration_endpoint"]:
        row["arms"]["mapped_correct_source"]["nll_delta"] = 0.36
    assert module.summarize(rows)["classification"] == "DURATION_HARMFUL_TRADEOFF"


def test_harmful_tradeoff_requires_kl_improvement_in_both_buckets():
    rows = examples()
    for row in rows["duration_endpoint"][:32]:
        row["arms"]["mapped_correct_source"]["nll_delta"] = 0.36
    for row in rows["duration_endpoint"][32:]:
        row["arms"]["mapped_correct_source"]["kl"] = 0.59
    result = module.summarize(rows)
    assert not result["buckets"][module.BUCKETS[0]]["gates"]["mean_nll_preservation"]
    assert not result["buckets"][module.BUCKETS[1]]["gates"]["mean_kl_gain"]
    assert result["classification"] == "DURATION_GENERALIZATION_NOT_SUPPORTED"


def test_controls_need_all_three_on_same_twenty_cases():
    rows = examples()
    for index, row in enumerate(rows["duration_endpoint"]):
        control = module.CONTROLS[index % 3]
        row["arms"][control]["kl"] = 0.2
    result = module.summarize(rows)
    assert result["classification"] == "DURATION_GENERALIZATION_NOT_SUPPORTED"
    assert all(
        row["cases_beating_all_controls"] == 0 for row in result["buckets"].values()
    )


def test_native_parity_failure_remains_failed():
    rows = examples()
    rows["starting_checkpoint"][0]["parity"]["passed"] = False
    result = module.summarize(rows)
    assert not result["buckets"][module.BUCKETS[0]]["gates"]["native_parity"]
    assert result["classification"] == "DURATION_GENERALIZATION_NOT_SUPPORTED"


def test_unpaired_order_and_nonfinite_rejected():
    rows = examples()
    rows["duration_endpoint"].reverse()
    with pytest.raises(module.ComparisonError):
        module.summarize(rows)
    rows = examples()
    rows["duration_endpoint"][0]["arms"]["mapped_correct_source"]["kl"] = float("nan")
    with pytest.raises(module.ComparisonError):
        module.summarize(rows)


def test_actual_built_protocol_roundtrip_and_objective_mutation(monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(HERE))
    sys.modules.pop("objective_switch", None)
    protocol_path = HERE / "protocol-gh200-v1.json"
    assert protocol_path.exists(), (
        "Build the prospective protocol before this integration check"
    )
    protocol = json.loads(protocol_path.read_text())
    payload = json.loads((HERE / "cases-v1.json").read_text())
    assert module._protocol(protocol, protocol_path, payload) is protocol
    changed = copy.deepcopy(protocol)
    changed["objectives"]["pure_kl"]["weight_sweep"] = True
    with pytest.raises(module.ComparisonError):
        module._protocol(changed, protocol_path, payload)


def test_training_comparator_reads_actual_producer_checkpoint(monkeypatch, tmp_path):
    """Run the real checkpoint writer, then read it through the training verifier."""
    import sys
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(HERE))
    spec = importlib.util.spec_from_file_location(
        "checkpoint_producer", HERE / "pilot_driver.py"
    )
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    monkeypatch.setitem(
        sys.modules, "resource_guard", SimpleNamespace(binding=module.binding)
    )
    protocol = json.loads((HERE / "protocol-gh200-v1.json").read_text())
    payload = json.loads((HERE / "cases-v1.json").read_text())
    captures = json.loads((HERE / "upload-v1/training-captures.json").read_text())
    root = tmp_path / "recipient/training/pure_kl"
    root.mkdir(parents=True)
    adapter = SimpleNamespace(state_dict=lambda: {})
    torch = SimpleNamespace(
        save=lambda _state, stream: stream.write(b"fixture-checkpoint")
    )
    endpoint = driver.save_checkpoint(
        adapter, "pure_kl", protocol, root, {"provenance": {}}, torch, 8192
    )
    schedule = module._schedule(payload)

    def write(name, value):
        (root / name).write_text(json.dumps(value))

    write(
        "arm-reset.json",
        {
            "optimizer_fresh": True,
            "optimizer_state_resumed": False,
            "starting_checkpoint": protocol["starting_checkpoint"],
            "schedule_sha256": module.canonical(schedule),
        },
    )
    write("step-00000.json", protocol["starting_checkpoint"])
    write(
        "ARM-COMPLETE.json",
        {
            "updates": 8192,
            "epochs": 4,
            "checkpoint": endpoint,
            "optimizer_deallocated": True,
            "early_stopping_used": False,
            "winner_selected": False,
        },
    )
    write(
        "training-summary.json",
        {
            "updates": 8192,
            "continuation_epochs": 4,
            "cumulative_endpoint_step": 8192,
            "checkpoint": endpoint,
            "unique_cases": 2048,
            "cases_per_epoch": 2048,
            **{
                key: 8192
                for key in (
                    "optimizer_updates",
                    "teacher_forward_calls",
                    "mapped_forward_calls",
                    "source_mappings",
                )
            },
        },
    )
    write("model-before.json", {"unchanged": True})
    write("model-after.json", {"unchanged": True})
    write(
        "cleanup.json", {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    )
    monkeypatch.setattr(
        module, "_manifest", lambda _path, label: {"manifest_sha256": label}
    )
    rows = [
        {
            **entry,
            "objective": protocol["objectives"]["pure_kl"],
            "optimizer_updates": 1,
            "source_frozen": True,
            "recipient_frozen": True,
            "source_file": captures[entry["case_id"]]["file"],
            "kl_native_to_mapped": 0.1,
            "loss": 0.1,
            "pre_clip_grad_norm": 1.0,
        }
        for entry in schedule
    ]
    (root / "updates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary = json.loads((root / "training-summary.json").read_text())
    summary.update(
        epoch_kl_summaries=module._epoch_summaries(rows),
        early_stopping_used=False,
        winner_selected=False,
    )
    write("training-summary.json", summary)
    _, actual_endpoint = module._training(tmp_path, protocol, payload)
    assert actual_endpoint == endpoint
    summary["epoch_kl_summaries"][3]["mean_kl_native_to_mapped"] += 0.01
    write("training-summary.json", summary)
    with pytest.raises(module.ComparisonError, match="training completion"):
        module._training(tmp_path, protocol, payload)
    summary["epoch_kl_summaries"] = module._epoch_summaries(rows)
    write("training-summary.json", summary)
    assert not (root / "step-08192.json").exists()
    (root / "endpoint-08192.json").rename(root / "step-08192.json")
    with pytest.raises(module.ComparisonError, match="endpoint-08192.json"):
        module._training(tmp_path, protocol, payload)


def test_evaluation_rejects_optimizer_activity_and_promotion(monkeypatch, tmp_path):
    payload = json.loads((HERE / "cases-v1.json").read_text())
    protocol = {"starting_checkpoint": {"sha256": "start"}}
    endpoint = {"sha256": "end"}
    rows = {
        candidate: [
            {
                "case_id": case_id,
                "candidate": candidate,
                "checkpoint_sha256": "start"
                if candidate == "starting_checkpoint"
                else "end",
                "optimizer_updates": 0,
                "promotion_allowed": False,
            }
            for case_id in payload["validation_ids"]
        ]
        for candidate in module.CANDIDATES
    }
    monkeypatch.setattr(module, "_load_validator", lambda: None)
    monkeypatch.setattr(module, "_jsonl", lambda path: rows[path.parent.name])
    monkeypatch.setattr(
        module,
        "_parsed_row",
        lambda _v, row, *_: {
            "case_id": row["case_id"],
            "target_ids": [1],
            "native_logits_sha256": "fixed",
        },
    )
    monkeypatch.setattr(module, "_control", lambda *_: {})
    training = {"before_manifest_sha256": "before", "after_manifest_sha256": "after"}
    module._evaluation(tmp_path, protocol, payload, {}, endpoint, training)
    for field, value in (
        ("optimizer_updates", 1),
        ("optimizer_updates", False),
        ("optimizer_updates", None),
        ("promotion_allowed", True),
    ):
        row = rows["duration_endpoint"][0]
        old = row[field]
        row[field] = value
        with pytest.raises(module.ComparisonError, match="evaluation lineage"):
            module._evaluation(tmp_path, protocol, payload, {}, endpoint, training)
        row[field] = old
