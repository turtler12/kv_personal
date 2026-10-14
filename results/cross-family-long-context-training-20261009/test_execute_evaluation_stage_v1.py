"""Lifecycle regressions for the sequential evaluation executor; CPU only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import admit_evaluation_cases_v1 as case_admission
import admit_training_checkpoints_v2 as checkpoints
import evaluation_rows_v3 as rows
import execute_evaluation_stage_v1 as executor
import final_evaluation_gate_v1 as gate
from materialize_admitted_evaluation_v3 import MaterializedCases
import test_audit_evaluation_v1 as legacy
from test_audit_evaluation_v4 import GENERATION_BYTES, GENERATION_SHA, geometry_for


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class TinyMapper(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.down = torch.nn.Parameter(torch.zeros(1))
        self.up = torch.nn.Parameter(torch.zeros(1))
        self.register_buffer("frozen", torch.tensor([3.0]))


def _campaign(tmp_path: Path) -> checkpoints.CampaignAdmission:
    arms = {
        budget: checkpoints.AdmittedArm(
            budget=budget,
            checkpoint_path=tmp_path / f"arm-{budget}.pt",
            checkpoint_sha256=_digest(f"checkpoint:{budget}"),
            done_sha256=_digest(f"done:{budget}"),
            parent_sha256=rows.PARENT_SHA256,
            source_provenance_sha256=_digest(f"source:{budget}"),
            residual_state_sha256={"down.weight": _digest(f"down:{budget}"),
                                   "up.weight": _digest(f"up:{budget}")},
            update_rows_sha256=_digest(f"updates:{budget}"),
        )
        for budget in rows.BUDGETS
    }
    return checkpoints.CampaignAdmission(
        parent_path=tmp_path / "selected-parent.pt",
        parent_sha256=rows.PARENT_SHA256,
        controller_done_sha256=_digest("controller"),
        supervisor_done_sha256=_digest("supervisor"),
        deployment_config_sha256=_digest("deployment"),
        arms=arms,
        training_launch_receipt_sha256=_digest("launch"),
        capacity_done_sha256=_digest("capacity"),
    )


def _install_reset(monkeypatch: pytest.MonkeyPatch, events: list[Any]):
    def reset(mapper, *, parent_path, parent_sha256, arm):
        del parent_path
        assert parent_sha256 == rows.PARENT_SHA256
        budget = None if arm is None else arm.budget
        events.append(("reset", budget))
        value = 0.0 if budget is None else float(rows.BUDGETS.index(budget) + 1)
        with torch.no_grad():
            mapper.down.fill_(value)
            mapper.up.fill_(-value)
            mapper.frozen.fill_(3.0)
        state = {name: checkpoints.tensor_sha256(tensor)
                 for name, tensor in sorted(mapper.state_dict().items())}
        return {
            "schema_version": checkpoints.SCHEMA,
            "configuration": "untouched-parent" if budget is None else f"arm-train-{budget:05d}",
            "parent_sha256": rows.PARENT_SHA256,
            "parent_residual_state_sha256": {"down.weight": state["down"], "up.weight": state["up"]},
            "residual_checkpoint_sha256": None if arm is None else arm.checkpoint_sha256,
            "residual_state_sha256": {"down.weight": state["down"], "up.weight": state["up"]},
            "frozen_state_sha256": {"frozen": state["frozen"]},
            "frozen_state_unchanged": True,
            "full_parent_reset": True,
        }

    monkeypatch.setattr(executor.checkpoints, "reset_and_apply_configuration", reset)
    return reset


def _materialized(tmp_path: Path, *, split: str = "smoke") -> MaterializedCases:
    count = rows.MODE_BASES[split]
    selected = {budget: values[:count] for budget, values in legacy.cases().items()}
    evidence = case_admission.PreparationEvidence(
        config={}, config_sha256=_digest("config"), projection_sha256=_digest("projection-source"),
        preparation_done_sha256=_digest("preparation"),
        freshness_attestation_sha256=_digest("attestation"), freshness_done_sha256=_digest("freshness"),
        named_private_cases_path=tmp_path / f"{split}-cases.jsonl",
        named_private_cases_sha256=_digest(f"private:{split}"), split=split,
        preparer_path=tmp_path / "prepare.py",
    )
    admitted = case_admission.AdmittedEvaluationCases(
        split=split, cases_by_budget=selected, safe_projection={}, geometry=geometry_for(selected), evidence=evidence)
    lock = rows.held_out_lock_payload(split=split, cases_by_budget=selected)
    output = tmp_path / f"materialized-{split}"
    output.mkdir()
    (output / "case-lock.json").write_text(json.dumps(lock, sort_keys=True) + "\n")
    return MaterializedCases(
        admitted=admitted, output=output,
        selected_private_cases_sha256=_digest(f"selected:{split}"),
        projection_sha256=_digest(f"projection:{split}"), geometry_sha256=_digest(f"geometry:{split}"),
        materialization_done_sha256=_digest(f"materialized:{split}"),
        admission_sha256=_digest(f"admission:{split}"), case_lock=lock,
    )


def _fixed_provenance(
    proofs: dict[str, dict[str, Any]], materialized: MaterializedCases,
) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for name in rows.CHECKPOINT_CONFIGURATIONS:
        values = {key: _digest(f"{name}:{key}") for key in gate.FIXED_PROVENANCE_FIELDS}
        values.update(
            evaluation_policy_sha256=rows.POLICY_SHA256,
            evaluation_adapter_sha256=rows.ADAPTER_SHA256,
            runtime_source_sha256=rows.RUNTIME_SHA256,
            parent_checkpoint_sha256=rows.PARENT_SHA256,
            checkpoint_sha256=(rows.PARENT_SHA256 if name == "untouched-parent"
                               else _digest(f"checkpoint:{name}")),
            mapper_state_sha256=proofs[name]["mapper_state_sha256"],
            configuration_proof_sha256=rows.hash_json(proofs[name]),
        )
        result[name] = values
    # Prove the prospective inventory is independently sufficient before execution.
    executor.split_provenance(result, materialized)
    return result


def _protocol(
    tmp_path: Path, proofs: dict[str, dict[str, Any]], materialized: MaterializedCases,
) -> tuple[Path, str]:
    path = tmp_path / "PROTOCOL.json"
    value = {
        "schema_version": gate.PROTOCOL_SCHEMA,
        "evaluation_policy_sha256": rows.POLICY_SHA256,
        "development_executor_sha256": rows.sha(Path(executor.__file__)),
        "source_sha256": gate.source_index(),
        "receiver_placement": dict(rows.EXPECTED_RECEIVER_PLACEMENT),
        "matrix": gate.MATRIX,
        "rules": gate.FINAL_RULES,
        "frozen_at": 1.0,
        "development_attempt": _digest("attempt"),
        "development_reconstruction": {"prospective": True},
        "cpu_audit_producer_sha256": _digest("cpu-audit-producer"),
        "target_tokenizer_files_sha256": {
            name: GENERATION_SHA if name == "generation_config.json" else _digest(f"tokenizer:{name}")
            for name in gate.TOKENIZER_FILES
        },
        "fixed_configuration_provenance": _fixed_provenance(proofs, materialized),
    }
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path, rows.sha(path)


class FakeAdapter:
    calls = 0
    fail_at: int | None = None
    events: list[Any] = []

    def __init__(self, runtime, source_tokenizer, target_tokenizer, **kwargs) -> None:
        del runtime, source_tokenizer, target_tokenizer, kwargs

    def runtime_provenance(self) -> dict[str, Any]:
        self.events.append(("runtime_provenance",))
        return {"reviewed": True}

    def evaluate_case(self, case, arm, *, max_new_tokens):
        assert max_new_tokens == 8
        type(self).calls += 1
        if self.fail_at is not None and type(self).calls == self.fail_at:
            raise RuntimeError("injected evaluation failure")
        output = legacy.adapter_output(
            arm=arm, case=case, budget=int(case["budget"]), base=int(case["base_index"]), repeat=0)
        output.update(
            schema_version=rows.ADAPTER_SCHEMA,
            case=case["id"],
            answer="unknown", correct=False, counterfactual_correct=False,
            generated_ids=[9], generated_ids_with_terminal=[9, 2], terminal_token_id=2,
            eos_token_ids=[2, 3], terminated=True,
            receiver_placement=dict(rows.EXPECTED_RECEIVER_PLACEMENT),
            receiver_placement_sha256=rows.hash_json(rows.EXPECTED_RECEIVER_PLACEMENT),
        )
        if arm == "split_native":
            output["target_forward_lengths"] = [case["target_prefix_tokens"], case["selected_suffix_tokens"], 1]
        return output


def _setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    events: list[Any] = []
    _install_reset(monkeypatch, events)
    monkeypatch.setattr(executor, "LongContextEvaluationAdapterV4", FakeAdapter)
    FakeAdapter.calls = 0
    FakeAdapter.fail_at = None
    FakeAdapter.events = events
    runtime = SimpleNamespace(mapper=TinyMapper())
    campaign = _campaign(tmp_path)
    proofs = executor.prepare_configuration_proofs(runtime, campaign)
    assert len(events) == 7 and events[-1] == ("reset", None)
    events.clear()
    materialized = _materialized(tmp_path)
    protocol, protocol_sha = _protocol(tmp_path, proofs, materialized)
    return events, runtime, campaign, proofs, materialized, protocol, protocol_sha


def _run(
    tmp_path: Path, setup, *, output_name: str = "stage", materialized=None,
    final_gate_artifacts=None, final_gate_pins=None, final_replay_inputs=None,
):
    events, runtime, campaign, proofs, default_materialized, protocol, protocol_sha = setup
    selected = default_materialized if materialized is None else materialized

    def guard():
        events.append(("guard",))
        return {"held": True}

    return executor.execute_stage(
        output=(tmp_path / output_name).resolve(), split=selected.admitted.split,
        runtime=runtime, source_tokenizer=object(), target_tokenizer=legacy.LocalTokenizer(),
        campaign=campaign, materialized=selected, smoke=default_materialized,
        configuration_proofs=proofs, protocol_path=protocol,
        expected_protocol_sha256=protocol_sha, generation_config_bytes=GENERATION_BYTES,
        expected_generation_config_sha256=GENERATION_SHA, runtime_guard=guard,
        final_gate_artifacts=final_gate_artifacts, final_gate_pins=final_gate_pins,
        final_replay_inputs=final_replay_inputs,
    )


def test_full_smoke_lifecycle_emits_real_900_row_contract_and_retains_low_quality(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    setup = _setup(monkeypatch, tmp_path)
    events = setup[0]
    original_append = executor._append

    def observed_append(stream, value, *, durable=False):
        if "phase" in value:
            events.append(("transition", value["configuration"], value["phase"]))
        return original_append(stream, value, durable=durable)

    monkeypatch.setattr(executor, "_append", observed_append)
    result = _run(tmp_path, setup)
    output = tmp_path / "stage"
    assert result["raw_rows"] == rows.planned_rows("smoke") == 900
    raw = [json.loads(line) for line in (output / "rows.jsonl").read_text().splitlines()]
    assert len(raw) == 900 and all(set(item) == rows.ROW_KEYS for item in raw)
    assert all(item["adapter_output"]["correct"] is False for item in raw)
    report = json.loads((output / "local-row-audit.json").read_bytes())
    assert report["raw_rows"] == 900 and report["quality_gate_applied"] is False
    assert all(item["accuracy"] == 0.0 for item in report["quality"])
    assert json.loads((output / "DONE.json").read_bytes())["status"] == "complete"
    assert len((output / "warmup.jsonl").read_text().splitlines()) == 18
    transitions = [event for event in events if event[0] == "transition"]
    assert len(transitions) == 12
    assert [event for event in events if event[0] == "reset"] == [
        ("reset", None), *(('reset', budget) for budget in rows.BUDGETS)
    ]
    # Every before/after transition is immediately preceded by runtime evidence,
    # and each boundary's evidence is itself preceded by a fresh guard.
    for index, event in enumerate(events):
        if event[0] == "transition" and event[2] == "before":
            assert events[index - 1] == ("runtime_provenance",)
            reset_index = max(i for i in range(index) if events[i][0] == "reset")
            assert events[reset_index - 1] == ("guard",)
        if event[0] == "transition" and event[2] == "after":
            assert events[index - 2:index] == [("guard",), ("runtime_provenance",)]


def test_bad_prospective_provenance_stops_before_guard_or_evaluation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    setup = _setup(monkeypatch, tmp_path)
    events, _runtime, _campaign, _proofs, _materialized, protocol, _sha = setup
    value = json.loads(protocol.read_bytes())
    value["fixed_configuration_provenance"]["untouched-parent"]["evaluation_adapter_sha256"] = "f" * 64
    protocol.write_text(json.dumps(value, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="adapter-v4"):
        _run(tmp_path, (*setup[:-1], rows.sha(protocol)))
    assert events == [] and FakeAdapter.calls == 0 and not (tmp_path / "stage").exists()


@pytest.mark.parametrize("mutation", ["schema", "extra-field"])
def test_protocol_schema_and_exact_field_inventory_stop_before_runtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutation: str,
) -> None:
    setup = _setup(monkeypatch, tmp_path)
    events, _runtime, _campaign, _proofs, _materialized, protocol, _sha = setup
    value = json.loads(protocol.read_bytes())
    if mutation == "schema":
        value["schema_version"] = "foreign-protocol/v9"
    else:
        value["unreviewed"] = _digest("extra")
    protocol.write_text(json.dumps(value, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="protocol schema or fields"):
        _run(tmp_path, (*setup[:-1], rows.sha(protocol)))
    assert events == [] and FakeAdapter.calls == 0 and not (tmp_path / "stage").exists()


def test_failure_preserves_immutable_partial_output_and_refuses_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    setup = _setup(monkeypatch, tmp_path)
    FakeAdapter.fail_at = 25
    with pytest.raises(RuntimeError, match="injected evaluation failure"):
        _run(tmp_path, setup)
    output = tmp_path / "stage"
    failed = json.loads((output / "FAILED.json").read_bytes())
    assert failed["status"] == "failed" and 0 < failed["raw_rows"] < 900
    assert failed["partial_artifacts_preserved"] is True
    assert all(path.stat().st_mode & 0o777 == 0o400 for path in output.iterdir() if path.is_file())
    calls = FakeAdapter.calls
    with pytest.raises(ValueError, match="new canonical stage output"):
        _run(tmp_path, setup)
    assert FakeAdapter.calls == calls


def test_final_stage_requires_completed_gate_before_guard_or_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    setup = _setup(monkeypatch, tmp_path)
    events = setup[0]
    final = _materialized(tmp_path, split="final")
    with pytest.raises(ValueError, match="completed development CPU gate"):
        _run(tmp_path, setup, materialized=final)
    assert events == [] and FakeAdapter.calls == 0 and not (tmp_path / "stage").exists()
