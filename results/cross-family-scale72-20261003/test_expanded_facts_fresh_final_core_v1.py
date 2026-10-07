from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import evaluate_expanded_facts_fresh_final_v1 as evaluator
import supervise_expanded_facts_fresh_final_v1 as supervisor


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def resolve_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluator, "INDEPENDENT_DEVELOPMENT_SHA256", "a" * 64)
    monkeypatch.setattr(
        evaluator, "CPU_AUDIT_SHA256",
        {name: "b" * 64 for name in evaluator.CPU_AUDIT_SHA256},
    )


def test_unresolved_pins_refuse_before_import_or_final_read(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(evaluator, "INDEPENDENT_DEVELOPMENT_SHA256", None)
    called = False

    def imported(_root: Path) -> Any:
        nonlocal called
        called = True
        raise AssertionError

    monkeypatch.setattr(evaluator, "_load_base", imported)
    with pytest.raises(RuntimeError, match="unresolved fresh-final admission pins"):
        evaluator.verify_final_inputs(tmp_path)
    assert called is False


def test_final_metadata_admission_does_not_bind_or_open_final(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    resolve_pins(monkeypatch)
    checkpoint = tmp_path / "expanded-facts-v1/train/checkpoints/step-00512.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    write(tmp_path / "expanded-facts-v1/config.json", {"candidate": "expanded-facts-v1"})
    write(tmp_path / "expanded-facts-evaluation-v1/provenance.json",
          {"placement": {}, "numerical_policy": {}})
    selection = {
        "step": 512, "checkpoint": str(checkpoint),
        "checkpoint_sha256": evaluator.SELECTED_CHECKPOINT_SHA256,
    }
    accepted = {"selection": selection}
    base = SimpleNamespace(
        verify_final_admission=lambda root, output: (accepted, selection),
        verify_training=lambda root: ({"candidate": "expanded-facts-v1"}, [checkpoint], {"ok": True}),
    )
    monkeypatch.setattr(evaluator, "_load_base", lambda root: base)
    monkeypatch.setattr(
        evaluator, "verify_independent_development_audit",
        lambda root: {"acceptance_gates": {f"g{i}": True for i in range(79)}},
    )
    monkeypatch.setattr(
        evaluator, "verify_completed_cpu_audits",
        lambda root: {"proof_sha256": {"proof": "c" * 64}},
    )

    def fake_sha(path: Path) -> str:
        if "data/final.json" in str(path):
            raise AssertionError("metadata admission read final data")
        if path == checkpoint:
            return evaluator.SELECTED_CHECKPOINT_SHA256
        return "d" * 64

    monkeypatch.setattr(evaluator, "sha", fake_sha)
    monkeypatch.setattr(evaluator, "pinned_admission_hashes",
                        lambda root: {"metadata": "f" * 64})
    _, _, actual, lineage = evaluator.verify_final_inputs(tmp_path)
    assert actual == selection
    assert lineage["final_data_read_during_admission"] is False


def test_selection_must_be_exact_step_512(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    resolve_pins(monkeypatch)
    checkpoint = tmp_path / "expanded-facts-v1/train/checkpoints/step-00512.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    selection = {"step": 384, "checkpoint": str(checkpoint),
                 "checkpoint_sha256": evaluator.SELECTED_CHECKPOINT_SHA256}
    base = SimpleNamespace(
        verify_final_admission=lambda root, output: ({"selection": selection}, selection),
        verify_training=lambda root: ({}, [checkpoint], {}),
    )
    monkeypatch.setattr(evaluator, "_load_base", lambda root: base)
    monkeypatch.setattr(evaluator, "verify_independent_development_audit",
                        lambda root: {"acceptance_gates": {f"g{i}": True for i in range(79)}})
    monkeypatch.setattr(evaluator, "verify_completed_cpu_audits",
                        lambda root: {"proof_sha256": {}})
    monkeypatch.setattr(evaluator, "sha", lambda path: evaluator.SELECTED_CHECKPOINT_SHA256)
    with pytest.raises(RuntimeError, match="selected checkpoint differs"):
        evaluator.verify_final_inputs(tmp_path)


def test_cpu_audit_chain_and_no_final_disclosure(monkeypatch: pytest.MonkeyPatch,
                                                  tmp_path: Path) -> None:
    source = tmp_path / "completed-expanded-facts-audit-src-v1/deployment-manifest.json"
    write(source, {"version": "completed-expanded-facts-audit-src-v1"})
    base = tmp_path / "expanded-facts-evaluation-v1/audits-v1"
    common = {
        "campaign": "expanded-facts-evaluation-v1", "validation_passed": True,
        "cpu_only": True,
    }
    tokenizer = base / "development-tokenizer-audit.json"
    checkpoint = base / "checkpoint-hash-validation.json"
    completed = base / "completed-cpu-audits.json"
    decode = base / "generated-token-decode-audit.json"
    write(tokenizer, {**common, "schema_version":
                      "scale72-expanded-facts-development-tokenizer-audit/v1",
                      "final_data_bytes_read": False})
    write(checkpoint, {**common, "schema_version":
                       "scale72-expanded-facts-checkpoint-hash-validation/v1"})
    write(completed, {**common, "schema_version":
                      "scale72-expanded-facts-completed-cpu-audits/v1",
                      "final_data_bytes_read": False, "final_completed": False,
                      "final_supervisor_sha256": None,
                      "tokenizer_audit_sha256": evaluator.sha(tokenizer),
                      "checkpoint_hash_audit_sha256": evaluator.sha(checkpoint)})
    write(decode, {**common, "schema_version":
                   "scale72-expanded-facts-generated-token-decode-audit/v1",
                   "final_data_bytes_read": False, "final_completed": False,
                   "final_supervisor_sha256": None,
                   "artifact_sha256": {"completed_cpu_audits": evaluator.sha(completed)}})
    pins = {str(path.relative_to(tmp_path)): evaluator.sha(path)
            for path in (source, tokenizer, checkpoint, completed, decode)}
    monkeypatch.setattr(evaluator, "CPU_AUDIT_SHA256", pins)
    result = evaluator.verify_completed_cpu_audits(tmp_path)
    assert result["proof_sha256"] == pins
    value = json.loads(decode.read_text())
    value["final_data_bytes_read"] = True
    write(decode, value)
    monkeypatch.setitem(evaluator.CPU_AUDIT_SHA256, str(decode.relative_to(tmp_path)),
                        evaluator.sha(decode))
    with pytest.raises(RuntimeError, match="audit (contract|chain) differs"):
        evaluator.verify_completed_cpu_audits(tmp_path)


def test_bind_final_cases_is_scoped_to_declared_frozen_artifact(
        tmp_path: Path) -> None:
    parent = tmp_path / "campaign-v13"
    final = parent / "data/final.json"
    cases = [{"id": index} for index in range(256)]
    write(final, cases)
    write(parent / "adoption.json", {
        "inherited_artifacts": {"data/final.json": evaluator.sha(final)}})
    scale72 = SimpleNamespace(_load_cases=lambda path: json.loads(path.read_text()))
    base = SimpleNamespace(
        PARENT="campaign-v13",
        _args=lambda config, output: SimpleNamespace(output=output),
        production=lambda root: (scale72, object(), object()),
    )
    args, actual, digest = evaluator.bind_fresh_final_cases(tmp_path, base, {})
    assert args.output == parent
    assert actual == cases
    assert digest == evaluator.sha(final)


def test_run_final_preserves_vetted_scientific_shape(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    output = tmp_path / evaluator.OUTPUT_NAME
    checkpoint = tmp_path / "expanded-facts-v1/train/checkpoints/step-00512.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    selection = {"step": 512, "checkpoint": str(checkpoint),
                 "checkpoint_sha256": evaluator.SELECTED_CHECKPOINT_SHA256}
    calls: dict[str, Any] = {}

    class Runtime:
        pass

    class Closer:
        def close(self) -> None:
            calls["closed"] = calls.get("closed", 0) + 1

    def paired(_dense: Any, _sparse: Any, cases: list[Any], path: Path, **kwargs: Any) -> dict[str, Any]:
        calls.update(kwargs)
        assert len(cases) == 256
        path.write_text("".join(json.dumps({"row": index}) + "\n" for index in range(3840)))
        return {"gates": {"runtime": True}}

    scale72 = SimpleNamespace(
        _load_runtime=lambda args, state: Runtime(),
        _runtime_placement=lambda runtime: {"hf_device_map": {"model": "cuda:0"}},
        _run_unrecorded_8k_warmup=lambda runtime, args, path: write(path, {"ok": True}),
        _optimized_pair=lambda runtime, args: (object(), object(), Closer(), Closer()),
        _development_acceptance=lambda summary, raw: {f"g{i}": True for i in range(79)},
    )
    sparse = SimpleNamespace(run_paired_rows=paired)
    base = SimpleNamespace(
        PARENT="campaign-v13", production=lambda root: (scale72, object(), sparse),
        _configure=lambda torch, seed: {"seed": seed},
        _load_checkpoint=lambda torch, path, step, config: {"state": True},
        _require_acceptance_gates=lambda gates: None,
        event=lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(evaluator, "inherited_lock_fd", lambda root: 9)
    monkeypatch.setattr(evaluator, "verify_final_inputs",
                        lambda root: (base, {"seed": 7}, selection, {"lineage": True}))
    monkeypatch.setattr(evaluator, "bind_fresh_final_cases",
                        lambda root, module, config: (
                            SimpleNamespace(output=tmp_path / "campaign-v13"),
                            [{} for _ in range(256)], "e" * 64))
    monkeypatch.setattr(evaluator, "verify_runtime_binding",
                        lambda runtime, placement, numerical, provenance: {
                            "placement": placement, "numerical_policy": numerical,
                            "model_dtype": {"source": "bfloat16", "target": "bfloat16"}})
    write(tmp_path / "expanded-facts-evaluation-v1/provenance.json", {})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(empty_cache=lambda: None)))
    assert evaluator.run_final(tmp_path, output) == 0
    done = json.loads((output / "final/DONE.json").read_text())
    assert calls["stage"] == "fresh_final"
    assert calls["repeats"] == 3 and calls["include_controls"] is True
    assert calls["checkpoint_sha256"] == evaluator.SELECTED_CHECKPOINT_SHA256
    assert calls["closed"] == 2
    assert done["raw_rows"] == 3840 and len(done["quality_gates"]) == 79
    assert done["selection_or_tuning_on_final"] is False


def test_supervisor_metadata_admission_never_binds_final_cases(
        monkeypatch: pytest.MonkeyPatch) -> None:
    training = {"checkpoint_sha256": {
        "step-00512.pt": supervisor.SELECTED_CHECKPOINT_SHA256}}
    base = object()
    fake = SimpleNamespace(
        verify_final_inputs=lambda root: (
            base, {"candidate": "expanded-facts-v1"},
            {"step": 512, "checkpoint_sha256": supervisor.SELECTED_CHECKPOINT_SHA256},
            {"development_accepted_sha256": "a" * 64,
             "independent_development_validation_sha256": "b" * 64,
             "independent_acceptance_gate_count": 79,
             "completed_cpu_audit_sha256": {"proof": "c" * 64},
             "pinned_admission_sha256": {"metadata": "d" * 64},
             "verified_training": training},
        ),
        bind_fresh_final_cases=lambda *args: (_ for _ in ()).throw(
            AssertionError("preflight bound final cases")),
    )
    monkeypatch.setattr(supervisor, "_module", lambda path, name: SimpleNamespace(
        verify_completed_training=lambda evaluator: training))
    result = supervisor.metadata_admission(fake)
    assert result["final_data_read"] is False
    assert result["accepted_development"]["selected_step"] == 512
    assert result["pinned_admission_sha256"] == {"metadata": "d" * 64}


def test_runtime_binding_matches_development_except_free_bytes() -> None:
    placement = {
        "cuda_devices": [
            {"index": index, "uuid": f"uuid-{index}", "name": "H100",
             "total_bytes": 80, "free_bytes": 60} for index in range(4)],
        "hf_device_map": {"model.embed_tokens": 1, "lm_head": 3},
        "mapper_devices": ["cuda:0"], "source_input_device": "cuda:0",
        "target_layer_devices": ["cuda:1"] * 27 + ["cuda:2"] * 27 + ["cuda:3"] * 26,
    }
    expected = json.loads(json.dumps(placement))
    for device in expected["cuda_devices"]:
        device["free_bytes"] = 1
    numerical = {"float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False}
    runtime = SimpleNamespace(
        source=SimpleNamespace(dtype="torch.bfloat16"),
        target=SimpleNamespace(dtype="torch.bfloat16"),
    )
    result = evaluator.verify_runtime_binding(
        runtime, placement, numerical,
        {"placement": expected, "numerical_policy": numerical})
    assert all("free_bytes" not in item for item in result["placement"]["cuda_devices"])
    changed = json.loads(json.dumps(placement))
    changed["cuda_devices"][0]["uuid"] = "other"
    with pytest.raises(RuntimeError, match="placement or numerical policy differs"):
        evaluator.verify_runtime_binding(
            runtime, changed, numerical,
            {"placement": expected, "numerical_policy": numerical})
    with pytest.raises(RuntimeError, match="placement or numerical policy differs"):
        evaluator.verify_runtime_binding(
            runtime, placement, {**numerical, "float32_matmul_precision": "medium"},
            {"placement": expected, "numerical_policy": numerical})


def test_postrun_pinned_recheck_detects_metadata_mutation(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(evaluator, "require_pins", lambda: None)
    monkeypatch.setattr(evaluator, "pinned_admission_hashes",
                        lambda root: {"checkpoint": "after"})
    with pytest.raises(RuntimeError, match="changed during evaluation"):
        evaluator.recheck_pinned_admission(tmp_path, {"checkpoint": "before"})


def test_gpu_admission_uses_only_zero_through_three(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def run(*args: Any, **kwargs: Any) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        if calls == 1:
            return SimpleNamespace(stdout="\n".join(
                [f"{index}, gpu-{index}, {81000 if index < 4 else 1}" for index in range(8)]))
        return SimpleNamespace(stdout="gpu-7, 999, other-work\n")

    monkeypatch.setattr(supervisor.subprocess, "run", run)
    result = supervisor.gpu_admission()
    assert [row[0] for row in result["gpus"]] == ["0", "1", "2", "3"]


def test_predecessor_final_marker_blocks_fresh_attempt(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    monkeypatch.setattr(supervisor, "SOURCE", tmp_path / "expanded-facts-fresh-final-src-v1")
    monkeypatch.setattr(supervisor, "OUTPUT", tmp_path / "expanded-facts-fresh-final-v1")
    monkeypatch.setattr(supervisor, "BASE_OUTPUT", tmp_path / "expanded-facts-evaluation-v1")
    (supervisor.BASE_OUTPUT / "final").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="predecessor final"):
        supervisor.require_fresh()


def test_validate_done_rejects_boolean_exit_code(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    output = tmp_path / "expanded-facts-fresh-final-v1"
    final = output / "final"
    final.mkdir(parents=True)
    (final / "rows.jsonl").write_text("{}\n" * 3840)
    write(final / "summary.json", {})
    write(final / "warmup-8k.json", {})
    write(output / "provenance.json", {})
    artifacts = {name: supervisor.sha(path) for name, path in {
        "rows": final / "rows.jsonl", "summary": final / "summary.json",
        "warmup": final / "warmup-8k.json", "provenance": output / "provenance.json",
    }.items()}
    write(final / "DONE.json", {
        "schema_version": "scale72-expanded-facts-fresh-final/v1", "status": "complete",
        "exit_code": True, "evaluation_completed": True, "quality_passed": True,
        "quality_gates": {f"g{i}": True for i in range(79)}, "raw_rows": 3840,
        "cases": 256, "selected_step": 512,
        "checkpoint_sha256": supervisor.SELECTED_CHECKPOINT_SHA256,
        "artifact_sha256": artifacts,
    })
    monkeypatch.setattr(supervisor, "OUTPUT", output)
    with pytest.raises(RuntimeError, match="DONE contract differs"):
        supervisor.validate_done()
