from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


RUN = load("test_diversity_evaluation_recovery", HERE / "run.py")
LAUNCH = load("test_diversity_evaluation_recovery_launch", HERE / "launch.py")


def budget() -> dict[str, int]:
    return {
        "reserve_bytes": RUN.RESERVE_BYTES, "journal_max_bytes": RUN.JOURNAL_MAX_BYTES,
        "concurrency_headroom_bytes": RUN.HEADROOM_BYTES,
        "phase_peak_bytes": RUN.PHASE_PEAK_BYTES,
    }


def test_exact_recovery_label_partition() -> None:
    assert len(RUN.COMPLETED_LABELS) == 9
    assert RUN.REMAINING_LABEL_ARMS == (
        ("reference-no_context", "no_context"),
        ("baseline-wrong_source", "wrong_source"),
        ("baseline-sourcezero", "sourcezero"),
        ("selected-wrong_source", "wrong_source"),
        ("selected-sourcezero", "sourcezero"),
    )
    assert len(set(RUN.COMPLETED_LABELS) | {row[0] for row in RUN.REMAINING_LABEL_ARMS}) == 14
    assert RUN.RECOVERY_PLAN == (
        ("reference-no_context", "no_context", "selected"),
        ("baseline-wrong_source", "wrong_source", "v8"),
        ("baseline-sourcezero", "sourcezero", "v8"),
        ("selected-wrong_source", "wrong_source", "selected"),
        ("selected-sourcezero", "sourcezero", "selected"),
    )


def test_binding_tamper_and_existing_output_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "bound.json"
    path.write_text("{}")
    binding = {"path": str(path), "bytes": 2,
               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert RUN.direct_binding(binding, "fixture") == path
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="changed"):
        RUN.direct_binding(binding, "fixture")
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError):
        RUN.execute_stage(output, lambda: {})


def test_evaluation_admission_counts_committed_journals_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol = {"evaluation_storage_budget": budget()}
    output = tmp_path / "output"
    output.mkdir()
    (output / "journal.jsonl").write_bytes(b"x" * 100)
    record = RUN.admit_resources(protocol, output, free_bytes=RUN.PHASE_PEAK_BYTES - 100)
    assert record["committed_journal_bytes"] == 100
    with pytest.raises(RuntimeError, match="admission failed"):
        RUN.admit_resources(protocol, output, free_bytes=RUN.PHASE_PEAK_BYTES - 101)
    monkeypatch.setattr(RUN, "_journal_bytes", lambda _output: RUN.JOURNAL_MAX_BYTES + 1)
    with pytest.raises(RuntimeError, match="allowance"):
        RUN.admit_resources(protocol, output, free_bytes=RUN.PHASE_PEAK_BYTES)


def test_runtime_and_checkpoint_mismatch_rejected(tmp_path: Path) -> None:
    runtime = {
        "alignment": "overlap",
        "source": {"attention": "sdpa", "device": "mps:0", "dtype": "torch.bfloat16",
                   "model_type": "llama", "requires_grad": False, "training": False},
        "target": {"attention": "eager", "device": "mps:0", "dtype": "torch.float16",
                   "model_type": "qwen3", "requires_grad": False, "training": False},
        "mapper": {"dtype": "torch.float32", "normalization": False, "rank": 64},
        "runtime": {"python": "3", "torch": "2", "transformers": "4"},
    }
    RUN.validate_runtime_provenance(runtime)
    runtime["target"]["dtype"] = "torch.bfloat16"
    with pytest.raises(ValueError, match="provenance"):
        RUN.validate_runtime_provenance(runtime)
    checkpoint = tmp_path / "selected.pt"
    checkpoint.write_bytes(b"selected")
    digest = RUN.file_sha(checkpoint)
    RUN.verify_frozen_files({checkpoint: digest})
    checkpoint.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="checkpoint changed"):
        RUN.verify_frozen_files({checkpoint: digest})


def test_protocol_file_and_canonical_object_hashes_are_unambiguous(tmp_path: Path) -> None:
    protocol = {"schema": RUN.SCHEMA, "value": 1}
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol, indent=2) + "\n")
    provenance = RUN.protocol_provenance(protocol, path)
    assert provenance["recovery_protocol_file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert provenance["recovery_protocol_canonical_object_sha256"] == hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert provenance["recovery_protocol_file_sha256"] != provenance[
        "recovery_protocol_canonical_object_sha256"
    ]


def test_completion_revalidates_all_bound_provenance(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact"
    artifact.write_text("frozen")
    binding = {"path": str(artifact), "bytes": artifact.stat().st_size,
               "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}
    names = (
        "runner", "supervisor", "original_runner", "scorer", "old_driver",
        "frozen_helper", "curriculum_data", "plan", "recovery_contract",
        "original_protocol", "original_failed", "original_runtime",
        "original_selection", "original_candidates", "dev_cases", "data_manifest",
        "data_review", "v8_checkpoint", "selected_checkpoint",
    )
    protocol = {
        **{name: binding for name in names},
        "original_measurements": {label: binding for label in RUN.COMPLETED_LABELS},
        "preparation_files": [binding], "implementation_files": [binding],
        "models": {
            "source": {"config": binding, "tokenizer_files": [binding]},
            "target": {"config": binding, "tokenizer_files": [binding]},
        },
    }
    candidate = tmp_path / "candidates.json"
    candidate.write_text("candidates")
    candidate_binding = {"path": str(candidate), "bytes": candidate.stat().st_size,
                         "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest()}
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("tokenizer")
    tokenizer_binding = {"path": str(tokenizer), "bytes": tokenizer.stat().st_size,
                         "sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest()}
    protocol["original_candidates"] = candidate_binding
    protocol["models"]["target"]["tokenizer_files"] = [tokenizer_binding]
    RUN.revalidate_completion_bindings(protocol)
    candidate.write_text("mutated")
    with pytest.raises(ValueError, match="completion original_candidates binding changed"):
        RUN.revalidate_completion_bindings(protocol)
    candidate.write_text("candidates")
    tokenizer.write_text("mutated")
    with pytest.raises(ValueError, match="completion target tokenizer 0 binding changed"):
        RUN.revalidate_completion_bindings(protocol)


def test_native_parity_requires_tokens_eos_nll_and_hook_geometry() -> None:
    class Scorer:
        @staticmethod
        def _validate_row(_row: dict[str, Any], _case: dict[str, Any], _arm: str) -> None:
            return None

        @staticmethod
        def _ids_digest(ids: list[int]) -> str:
            return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()

    case = {"id": "c", "target_prefix_tokens": 10, "target_suffix_tokens": 2,
            "target_full_ids_sha256": "prompt"}
    row = {"case": "c", "measurement": "runtime-parity-native",
           "generated_tokens": [5], "terminated": True,
           "gold_first_token_nll": 0.25, "target_forward_lengths": [12, 1]}
    evidence = {
        "rows": [row], "source_forwards": [], "sourcezero_pre_mapper": [],
        "targetzero_pre_cache": [],
        "target_forwards": [
            {"measurement": "runtime-parity-native", "arm": "native", "case_id": "c",
             "batch_size": 1, "input_tokens": 12, "has_cache": False,
             "cache_length": None, "input_ids_sha256": "prompt"},
            {"measurement": "runtime-parity-native", "arm": "native", "case_id": "c",
             "batch_size": 1, "input_tokens": 1, "has_cache": True,
             "cache_length": 12, "input_ids_sha256": Scorer._ids_digest([5])},
        ],
    }
    old = {"rows": [dict(row)]}
    RUN.validate_native_parity(Scorer(), [case], "runtime-parity-native", evidence, old)
    evidence["rows"][0]["gold_first_token_nll"] += 2e-6
    with pytest.raises(ValueError, match="differs"):
        RUN.validate_native_parity(Scorer(), [case], "runtime-parity-native", evidence, old)
    evidence["rows"][0]["gold_first_token_nll"] = 0.25
    evidence["rows"][0]["measurement"] = "wrong-label"
    with pytest.raises(ValueError, match="provenance"):
        RUN.validate_native_parity(Scorer(), [case], "runtime-parity-native", evidence, old)


def test_combined_score_uses_frozen_step_and_explicit_reuse() -> None:
    class Scorer:
        @staticmethod
        def measurement_labels() -> tuple[str, ...]:
            return ("old", "new")

        @staticmethod
        def expected_reuse(step: int) -> dict[str, Any]:
            assert step == 256
            return {"selected_step": step}

        @staticmethod
        def score_development(
            cases: list[dict[str, Any]], measurements: dict[str, Any], *,
            selected_step: int, reuse: dict[str, Any],
        ) -> dict[str, Any]:
            assert selected_step == 256 and list(measurements) == ["old", "new"]
            assert reuse == {"selected_step": 256} and cases == [{"id": "case"}]
            return {"passed": True}

    reuse, score = RUN.score_combined(
        Scorer(), [{"id": "case"}], {"new": {}, "old": {}},
    )
    assert reuse == {"selected_step": 256} and score == {"passed": True}
    with pytest.raises(ValueError, match="incomplete"):
        RUN.score_combined(Scorer(), [], {"old": {}})


class Child:
    def __init__(self, output: Path, error: BaseException | None = None) -> None:
        self.output, self.error, self.terminated = output, error, False

    def wait(self, timeout: int | None = None) -> int:
        if self.error is not None and not self.terminated:
            raise self.error
        if not self.output.exists():
            self.output.mkdir()
            (self.output / "DONE.json").write_text('{"remaining_measurements":5}')
            (self.output / "exit.json").write_text('{"exit_code":0,"status":"done"}')
        return 0

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("evaluation", 21600), KeyboardInterrupt()])
def test_orchestrator_reaps_owned_child_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException,
) -> None:
    output = tmp_path / "output"
    child = Child(output / "evaluation", error)
    monkeypatch.setattr(RUN, "_admit_parent", lambda *_args: {"free": 1})
    assert RUN.orchestrate(tmp_path / "protocol.json", {}, output, 9,
                           lambda *_args, **_kwargs: child) == 1
    assert child.terminated and (output / "FAILED.json").is_file()


def test_execute_stage_records_failure_without_touching_original(tmp_path: Path) -> None:
    output = tmp_path / "new"
    original = tmp_path / "old-FAILED.json"
    original.write_text('{"old":true}')

    def fail() -> dict[str, Any]:
        raise RuntimeError("evaluation failed")

    assert RUN.execute_stage(output, fail) == 1
    assert json.loads(original.read_text()) == {"old": True}
    assert "evaluation failed" in (output / "FAILED.json").read_text()


def test_launcher_uses_evaluation_only_peak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    protocol = {"evaluation_storage_budget": {"phase_peak_bytes": 1000},
                "min_memory_free_percent": 70}
    monkeypatch.setattr(LAUNCH.shutil, "disk_usage", lambda _path: type("Usage", (), {"free": 999})())
    monkeypatch.setattr(LAUNCH.subprocess, "run", lambda *_args, **_kwargs: type(
        "Result", (), {"stdout": "System-wide memory free percentage: 90%"})())
    with pytest.raises(RuntimeError, match="admission failed"):
        LAUNCH.admit_evaluation(protocol, tmp_path / "output")


def test_mocked_evaluation_stage_load_order_reuse_and_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = tmp_path / "selected.pt"
    v8 = tmp_path / "v8.pt"
    selected.write_bytes(b"selected")
    v8.write_bytes(b"v8")
    loads: list[Path] = []
    measured: list[tuple[str, str]] = []

    class Handle:
        @staticmethod
        def remove() -> None:
            return None

    class Model:
        @staticmethod
        def parameters() -> list[Any]:
            return []

        @staticmethod
        def register_forward_pre_hook(*_args: Any, **_kwargs: Any) -> Handle:
            return Handle()

    class Mapper(Model):
        pass

    class Experiment:
        source, target, mapper = Model(), Model(), Mapper()

        def load(self, path: Path) -> None:
            loads.append(Path(path))
            self.mapper = Mapper()

    exp = Experiment()
    runtime = {
        "runtime": {"python": "test", "torch": "test", "transformers": "test"},
        "source": {}, "target": {}, "mapper": {}, "alignment": "overlap",
    }

    class Original:
        @staticmethod
        def _experiment(*_args: Any) -> Experiment:
            return exp

        @staticmethod
        def runtime_metadata(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return dict(runtime)

        @staticmethod
        def evaluate_measurement(
            _exp: Any, _cases: Any, label: str, arm: str, *_args: Any,
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            measured.append((label, arm))
            measurement = {"rows": []}
            RUN.json_write(_args[3] / f"measurement-{label}.json", measurement)
            return measurement, {}

    class Helper:
        @staticmethod
        def load_archived_implementation(_protocol: Any) -> object:
            return object()

    class Probe:
        @staticmethod
        def _binding(_binding: Any, _label: str) -> Path:
            return tmp_path / "helper.py"

        @staticmethod
        def load_helper(_path: Path) -> Helper:
            return Helper()

    labels = (*RUN.COMPLETED_LABELS, *(label for label, _arm in RUN.REMAINING_LABEL_ARMS))

    class Scorer:
        @staticmethod
        def measurement_labels() -> tuple[str, ...]:
            return labels

        @staticmethod
        def expected_reuse(step: int) -> dict[str, Any]:
            assert step == 256
            return {"unique_measured_rows": 14336}

        @staticmethod
        def score_development(
            _dev: Any, measurements: dict[str, Any], *, selected_step: int, reuse: Any,
        ) -> dict[str, Any]:
            assert selected_step == 256 and tuple(measurements) == labels
            assert len(measurements) == 14 and reuse["unique_measured_rows"] == 14336
            return {"passed": True}

    fake_mps = type("MPS", (), {
        "set_per_process_memory_fraction": staticmethod(lambda _value: None),
        "synchronize": staticmethod(lambda: None), "empty_cache": staticmethod(lambda: None),
        "current_allocated_memory": staticmethod(lambda: 0),
        "driver_allocated_memory": staticmethod(lambda: 0),
        "recommended_max_memory": staticmethod(lambda: 0),
    })()
    monkeypatch.setitem(sys.modules, "torch", type("Torch", (), {"mps": fake_mps,
                                                                  "__version__": "test"})())
    monkeypatch.setitem(sys.modules, "transformers", type("Transformers", (), {
        "__version__": "test",
    })())
    monkeypatch.setattr(RUN, "admit_resources", lambda *_args, **_kwargs: {"free": 1})
    monkeypatch.setattr(RUN, "direct_binding", lambda *_args, **_kwargs: tmp_path / "bound")
    monkeypatch.setattr(RUN, "revalidate_completion_bindings", lambda _protocol: None)
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text("{}")
    protocol = {
        "frozen_helper": {}, "selected_checkpoint": {"sha256": RUN.file_sha(selected)},
        "v8_checkpoint": {"sha256": RUN.file_sha(v8)},
        "original_protocol": {}, "original_selection": {}, "original_runtime": {},
        "original_measurements": {label: {"sha256": label} for label in RUN.COMPLETED_LABELS},
    }
    validated = {
        "original": Original(), "original_protocol": {"frozen_helper": {}},
        "original_validated": {"probe": Probe(), "data_module": object()},
        "paths": {"selected_checkpoint": selected, "v8_checkpoint": v8},
        "original_runtime": runtime, "dev": [], "scorer": Scorer(),
        "development_index": {}, "parity_cases": [],
        "protocol_path": protocol_path,
        "measurements": {label: {"rows": []} for label in RUN.COMPLETED_LABELS},
    }
    output = tmp_path / "output"
    output.mkdir()
    result = RUN.evaluation_stage(protocol, validated, output)
    assert loads == [selected, v8, selected]
    assert measured == [("runtime-parity-native", "native"), *RUN.REMAINING_LABEL_ARMS]
    assert result["parity_rows"] == 8 and result["reused_scored_rows"] == 9216
    assert result["new_scored_rows"] == 5120 and result["total_scored_rows"] == 14336
    assert result["physical_rows_produced_in_recovery"] == 5128
