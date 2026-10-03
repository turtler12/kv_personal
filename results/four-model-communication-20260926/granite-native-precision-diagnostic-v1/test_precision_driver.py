from __future__ import annotations

import importlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
driver = importlib.import_module("precision_driver")
metrics = importlib.import_module("precision_metrics")


def _binding(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": driver.digest(path),
    }


def _protocol(tmp_path: Path) -> dict[str, Any]:
    support = HERE.parent / "layer-correspondence-audit-v2"
    data = HERE.parent / "layer-correspondence-audit-v1" / "cases-v1.json"
    payload = json.loads(data.read_text())
    paths = {
        "precision_driver.py": HERE / "precision_driver.py",
        "precision_metrics.py": HERE / "precision_metrics.py",
        "roster_runtime.py": support / "roster_runtime.py",
        "mesh_rendering.py": support / "mesh_rendering.py",
        "mesh_architectures.py": support / "mesh_architectures.py",
        "transfer_runtime.py": support / "transfer_runtime.py",
        "continuation_scoring.py": support / "continuation_scoring.py",
    }
    return {
        "schema": "granite-native-precision-diagnostic-protocol/v1",
        "seed": 2026100118,
        "worker": "h100",
        "output": str((tmp_path / "output").resolve()),
        "gpu_uuid": "GPU-test",
        "protected_pid": 1,
        "lock": {"path": "/tmp/test.lock", "device": 1, "inode": 2},
        "minimum_free_bytes": 1,
        "allocator_limit_bytes": 1,
        "process_ceiling_bytes": 2,
        "queue_timeout_seconds": 1,
        "runtime_timeout_seconds": 1,
        "code": {name: _binding(path) for name, path in paths.items()},
        "data": _binding(data),
        "plan": _binding(HERE / "PLAN.md"),
        "model": payload["edges"]["phi3_to_granite"]["target_model_spec"],
        **driver.FLAGS,
    }


def test_actual_frozen_data_protocol_and_validate_only_cli(tmp_path: Path):
    stage = tmp_path / "stage"
    stage.mkdir()
    support = HERE.parent / "layer-correspondence-audit-v2"
    for name in ("precision_driver.py", "precision_metrics.py"):
        shutil.copy2(HERE / name, stage / name)
    for name in (
        "roster_runtime.py",
        "mesh_rendering.py",
        "mesh_architectures.py",
        "transfer_runtime.py",
        "continuation_scoring.py",
    ):
        shutil.copy2(support / name, stage / name)
    protocol = _protocol(tmp_path)
    protocol["code"] = {name: _binding(stage / name) for name in protocol["code"]}
    _edge, cases = driver.validate_protocol(protocol)
    assert len(cases) == 32
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol, sort_keys=True))
    completed = subprocess.run(
        [
            sys.executable,
            str(stage / "precision_driver.py"),
            "--protocol",
            str(path),
            "--sha256",
            driver.digest(path),
            "--validate-only",
        ],
        check=True,
        text=True,
        capture_output=True,
        cwd=stage,
    )
    value = json.loads(completed.stdout)
    assert value["validated"] is True and value["cases"] == 32
    assert value["domains"] == list(driver.DOMAINS)
    assert value["import_closure"]["cuda_initialized"] is False
    assert value["import_closure"]["modules"] == [
        "mesh_architectures",
        "mesh_rendering",
        "roster_runtime",
        "transfer_runtime",
        "continuation_scoring",
        "precision_metrics",
        "transformers",
    ]


def test_protocol_scope_and_runtime_bounds_fail_closed(tmp_path: Path):
    protocol = _protocol(tmp_path)
    protocol["qualification_allowed"] = True
    with pytest.raises(ValueError, match="scope changed"):
        driver.validate_protocol(protocol)
    protocol = _protocol(tmp_path)
    protocol["allocator_limit_bytes"] = 3
    with pytest.raises(ValueError, match="runtime bounds"):
        driver.validate_protocol(protocol)
    protocol = _protocol(tmp_path)
    payload = json.loads(Path(protocol["data"]["path"]).read_text())
    fit = next(
        case
        for case in payload["edges"]["phi3_to_granite"]["cases"]
        if case["audit_split"] == "fit"
    )
    fit["quartile"] = "q2" if fit["quartile"] != "q2" else "q3"
    mutated = tmp_path / "mutated-cases.json"
    mutated.write_text(json.dumps(payload))
    protocol["data"] = _binding(mutated)
    with pytest.raises(ValueError, match="cohort changed"):
        driver.validate_protocol(protocol)


def test_build_runtime_uses_only_load_dtype_as_domain_difference():
    calls: list[dict[str, Any]] = []

    class Model:
        config = SimpleNamespace(model_type="granite")
        generation_config = SimpleNamespace(eos_token_id=7)

        def __init__(self, dtype: torch.dtype):
            self.parameter = torch.ones(1, dtype=dtype)
            value = 0 if dtype == torch.float16 else 1
            self.model = SimpleNamespace(
                layers=[
                    SimpleNamespace(
                        self_attn=SimpleNamespace(
                            q_proj=SimpleNamespace(
                                weight=torch.full((1, 1), value, dtype=dtype)
                            ),
                            k_proj=SimpleNamespace(
                                weight=torch.full((1, 1), value, dtype=dtype)
                            ),
                        )
                    )
                    for _ in range(30)
                ]
            )

        def parameters(self) -> list[torch.Tensor]:
            return [self.parameter]

        def to(self, **kwargs: Any) -> Model:
            calls[-1]["to"] = kwargs
            self.parameter = self.parameter.to(dtype=kwargs["dtype"])
            for layer in self.model.layers:
                layer.self_attn.q_proj.weight = layer.self_attn.q_proj.weight.to(
                    dtype=kwargs["dtype"]
                )
                layer.self_attn.k_proj.weight = layer.self_attn.k_proj.weight.to(
                    dtype=kwargs["dtype"]
                )
            return self

        def eval(self) -> Model:
            return self

        def requires_grad_(self, value: bool) -> Model:
            calls[-1]["requires_grad"] = value
            return self

        def register_forward_pre_hook(self, hook: Any, *, with_kwargs: bool) -> None:
            calls[-1]["hook"] = (hook, with_kwargs)

    class Factory:
        @staticmethod
        def from_pretrained(path: str, **kwargs: Any) -> Model:
            calls.append({"path": path, **kwargs})
            return Model(kwargs["dtype"])

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda *_a, **_k: SimpleNamespace()
        ),
        AutoModelForCausalLM=Factory,
    )

    class NativeRuntime:
        pass

    roster = SimpleNamespace(
        NativeRuntime=NativeRuntime,
        _verify_model_spec=lambda _spec: None,
        _validate_execution_domain=lambda _torch, _model: None,
    )
    spec = {
        "path": "/model",
        "identity": {},
        "artifact_manifest": {"manifest_sha256": "a"},
    }
    for domain, expected in zip(
        driver.DOMAINS, (torch.float16, torch.bfloat16), strict=True
    ):
        runtime = driver.build_runtime(
            domain, spec, torch, transformers, SimpleNamespace(), roster
        )
        assert runtime.device == torch.device("cuda:0")
        assert calls[-1]["dtype"] == expected
        assert calls[-1]["to"] == {
            "device": torch.device("cuda:0"),
            "dtype": torch.float32,
        }
        assert calls[-1]["requires_grad"] is False
        evidence = runtime.load_precision_evidence
        assert evidence["all_implicated_values_preserved_exactly"] is True
        expected_nonzero = 0 if domain == driver.DOMAINS[0] else 1
        assert {row["fp32_nonzero"] for row in evidence["implicated_coefficients"]} == {
            expected_nonzero
        }


def test_measure_domain_preserves_primary_and_persists_strict_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    sentinel = SimpleNamespace()
    monkeypatch.setattr(driver, "build_runtime", lambda *_a, **_k: sentinel)
    monkeypatch.setattr(
        driver,
        "ProcessMemoryMonitor",
        lambda *_a, **_k: SimpleNamespace(
            start=lambda: None,
            finish=lambda: (_ for _ in ()).throw(
                RuntimeError("secondary monitor failure")
            ),
        ),
    )

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        retained = bytearray(1024)
        assert retained
        raise RuntimeError("primary measurement failure")

    monkeypatch.setattr(driver, "_measure_loaded", fail)
    roster = SimpleNamespace(
        _final_cleanup=lambda _torch, runtime: {
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "strict_zero": runtime is sentinel,
        }
    )
    with pytest.raises(RuntimeError, match="primary measurement failure"):
        driver.measure_domain(
            driver.DOMAINS[0],
            1,
            {"model": {}, "process_ceiling_bytes": 10},
            [],
            tmp_path,
            object(),
            object(),
            object(),
            roster,
            object(),
            object(),
            object(),
            object(),
        )
    receipt = json.loads(
        (tmp_path / f"repeat-1-{driver.DOMAINS[0]}-cleanup.json").read_text()
    )
    assert receipt["strict_zero"] is True
    assert receipt["cleanup_error"] is None
    assert all(receipt[name] is False for name in driver.FLAGS)


def test_measure_domain_finish_failure_still_cleans_and_preserves_finish_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    sentinel = SimpleNamespace()
    monkeypatch.setattr(driver, "build_runtime", lambda *_a, **_k: sentinel)
    monkeypatch.setattr(driver, "_measure_loaded", lambda *_a, **_k: ({}, []))
    monkeypatch.setattr(
        driver,
        "ProcessMemoryMonitor",
        lambda *_a, **_k: SimpleNamespace(
            start=lambda: None,
            finish=lambda: (_ for _ in ()).throw(RuntimeError("late monitor failure")),
        ),
    )
    cleanup_calls: list[Any] = []

    def cleanup(_torch: Any, runtime: Any) -> dict[str, Any]:
        cleanup_calls.append(runtime)
        return {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}

    roster = SimpleNamespace(_final_cleanup=cleanup)
    with pytest.raises(RuntimeError, match="late monitor failure"):
        driver.measure_domain(
            driver.DOMAINS[0],
            1,
            {"model": {}, "process_ceiling_bytes": 10},
            [],
            tmp_path,
            object(),
            object(),
            object(),
            roster,
            object(),
            object(),
            object(),
            object(),
        )
    assert cleanup_calls == [sentinel]
    receipt = json.loads(
        (tmp_path / f"repeat-1-{driver.DOMAINS[0]}-cleanup.json").read_text()
    )
    assert receipt["strict_zero"] is True


def test_greedy_native_uses_one_initial_and_seven_cached_forwards():
    runtime = SimpleNamespace(
        trace=[],
        _native_prefix_length=0,
        _forward_purpose=None,
        eos_ids={9},
        tokenizer=SimpleNamespace(
            decode=lambda tokens, **_kwargs: ",".join(str(value) for value in tokens)
        ),
        ids=lambda values: torch.tensor([values], dtype=torch.long),
    )

    class Cache:
        def __init__(self, length: int):
            self.length = length

        def get_seq_length(self) -> int:
            return self.length

    class Model:
        calls = 0

        def __call__(
            self,
            *,
            input_ids: torch.Tensor,
            past_key_values: Any = None,
            **_kwargs: Any,
        ) -> Any:
            self.calls += 1
            runtime.trace.append(
                {
                    "purpose": runtime._forward_purpose,
                    "input_tokens": int(input_ids.shape[-1]),
                    "input_ids_sha256": driver.canonical(input_ids.tolist()),
                    "cache_present": past_key_values is not None,
                    "cache_seq_length": (
                        past_key_values.get_seq_length()
                        if past_key_values is not None
                        else 0
                    ),
                    "prefix_tokens_forwarded": runtime._native_prefix_length,
                }
            )
            logits = torch.zeros(1, 1, 10)
            logits[..., self.calls] = 1
            old = past_key_values.get_seq_length() if past_key_values is not None else 3
            return SimpleNamespace(logits=logits, past_key_values=Cache(old + 1))

    runtime.model = Model()
    row = driver.greedy_natural(
        runtime,
        {"prefix_ids": [4, 5], "continuation_ids": [6, *range(64)]},
        torch,
        metrics,
    )
    assert row["tokens"] == list(range(1, 9))
    assert row["terminated"] is False
    assert len(row["trace"]) == 8
    assert row["trace"][0]["cache_present"] is False
    assert all(trace["cache_present"] is True for trace in row["trace"][1:])
    assert row["decoded_response"] == "1,2,3,4,5,6,7,8"


def test_process_memory_monitor_records_peak_and_interrupts_on_ceiling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    values = iter((10, 20))
    monkeypatch.setattr(driver, "_owned_gpu_bytes", lambda _uuid: next(values))
    signals: list[tuple[int, signal.Signals]] = []
    monkeypatch.setattr(
        driver.os, "kill", lambda pid, value: signals.append((pid, value))
    )
    monitor = driver.ProcessMemoryMonitor(
        {"gpu_uuid": "GPU-test", "process_ceiling_bytes": 15},
        tmp_path,
        1,
        driver.DOMAINS[0],
    )
    monitor.start()
    assert monitor.violation.wait(timeout=2)
    summary = monitor.finish()
    assert summary["within_process_ceiling"] is False
    assert summary["peak_own_bytes"] == 20 and summary["samples"] == 2
    assert signals == [(driver.os.getpid(), signal.SIGUSR1)]
    rows = [json.loads(line) for line in monitor.path.read_text().splitlines()]
    assert [row["own_bytes"] for row in rows] == [10, 20]
    assert all(all(row[name] is False for name in driver.FLAGS) for row in rows)


def test_process_memory_monitor_query_failure_is_bounded_and_signaled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        driver,
        "_owned_gpu_bytes",
        lambda _uuid: (_ for _ in ()).throw(subprocess.TimeoutExpired("nvidia-smi", 5)),
    )
    signals: list[int] = []
    monkeypatch.setattr(driver.os, "kill", lambda _pid, value: signals.append(value))
    monitor = driver.ProcessMemoryMonitor(
        {"gpu_uuid": "GPU-test", "process_ceiling_bytes": 15},
        tmp_path,
        2,
        driver.DOMAINS[1],
    )
    monitor.start()
    assert monitor.violation.wait(timeout=2)
    summary = monitor.finish()
    assert summary["within_process_ceiling"] is False
    assert "TimeoutExpired" in (summary["error"] or "")
    assert signals == [signal.SIGUSR1]
    assert monitor.thread.is_alive() is False


def test_execute_counterbalances_four_loads_and_publishes_terminal_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    class Matmul:
        allow_tf32 = True
        allow_fp16_reduced_precision_reduction = True
        allow_fp16_accumulation = True

    class Cudnn:
        allow_tf32 = True
        benchmark = True

    cuda = SimpleNamespace(
        matmul=Matmul(),
        set_device=lambda _index: None,
        get_device_properties=lambda _index: SimpleNamespace(total_memory=100),
        set_per_process_memory_fraction=lambda _value: None,
        empty_cache=lambda: None,
        synchronize=lambda: None,
    )
    fake_torch = SimpleNamespace(
        set_num_threads=lambda _value: None,
        manual_seed=lambda _value: None,
        set_float32_matmul_precision=lambda _value: None,
        get_float32_matmul_precision=lambda: "highest",
        use_deterministic_algorithms=lambda _value: None,
        are_deterministic_algorithms_enabled=lambda: True,
        backends=SimpleNamespace(cuda=cuda, cudnn=Cudnn()),
        cuda=cuda,
    )
    fake_metrics = SimpleNamespace(
        compare_logits=lambda *_a, **_k: {
            "bf16_minus_historical_nll": 0.1,
            "kl_historical_to_bf16": 0.2,
            "kl_bf16_to_historical": 0.3,
            "maximum_absolute_logit_delta": 0.4,
            "rms_logit_delta": 0.05,
            "gold_log_probability_deltas": [0.1] * 64,
            "argmax_agreement": [True] * 64,
        },
        paired_bootstrap=lambda values, **kwargs: {
            "cases": len(values),
            "samples": 10_000,
            "seed": kwargs["seed"],
            "mean": sum(values) / len(values),
            "median": 0.1,
            "lower": 0.05,
            "upper": 0.15,
            "excludes_zero": True,
        },
    )
    for name, module in {
        "torch": fake_torch,
        "transformers": SimpleNamespace(),
        "continuation_scoring": SimpleNamespace(),
        "mesh_architectures": SimpleNamespace(),
        "mesh_rendering": SimpleNamespace(),
        "precision_metrics": fake_metrics,
        "roster_runtime": SimpleNamespace(),
        "transfer_runtime": SimpleNamespace(),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(driver, "_verify_module_paths", lambda *_a: None)
    calls: list[tuple[int, str]] = []

    def measured(domain: str, repeat: int, *_args: Any, **_kwargs: Any) -> Any:
        calls.append((repeat, domain))
        rows = [
            {
                "case_id": f"case-{index}",
                "execution_proof": {"target_ids": [0] * 64},
                "logits": {
                    "logits_sha256": f"{domain}-{index}",
                    "target_match_count": 1,
                },
                "greedy": {
                    "tokens": [index],
                    "terminated": False,
                    "first_logits_sha256": f"first-{domain}-{index}",
                },
                "activation_statistics": {},
                "cache_statistics": {},
                **driver.FLAGS,
            }
            for index in range(32)
        ]
        return (
            {
                "normalized_model_manifest_sha256": domain,
                "projection_statistics": {},
                "load_precision_evidence": {},
                "rows": rows,
                **driver.FLAGS,
            },
            [object()] * 32,
        )

    monkeypatch.setattr(driver, "measure_domain", measured)
    cases = [
        {
            "case_id": f"case-{index}",
            "prefix_bucket": "approximately-256" if index < 16 else "approximately-512",
        }
        for index in range(32)
    ]
    protocol = {"seed": 2026100118, "allocator_limit_bytes": 40, "code": {}}
    driver.execute(protocol, cases, tmp_path, "protocol-hash")
    assert calls == [
        (1, driver.DOMAINS[0]),
        (1, driver.DOMAINS[1]),
        (2, driver.DOMAINS[1]),
        (2, driver.DOMAINS[0]),
    ]
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["cases"] == 32
    assert result["token_behavior_classification"].startswith("NO_NATIVE")
    assert result["nll_classification"].startswith("PAIRED_NLL_SHIFT_DETECTED")
    assert result["paired_nll"]["by_prefix_bucket"]["approximately-256"]["cases"] == 16
    assert all(result[name] is False for name in driver.FLAGS)


def test_main_admission_and_terminal_receipts_are_nonqualifying(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    output = tmp_path / "run"
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(
        json.dumps(
            {
                "output": str(output),
                "runtime_timeout_seconds": 1,
                "gpu_uuid": "GPU-test",
                "minimum_free_bytes": 1,
            }
        )
    )
    monkeypatch.setattr(driver, "digest", lambda _path: "bound")
    monkeypatch.setattr(driver, "validate_protocol", lambda _protocol: ({}, []))
    monkeypatch.setattr(
        driver, "acquire", lambda _protocol: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        driver,
        "resources",
        lambda _protocol, _output: {
            "free_bytes": 10,
            "own_bytes": 0,
            "owners": [],
            "disk_free_bytes": 10,
        },
    )
    monkeypatch.setattr(
        driver,
        "execute",
        lambda _protocol, _cases, out, _sha: driver.write_new(
            out / "result.json", {"schema": "test", **driver.FLAGS}
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["precision_driver.py", "--protocol", str(protocol_path), "--sha256", "bound"],
    )
    old_alarm = signal.getsignal(signal.SIGALRM)
    old_usr1 = signal.getsignal(signal.SIGUSR1)
    driver.main()
    assert signal.getsignal(signal.SIGALRM) == old_alarm
    assert signal.getsignal(signal.SIGUSR1) == old_usr1
    for name in ("RUN.json", "admission.json", "result.json", "DONE.json"):
        value = json.loads((output / name).read_text())
        assert all(value[field] is False for field in driver.FLAGS)
