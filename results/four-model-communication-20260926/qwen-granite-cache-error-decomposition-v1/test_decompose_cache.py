from __future__ import annotations

import ast
import importlib.util
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load("decompose_cache_under_test", ROOT / "decompose_cache.py")
metrics = load("cache_error_metrics_under_test", ROOT / "cache_error_metrics.py")


class Tensor:
    def __init__(self, value, *, requires_grad=False):
        self.value = np.asarray(value, dtype=np.float32)
        self.requires_grad = requires_grad
        self.dtype = "float32"

    @property
    def ndim(self):
        return self.value.ndim

    @property
    def shape(self):
        return self.value.shape

    def detach(self):
        return self

    def float(self):
        return self

    def to(self, *_args, **_kwargs):
        return self

    def argmax(self, axis):
        return self.value.argmax(axis)


class FakeTorch:
    float32 = "float32"

    @staticmethod
    def no_grad():
        return nullcontext()

    @staticmethod
    def isfinite(value):
        return SimpleNamespace(all=lambda: bool(np.isfinite(value.value).all()))


class Frozen:
    training = False

    @staticmethod
    def parameters():
        return [SimpleNamespace(requires_grad=False)]


class RuntimeAPI:
    def __init__(self, events, *, bad_mapped_trace=False):
        self.events = events
        self.bad_mapped_trace = bad_mapped_trace

    def prefix_cache(self, runtime, rendered, purpose):
        self.events.append(("prefix", purpose))
        runtime.trace = [
            {
                "purpose": purpose,
                "cache_present": False,
                "cache_seq_length": 0,
                "prefix_tokens_forwarded": 2,
                "used_native_prefix": True,
                "generated_native_prefix": True,
            }
        ]
        return "native-cache"

    def continuation_logits(self, runtime, rendered, cache, purpose):
        self.events.append(("suffix", purpose, cache))
        prefix_tokens_forwarded = (
            1 if self.bad_mapped_trace and purpose == "mapped_correct_source" else 0
        )
        runtime.trace = [
            {
                "purpose": purpose,
                "cache_present": True,
                "cache_seq_length": 2,
                "prefix_tokens_forwarded": prefix_tokens_forwarded,
                "used_native_prefix": bool(prefix_tokens_forwarded),
                "generated_native_prefix": bool(prefix_tokens_forwarded),
            }
        ]
        return Tensor(np.zeros((1, 64, 3), dtype=np.float32))


def fixture(*, cleanup=None, bad_mapped_trace=False, metric_failure=False):
    events = []
    runtime = SimpleNamespace(trace=[], model=Frozen())
    native = np.arange(40 * 2 * 2048, dtype=np.float32).reshape(40, 2, 2048)
    mapped = native + 1.0

    class Driver:
        @staticmethod
        def _render(_runtime, case, _rendering):
            events.append(("render", case["id"]))
            return {
                "prefix_ids": [1, 2],
                "continuation_ids": list(range(65)),
                "target_ids": list(range(64)),
                "geometry": {"target": True},
            }

    class Rendering:
        @staticmethod
        def alignment_plan(source_geometry, target_geometry, *, device):
            events.append(("plan", source_geometry, target_geometry, device))
            return "plan"

    class Architectures:
        @staticmethod
        def cache_to_content(cache, model):
            events.append(("cache_to_content", cache, model))
            return Tensor(native)

        @staticmethod
        def content_to_cache(content, model):
            events.append(("content_to_cache", model))
            return "mapped-cache" if np.any(content.value) else "zero-cache"

    class Mesh:
        calls = 0

        @classmethod
        def map_content(cls, adapter, source, plan):
            cls.calls += 1
            events.append(("map", adapter, plan, cls.calls))
            return Tensor(mapped if cls.calls == 1 else np.zeros_like(mapped))

    class Scoring:
        @staticmethod
        def validate_prefill(*_args, **kwargs):
            return {"purpose": kwargs["purpose"]}

        @staticmethod
        def validate_execution(*_args, **kwargs):
            return {"purpose": kwargs["purpose"], "kind": kwargs["execution_kind"]}

        @staticmethod
        def score_logits(*_args):
            return {"kl_native_to_arm": 0.0, "nll_delta": 0.0}

    class Controls:
        @staticmethod
        def physical_zero(source, _torch):
            events.append(("zero",))
            return Tensor(np.zeros_like(source.value)), {"strict_zero_source": True}

    class Metrics:
        @staticmethod
        def compute_case_metrics(mapped_value, native_value):
            events.append(("metrics", mapped_value.shape, native_value.shape))
            if metric_failure:
                raise ValueError("metric failure")
            return metrics.compute_case_metrics(mapped_value.value, native_value.value)

    modules = {
        "reference_driver": object(),
        "fit_probe": Driver,
        "mesh_rendering": Rendering,
        "mesh_architectures": Architectures,
        "mesh_adapter": Mesh,
        "continuation_scoring": Scoring,
        "transfer_runtime": RuntimeAPI(events, bad_mapped_trace=bad_mapped_trace),
        "transfer_controls": Controls,
        "cache_error_metrics": Metrics,
    }
    cleanup_calls = []

    def clean():
        cleanup_calls.append(True)
        return {"case_tensors_released": True} if cleanup is None else cleanup()

    return events, cleanup_calls, runtime, modules, clean


def test_decompose_case_call_order_precision_and_no_efficacy_metrics():
    events, cleanup_calls, runtime, modules, clean = fixture()
    result = driver.decompose_case(
        runtime=runtime,
        case={"id": "case-1", "article_sha256": "a" * 64},
        endpoint=driver.ENDPOINTS[0],
        adapter=Frozen(),
        source_record={"source": Tensor(np.ones((36, 2, 4096))), "source_geometry": {}},
        native_reference={
            "logits": Tensor(np.zeros((1, 64, 3))),
            "file": {"sha256": "f" * 64},
            "target_ids": list(range(64)),
        },
        modules=modules,
        torch=FakeTorch,
        parity={"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
    )
    names = [row[0] for row in events]
    assert names == [
        "render",
        "prefix",
        "cache_to_content",
        "suffix",
        "plan",
        "map",
        "metrics",
        "content_to_cache",
        "suffix",
        "zero",
        "map",
        "content_to_cache",
        "suffix",
    ]
    assert len(result["metric_rows"]) == 80
    assert result["efficacy_metrics_computed"] is False
    assert result["wrong_source_rerun"] is False
    assert cleanup_calls == []


def test_mapped_path_rejects_target_prefix_execution_and_cleans():
    _, cleanup_calls, runtime, modules, clean = fixture(bad_mapped_trace=True)
    with pytest.raises(driver.CacheDecompositionError, match="target prefix"):
        driver.decompose_case(
            runtime=runtime,
            case={"id": "case-1", "article_sha256": "a" * 64},
            endpoint=driver.ENDPOINTS[0],
            adapter=Frozen(),
            source_record={
                "source": Tensor(np.ones((36, 2, 4096))),
                "source_geometry": {},
            },
            native_reference={
                "logits": Tensor(np.zeros((1, 64, 3))),
                "file": {},
                "target_ids": list(range(64)),
            },
            modules=modules,
            torch=FakeTorch,
            parity={
                "kl_maximum": 1e-5,
                "nll_delta_maximum": 1e-4,
                "argmax_matches": 64,
            },
        )
    assert cleanup_calls == []


def test_metric_failure_preserves_primary_error_and_cleans():
    _, cleanup_calls, runtime, modules, clean = fixture(metric_failure=True)
    with pytest.raises(ValueError, match="metric failure"):
        driver.decompose_case(
            runtime=runtime,
            case={"id": "case-1", "article_sha256": "a" * 64},
            endpoint=driver.ENDPOINTS[0],
            adapter=Frozen(),
            source_record={
                "source": Tensor(np.ones((36, 2, 4096))),
                "source_geometry": {},
            },
            native_reference={
                "logits": Tensor(np.zeros((1, 64, 3))),
                "file": {},
                "target_ids": list(range(64)),
            },
            modules=modules,
            torch=FakeTorch,
            parity={
                "kl_maximum": 1e-5,
                "nll_delta_maximum": 1e-4,
                "argmax_matches": 64,
            },
        )
    assert cleanup_calls == []


def test_source_load_failure_is_preserved():
    _, cleanup_calls, runtime, modules, _ = fixture()

    class BrokenSource(Tensor):
        def to(self, *_args, **_kwargs):
            raise OSError("source load failed")

    with pytest.raises(OSError, match="source load failed"):
        driver.decompose_case(
            runtime=runtime,
            case={"id": "case-1", "article_sha256": "a" * 64},
            endpoint=driver.ENDPOINTS[0],
            adapter=Frozen(),
            source_record={
                "source": BrokenSource(np.ones((36, 2, 4096))),
                "source_geometry": {},
            },
            native_reference={
                "logits": Tensor(np.zeros((1, 64, 3))),
                "file": {},
                "target_ids": list(range(64)),
            },
            modules=modules,
            torch=FakeTorch,
            parity={
                "kl_maximum": 1e-5,
                "nll_delta_maximum": 1e-4,
                "argmax_matches": 64,
            },
        )
    assert cleanup_calls == []


def test_e64_is_endpoint_major_and_summarizes_without_new_controls(monkeypatch):
    order = [f"case-{index:02d}" for index in range(64)]
    calls = []

    def fake_case(**kwargs):
        calls.append((kwargs["endpoint"], kwargs["case"]["id"]))
        return {"metric_rows": [{"scalar": True}]}

    class Metrics:
        @staticmethod
        def summarize_e64(case_order, buckets, rows):
            assert list(case_order) == order
            assert set(rows) == set(driver.ENDPOINTS)
            return {"schema": "summary", "metric_rows": 10240}

    monkeypatch.setattr(driver, "decompose_case", fake_case)
    result = driver.decompose_e64(
        case_order=order,
        cases={case_id: {"id": case_id} for case_id in order},
        bucket_by_case={
            case_id: "approximately-256" if index < 32 else "approximately-512"
            for index, case_id in enumerate(order)
        },
        load_endpoint=lambda _name: Frozen(),
        release_endpoint=lambda _name, _adapter: {"endpoint_released": True},
        load_source=lambda case_id: {"case_id": case_id},
        load_native_reference=lambda case_id: {"case_id": case_id},
        runtime=object(),
        modules={"cache_error_metrics": Metrics},
        torch=object(),
        parity={},
        release_case=lambda: {"case_tensors_released": True},
        final_cleanup=lambda: {"strict_zero": True},
    )
    assert calls[:64] == [(driver.ENDPOINTS[0], case_id) for case_id in order]
    assert calls[64:] == [(driver.ENDPOINTS[1], case_id) for case_id in order]
    assert result["new_efficacy_comparison_performed"] is False
    assert result["tensor_outputs_persisted"] == 0


def test_cpu_validate_rejects_extra_top_key_without_torch(tmp_path, monkeypatch):
    binding = {"path": "/bound", "bytes": 1, "sha256": "a" * 64}
    config = {
        "schema": driver.CONFIG_SCHEMA,
        "worker_id": driver.WORKER,
        "seed": driver.SEED,
        "reference_evaluation_driver": binding,
        "accepted_evaluation": {
            name: binding for name in driver.ACCEPTED_EVALUATION_KEYS
        },
        "proposal": binding,
        "proposal_review": binding,
        "resource_projection": binding,
        "resource_projection_review": binding,
        "code": {name: binding for name in driver.CODE_KEYS},
        "cuda": {},
        "lock": {},
        "output_root": driver.OUTPUT_ROOT,
        "timeout_seconds": 600,
        "inner_timeout_seconds": 480,
        "flags": driver.FLAGS,
    }
    path = tmp_path / "protocol.json"
    monkeypatch.setattr(
        driver,
        "validate_prerequisites",
        lambda _config: {
            "accepted_inputs": {"dev": [{} for _ in range(64)]},
            "reference_driver": SimpleNamespace(load_helpers=lambda _accepted: {}),
            "accepted_config": {},
        },
    )
    raw = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(raw)
    receipt = driver.cpu_validate(path, __import__("hashlib").sha256(raw).hexdigest())
    assert receipt["torch_imported"] is True
    config["extra"] = True
    raw = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(raw)
    with pytest.raises(driver.CacheDecompositionError, match="top-level"):
        driver.cpu_validate(path, __import__("hashlib").sha256(raw).hexdigest())


def test_metric_serialization_bound_is_enforced():
    rows = [
        {
            "metric_rows": [
                {"layer": index % 40, "component": "key", "sse": 1.0, "sst": 2.0}
                for index in range(80)
            ]
        }
        for _ in range(128)
    ]
    projection = {
        "metric_row_projected_bytes_maximum": 1024,
        "metadata_bytes_maximum": 10 << 20,
    }
    proof = driver.metric_serialization_proof(rows, projection)
    assert proof["metric_rows"] == 10_240
    assert proof["within_projection"] is True
    rows[0]["metric_rows"][0]["padding"] = "x" * 1024
    with pytest.raises(driver.CacheDecompositionError, match="projection exceeded"):
        driver.metric_serialization_proof(rows, projection)


def test_adapter_freeze_proof_rejects_endpoint_mutation():
    manifest = {"parameters": [{"name": "decoder.weight", "version": 0}]}
    proof = driver.adapter_freeze_proof(
        driver.ENDPOINTS[0], manifest, json.loads(json.dumps(manifest))
    )
    assert proof["unchanged"] is True
    changed = {"parameters": [{"name": "decoder.weight", "version": 1}]}
    with pytest.raises(driver.CacheDecompositionError, match="adapter state changed"):
        driver.adapter_freeze_proof(driver.ENDPOINTS[0], manifest, changed)


def test_cuda_setup_failure_writes_strict_cleanup_and_preserves_primary(
    tmp_path, monkeypatch
):
    calls = []

    class Cuda:
        @staticmethod
        def manual_seed_all(seed):
            calls.append(("seed", seed))

        @staticmethod
        def set_device(device):
            calls.append(("device", device))

        @staticmethod
        def get_device_properties(_device):
            return SimpleNamespace(total_memory=100)

        @staticmethod
        def set_per_process_memory_fraction(fraction, device):
            calls.append(("fraction", fraction, device))

        @staticmethod
        def is_initialized():
            return True

        @staticmethod
        def synchronize():
            calls.append("synchronize")

        @staticmethod
        def empty_cache():
            calls.append("empty-cache")

        @staticmethod
        def memory_allocated():
            return 0

        @staticmethod
        def memory_reserved():
            return 0

    fake_torch = SimpleNamespace(
        cuda=Cuda(),
        backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
            cudnn=SimpleNamespace(allow_tf32=True),
        ),
        use_deterministic_algorithms=lambda enabled: calls.append(
            ("deterministic", enabled)
        ),
        manual_seed=lambda seed: calls.append(("manual-seed", seed)),
        are_deterministic_algorithms_enabled=lambda: True,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(
        driver, "_bound_bytes", lambda *_args: (tmp_path / "metrics.py", b"pass\n")
    )
    monkeypatch.setattr(driver, "_load_module", lambda *_args: SimpleNamespace())
    reference = SimpleNamespace(
        load_helpers=lambda _config: (_ for _ in ()).throw(RuntimeError("helper-boom"))
    )
    config = {
        "cuda": {"allocator_limit_bytes": 50},
        "code": {"metrics": {}},
    }
    with pytest.raises(RuntimeError, match="helper-boom"):
        driver._initialize_cuda_runtime(config, {}, tmp_path, reference)
    cleanup = json.loads((tmp_path / "cleanup.json").read_text())
    assert cleanup["strict_zero"] is True
    assert cleanup["cuda_initialized"] is True
    assert "empty-cache" in calls

    secondary = tmp_path / "secondary"
    secondary.mkdir()
    monkeypatch.setattr(
        driver,
        "_empty_cuda_cleanup",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("cleanup-boom")),
    )
    with pytest.raises(RuntimeError, match="helper-boom"):
        driver._initialize_cuda_runtime(config, {}, secondary, reference)
    cleanup_error = json.loads((secondary / "cleanup-error.json").read_text())
    assert cleanup_error["primary_error_message"] == "helper-boom"
    assert cleanup_error["cleanup_error_message"] == "cleanup-boom"


def test_projection_review_pins_exact_review_and_four_files():
    assert driver.PROJECTION_REVIEW_SHA256 == (
        "21ed33494388e637b48daf8f6de1edcb7c4ed52a9eec3b3b5fd5919d16c5ed46"
    )
    assert driver.PROJECTION_REVIEW_FILES == {
        "cache_error_metrics.py": "927114cdba9d407e70b21de80f9a76252570519f69a229be4533f68a862d48b1",
        "test_cache_error_metrics.py": "549d3630d75aa6fb23a06e7565dd5f8a7e4e730200cfa74e40145d8050f813a8",
        "project_resources.py": "e67a70c8d740da8a8b1eed8116dc3e6b4c252f9ffa3c489c24ad85bb11dd2313",
        "test_project_resources.py": "cfb5d9981b0e7220c3ec775b59ca31385cac1f39ebf0714bc4e4cb9103eb1f0f",
    }


def test_projection_review_accepts_remote_shape_without_reopening_local_review_files():
    review = json.loads(
        (ROOT / "resource-projection-independent-review-v1.json").read_text()
    )
    files = json.loads(json.dumps(review["files"]))
    for label in files:
        files[label]["path"] = f"/reviewer-only/not-staged/{label}"
    metrics = dict(files["cache_error_metrics.py"])
    metrics["path"] = "/remote/code-v1/cache_error_metrics.py"
    driver._validate_projection_review_files(files, metrics)
    files["project_resources.py"]["sha256"] = "0" * 64
    with pytest.raises(driver.CacheDecompositionError, match="project_resources"):
        driver._validate_projection_review_files(files, metrics)


def test_calls_match_exact_accepted_helper_signatures():
    helper_root = ROOT.parent / "qwen-granite-adapter-fit-map-retry-v1/upload-v1"

    def positional(path: Path, name: str):
        tree = ast.parse(path.read_text())
        function = next(
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        )
        return [argument.arg for argument in function.args.args], [
            argument.arg for argument in function.args.kwonlyargs
        ]

    assert positional(helper_root / "fit_probe.py", "_render")[0] == [
        "runtime",
        "case",
        "rendering",
    ]
    assert positional(helper_root / "mesh_rendering.py", "alignment_plan") == (
        ["source_geometry", "target_geometry", "device"],
        [],
    )
    assert positional(helper_root / "continuation_scoring.py", "validate_prefill") == (
        ["trace", "prefix_ids"],
        ["model_id", "purpose"],
    )
    execution_args, execution_keywords = positional(
        helper_root / "continuation_scoring.py", "validate_execution"
    )
    assert execution_args == ["trace", "prefix_tokens", "continuation_ids"]
    assert execution_keywords == ["execution_kind", "prefix_ids", "model_id", "purpose"]
    assert positional(helper_root / "transfer_controls.py", "physical_zero")[0] == [
        "source",
        "torch",
    ]
    assert positional(helper_root / "transfer_runtime.py", "prefix_cache")[0] == [
        "runtime",
        "rendered",
        "purpose",
    ]
    assert positional(helper_root / "transfer_runtime.py", "continuation_logits")[
        0
    ] == [
        "runtime",
        "rendered",
        "cache",
        "purpose",
    ]


def test_actual_scoring_helper_and_driver_accept_real_cached_suffix_trace():
    scoring = load(
        "accepted_continuation_scoring_trace_test",
        ROOT.parent
        / "qwen-granite-adapter-fit-map-retry-v1/upload-v1/continuation_scoring.py",
    )
    continuation = list(range(65))
    row = {
        "model_id": "granite",
        "process_id": 123,
        "model_artifacts_sha256": "a" * 64,
        "input_tokens": 64,
        "input_ids_sha256": scoring._digest([continuation[:-1]]),
        "cache_present": True,
        "cache_seq_length": 2,
        "prefix_tokens_forwarded": 0,
        "used_native_prefix": False,
        "generated_native_prefix": False,
        "purpose": "mapped_correct_source",
    }
    proof = scoring.validate_execution(
        [row],
        2,
        continuation,
        execution_kind="cached_suffix",
        model_id="granite",
        purpose="mapped_correct_source",
    )
    assert proof["cache_tokens_consumed"] == 2
    assert driver._trace_has_only_cached_suffix([row], "mapped_correct_source", 2)
    hostile = {**row, "prefix_tokens_forwarded": 1}
    with pytest.raises(scoring.ContinuationScoringError):
        scoring.validate_execution(
            [hostile],
            2,
            continuation,
            execution_kind="cached_suffix",
            model_id="granite",
            purpose="mapped_correct_source",
        )
    assert not driver._trace_has_only_cached_suffix(
        [hostile], "mapped_correct_source", 2
    )
