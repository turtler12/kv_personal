"""CPU integration of the native calibration driver with its real helper and corpus."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = _load("native_integration_driver", HERE / "native_driver.py")
P = _load("native_integration_prepare", HERE / "prepare_calibration.py")


class FakeTokenizer:
    @staticmethod
    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return [ord(character) for character in text]

    @staticmethod
    def decode(tokens: list[int], *, skip_special_tokens: bool) -> str:
        assert skip_special_tokens is True
        return "exact" if tokens == [7, 8] else "unexpected"


class FakeRendering:
    @staticmethod
    def render_case(
        tokenizer: FakeTokenizer,
        _case: dict[str, Any],
        *,
        counterfactual: bool,
    ) -> dict[str, Any]:
        prefix = "C:" if counterfactual else "O:"
        suffix = "Q:"
        empty = "E:"
        return {
            "prefix": prefix,
            "suffix": suffix,
            "empty": empty,
            "prefix_ids": tokenizer.encode(prefix, add_special_tokens=False),
            "suffix_ids": tokenizer.encode(suffix, add_special_tokens=False),
            "empty_ids": tokenizer.encode(empty, add_special_tokens=False),
        }


class FakeCampaign:
    @staticmethod
    def digest(value: Any) -> str:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def exact_answer_ids(_runtime: Any, _rendered: Any, answer: str) -> list[int]:
        assert answer in P.COLORS
        return [7, 8, 9]


class FakeCache:
    def __init__(self, length: int, step: int) -> None:
        self.length = length
        self.step = step

    def get_seq_length(self) -> int:
        return self.length


class FakeModel:
    training = False

    def __init__(self, runtime: "FakeRuntime") -> None:
        self.runtime = runtime
        self.parameter = SimpleNamespace(requires_grad=False)

    def parameters(self) -> Any:
        return iter((self.parameter,))

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        use_cache: bool,
        logits_to_keep: int,
        past_key_values: FakeCache | None = None,
    ) -> Any:
        cache_length = 0 if past_key_values is None else past_key_values.get_seq_length()
        self.runtime.trace.append({
            "model_id": "fake-phi3",
            "process_id": 1,
            "model_artifacts_sha256": "a" * 64,
            "input_tokens": int(input_ids.shape[-1]),
            "input_ids_sha256": FakeCampaign.digest(input_ids.detach().cpu().tolist()),
            "cache_present": past_key_values is not None,
            "cache_seq_length": cache_length,
            "prefix_tokens_forwarded": self.runtime._native_prefix_length,
            "used_native_prefix": bool(self.runtime._native_prefix_length),
            "generated_native_prefix": bool(self.runtime._native_prefix_length),
            "purpose": self.runtime._forward_purpose,
        })
        logits = torch.full((1, logits_to_keep, 16), -4.0)
        if use_cache:
            step = 0 if past_key_values is None else past_key_values.step
            target = (7, 8, 9)[step]
            logits[0, -1, target] = 4.0
            next_step = step + 1
        else:
            for index, target in enumerate((7, 8, 9)):
                logits[0, index, target] = 4.0
            next_step = 0
        return SimpleNamespace(
            logits=logits,
            past_key_values=FakeCache(cache_length + int(input_ids.shape[-1]), next_step),
        )


class FakeRuntime:
    def __init__(self, preflight_mutation: str | None = None) -> None:
        self.trace: list[dict[str, Any]] = []
        self._native_prefix_length = 0
        self._forward_purpose: str | None = None
        self.eos_ids = {9}
        self.tokenizer = FakeTokenizer()
        self.model = FakeModel(self)
        self.device = "cpu"
        self.cleanup_calls = 0
        self.preflight_mutation = preflight_mutation
        self.preflight_path: Path | None = None

    @staticmethod
    def ids(values: list[int]) -> torch.Tensor:
        return torch.tensor([values], dtype=torch.long)

    def render(self, case: dict[str, Any], counterfactual: bool = False) -> dict[str, Any]:
        return FakeRendering.render_case(
            self.tokenizer, case, counterfactual=counterfactual
        )

    def answer(
        self,
        rendered: dict[str, Any],
        *,
        mode: str = "native",
        max_new_tokens: int = 32,
    ) -> dict[str, Any]:
        assert mode == "native" and max_new_tokens == 8
        self.trace.clear()
        self._native_prefix_length = len(rendered["prefix_ids"])
        try:
            output = self.model(
                input_ids=self.ids(rendered["prefix_ids"] + rendered["suffix_ids"]),
                use_cache=True,
                logits_to_keep=1,
            )
        finally:
            self._native_prefix_length = 0
        first_logits = output.logits[:, -1:].detach().float().cpu()
        tokens: list[int] = []
        terminated = False
        for index in range(max_new_tokens):
            token = output.logits[:, -1].argmax(-1)
            value = int(token.item())
            if value in self.eos_ids:
                terminated = True
                break
            tokens.append(value)
            if index + 1 == max_new_tokens:
                break
            output = self.model(
                input_ids=token[:, None],
                past_key_values=output.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
        return {
            "response": self.tokenizer.decode(tokens, skip_special_tokens=True),
            "tokens": tokens,
            "terminated": terminated,
            "forward_trace": self.trace.copy(),
            "first_logits": first_logits,
        }

    def cleanup_callback(self) -> None:
        assert self._native_prefix_length == 0
        assert self._forward_purpose is None
        self.trace.clear()
        if self.cleanup_calls == 0 and self.preflight_mutation is not None:
            assert self.preflight_path is not None
            if self.preflight_mutation == "remove":
                self.preflight_path.unlink()
            else:
                assert self.preflight_mutation == "mutate"
                self.preflight_path.write_text("{}")
        self.cleanup_calls += 1


class FakeOriginal:
    def __init__(self) -> None:
        self.core_calls = 0
        self.helper_calls = 0

    def load_frozen_core(self, plan: dict[str, Any]) -> dict[str, Any]:
        assert plan == {"test": "native-integration"}
        self.core_calls += 1
        return {"mesh_campaign": FakeCampaign, "mesh_rendering": FakeRendering}

    def load_bound_helpers(self, plan: dict[str, Any]) -> None:
        assert plan == {"test": "native-integration"}
        self.helper_calls += 1


class FakeDevice:
    def __init__(self, preflight_mutation: str | None = None) -> None:
        self.runtime = FakeRuntime(preflight_mutation)
        self.configure_calls = 0
        self.manifest_calls = 0
        self.memory_completed: list[int] = []

    def configure_torch(self, plan: dict[str, Any]) -> None:
        assert plan == {"test": "native-integration"}
        self.configure_calls += 1

    def build_runtime(
        self,
        plan: dict[str, Any],
        core: dict[str, Any],
        output: Path,
        role: str,
    ) -> FakeRuntime:
        assert plan == {"test": "native-integration"}
        assert core == {"mesh_campaign": FakeCampaign, "mesh_rendering": FakeRendering}
        assert output.is_dir() and role == "recipient"
        self.runtime.preflight_path = output / "render-preflight.json"
        return self.runtime

    def parameter_manifest(self, torch_module: Any, model: FakeModel) -> dict[str, Any]:
        assert torch_module is torch and model is self.runtime.model
        self.manifest_calls += 1
        return {"parameters": 1, "requires_grad": model.parameter.requires_grad}

    def record_memory(
        self,
        plan: dict[str, Any],
        output: Path,
        role: str,
        phase: str,
        device: str,
        *,
        completed: int,
    ) -> None:
        assert plan == {"test": "native-integration"}
        assert output.is_dir() and role == "recipient"
        assert phase == "native_direction_complete" and device == "cpu"
        self.memory_completed.append(completed)


def _protocol() -> dict[str, Any]:
    return {
        "seed": 2_026_093_002,
        "code": {"native_eval": {
            "path": str((HERE / "native_eval.py").resolve()),
            "bytes": (HERE / "native_eval.py").stat().st_size,
            "sha256": D.sha(HERE / "native_eval.py"),
        }},
    }


def test_execute_real_helper_over_full_frozen_inventory(tmp_path: Path) -> None:
    payload = json.loads((HERE / "calibration-v1.json").read_text())
    assert P.validate_payload(payload)["direction_count"] == 144
    protocol = _protocol()
    plan = {"test": "native-integration"}
    original = FakeOriginal()
    device = FakeDevice()
    output = tmp_path / "run"
    output.mkdir()

    result = D.execute(protocol, payload, P, plan, original, device, output)

    rows = [json.loads(line) for line in (output / "measurements.jsonl").read_text().splitlines()]
    expected_identity = [
        (case["case_id"], case["layout_id"], case["semantic_pair_id"], variant,
         case["record_count"])
        for case in payload["cases"]
        for variant in P.VARIANTS
    ]
    actual_identity = [
        (row["case_id"], row["layout_id"], row["semantic_pair_id"], row["variant"],
         row["record_count"])
        for row in rows
    ]
    assert actual_identity == expected_identity
    assert len(rows) == 144
    assert all(row["schema"] == "native-comparison-calibration-direction/v1" for row in rows)
    assert all(row["exact_eos"] and row["teacher_exact_eos"] for row in rows)
    assert all(row["greedy_exact_answer"] and row["terminated"] for row in rows)
    assert all(row["forward_count"] == 4 for row in rows)
    assert all(row["adapter_used"] is False for row in rows)
    assert all(row["source_capture_used"] is False for row in rows)
    assert all(row["training_performed"] is False for row in rows)

    assert result["schema"] == "native-comparison-calibration-result/v1"
    assert result["directions"] == 144 and result["forward_count"] == 576
    assert result["measurements_sha256"] == D.sha(output / "measurements.jsonl")
    assert result["render_preflight"] == {
        "path": str(output / "render-preflight.json"),
        "bytes": (output / "render-preflight.json").stat().st_size,
        "sha256": D.sha(output / "render-preflight.json"),
        "cases": 72,
        "directions": 144,
    }
    assert D.check({
        key: result["render_preflight"][key] for key in ("path", "bytes", "sha256")
    }) == output / "render-preflight.json"
    assert result["recipient_parameter_manifest"] == {
        "parameters": 1, "requires_grad": False,
    }
    assert result["recipient_unchanged"] is True
    assert result["summary"] == {
        "schema": "native-comparison-calibration-summary/v1",
        "calibration_sha256": payload["calibration_sha256"],
        "rows": 144,
        "complete_inventory": True,
        "exact_eos_by_layout": {layout: 48 for layout in P.LAYOUTS},
        "exact_eos_by_layout_record_count": {
            layout: {str(count): 16 for count in P.ROW_COUNTS} for layout in P.LAYOUTS
        },
        "qualifying_layouts": list(P.LAYOUTS),
        "selected_layout": "reference",
        "calibration_eligible": True,
        "if_ineligible": None,
        "fresh_full_cohort_native_preflight_required_before_training": True,
        "retired_cases_reused": False,
        "posthoc_rows_dropped": 0,
        "quality_certified": False,
        "execution_authorized": False,
        "routing_mechanism_tested": False,
    }
    assert result["adapter_loaded"] is False
    assert result["source_model_loaded"] is False
    assert result["training_performed"] is False
    assert result["quality_certified"] is False
    assert result["promotion_allowed"] is False

    render_preflight = json.loads((output / "render-preflight.json").read_text())
    assert set(render_preflight) == {case["case_id"] for case in payload["cases"]}
    assert all(set(value) == set(P.VARIANTS) for value in render_preflight.values())
    assert device.configure_calls == 1
    assert device.manifest_calls == 2
    assert device.runtime.cleanup_calls == 144
    assert device.memory_completed == list(range(1, 145))
    assert original.core_calls == 1 and original.helper_calls == 1
    assert device.runtime.model.parameter.requires_grad is False
    assert device.runtime._native_prefix_length == 0
    assert device.runtime._forward_purpose is None


@pytest.mark.parametrize("mutation", ["mutate", "remove"])
def test_execute_rejects_preflight_changed_during_measurement(
    tmp_path: Path,
    mutation: str,
) -> None:
    payload = json.loads((HERE / "calibration-v1.json").read_text())
    output = tmp_path / "run"
    output.mkdir()
    device = FakeDevice(mutation)

    with pytest.raises(ValueError, match="file binding changed:.*render-preflight"):
        D.execute(
            _protocol(), payload, P, {"test": "native-integration"},
            FakeOriginal(), device, output,
        )

    assert device.runtime.cleanup_calls == 144
    assert device.memory_completed == list(range(1, 145))
