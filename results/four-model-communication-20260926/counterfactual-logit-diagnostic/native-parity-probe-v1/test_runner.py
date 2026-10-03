from __future__ import annotations
# pyright: reportMissingImports=false

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import Phi3Config, Phi3ForCausalLM

import runner


HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol-proposal-v2.json"


def _runtime_cache():
    path = HERE.parent / "runtime_cache.py"
    spec = importlib.util.spec_from_file_location("probe_test_runtime_cache", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tiny_protocol() -> dict:
    value = json.loads(PROTOCOL.read_text())
    prefix = [11, 12, 13, 14]
    suffix = [21, 22]
    value["tokens"] = {
        **value["tokens"],
        "prefix_ids": prefix,
        "suffix_ids": suffix,
        "prefix_count": len(prefix),
        "suffix_count": len(suffix),
        "prefix_ids_sha256": "a" * 64,
        "target_geometry_sha256": "b" * 64,
        "teachers": {
            "original": {"content_ids": [31], "content_count": 1},
            "counterfactual": {"content_ids": [32, 33], "content_count": 2},
        },
    }
    # 2 layers * K/V * 4 KV heads * 4 tokens * 8 head dim * FP16.
    value["memory_lifecycle"]["prefix_bytes"] = 2 * 2 * 4 * 4 * 8 * 2
    value["resource_and_safety"]["cache_bytes"] = 16 << 20
    value["resource_and_safety"]["spool_bytes"] = 16 << 20
    value["model_artifacts_sha256"] = "c" * 64
    return value


def _tiny_phi() -> Phi3ForCausalLM:
    config = Phi3Config(
        vocab_size=32064,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        max_position_embeddings=512,
        original_max_position_embeddings=512,
        sliding_window=512,
        bos_token_id=1,
        eos_token_id=32007,
        pad_token_id=32000,
        use_cache=True,
        attn_implementation="eager",
    )
    return Phi3ForCausalLM(config).half().eval().requires_grad_(False)


def test_frozen_protocol_selection_bindings_and_inventory_validate() -> None:
    protocol = runner.validate_protocol(PROTOCOL)
    assert protocol["selection"]["selected_case_id"] == "mesh-comparison-16-202d38cae3300b616fd2df50"
    assert protocol["inventory"]["total_model_forwards"] == 25
    assert protocol["scoring_contract"]["labels"] == "content_ids + [32007]"


def test_protocol_rejects_inventory_or_dependency_drift(tmp_path: Path) -> None:
    value = json.loads(PROTOCOL.read_text())
    value["inventory"]["events"][2]["dependency"] = "future-event"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(value))
    with pytest.raises(runner.ProbeError, match="dependency"):
        runner.validate_protocol(path)


def test_protocol_rejects_bound_teacher_token_drift(tmp_path: Path) -> None:
    value = json.loads(PROTOCOL.read_text())
    for binding in value["bindings"].values():
        binding["path"] = str((PROTOCOL.parent / binding["path"]).resolve())
    value["tokens"]["teachers"]["original"]["content_ids"] = [999]
    path = tmp_path / "bad-token.json"
    path.write_text(json.dumps(value))
    with pytest.raises(runner.ProbeError, match="teacher tokens"):
        runner.validate_protocol(path)


def test_tiny_real_phi_executes_exact_25_calls_and_saves_all_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(20260928)
    output = tmp_path / "probe"
    output.mkdir()
    protocol = _tiny_protocol()
    model = _tiny_phi()
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "synchronize", lambda: pytest.fail("CPU probe touched MPS synchronize"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: pytest.fail("CPU probe touched MPS cache"))
    report = runner.execute_probe(model, protocol, _runtime_cache(), output, torch)
    assert report["physical_calls"] == 25
    assert report["scored_calls"] == 20
    assert report["quality_certified"] is False
    rows = [json.loads(line) for line in (output / "raw-forward-records.jsonl").read_text().splitlines()]
    assert len(rows) == 25
    preparations = [row for row in rows if row.get("kind") == "prefix-preparation"]
    assert len(preparations) == 5
    assert all(len(row["prefix"]) == 2 for row in preparations)
    assert all(row["prefix"][0]["layer_class"].startswith("transformers.cache_utils.Dynamic") for row in preparations)
    assert all(row["cache_object_id"] == row["forward"]["cache_object_id_after"] for row in preparations)
    scored = [row for row in rows if row.get("path") in set("ABCDE")]
    assert len(scored) == 20 and len(list((output / "logits").glob("*.pt"))) == 20
    for row in scored:
        expected = len(row["labels"])
        assert row["labels"][-1] == 32007
        assert row["logits"]["shape"] == [expected, 32064]
        assert row["logits"]["dtype"] == "torch.float32"
        assert len(row["token_logps"]) == expected
        assert len(row["forward"]["derived_layers"]) == 2
        assert row["forward"]["external"] == {
            "external_attention_mask": None,
            "external_position_ids": None,
            "external_cache_position": None,
        }
        assert len(row["output_prefix"]) == 2
        assert row["output_prefix"][0]["layer_class"].startswith("transformers.cache_utils.Dynamic")
        assert row["output_prefix"][0]["key"]["device"] == "cpu"
        assert row["output_prefix"][0]["key"]["stride"]
        assert isinstance(row["output_prefix"][0]["key"]["data_ptr"], int)
        positions = row["forward"]["expected_absolute_positions"]
        assert positions[0] == (0 if row["path"] == "A" else 4)
        expected_input = (
            protocol["tokens"]["prefix_ids"]
            if row["path"] == "A"
            else []
        ) + protocol["tokens"]["suffix_ids"] + protocol["tokens"]["teachers"][row["teacher"]]["content_ids"]
        assert row["input_ids"] == expected_input
        if row["path"] == "A":
            assert row["cache_object_id"] is None
            assert row["output_cache_object_id"] == row["forward"]["cache_object_id_after"]
            assert row["cache_before"] is None and row["cache_after"] is None
        else:
            assert isinstance(row["cache_object_id"], int)
            assert row["cache_object_id"] == row["output_cache_object_id"]
            assert row["forward"]["cache_object_id_before"] == row["forward"]["cache_object_id_after"]
            assert [
                (layer["key"]["sha256"], layer["value"]["sha256"])
                for layer in row["cache_before"]
            ] == [
                (layer["key"]["sha256"], layer["value"]["sha256"])
                for layer in row["cache_after"]
            ]
        if row["path"] == "B":
            assert row["cache_object_id"] == row["cache_constructor"]["prep_cache_object_id"]
    a_parents = {
        (row["teacher"], row["repeat"]): (row["instance_id"], row["output_cache_object_id"])
        for row in scored
        if row["path"] == "A"
    }
    for row in (item for item in scored if item["path"] == "E"):
        assert (row["parent_cache_id"], row["parent_output_cache_object_id"]) == a_parents[(row["teacher"], row["repeat"])]
    constructors = {row["path"]: row["cache_constructor"]["kind"] for row in scored}
    assert constructors == {
        "A": "none",
        "B": "live-native-prefill",
        "C": "CacheArtifact.new_cache",
        "D": "DynamicCache(ddp_cache_data,config)",
        "E": "full-derived-prefix",
    }
    cd = [item for item in report["prefix_comparisons"] if item.get("C_D_identity_component")]
    assert len(cd) == 8 and all(item["bitwise_equal"] for item in cd)
    assert len([item for item in report["prefix_comparisons"] if item["name"].startswith("A-vs-B")]) == 4
    assert len([item for item in report["prefix_comparisons"] if item["name"].startswith("B-vs-C")]) == 4
    assert len(report["score_comparisons"]) == 26
    assert {item["name"].split("-")[0] for item in report["score_comparisons"]} == {"repeat", "A", "B", "C"}
    assert (output / "prefix-kv-evidence.json").is_file()
    prefix_evidence = json.loads((output / "prefix-kv-evidence.json").read_text())
    assert prefix_evidence["shared_artifact"]["prefix_length"] == 4
    assert not prefix_evidence["input_variance_confounds"]
    assert report["actual_prefix_bytes"] == protocol["memory_lifecycle"]["prefix_bytes"]
    assert report["memory_final_live_bytes"] == 0
    assert not report["descriptive_reference_gates"]["qualification_effect"]


def test_memory_ledger_fails_before_overallocation() -> None:
    ledger = runner.MemoryLedger(10)
    ledger.allocate("first", 6)
    with pytest.raises(runner.ProbeError, match="before allocation"):
        ledger.allocate("second", 5)
    assert ledger.live == {"first": 6}


def test_score_aggregate_transfers_to_cpu_before_numeric_reduction() -> None:
    calls: list[str] = []

    class GuardedDeviceValues:
        def detach(self) -> GuardedDeviceValues:
            calls.append("detach")
            return self

        def cpu(self) -> list[float]:
            calls.append("cpu")
            return [-0.25, -0.5, -1.0]

        def double(self) -> None:
            pytest.fail("device values were converted to float64 before CPU transfer")

    values, total, mean = runner._cpu_logp_aggregate(GuardedDeviceValues())
    assert calls == ["detach", "cpu"]
    assert values == [-0.25, -0.5, -1.0]
    assert total == -1.75
    assert mean == pytest.approx(-1.75 / 3)


def test_cached_forward_identity_rejects_replacement() -> None:
    supplied = object()
    runner._require_returned_cache_identity(supplied, supplied)
    with pytest.raises(runner.ProbeError, match="different cache object"):
        runner._require_returned_cache_identity(supplied, object())


def test_actual_prefix_bytes_must_match_protocol(tmp_path: Path) -> None:
    protocol = _tiny_protocol()
    protocol["memory_lifecycle"]["prefix_bytes"] -= 1
    output = tmp_path / "probe"
    output.mkdir()
    with pytest.raises(runner.ProbeError, match="actual prefix K/V bytes"):
        runner.execute_probe(_tiny_phi(), protocol, _runtime_cache(), output, torch)


def test_cache_budget_reserves_constructor_and_update_transients(tmp_path: Path) -> None:
    protocol = _tiny_protocol()
    protocol["resource_and_safety"]["cache_bytes"] = 3 * protocol["memory_lifecycle"]["prefix_bytes"]
    output = tmp_path / "probe"
    output.mkdir()
    with pytest.raises(runner.ProbeError, match="budget exceeded before allocation"):
        runner.execute_probe(_tiny_phi(), protocol, _runtime_cache(), output, torch)


def test_predicted_logit_spool_fails_before_first_forward(tmp_path: Path) -> None:
    model = _tiny_phi()
    protocol = _tiny_protocol()
    protocol["resource_and_safety"]["spool_bytes"] = 1
    output = tmp_path / "probe"
    output.mkdir()
    with pytest.raises(runner.ProbeError, match="predicted full-vocabulary"):
        runner.execute_probe(model, protocol, _runtime_cache(), output, torch)
    assert not (output / "raw-forward-records.jsonl").exists()


def test_run_refuses_existing_output_before_runtime_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    plan = {"plan_sha256": "a" * 64}
    monkeypatch.setattr(runner, "validate_plan", lambda _path: (plan, {}))
    monkeypatch.setattr(runner, "validate_launch_review", lambda *_args: None)
    with pytest.raises(runner.ProbeError, match="already exists"):
        runner.run(tmp_path / "plan.json", tmp_path / "review.json", output)


def test_launch_review_requires_exact_binding_map(tmp_path: Path) -> None:
    plan = {"plan_sha256": "a" * 64, "bindings": {"runner.py": {"sha256": "b" * 64}}}
    review = tmp_path / "review.json"
    review.write_text(
        json.dumps(
            {
                "schema": runner.REVIEW_SCHEMA,
                "decision": "approved",
                "independent_review": True,
                "plan_sha256": "a" * 64,
                "reviewed_binding_sha256": {"runner.py": "c" * 64},
            }
        )
    )
    with pytest.raises(runner.ProbeError, match="does not approve"):
        runner.validate_launch_review(plan, review)
