from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("h64_capture", HERE / "capture_phase.py")
assert spec and spec.loader
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


def dump(path: Path, value):
    path.write_text(json.dumps(value, sort_keys=True))
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def raw(path: Path, text="x"):
    path.write_text(text)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def base_config(tmp: Path):
    dummy = raw(tmp / "dummy.py", "x")
    return {
        "schema": capture.CONFIG_SCHEMA,
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": {n: dummy for n in capture.HELPERS},
        "code": {"driver": dummy, "launcher": dummy},
        "manifest": dummy,
        "proposal": dummy,
        "proposal_review": dummy,
        "feasibility_config": dummy,
        "fresh_dev_cases": dummy,
        "fresh_dev_acceptance": dummy,
        "feasibility_acceptance": dummy,
        "feasibility_result": dummy,
        "feasibility_physical_closure": dummy,
        "model": {
            "alias": "qwen3",
            "identity": capture.SOURCE_IDENTITY,
            "artifact_manifest_sha256": capture.SOURCE_ARTIFACT,
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "capture": {
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": 25735,
            "total_raw_bytes": 7589560320,
            "new_source_tokens": 25735,
            "new_raw_bytes": 7589560320,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "new_files": 64,
            "new_bytes_maximum": 64 << 30,
            "serialized_bytes_maximum": 8482734081,
            "disk_reserve_bytes": 30 << 30,
        },
        "cuda": {
            "allocator_limit_bytes": 44 << 30,
            "device": "cuda:0",
            "disk_reserve_bytes": 30 << 30,
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "minimum_free_bytes": 50 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_ceiling_bytes": 43 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "external_owner_baseline": [],
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        },
        "output_root": capture.OUTPUT_ROOT,
        "timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "flags": dict(capture.FLAGS),
    }


def staged(tmp: Path):
    config = base_config(tmp)
    config["manifest"] = dump(tmp / "manifest.json", {})
    approval = {
        "schema": "qwen-granite-cache-supervision-proposal-independent-review/v1",
        "verdict": "APPROVE_PROSPECTIVE_CACHE_SUPERVISION_PROPOSAL_ONLY",
        "approved": True,
        "proposal": dict(config["proposal"]),
        **capture.FLAGS,
    }
    config["proposal_review"] = dump(tmp / "approval.json", approval)
    config["feasibility_config"] = dump(tmp / "probe-config.json", {"test": True})
    rows = []
    ordered = []
    total_tokens = 0
    for bucket_index, bucket in enumerate(("approximately-256", "approximately-512")):
        for quartile_index, quartile in enumerate(("q1", "q2", "q3", "q4")):
            for offset in range(8):
                index = bucket_index * 32 + quartile_index * 8 + offset
                case_id = f"fresh-dev-{index:02d}"
                tokens = 256 + index
                ordered.append(case_id)
                total_tokens += tokens
                rows.append(
                    {
                        "id": case_id,
                        "article_sha256": f"{index + 1:064x}",
                        "study_split": "candidate_validation",
                        "prefix_bucket": bucket,
                        "granite_prefix_quantile_stratum": quartile,
                        "render_checks": {
                            "qwen3": {
                                "prefix_tokens": tokens,
                                "prefix_ids": {
                                    "count": tokens,
                                    "sha256": f"{index + 101:064x}",
                                },
                            }
                        },
                    }
                )
    raw_bytes = total_tokens * capture.SOURCE_LAYERS * capture.SOURCE_WIDTH * 4
    serialized_cap = raw_bytes + (1 << 20)
    data = {
        "schema": capture.DATA_SCHEMA,
        **capture.FLAGS,
        "validation_cases": rows,
        "validation_ids": ordered,
        "validation_order_sha256": capture.canonical(ordered),
        "tensor_budget": {
            "source_capture_serialized_bytes_upper_bound": serialized_cap,
            "source_capture_serialized_bytes_maximum": capture.NEW_BYTES_MAX,
        },
    }
    config["capture"].update(
        {
            "total_source_tokens": total_tokens,
            "new_source_tokens": total_tokens,
            "total_raw_bytes": raw_bytes,
            "new_raw_bytes": raw_bytes,
        }
    )
    config["tensor_budget"]["serialized_bytes_maximum"] = serialized_cap
    config["fresh_dev_cases"] = dump(tmp / "cases.json", data)
    fresh = {
        "schema": capture.DATA_ACCEPTANCE_SCHEMA,
        "verdict": "ACCEPT_FROZEN_CACHE_SUPERVISION_COHORT",
        "approved": True,
        "validation_case_count": 64,
        "validation_article_count": 64,
        "source_prefix_tokens_total": total_tokens,
        "projected_source_capture_raw_bytes": raw_bytes,
        "source_serialized_bytes_maximum": serialized_cap,
        "data": dict(config["fresh_dev_cases"]),
        **capture.FLAGS,
    }
    config["fresh_dev_acceptance"] = dump(tmp / "fresh.json", fresh)
    result = {
        "schema": capture.FEASIBILITY_RESULT_SCHEMA,
        "config_sha256": config["feasibility_config"]["sha256"],
        "probes": 2,
        "forward_backward_passes": 4,
        "optimizer_steps": 2,
        "strict_zero_cleanups": 2,
        "endpoints_written": 0,
        "tensor_values_written": 0,
        **capture.FLAGS,
    }
    config["feasibility_result"] = dump(tmp / "probe-result.json", result)
    physical = {
        "schema": capture.FEASIBILITY_PHYSICAL_SCHEMA,
        "verdict": "PASS_CACHE_SUPERVISION_FEASIBILITY_OBJECTIVE_CONTRACT_V2_PHYSICAL_CLOSURE",
        "config_sha256": config["feasibility_config"]["sha256"],
        "result": dict(config["feasibility_result"]),
        "probe_source_files_statted": 2,
        "checkpoint_files_statted": 2,
        "historical_tensor_files_rehashed": 0,
        "tensor_values_loaded": 0,
        "contains_tensors": False,
        "prehash_metadata_validated": True,
        "delegated_predecessor_validation_passed": True,
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "strict_zero_cleanup": True,
        "task_pids_absent": [101, 102],
        **capture.FLAGS,
    }
    config["feasibility_physical_closure"] = dump(tmp / "physical.json", physical)
    accepted = {
        "schema": capture.FEASIBILITY_ACCEPTANCE_SCHEMA,
        "verdict": "ACCEPT_VALID_CACHE_SUPERVISION_FEASIBILITY",
        "approved": True,
        "config_sha256": config["feasibility_config"]["sha256"],
        "config": dict(config["feasibility_config"]),
        "result": dict(config["feasibility_result"]),
        "physical_closure": dict(config["feasibility_physical_closure"]),
        "probes": 2,
        "forward_backward_passes": 4,
        "optimizer_steps": 2,
        "strict_zero_cleanups": 2,
        **capture.FLAGS,
    }
    config["feasibility_acceptance"] = dump(tmp / "accepted.json", accepted)
    return config, data


def test_exact_config_and_real_frozen_rows(tmp_path):
    config, data = staged(tmp_path)
    capture.validate_config(config)
    by_id, ordered = capture._rows(data, config)
    assert (
        len(by_id) == len(ordered) == 64
        and sum(by_id[x]["render_checks"]["qwen3"]["prefix_tokens"] for x in ordered)
        == config["capture"]["total_source_tokens"]
    )


def test_cache_supervision_contract_and_fixed_lineage_are_exact() -> None:
    assert (
        capture.CONFIG_SCHEMA
        == "qwen-granite-cache-supervision-source-capture-config/v1"
    )
    assert (
        capture.RESULT_SCHEMA
        == "qwen-granite-cache-supervision-source-capture-result/v1"
    )
    assert capture.OUTPUT_ROOT.endswith(
        "/qwen-granite-cache-supervision-v1/capture-v1/attempt-v1"
    )
    assert capture.TOP_KEYS == {
        "schema",
        "worker_id",
        "seed",
        "helpers",
        "fresh_dev_cases",
        "fresh_dev_acceptance",
        "feasibility_acceptance",
        "feasibility_result",
        "feasibility_physical_closure",
        "manifest",
        "proposal",
        "proposal_review",
        "feasibility_config",
        "code",
        "cuda",
        "lock",
        "output_root",
        "timeout_seconds",
        "inner_timeout_seconds",
        "model",
        "capture",
        "tensor_budget",
        "flags",
    }
    assert capture.FIXED_METADATA == {
        "proposal": "95ed51b56cd9c33267a1c9fbfefff1e268e9fe35cea6f48739d20192944e5093",
        "proposal_review": "f7cf1dc264afa8a4ba966effbd11a463d98cc8199e03135238dad4ac8dd629ec",
        "fresh_dev_cases": "07a16b5d45157d8125ea93f1eb735a9badccab204aee8b47f5786bdd39b54907",
        "fresh_dev_acceptance": "7b71117475c7bffb8f6252acdae10365f24b1e2cfe47928a4812b8acf635973d",
        "feasibility_config": "d076b5458ab3405bc9a359aa62257442dcce85c325df8bf6887a64328a081c28",
    }


def test_load_inputs_requires_independent_feasibility_acceptance(tmp_path):
    config, _ = staged(tmp_path)
    loaded = capture.load_inputs(config)
    assert len(loaded["ordered_ids"]) == 64
    bad = json.loads(Path(config["feasibility_acceptance"]["path"]).read_text())
    bad["approved"] = False
    config["feasibility_acceptance"] = dump(tmp_path / "bad-accepted.json", bad)
    with pytest.raises(capture.CaptureError, match="independently accepted"):
        capture.load_inputs(config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("strict_zero_cleanup", False),
        ("historical_tensor_files_rehashed", 1),
        ("tensor_values_loaded", 1),
        ("probe_source_files_statted", 1),
        ("checkpoint_files_statted", 1),
        ("task_pids_absent", []),
        ("original_lock_released", False),
        ("external_owner_baseline_preserved", False),
    ],
)
def test_incomplete_physical_evidence_is_rejected(tmp_path, field, value):
    config, _ = staged(tmp_path)
    physical = json.loads(
        Path(config["feasibility_physical_closure"]["path"]).read_text()
    )
    physical[field] = value
    config["feasibility_physical_closure"] = dump(
        tmp_path / "bad-physical.json", physical
    )
    accepted = json.loads(Path(config["feasibility_acceptance"]["path"]).read_text())
    accepted["physical_closure"] = dict(config["feasibility_physical_closure"])
    config["feasibility_acceptance"] = dump(tmp_path / "bad-accepted.json", accepted)
    with pytest.raises(capture.CaptureError, match="independently accepted"):
        capture.load_inputs(config)


def test_fresh_acceptance_relocation_uses_content_identity(tmp_path):
    config, _ = staged(tmp_path)
    fresh = json.loads(Path(config["fresh_dev_acceptance"]["path"]).read_text())
    fresh["data"]["path"] = "/different/local/path"
    config["fresh_dev_acceptance"] = dump(tmp_path / "relocated.json", fresh)
    assert len(capture.load_inputs(config)["ordered_ids"]) == 64


def test_config_rejects_scope_and_budget_mutation(tmp_path):
    config, _ = staged(tmp_path)
    config["capture"]["dev_continuation_or_target_forward_allowed"] = True
    with pytest.raises(capture.CaptureError, match="dev_continuation"):
        capture.validate_config(config)
    config, data = staged(tmp_path)
    config["tensor_budget"]["serialized_bytes_maximum"] = (
        config["capture"]["total_raw_bytes"] - 1
    )
    capture.validate_config(config)
    with pytest.raises(capture.CaptureError, match="capacity arithmetic"):
        capture._rows(data, config)


def test_rows_reject_order_digest_and_split(tmp_path):
    config, data = staged(tmp_path)
    bad = copy.deepcopy(data)
    bad["validation_order_sha256"] = "f" * 64
    with pytest.raises(capture.CaptureError, match="order digest"):
        capture._rows(bad, config)
    bad = copy.deepcopy(data)
    bad["validation_cases"][0]["study_split"] = "training"
    with pytest.raises(capture.CaptureError, match="split"):
        capture._rows(bad, config)


def test_resources_emit_collector_required_disk_evidence(monkeypatch, tmp_path):
    config, _ = staged(tmp_path)
    config["output_root"] = str(tmp_path / "attempt-v1")
    monkeypatch.setattr(
        capture.subprocess,
        "check_output",
        lambda command, **_kwargs: (
            ""
            if "compute-apps" in command[1]
            else f"{config['cuda']['gpu_uuid']}, 100000, 120000\n"
        ),
    )
    original = capture.Path.read_text

    def memory(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            return "MemAvailable: 100000000 kB\n"
        if str(path) == "/proc/self/status":
            return "VmRSS: 1000 kB\n"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(capture.Path, "read_text", memory)
    monkeypatch.setattr(
        capture.shutil,
        "disk_usage",
        lambda _path: type("Usage", (), {"free": 100 << 30})(),
    )
    observed = capture.resources(config, admission=True)
    assert set(observed) == {
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
    }
    assert observed["processes"] == []
    assert observed["free_disk_bytes"] == 100 << 30


def test_disk_guard_uses_serialization_cap(monkeypatch, tmp_path):
    class Usage:
        free = 30 << 30

    monkeypatch.setattr(capture.shutil, "disk_usage", lambda _: Usage())
    with pytest.raises(capture.CaptureError, match="serialization cap"):
        capture.disk_guard(tmp_path, 1 << 30, 1, 1 << 30)


@pytest.fixture(autouse=True)
def allow_synthetic_metadata(monkeypatch, request):
    if (
        request.node.name
        != "test_cache_supervision_contract_and_fixed_lineage_are_exact"
    ):
        monkeypatch.setattr(capture, "FIXED_METADATA", {})


def test_fixed_content_pin_is_enforced(tmp_path, monkeypatch):
    config, _ = staged(tmp_path)
    monkeypatch.setattr(capture, "FIXED_METADATA", {"fresh_dev_cases": "0" * 64})
    with pytest.raises(capture.CaptureError, match="fixed prerequisite"):
        capture.load_inputs(config)


def test_metadata_loader_rejects_tensor_and_symlink(tmp_path):
    tensor = raw(tmp_path / "historical.pt", "do not read")
    with pytest.raises(capture.CaptureError, match="metadata-only"):
        capture.snapshot_metadata(tensor)
    real = tmp_path / "real.json"
    record = dump(real, {})
    link = tmp_path / "link.json"
    link.symlink_to(real)
    record["path"] = str(link)
    with pytest.raises(OSError):
        capture.snapshot_metadata(record)


def test_actual_frozen_cohort_matches_geometry_and_capacity(tmp_path):
    data = json.loads((HERE.parent / "cohort-v1/data-v1/cases-v1.json").read_text())
    config = base_config(tmp_path)
    config["capture"].update(
        total_source_tokens=25735,
        new_source_tokens=25735,
        total_raw_bytes=7589560320,
        new_raw_bytes=7589560320,
    )
    config["tensor_budget"]["serialized_bytes_maximum"] = 8482734081
    by_id, ordered = capture._rows(data, config)
    assert len(by_id) == len(ordered) == 64
    assert (
        capture.canonical(ordered)
        == "0ba37cce17c4f5a03649ec98d314f234b4af6f6b077d622a2c4da457fb6448e2"
    )


def test_config_uses_verified_snapshot_after_path_replacement(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    binding = dump(path, {"value": 1})
    original = capture.snapshot_metadata

    def swap(record):
        result = original(record)
        replacement = tmp_path / "replacement.json"
        replacement.write_text(path.read_text().replace("1", "2"))
        replacement.replace(path)
        return result

    monkeypatch.setattr(capture, "snapshot_metadata", swap)
    assert capture.load_config(path, binding["sha256"]) == {"value": 1}
    assert json.loads(path.read_text()) == {"value": 2}


def test_config_refuses_symlink(tmp_path):
    path = tmp_path / "config.json"
    binding = dump(path, {"value": 1})
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(OSError):
        capture.load_config(link, binding["sha256"])


def test_helper_executes_verified_snapshot_after_replacement(tmp_path, monkeypatch):
    name = "capture_snapshot_hostile_helper"
    path = tmp_path / "helper.py"
    record = raw(path, "VALUE=1\n")
    monkeypatch.setattr(capture, "HELPER_IMPORT_ORDER", (name,))
    old_module = capture.sys.modules.get(name)
    old_path = list(capture.sys.path)
    original = capture.snapshot_metadata

    def swap(binding):
        result = original(binding)
        replacement = tmp_path / "replacement.py"
        replacement.write_text("VALUE=2\n")
        replacement.replace(path)
        return result

    monkeypatch.setattr(capture, "snapshot_metadata", swap)
    try:
        assert capture.load_helpers({"helpers": {name: record}})[name].VALUE == 1
    finally:
        capture.sys.path[:] = old_path
        if old_module is None:
            capture.sys.modules.pop(name, None)
        else:
            capture.sys.modules[name] = old_module


def test_helper_refuses_symlink(tmp_path, monkeypatch):
    name = "capture_snapshot_hostile_helper"
    path = tmp_path / "helper.py"
    record = raw(path, "VALUE=1\n")
    link = tmp_path / "link.py"
    link.symlink_to(path)
    record["path"] = str(link)
    monkeypatch.setattr(capture, "HELPER_IMPORT_ORDER", (name,))
    with pytest.raises(OSError):
        capture.load_helpers({"helpers": {name: record}})
