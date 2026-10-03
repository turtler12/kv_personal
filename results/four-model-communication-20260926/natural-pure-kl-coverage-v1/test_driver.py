from __future__ import annotations
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path
import pytest

HERE = Path(__file__).parent
for name in ("objective_switch", "prepare_data"):
    s = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert s and s.loader
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    sys.modules[name] = m
    if name == "objective_switch":
        objective_switch = m
s = importlib.util.spec_from_file_location("driver", HERE / "pilot_driver.py")
assert s and s.loader
driver = importlib.util.module_from_spec(s)
s.loader.exec_module(driver)


def test_schedule_exact_scale_prefix_then_unique_coverage():
    p = json.loads((HERE / "cases-v1.json").read_text())
    rows = driver.training_schedule(p)
    assert len(rows) == 8192 and len({r["case_id"] for r in rows}) == 8192
    assert rows[0] == {
        "continuation_step": 1,
        "cumulative_step": 2049,
        "epoch": 1,
        "case_id": p["training_schedule"][0]["case_id"],
    }
    assert rows[2048]["epoch"] == 1
    assert rows[-1] == {
        "continuation_step": 8192,
        "cumulative_step": 10240,
        "epoch": 1,
        "case_id": p["training_schedule"][-1]["case_id"],
    }
    reference = json.loads((HERE / "duration-prefix-reference-v1.json").read_text())
    for current, old in zip(rows[:2048], reference["rows"], strict=True):
        assert current["case_id"] == old["case_id"]
        assert current["continuation_step"] == old["continuation_step"]
        assert current["epoch"] == old["epoch"] == 1
        assert current["cumulative_step"] == old["cumulative_step"] + 2048


@pytest.mark.parametrize(
    "flag",
    [
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    ],
)
def test_actual_plan_data_readiness_rejects_publication_flag_mutation(flag):
    readiness = json.loads((HERE / "plan-data-readiness-v1.json").read_text())
    bindings = readiness["bindings"]
    protocol = {
        "plan": bindings["plan"],
        "data": bindings["cases"],
        "code": {"prepare": bindings["prepare"]},
        "reuse_inventory": bindings["reuse_inventory"],
        "starting_checkpoint": bindings["starting_checkpoint"],
        "scale_independent_acceptance": bindings[
            "supporting_scale_independent_acceptance"
        ],
        "prior_duration_acceptance": bindings["prior_duration_acceptance"],
    }
    driver.validate_plan_data_readiness(readiness, protocol)
    mutated = dict(readiness)
    mutated[flag] = True
    with pytest.raises(ValueError, match="plan-data readiness"):
        driver.validate_plan_data_readiness(mutated, protocol)


def test_verify_reused_sources_physical(tmp_path):
    files = {}
    ids = []
    for i in range(2):
        path = tmp_path / f"{i}.pt"
        path.write_bytes(bytes([i]))
        cid = f"c{i}"
        ids.append(cid)
        files[cid] = {
            "file": {"path": str(path), "bytes": 1, "sha256": driver.sha(path)}
        }
    receipt = driver.verify_sources(files, ids, tmp_path / "receipt.json")
    assert receipt["rows"] == 2
    (tmp_path / "0.pt").write_bytes(b"x")
    with pytest.raises(ValueError):
        driver.verify_sources(files, ids, tmp_path / "again.json")


def test_evaluation_inventory_requires_64_dev(monkeypatch, tmp_path):
    # Production boundary: fail before model work if a TRAIN row enters DEV.
    payload = {
        "cases": [{"study_split": "validation"} for _ in range(63)]
        + [{"study_split": "training"}]
    }
    with pytest.raises(ValueError, match="fresh DEV"):
        driver.evaluate(
            object(),
            {},
            payload,
            {},
            {},
            tmp_path,
            {},
            "starting_checkpoint",
            object(),
            lambda _x: None,
        )


def endpoint_payload():
    return {
        "schema": "natural-pure-kl-coverage-adapter/v1",
        "step": 8192,
        "pilot_update": 8192,
        "training_updates": 8192,
        "epochs": 1,
        "inherited_updates": 2048,
        "lineage_total_updates": 10240,
        "arm": "pure_kl",
        "objective": objective_switch.specification("pure_kl"),
        "dimensions": driver.DIMENSIONS,
        "state_dict": {},
        "starting_checkpoint_sha256": driver.START_SHA,
        "optimizer_state_resumed": False,
        "training_data_sha256": "data-sha",
        "seed": 2026100112,
        "provenance": {"source_identity": "source", "target_identity": "target"},
        "quality_certified": False,
        "qualification_allowed": False,
        "route_qualified": False,
        "promotion_allowed": False,
        "winner_selected": False,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("training_updates", 8191),
        ("epochs", 4),
        ("lineage_total_updates", 8192),
        ("starting_checkpoint_sha256", "wrong"),
        ("optimizer_state_resumed", True),
        ("training_data_sha256", "wrong"),
        ("quality_certified", True),
    ],
)
def test_endpoint_lineage_mutations_fail(field, value):
    saved = endpoint_payload()
    saved[field] = value
    with pytest.raises(ValueError, match="endpoint lineage"):
        driver.validate_endpoint_payload(
            saved,
            "pure_kl",
            {"data": {"sha256": "data-sha"}, "seed": 2026100112},
            {
                "models": {
                    "qwen3": {"identity": "source"},
                    "phi3": {"identity": "target"},
                }
            },
        )


def test_production_checkpoint_writer_uses_sole_endpoint_08192(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules,
        "resource_guard",
        types.SimpleNamespace(
            binding=lambda path: {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": driver.sha(path),
            }
        ),
    )
    adapter = types.SimpleNamespace(state_dict=lambda: {})
    torch = types.SimpleNamespace(
        save=lambda _payload, stream: stream.write(b"duration-endpoint")
    )
    record = driver.save_checkpoint(
        adapter,
        "pure_kl",
        {"data": {"sha256": "data-sha"}, "seed": 2026100112},
        tmp_path,
        {"provenance": {"source_identity": "source", "target_identity": "target"}},
        torch,
        8192,
    )
    assert (tmp_path / "endpoint-08192.pt").is_file()
    assert json.loads((tmp_path / "endpoint-08192.json").read_text()) == record
    assert not list(tmp_path.glob("endpoint-0[0-7]*"))


def test_partition_reuses_2048_and_captures_exact_6208():
    reused = [f"old-{index}" for index in range(2048)]
    added = [f"new-{index}" for index in range(6144)]
    dev = [f"dev-{index}" for index in range(64)]
    payload = {
        "capture_reuse_ids": reused,
        "training_ids": [*reused, *added],
        "cases": [
            *({"id": case_id, "study_split": "training"} for case_id in [*reused, *added]),
            *({"id": case_id, "study_split": "validation"} for case_id in dev),
        ],
    }
    old = {case_id: {"file": {}} for case_id in reused}
    observed, pending = driver.partition_capture_inventory(payload, old)
    assert observed == old
    assert len(pending) == 6208
    assert sum(row["study_split"] == "training" for row in pending) == 6144


def test_storage_admission_uses_float32_and_all_allowances(monkeypatch, tmp_path):
    cases = [
        {"render_checks": {"qwen3": {"prefix_tokens": 2}}}
        for _ in range(6208)
    ]
    budget = {
        "minimum_free_bytes": 1,
        "checkpoint_output_allowance_bytes": 4,
        "bytes_per_source_element": 4,
        "publication_overhead_per_capture_bytes": 2,
        "fixed_metadata_allowance_bytes": 3,
        "disk_reserve_bytes": 5,
    }
    monkeypatch.setattr(
        driver.shutil,
        "disk_usage",
        lambda _path: types.SimpleNamespace(free=1 << 60),
    )
    receipt = driver.source_capture_admission(
        {
            "source_capture_storage_budget": budget,
            "source_capture_timing_basis": {"descriptive_only": True},
        },
        cases,
        tmp_path,
    )
    per_capture = 36 * 2 * 2048 * 4
    assert receipt["projected_source_capture_bytes"] == 6208 * per_capture
    assert receipt["maximum_single_capture_spool_bytes"] == per_capture
    assert receipt["calculated_required_bytes"] == (
        6208 * per_capture + 6208 * 2 + 3 + per_capture + 4 + 5
    )


def test_endpoint_freeze_precedes_every_dev_evaluation(monkeypatch, tmp_path):
    recipient_root = tmp_path / "recipient"
    checkpoint = {"path": "/endpoint.pt", "bytes": 1, "sha256": "endpoint"}
    start = {"path": "/start.pt", "bytes": 1, "sha256": driver.START_SHA}
    calls = []

    base = types.SimpleNamespace(
        frozen_after=lambda *_args: None,
        cleanup=lambda _torch, _runtime, path: driver.write(
            path,
            {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
        ),
    )
    roster = types.SimpleNamespace(
        NativeRuntime=lambda *_args: types.SimpleNamespace(model=object()),
        parameter_manifest=lambda *_args: {
            "manifest_sha256": "model",
            "finite": True,
        },
    )
    monkeypatch.setitem(sys.modules, "base_driver", base)
    monkeypatch.setitem(sys.modules, "roster_runtime", roster)
    monkeypatch.setitem(sys.modules, "mesh_rendering", types.SimpleNamespace())
    monkeypatch.setattr(
        driver,
        "run_training_arm",
        lambda *_args: (checkpoint, "start-manifest"),
    )

    def fake_evaluate(*args):
        label = args[7]
        assert (recipient_root / "ENDPOINT-FROZEN.json").is_file()
        calls.append(label)
        return {
            "rows": 64,
            "checkpoint": args[6],
            "measurements": {"path": "/m", "bytes": 1, "sha256": "m"},
            "candidate_manifest_sha256": "manifest",
        }

    monkeypatch.setattr(driver, "evaluate", fake_evaluate)
    monkeypatch.setattr(
        driver,
        "verify_sources",
        lambda _captures, ids, _path: {"rows": len(ids)},
    )
    payload = {"cases": [{"id": f"case-{index}"} for index in range(8256)]}
    driver.recipient(
        {
            "stage_timeout_seconds": {"training": 1, "evaluation": 1},
            "starting_checkpoint": start,
            "duration_checkpoint": {"path": "/duration.pt", "bytes": 1, "sha256": driver.DURATION_SHA},
            "duration_adapter_manifest": {"path": "/duration-manifest.json", "bytes": 1, "sha256": "manifest"},
        },
        payload,
        {},
        {},
        tmp_path,
        object(),
        object(),
        lambda _row: None,
    )
    assert calls == list(driver.CANDIDATES)


def test_actual_validate_cpu_with_locally_rebound_bundle(monkeypatch, tmp_path):
    stage = HERE / "upload-v1"
    protocol_path = HERE / "protocol-gh200-v1.json"
    if not stage.is_dir() or not protocol_path.is_file():
        pytest.skip("final bundle has not been built")
    local = tmp_path / "code-v1"
    shutil.copytree(stage, local)
    protocol = json.loads(protocol_path.read_text())
    for record in protocol["code"].values():
        record["path"] = str(local / Path(record["path"]).name)
    for key in (
        "manifest", "data", "plan", "plan_data_readiness", "training_capture_index",
        "scale_independent_acceptance", "prior_generalization_acceptance",
        "prior_duration_acceptance", "duration_adapter_manifest",
        "duration_prefix_reference", "reuse_inventory",
    ):
        protocol[key]["path"] = str(local / Path(protocol[key]["path"]).name)
    rebound = local / "protocol-rebound.json"
    rebound.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    for name in ("objective_switch", "prepare_data", "resource_guard"):
        sys.modules.pop(name, None)
    monkeypatch.syspath_prepend(str(local))
    spec = importlib.util.spec_from_file_location("rebound_driver", local / "pilot_driver.py")
    assert spec is not None and spec.loader is not None
    rebound_driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rebound_driver)
    original_check = rebound_driver.check

    def check_with_external_checkpoints(record):
        if record.get("sha256") in {driver.START_SHA, driver.DURATION_SHA}:
            return rebound
        return original_check(record)

    monkeypatch.setattr(rebound_driver, "check", check_with_external_checkpoints)
    monkeypatch.setattr(
        rebound_driver.importlib.metadata,
        "version",
        lambda name: protocol["runtime_versions"][name],
    )
    validated, payload = rebound_driver.validate(rebound, rebound_driver.sha(rebound))
    assert validated["schema"] == driver.SCHEMA
    assert len(payload["training_schedule"]) == 8192
