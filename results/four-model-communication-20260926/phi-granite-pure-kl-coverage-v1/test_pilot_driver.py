from __future__ import annotations
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path
import pytest

HERE = Path(__file__).parent
for name in ("objective_switch",):
    s = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert s and s.loader
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    sys.modules[name] = m
s = importlib.util.spec_from_file_location("driver", HERE / "pilot_driver.py")
assert s and s.loader
driver = importlib.util.module_from_spec(s)
s.loader.exec_module(driver)


def test_schedule_exact_scale_order():
    p = {
        "training_ids": [f"case-{index}" for index in range(2048)],
        "training_order": [
            {"step": index + 1, "epoch": 1, "case_id": f"case-{index}"}
            for index in range(2048)
        ],
    }
    rows = driver.training_schedule(p)
    assert len(rows) == 2048 and len({r["case_id"] for r in rows}) == 2048
    assert rows[0] == {
        "continuation_step": 1,
        "cumulative_step": 129,
        "epoch": 1,
        "case_id": p["training_order"][0]["case_id"],
    }
    assert rows[128]["epoch"] == 1
    assert rows[-1]["cumulative_step"] == 2176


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
        "schema": "phi-granite-pure-kl-coverage-adapter/v1",
        "step": 2048,
        "pilot_update": 2048,
        "training_updates": 2048,
        "pilot_updates": 2048,
        "inherited_updates": 128,
        "lineage_total_updates": 2176,
        "arm": "pure_kl",
        "objective": sys.modules["objective_switch"].specification("pure_kl"),
        "dimensions": driver.DIMENSIONS,
        "state_dict": {},
        "starting_checkpoint_sha256": driver.START_SHA,
        "optimizer_state_resumed": False,
        "training_data_sha256": "data-sha",
        "seed": 2026100111,
        "provenance": {
            "source_identity": "source",
            "target_identity": "target",
            "starting_checkpoint_sha256": driver.START_SHA,
            "source_training_acceptance_sha256": "source-acceptance",
            "prior_generalization_acceptance_sha256": "prior-acceptance",
            "reuse_inventory_sha256": "inventory",
        },
        "quality_certified": False,
        "promotion_allowed": False,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("training_updates", 2047),
        ("lineage_total_updates", 2048),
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
            {
                "data": {"sha256": "data-sha"},
                "seed": 2026100111,
                "source_training_acceptance": {"sha256": "source-acceptance"},
                "prior_generalization_acceptance": {"sha256": "prior-acceptance"},
                "reuse_inventory": {"sha256": "inventory"},
            },
            {
                "models": {
                    "phi3": {"identity": "source"},
                    "granite": {"identity": "target"},
                }
            },
        )


def test_endpoint_freeze_precedes_every_dev_evaluation(monkeypatch, tmp_path):
    recipient_root = tmp_path / "recipient"
    checkpoint = {"path": "/endpoint.pt", "bytes": 1, "sha256": "endpoint"}
    start = {"path": "/start.pt", "bytes": 1, "sha256": driver.START_SHA}
    narrow = {"path": "/narrow.pt", "bytes": 1, "sha256": driver.NARROW_SHA}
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
    payload = {"cases": [{"id": f"case-{index}"} for index in range(2112)]}
    driver.recipient(
        {
            "stage_timeout_seconds": {"training": 1, "evaluation": 1},
            "starting_checkpoint": start,
            "narrow_checkpoint": narrow,
            "narrow_adapter_manifest": {"path": "/narrow-manifest.json"},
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


def test_source_capture_admission_binds_exact_storage_arithmetic(monkeypatch, tmp_path):
    gib = 1 << 30
    monkeypatch.setattr(
        driver.shutil,
        "disk_usage",
        lambda _path: types.SimpleNamespace(free=1 << 40),
    )
    protocol = {
        "source_capture_timing_basis": {"descriptive_only": True},
        "source_capture_storage_budget": {
            "minimum_free_bytes": 1 << 40,
            "checkpoint_output_allowance_bytes": 4 * gib,
            "bytes_per_source_element": 4,
            "publication_overhead_per_capture_bytes": 2 << 20,
            "fixed_metadata_allowance_bytes": 64 << 20,
            "disk_reserve_bytes": 30 * gib,
        }
    }
    cases = [
        {"render_checks": {"phi3": {"prefix_tokens": 5}}},
        {"render_checks": {"phi3": {"prefix_tokens": 7}}},
    ]
    receipt = driver.source_capture_admission(protocol, cases, tmp_path)
    assert receipt["new_capture_cases"] == 2
    assert receipt["projected_source_capture_bytes"] == 32 * 12 * 6144 * 4
    assert receipt["maximum_single_capture_spool_bytes"] == 32 * 7 * 6144 * 4
    assert receipt["required_free_bytes"] == 1 << 40
    assert receipt["admission_passed"] is True
    assert receipt["timing_basis"] == {"descriptive_only": True}


def test_actual_new_capture_inventory_fits_prospective_one_tib_floor(monkeypatch):
    payload = json.loads((HERE / "cases-v1.json").read_text())
    reused = set(payload["capture_reuse_ids"])
    new_cases = [case for case in payload["cases"] if case["id"] not in reused]
    monkeypatch.setattr(
        driver.shutil, "disk_usage", lambda _path: types.SimpleNamespace(free=1 << 40)
    )
    protocol = {
        "source_capture_timing_basis": {"new_cases": 1984},
        "source_capture_storage_budget": {
            "minimum_free_bytes": 1 << 40,
            "checkpoint_output_allowance_bytes": 4 << 30,
            "bytes_per_source_element": 4,
            "publication_overhead_per_capture_bytes": 2 << 20,
            "fixed_metadata_allowance_bytes": 64 << 20,
            "disk_reserve_bytes": 30 << 30,
        },
    }
    receipt = driver.source_capture_admission(protocol, new_cases, HERE)
    assert receipt["new_capture_cases"] == 1984
    assert receipt["calculated_required_bytes"] < 1 << 40
    assert receipt["required_free_bytes"] == 1 << 40


def test_reused_capture_metadata_proves_float32_payload_size():
    shape = [32, 7, 6144]
    payload_bytes = 32 * 7 * 6144 * 4
    captures = {"case": {"shape": shape, "file": {"bytes": payload_bytes + 1024}}}
    driver.validate_reused_capture_storage(captures)
    captures["case"]["file"]["bytes"] = payload_bytes // 2
    with pytest.raises(ValueError, match="float32 payload"):
        driver.validate_reused_capture_storage(captures)


def test_actual_capture_partition_is_128_reused_and_1984_new():
    payload = json.loads((HERE / "cases-v1.json").read_text())
    old = {case_id: {"file": {}} for case_id in payload["capture_reuse_ids"]}
    reused, new_cases = driver.partition_capture_inventory(payload, old)
    assert list(reused) == payload["capture_reuse_ids"]
    assert len(new_cases) == 1984
    assert sum(case["study_split"] == "training" for case in new_cases) == 1920
    assert sum(case["study_split"] == "validation" for case in new_cases) == 64
    old["foreign"] = old.pop(payload["capture_reuse_ids"][0])
    with pytest.raises(ValueError, match="reused TRAIN"):
        driver.partition_capture_inventory(payload, old)


def test_actual_validate_cpu_with_locally_rebound_bundle(monkeypatch, tmp_path):
    stage = HERE / "upload-v1"
    protocol_path = HERE / "protocol-h100-v1.json"
    assert stage.is_dir() and protocol_path.is_file()
    local = tmp_path / "code-v1"
    shutil.copytree(stage, local)
    protocol = json.loads(protocol_path.read_text())
    for record in protocol["code"].values():
        record["path"] = str(local / Path(record["path"]).name)
    for key in (
        "manifest", "data", "plan", "plan_data_readiness", "training_capture_index",
        "source_training_acceptance", "fit_independent_acceptance",
        "prior_generalization_acceptance", "narrow_adapter_manifest",
        "narrow_prefix_reference", "reuse_inventory",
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

    def check_with_bound_external_checkpoints(record):
        if record.get("sha256") in {driver.START_SHA, driver.NARROW_SHA}:
            return rebound
        return original_check(record)

    monkeypatch.setattr(rebound_driver, "check", check_with_bound_external_checkpoints)
    monkeypatch.setattr(
        rebound_driver.importlib.metadata,
        "version",
        lambda name: protocol["runtime_versions"][name],
    )
    validated, payload = rebound_driver.validate(rebound, rebound_driver.sha(rebound))
    assert validated["schema"] == driver.SCHEMA
    assert len(payload["training_order"]) == 2048
