from __future__ import annotations
import importlib.util
import json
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


def test_schedule_exact_scale_order():
    p = json.loads((HERE / "cases-v1.json").read_text())
    rows = driver.training_schedule(p)
    assert len(rows) == 8192 and len({r["case_id"] for r in rows}) == 2048
    assert rows[0] == {
        "continuation_step": 1,
        "cumulative_step": 1,
        "epoch": 1,
        "case_id": p["training_schedule"][0]["case_id"],
    }
    assert rows[2048]["epoch"] == 2
    assert rows[-1] == {
        "continuation_step": 8192,
        "cumulative_step": 8192,
        "epoch": 4,
        "case_id": p["training_schedule"][-1]["case_id"],
    }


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
        "schema": "natural-pure-kl-duration-adapter/v1",
        "step": 8192,
        "pilot_update": 8192,
        "training_updates": 8192,
        "epochs": 4,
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
        ("epochs", 3),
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
    payload = {"cases": [{"id": f"case-{index}"} for index in range(2112)]}
    driver.recipient(
        {"stage_timeout_seconds": {"training": 1, "evaluation": 1}, "starting_checkpoint": start},
        payload,
        {},
        {},
        tmp_path,
        object(),
        object(),
        lambda _row: None,
    )
    assert calls == list(driver.CANDIDATES)
