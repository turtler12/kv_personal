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
s = importlib.util.spec_from_file_location("driver", HERE / "pilot_driver.py")
assert s and s.loader
driver = importlib.util.module_from_spec(s)
s.loader.exec_module(driver)


def test_schedule_exact_scale_order():
    p = json.loads((HERE / "cases-v1.json").read_text())
    rows = driver.training_schedule(p)
    assert len(rows) == 2048 and len({r["case_id"] for r in rows}) == 128
    assert rows[0] == {
        "continuation_step": 1,
        "cumulative_step": 129,
        "epoch": 1,
        "case_id": p["training_schedule"][0]["case_id"],
    }
    assert rows[128]["epoch"] == 2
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
        "schema": "phi-granite-pure-kl-generalization-adapter/v1",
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
            "fit_independent_acceptance_sha256": "fit-acceptance",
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
                "fit_independent_acceptance": {"sha256": "fit-acceptance"},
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
    payload = {"cases": [{"id": f"case-{index}"} for index in range(192)]}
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
