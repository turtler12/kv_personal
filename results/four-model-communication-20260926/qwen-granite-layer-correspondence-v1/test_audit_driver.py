"""CPU-only contract tests for the direct Qwen-to-Granite audit driver."""

from __future__ import annotations

import ast
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
V2 = CAMPAIGN / "layer-correspondence-audit-v2"
HELPERS = (
    CAMPAIGN
    / "qwen-granite-cache-supervision-v1/feasibility-objective-contract-v2/upload-v1"
)
for directory in (V2, HELPERS):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

_driver_spec = importlib.util.spec_from_file_location(
    "qwen_granite_layer_audit_driver", HERE / "audit_driver.py"
)
assert _driver_spec and _driver_spec.loader
driver = importlib.util.module_from_spec(_driver_spec)
_driver_spec.loader.exec_module(driver)


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


roster = _load("roster_runtime", V2 / "roster_runtime.py")


def binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def cases() -> list[dict[str, Any]]:
    return [
        {
            "case_id": f"c{i:03d}",
            "article_sha256": f"{i:064x}",
            "audit_split": "fit" if i < 32 else "selection" if i < 64 else "validation",
            "cka_positions": list(range(128)),
            "probe_positions": list(range(0, 128, 16)),
            "raw_case": {"study_split": "training", "split": "train"},
        }
        for i in range(128)
    ]


def test_approved_v2_numerical_functions_are_unchanged() -> None:
    spec = importlib.util.spec_from_file_location(
        "approved_v2_driver", V2 / "audit_driver.py"
    )
    assert spec and spec.loader
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    for name in (
        "cka_scores",
        "defined_matrix",
        "compare_masked_documents",
        "descriptive_matrix_mean",
        "concatenate",
    ):
        new_node = ast.parse(
            __import__("inspect").getsource(getattr(driver, name))
        ).body[0]
        old_node = ast.parse(__import__("inspect").getsource(getattr(old, name))).body[
            0
        ]
        assert ast.dump(new_node, include_attributes=False) == ast.dump(
            old_node, include_attributes=False
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rows: rows[64].update(article_sha256=rows[0]["article_sha256"]),
        lambda rows: rows[64].update(audit_split="fit"),
        lambda rows: rows[0]["raw_case"].update(study_split="dev"),
        lambda rows: rows[0].update(probe_positions=[0] * 8),
        lambda rows: rows[0].update(cka_positions=[0] * 128),
    ],
)
def test_split_and_position_guards(mutate: Any) -> None:
    rows = cases()
    driver.validate_splits(rows)
    mutate(rows)
    with pytest.raises(ValueError):
        driver.validate_splits(rows)


def test_source_load_uses_held_descriptor_and_current_stat_without_hash(
    tmp_path: Path,
) -> None:
    path = tmp_path / "source.pt"
    saved = {"case_id": "c", "source": torch.ones(1)}
    with path.open("xb") as stream:
        torch.save(saved, stream)
    current = driver._identity(path.stat())
    case = {
        "capture": {
            "file": {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": "historical-lineage-is-not-rehashed",
            }
        },
        "source_current_stat": {"stat": current},
    }
    loaded, observed = driver._load_source(case, torch)
    assert loaded["case_id"] == "c" and observed == current
    assert driver.digest(path) != case["capture"]["file"]["sha256"]
    changed = copy.deepcopy(case)
    changed["source_current_stat"]["stat"]["st_ino"] += 1
    with pytest.raises(ValueError, match="current stat"):
        driver._load_source(changed, torch)


def test_snapshot_rejects_symlink_and_atomic_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bound.json"
    path.write_bytes(b"{}")
    record = binding(path)
    link = tmp_path / "link.json"
    link.symlink_to(path)
    bad = dict(record, path=str(link))
    with pytest.raises(OSError):
        driver.snapshot(bad)
    original_lstat = driver.os.lstat
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(b"[]")
    fired = False

    def replace_then_lstat(value: Path) -> os.stat_result:
        nonlocal fired
        if not fired and Path(value) == path:
            fired = True
            os.replace(replacement, path)
        return original_lstat(value)

    monkeypatch.setattr(driver.os, "lstat", replace_then_lstat)
    with pytest.raises(ValueError, match="changed during snapshot"):
        driver.snapshot(record)


def test_inherited_lock_is_required_and_duplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "lock"
    path.write_bytes(b"")
    # The reviewed launcher opens the persistent lock read-only and passes that
    # exact descriptor to the child.
    held = path.open("rb")
    fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = {
        "lock": {
            "path": str(path),
            "device": path.stat().st_dev,
            "inode": path.stat().st_ino,
        }
    }
    monkeypatch.delenv("LAYER_AUDIT_LOCK_FD", raising=False)
    with pytest.raises(RuntimeError, match="missing inherited"):
        driver.acquire(protocol)
    monkeypatch.setenv("LAYER_AUDIT_LOCK_FD", str(held.fileno()))
    owned = driver.acquire(protocol)
    assert owned.fileno() != held.fileno()
    contender = path.open("r+b")
    with pytest.raises(BlockingIOError):
        fcntl.flock(contender.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    contender.close()
    owned.close()
    held.close()


def _tiny_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = cases()
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=1)
    )
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(driver, "resources", lambda *_args, **_kwargs: {})
    runtime = SimpleNamespace(
        model=object(), load_precision_evidence={"preserved": True}
    )
    helper = ModuleType("precision_helper")
    helper.build_bf16_runtime = lambda *_args, **_kwargs: runtime  # type: ignore[attr-defined]

    def load_modules(_protocol: dict[str, Any]) -> dict[str, Any]:
        sys.modules["precision_helper"] = helper
        return {"roster_runtime": roster}

    monkeypatch.setattr(driver, "load_execution_modules", load_modules)
    monkeypatch.setattr(
        roster, "parameter_manifest", lambda *_: {"immutable": True, "finite": True}
    )
    monkeypatch.setattr(roster, "_final_cleanup", lambda *_: {"strict_zero": True})
    original_tensor, original_arange = torch.tensor, torch.arange

    def cpu_tensor(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("device", None)
        return original_tensor(*args, **kwargs)

    def cpu_arange(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("device", None)
        return original_arange(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch, "arange", cpu_arange)
    seen: list[str] = []

    def capture(
        _runtime: Any, case: dict[str, Any], _torch: Any
    ) -> tuple[Any, Any, dict[str, Any]]:
        if case["audit_split"] == "validation":
            frozen = json.loads((tmp_path / "FROZEN-MAPPINGS.json").read_text())
            assert frozen["validation_not_read"] is True
        else:
            assert not (tmp_path / "FROZEN-MAPPINGS.json").exists()
        i = int(case["case_id"][1:])
        gen = torch.Generator().manual_seed(i)
        source = torch.randn(2, 128, 4, generator=gen)
        source[:, :, 0] = i
        target = source[[1, 0]].clone()
        seen.append(case["case_id"])
        return (
            source,
            target,
            {"positions": list(range(128)), "case_id": case["case_id"]},
        )

    monkeypatch.setattr(driver, "capture_case", capture)
    edge = {
        "cases": rows,
        "target_model_spec": {},
        "source_layers": 2,
        "target_layers": 2,
        "fixed_source_layer_map": [0, 1],
    }
    protocol = {
        "edge": driver.EDGE,
        "precision_helper": {},
        "allocator_limit_bytes": 1,
    }
    driver.run_audit(protocol, edge, tmp_path)
    assert seen == [row["case_id"] for row in rows]


def test_actual_flow_freezes_before_outer_and_persists_no_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("audit attempted durable tensor serialization")

    monkeypatch.setattr(torch, "save", forbidden)
    _tiny_execution(tmp_path, monkeypatch)
    assert not (tmp_path / "samples").exists()
    assert not list(tmp_path.rglob("*.pt"))
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["durable_tensor_files"] == 0
    assert result["historical_source_files_rehashed"] == 0
    assert (
        result["execution_domain"] == "BF16 checkpoint load then FP32 eager execution"
    )


def test_precision_helper_is_verified_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = tmp_path / "sentinel"
    helper = tmp_path / "precision.py"
    helper.write_text(
        f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('executed')\n"
    )
    record = binding(helper)
    record["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="bound file changed"):
        driver.compile_module("bad_precision_helper", record)
    assert not sentinel.exists()


def _protocol_fixture(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    tensor_root = "/home/ubuntu/model-mesh-20260926/source"
    rows = []
    prepared = cases()
    for index, case in enumerate(prepared):
        tensor_binding = {
            "path": f"{tensor_root}/{index}.pt",
            "bytes": 100 + index,
            "sha256": f"{index + 1:064x}",
        }
        row = {
            "order_index": index,
            "case_id": case["case_id"],
            "article_sha256": case["article_sha256"],
            "audit_split": case["audit_split"],
            "path": tensor_binding["path"],
            "stat": {
                "st_dev": 1,
                "st_ino": index + 1,
                "st_size": tensor_binding["bytes"],
                "st_mtime_ns": 2,
            },
            "historical_sha256_lineage": tensor_binding["sha256"],
            "current_sha256_verified": False,
            "historical_content_reverified": False,
        }
        rows.append(row)
        case.update(
            {
                "source_current_stat": row,
                "capture": {
                    "file": tensor_binding,
                    "source_only_trace": [
                        {
                            "model_id": "qwen3",
                            "model_artifacts_sha256": driver.SOURCE_MANIFEST_SHA256,
                        }
                    ],
                },
            }
        )
    stats = tmp_path / "stats.json"
    stats.write_text(
        json.dumps(
            {
                "schema": "qwen-granite-layer-current-source-stat-inventory/v1",
                "counts": {"records": 128, "unique_current_inodes": 128},
                "path_stat_identities": rows,
                "historical_content_reverified": False,
                "current_sha256_verified": False,
            }
        )
    )
    acceptance = tmp_path / "acceptance.json"
    acceptance.write_text(
        json.dumps(
            {
                "schema": "qwen-granite-layer-source-availability-independent-acceptance/v1",
                "verdict": "ACCEPT_VALID_CURRENT_SOURCE_STAT_AVAILABILITY",
                "records": 128,
                "historical_content_reverified": False,
                "current_sha256_verified": False,
                "bindings": {"source-availability-v1.json": binding(stats)},
                **driver.FLAGS,
            }
        )
    )
    data = tmp_path / "cases.json"
    data.write_text(
        json.dumps(
            {
                "schema": "qwen-granite-layer-correspondence-cases/v1",
                "bindings": {"source_availability": binding(stats)},
                "edges": {
                    driver.EDGE: {
                        "cases": prepared,
                        "source_layers": 36,
                        "target_layers": 40,
                        "dimensions": {
                            "source_layers": 36,
                            "source_width": 2048,
                            "target_layers": 40,
                            "target_width": 2048,
                        },
                        "fixed_source_layer_map": [
                            round(i * 35 / 39) for i in range(40)
                        ],
                        "source_alias": "qwen3",
                        "target_alias": "granite",
                        "source_model_spec": {
                            "artifact_manifest": {
                                "manifest_sha256": driver.SOURCE_MANIFEST_SHA256
                            }
                        },
                        "target_model_spec": {
                            "artifact_manifest": {
                                "manifest_sha256": driver.TARGET_MANIFEST_SHA256
                            }
                        },
                    }
                },
                **driver.FLAGS,
            }
        )
    )
    helper = tmp_path / "precision.py"
    helper.write_text("def build_bf16_runtime(*args, **kwargs): return None\n")
    extra_code = {}
    for name in driver.CODE_KEYS - {"audit_driver.py"}:
        item = tmp_path / name
        item.write_text("# reviewed fixture\n")
        extra_code[name] = binding(item)
    extra_code["selected_layer_training.py"] = binding(helper)
    protocol = {
        "schema": driver.SCHEMA,
        "edge": driver.EDGE,
        "output": "/home/ubuntu/model-mesh-20260926/"
        "qwen-granite-layer-correspondence-v1/attempt-v1/run-v1",
        "outer_timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "runtime_timeout_seconds": 780,
        "gpu_uuid": driver.GPU_UUID,
        "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30,
        "process_ceiling_bytes": 43 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
        "disk_reserve_bytes": 30 << 30,
        "cuda": {"external_owner_baseline": []},
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 1,
            "inode": 2,
        },
        "code": {"audit_driver.py": binding(HERE / "audit_driver.py"), **extra_code},
        "precision_helper": binding(helper),
        "source_current_stats": binding(stats),
        "availability_acceptance": binding(acceptance),
        "data": binding(data),
        **driver.FLAGS,
    }
    return protocol, data


def test_actual_prepared_protocol_shape_and_current_stat_crosslinks(
    tmp_path: Path,
) -> None:
    protocol, data = _protocol_fixture(tmp_path)
    edge = driver.verify_bundle(protocol)
    assert (
        len(edge["cases"]) == 128
        and edge["source_layers"] == 36
        and edge["target_layers"] == 40
    )
    payload = json.loads(data.read_text())
    payload["edges"][driver.EDGE]["cases"][0]["source_current_stat"]["stat"][
        "st_ino"
    ] = 999
    data.write_text(json.dumps(payload))
    protocol["data"] = binding(data)
    with pytest.raises(ValueError, match="crosslink"):
        driver.verify_bundle(protocol)


def test_resource_contract_checks_host_gpu_owner_and_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        driver,
        "_host_memory",
        lambda: {"available_bytes": 65 << 30, "process_rss_bytes": 1 << 30},
    )
    outputs = iter(
        [
            "GPU-x, 60000, 96000\n",
            f"GPU-x, {os.getpid()}, 1024\n",
        ]
    )
    monkeypatch.setattr(
        driver.subprocess, "check_output", lambda *_a, **_k: next(outputs)
    )
    monkeypatch.setattr(
        driver.shutil, "disk_usage", lambda _: SimpleNamespace(free=31 << 30)
    )
    protocol = {
        "gpu_uuid": "GPU-x",
        "minimum_free_bytes": 50 << 30,
        "process_ceiling_bytes": 43 << 30,
        "allocator_limit_bytes": 44 << 30,
        "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
        "disk_reserve_bytes": 30 << 30,
        "cuda": {"external_owner_baseline": []},
    }
    row = driver.resources(protocol, tmp_path, admission=True)
    assert row["own_bytes"] == 1 << 30 and row["processes"] == [
        {"pid": os.getpid(), "used_bytes": 1 << 30}
    ]
