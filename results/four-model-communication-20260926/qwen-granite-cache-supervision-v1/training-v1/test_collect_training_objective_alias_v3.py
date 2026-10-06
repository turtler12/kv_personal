from __future__ import annotations

import copy
import base64
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parent
PATH = ROOT / "collect_training_objective_alias_v3.py"
SPEC = importlib.util.spec_from_file_location("objective_alias_v3", PATH)
assert SPEC and SPEC.loader
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def frozen_module() -> types.ModuleType:
    raw = (ROOT / "collect_training.py").read_bytes()
    result = types.ModuleType("frozen_training_collector_for_test")
    result.__file__ = str(ROOT / "collect_training.py")
    exec(compile(raw, result.__file__, "exec"), result.__dict__)
    return result


def repaired_frozen_module() -> types.ModuleType:
    raw = mod.repaired_collector_source((ROOT / "collect_training.py").read_bytes())
    result = types.ModuleType("repaired_training_collector_for_test")
    result.__file__ = str(ROOT / "collect_training.py")
    exec(compile(raw, result.__file__, "exec"), result.__dict__)
    return result


def actual_contract():
    frozen = frozen_module()
    config_raw = (ROOT / "protocol-gh200-v1.json").read_bytes()
    config = json.loads(config_raw)
    remote_root = Path(
        "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-supervision-v1/training-v1"
    )
    installed = frozen.validate_upload_manifest(
        (ROOT / "upload-manifest-v1.json").read_bytes(),
        ROOT / "upload-v1",
        remote_root / "code-v1",
        config_raw,
    )
    return frozen, config, config_raw, installed, remote_root


def test_actual_d714_contract_passes_only_derived_alias_gate():
    frozen, config, raw, installed, remote = actual_contract()
    with pytest.raises(ValueError, match="staged protocol scientific contract changed"):
        frozen.validate_protocol_contract(config, raw, installed, remote)
    mod.validate_protocol_contract(
        frozen.validate_protocol_contract, config, raw, installed, remote
    )


@pytest.mark.parametrize("kind", ["content", "helper_path", "objective_path"])
def test_alias_tampering_remains_fatal(kind: str):
    frozen, config, raw, installed, remote = actual_contract()
    changed = copy.deepcopy(config)
    changed_installed = dict(installed)
    if kind == "content":
        changed["helpers"]["objective_switch"]["sha256"] = "0" * 64
        changed_installed["helper-objective_switch.py"] = "0" * 64
    elif kind == "helper_path":
        changed["helpers"]["objective_switch"]["path"] = str(
            remote / "code-v1/objective_switch.py"
        )
    else:
        changed["objective_switch"]["path"] = str(
            remote / "code-v1/helper-objective_switch.py"
        )
    with pytest.raises(ValueError, match="objective alias"):
        mod.validate_protocol_contract(
            frozen.validate_protocol_contract,
            changed,
            raw,
            changed_installed,
            remote,
        )


def binding(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def test_review_and_lineage_gate_before_original_execution(tmp_path: Path, monkeypatch):
    names = list(mod.FROZEN) + [
        "collect_training_objective_alias_v3.py",
        "test_collect_training_objective_alias_v3.py",
    ]
    for name in names:
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    review_path = tmp_path / "objective-alias-collector-code-review-v3.json"
    review = {
        "schema": mod.REVIEW_SCHEMA,
        "verdict": mod.REVIEW_VERDICT,
        "approved": True,
        "files": {
            name: binding(tmp_path / name)
            for name in (
                "collect_training_objective_alias_v3.py",
                "test_collect_training_objective_alias_v3.py",
            )
        },
        "lineage": {name: binding(tmp_path / name) for name in mod.FROZEN},
        "scope": "Exact deployed signature, monitor path, objective alias, four-field gradient, and seven-field admission compatibility; no fabricated hashes or flags; numeric, physical, scientific, lifecycle, cleanup, and endpoint-hash checks retained.",
        **mod.FLAGS,
    }
    review_path.write_text(json.dumps(review))
    context = mod._load_context(tmp_path)
    assert context["frozen"].REMOTE_CHECK == frozen_module().REMOTE_CHECK

    sentinel = tmp_path / "sentinel"
    original = (tmp_path / "collect_training.py").read_text()
    replacement = f"open({str(sentinel)!r}, 'w').write('executed')\n" + original
    (tmp_path / "collect_training.py").write_text(replacement)
    with pytest.raises(ValueError, match="frozen collector lineage changed"):
        mod._load_context(tmp_path)
    assert not sentinel.exists()


def test_claim_declares_wrapper_validator_and_frozen_remote_checker(tmp_path: Path):
    frozen, config, raw, installed, remote = actual_contract()
    fake = {
        "snapshots": {
            "collect_training_objective_alias_v3.py": (
                b"w",
                {"path": "w", "bytes": 1, "sha256": "a" * 64},
                (1, 1, 1, 1),
            ),
            "test_collect_training_objective_alias_v3.py": (
                b"t",
                {"path": "t", "bytes": 1, "sha256": "b" * 64},
                (1, 2, 1, 1),
            ),
            "objective-alias-collector-code-review-v3.json": (
                b"r",
                {"path": "r", "bytes": 1, "sha256": "c" * 64},
                (1, 3, 1, 1),
            ),
            "collect_training.py": (
                b"o",
                {
                    "path": "o",
                    "bytes": 1,
                    "sha256": mod.FROZEN["collect_training.py"][1],
                },
                (1, 4, 1, 1),
            ),
        }
    }
    claim = json.loads(mod._claim_payload(fake, installed, raw, remote))
    assert claim["derived_validator_sha256"] == mod.validator_sha256()
    assert claim["original_collector"]["sha256"] == mod.FROZEN["collect_training.py"][1]
    assert all(claim[key] is False for key in mod.FLAGS)
    mod.validate_protocol_contract(
        frozen.validate_protocol_contract, config, raw, installed, remote
    )


def test_actual_producer_signature_and_exact_remote_repairs():
    phase_spec = importlib.util.spec_from_file_location(
        "actual_training_phase_signature", ROOT / "training_phase.py"
    )
    assert phase_spec and phase_spec.loader
    phase = importlib.util.module_from_spec(phase_spec)
    phase_spec.loader.exec_module(phase)
    assert list(inspect.signature(phase.validate_config).parameters) == [
        "config",
        "path",
        "claimed",
    ]
    original = frozen_module().REMOTE_CHECK
    repaired = mod.repaired_remote_check(original)
    assert "phase.validate_config(config,config_path,config_sha)" in repaired
    assert "snapshot(config_path))" not in repaired
    assert "objective-alias-v3-collector-once.claim" in repaired
    assert "/runtime/bin/python" in repaired
    assert "/venv/bin/python" not in repaired
    compile(repaired, "<repaired-remote>", "exec")


def test_actual_first_rows_pass_full_repaired_update_validator():
    collector = repaired_frozen_module()
    rows = json.loads((ROOT / "root-training-first-updates-v1.json").read_bytes())
    data = json.loads((ROOT / "upload-v1/data.json").read_bytes())
    cases = {row["id"]: row for row in data["training_cases"]}
    first = data["training_order"][0]
    for arm in collector.ARMS:
        expected = {
            **first,
            "arm": arm,
            "render_checks": cases[first["case_id"]]["render_checks"],
        }
        collector.validate_training_update(rows[arm], expected)

        extra = copy.deepcopy(rows[arm])
        extra["gradients"]["rows"][0]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="training gradient row changed"):
            collector.validate_training_update(extra, expected)

        zero = copy.deepcopy(rows[arm])
        for item in zero["gradients"]["rows"]:
            item["norm"] = 0.0
        with pytest.raises(ValueError, match="adapter gradients are all zero"):
            collector.validate_training_update(zero, expected)


def test_actual_35_metadata_files_pass_full_local_semantic_replay():
    collector = repaired_frozen_module()
    config_raw = (ROOT / "protocol-gh200-v1.json").read_bytes()
    config = json.loads(config_raw)
    diagnostic = json.loads(
        (ROOT / "root-training-metadata-diagnostic-v1.json").read_bytes()
    )
    assert diagnostic["diagnostic_only"] is True
    assert diagnostic["tensor_files_read"] == 0
    assert diagnostic["gpu_started"] is False
    decoded = {
        name: base64.b64decode(raw, validate=True)
        for name, raw in diagnostic["files"].items()
    }
    assert len(decoded) == 35
    remote = Path(
        "/home/ubuntu/model-mesh-20260926/qwen-granite-cache-supervision-v1/training-v1"
    )
    mod.validate_decoded_metadata(
        collector.validate_decoded_metadata, decoded, config, remote, config_raw
    )

    admission = json.loads(decoded["run-v1/admission.json"])
    admission["quality_certified"] = False
    changed = dict(decoded)
    changed["run-v1/admission.json"] = json.dumps(admission).encode()
    with pytest.raises(ValueError, match="admission fields changed"):
        mod.validate_decoded_metadata(
            collector.validate_decoded_metadata, changed, config, remote, config_raw
        )


def test_prehash_script_is_claimless_and_stops_before_endpoint_hash():
    repaired = mod.repaired_remote_check(frozen_module().REMOTE_CHECK)
    prehash = mod.prehash_remote_check(repaired)
    assert "claim=root/" not in prehash
    assert "endpoint_bindings={}" not in prehash
    assert "binding=bind(path)" not in prehash
    assert "endpoint-hash-complete" not in prehash
    assert "'endpoint_files_hashed':0" in prehash
    assert "import torch" not in prehash
    compile(prehash, "<metadata-prehash>", "exec")


def test_actual_monitor_receipt_adapts_only_reviewed_python_path():
    _, config, raw, _, remote = actual_contract()
    status = json.loads((ROOT / "status-training-v4.json").read_bytes())
    actual = status["monitor-launch.json"]
    seen = {}

    def original(decoded, *_args):
        seen.update(json.loads(decoded["monitor-launch.json"]))

    mod.validate_decoded_metadata(
        original,
        {"monitor-launch.json": json.dumps(actual).encode()},
        config,
        remote,
        raw,
    )
    assert seen["arguments"][0].endswith("/venv/bin/python")
    assert seen["arguments"][1:] == actual["arguments"][1:]
    changed = copy.deepcopy(actual)
    changed["arguments"].insert(1, "-u")
    with pytest.raises(ValueError, match="monitor argument"):
        mod.validate_decoded_metadata(
            original,
            {"monitor-launch.json": json.dumps(changed).encode()},
            config,
            remote,
            raw,
        )


def _context_with_frozen(frozen: types.ModuleType):
    paths = {
        "collect_training_objective_alias_v3.py": PATH,
        "test_collect_training_objective_alias_v3.py": Path(__file__),
        "objective-alias-collector-code-review-v3.json": ROOT
        / "training-code-review-v1.json",
        "collect_training.py": ROOT / "collect_training.py",
        "protocol-gh200-v1.json": ROOT / "protocol-gh200-v1.json",
        "upload-manifest-v1.json": ROOT / "upload-manifest-v1.json",
    }
    snaps = {name: mod.snapshot(path) for name, path in paths.items()}
    return {"paths": paths, "snapshots": snaps, "frozen": frozen}


def test_collect_fresh_then_recovery_uses_patched_gate_and_zero_remote(
    tmp_path: Path, monkeypatch
):
    actual_frozen, config, raw, installed, remote = actual_contract()
    calls = {"remote": 0, "protocol": 0}

    def make_context():
        frozen = frozen_module()
        original_validate = frozen.validate_protocol_contract

        def decode(_response, got_installed, got_remote, got_config, got_raw):
            calls["protocol"] += 1
            frozen.validate_protocol_contract(
                got_config, got_raw, got_installed, got_remote
            )
            return {"run-v1/result.json": b"{}\n"}, {
                "verdict": "PASS_CACHE_SUPERVISION_PAIRED_TRAINING_PHYSICAL_CLOSURE",
                "files": {"run-v1/result.json": {}},
            }

        setattr(frozen, "decode_remote_payload", decode)
        setattr(frozen, "validate_upload_manifest", lambda *_args: dict(installed))
        setattr(frozen, "validate_protocol_contract", original_validate)
        return _context_with_frozen(frozen)

    class Response:
        stdout = "{}"

    class Transport:
        def _remote_python(self, *_args, **_kwargs):
            calls["remote"] += 1
            return Response()

    operate = types.ModuleType("operate_training")
    setattr(operate, "REMOTE", remote)
    setattr(operate, "transport", lambda: Transport())
    monkeypatch.setitem(sys.modules, "operate_training", operate)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "_load_context", make_context)

    mod._collect()
    assert calls == {"remote": 1, "protocol": 1}
    assert (tmp_path / "paired-training-physical-closure-v1.json").is_file()
    shutil.rmtree(tmp_path / "retrieved-paired-training-v1")
    (tmp_path / "paired-training-physical-closure-v1.json").unlink()
    (tmp_path / "paired-training-objective-alias-v3-provenance.json").unlink()
    calls["remote"] = 0
    mod._collect()
    assert calls == {"remote": 0, "protocol": 2}
    assert actual_frozen.REMOTE_CHECK == frozen_module().REMOTE_CHECK
    mod.validate_protocol_contract(
        actual_frozen.validate_protocol_contract, config, raw, installed, remote
    )


@pytest.mark.parametrize("swap", ["tree", "receipt"])
def test_publication_swap_preserves_competitor(tmp_path: Path, monkeypatch, swap: str):
    frozen = frozen_module()
    destination = tmp_path / "tree"
    receipt = tmp_path / "receipt.json"
    provenance = tmp_path / "provenance.json"
    competitor_tree = tmp_path / "competitor-tree"
    competitor_tree.mkdir()
    (competitor_tree / "marker").write_text("competitor")
    competitor_receipt = tmp_path / "competitor-receipt.json"
    competitor_receipt.write_text("competitor")
    original_publish = mod.publish_exclusive

    def adversarial_publish(path: Path, raw: bytes):
        identity = original_publish(path, raw)
        if path == receipt:
            if swap == "receipt":
                os.replace(competitor_receipt, receipt)
            else:
                owned = tmp_path / "owned-tree"
                os.rename(destination, owned)
                os.rename(competitor_tree, destination)
        return identity

    monkeypatch.setattr(mod, "publish_exclusive", adversarial_publish)
    with pytest.raises(RuntimeError, match="published training"):
        mod.publish_collection(
            frozen,
            destination,
            {"result.json": b"{}\n"},
            receipt,
            b"receipt\n",
            provenance,
            b"provenance\n",
        )
    if swap == "receipt":
        assert receipt.read_text() == "competitor"
        assert not destination.exists()
    else:
        assert (destination / "marker").read_text() == "competitor"
        assert not receipt.exists()
    assert not provenance.exists()
