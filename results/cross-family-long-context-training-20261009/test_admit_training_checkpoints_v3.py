from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import stat
import subprocess
import sys
from types import ModuleType
from typing import Any

import pytest
import torch

import admit_training_checkpoints_v3 as admission


HERE = Path(__file__).resolve().parent


class TinyMapper(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_parameter("frozen_weight", torch.nn.Parameter(torch.arange(6.0).reshape(2, 3), requires_grad=False))
        self.register_buffer("x_scale", torch.tensor([1.0, 2.0, 3.0]))
        self.down = torch.nn.Parameter(torch.full((3, 2), 0.25))
        self.up = torch.nn.Parameter(torch.full((2, 3), -0.5))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")))


def _state_report(state: dict[str, torch.Tensor], frozen: dict[str, str]) -> dict[str, object]:
    return {
        "all_floating_state_finite": True,
        "frozen_state_bit_identical": True,
        "frozen_state_sha256": frozen,
        "trainable_state_sha256": {
            name: admission.tensor_sha256(state[name]) for name in sorted(admission.TRAINABLE_FIELDS)
        },
    }


def _expected_inputs(mode: str, count: int | None = None) -> list[dict[str, Any]]:
    return [{"base_id_sha256": hashlib.sha256(f"{mode}-base-{index}".encode()).hexdigest(),
             "context_names": list(admission.CONTEXT_ORDER), "source_tokens": [8] * 4,
             "target_prefix_tokens": [8] * 4}
            for index in range(count if count is not None else (64 if mode == "train" else 1))]


def _prepared_fixture(root: Path) -> tuple[dict[str, Any], dict[str, str]]:
    preparation = root / "preparation-v4"
    freshness = root / "freshness-proof-v2"
    _write_json(preparation / "config.json", {"fixture": "CPU-only synthetic train/smoke metadata"})
    private = {f"private/{split}-cases.jsonl": "e" * 64 for split in ("development", "final")}
    identities = []
    for split, count in (("smoke", 2), ("train", 64)):
        rows = []
        for index, expected in enumerate(_expected_inputs(split, count)):
            identities.append({"split": split, "base_index": index, "base_id_sha256": expected["base_id_sha256"]})
            for budget in admission.BUDGETS:
                for context in admission.CONTEXT_ORDER:
                    rows.append({"split": split, "base_index": index, "base_id": f"{split}-base-{index}",
                        "context_name": context, "total_token_budget": budget, "bucket": budget,
                        "source_tokens": 8, "target_prefix_tokens": 8,
                        "max_question_suffix_tokens": 4, "max_new_tokens": 8,
                        "unused_budget_tokens": budget - 20})
        path = preparation / "private" / f"{split}-cases.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        private[f"private/{split}-cases.jsonl"] = admission.sha256_file(path)
    projection = {"identities": identities, "identity_projection_sha256": admission.hash_json(identities),
                  "private_artifacts_sha256": private, "config_sha256": admission.sha256_file(preparation / "config.json")}
    _write_json(preparation / "projection.json", projection)
    _write_json(preparation / "DONE.json", {**{key: value for key, value in projection.items() if key != "identities"},
        "projection_sha256": admission.sha256_file(preparation / "projection.json"),
        "status": "prepared_pending_freshness", "training_admissible": False})
    _write_json(freshness / "DONE.json", {"fixture": "upstream proof is externally bound"})
    bindings = {"config_sha256": projection["config_sha256"],
                "projection_sha256": admission.sha256_file(preparation / "projection.json"),
                "preparation_done_sha256": admission.sha256_file(preparation / "DONE.json"),
                "freshness_done_sha256": admission.sha256_file(freshness / "DONE.json")}
    config = {"root": str(root), "preparation_arguments": {"preparation": str(preparation), "audit": str(freshness)}}
    return config, bindings


def _parent(tmp_path: Path) -> tuple[Path, str, dict[str, torch.Tensor]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    mapper = TinyMapper()
    state = {name: tensor.detach().clone() for name, tensor in mapper.state_dict().items()}
    payload = {
        "state_dict": state,
        "step": 512,
        "source": "tiny-source",
        "target": "tiny-target",
        "rank": 64,
        "alignment": "overlap",
        "config": {"test": True},
    }
    path = tmp_path / "step-00512.pt"
    torch.save(payload, path)
    return path, admission.sha256_file(path), state


def runtime_binding():
    placement = admission.target_device_map()
    return {
        "source_device_map": {"": 0}, "source_parameter_devices": ["cuda:0"],
        "expected_target_device_map": placement, "actual_target_device_map": placement,
        "prepared_target_runtime_config": admission.TARGET_RUNTIME_CONFIG,
        "actual_target_runtime_config": admission.TARGET_RUNTIME_CONFIG,
        "bf16_reduced_precision_reduction": True, "placement_change_only": True,
        "qwen_mlp": {"layers": 80, "chunk_wrapper_installed": False,
            "core_forward_sha256": "03df2d7685cf8446594448cbd33ef676a2b088779d99d9803abe3bed2ec7ad9b",
            "class_source_sha256": "b730c73312e802d9d8b7234a5bf789ee8b1737bd85909f6d910550f51fcedbbf",
            "hooked_original_forward_layers": [{"layer": i, "device": placement[f"model.layers.{i}"],
                "hook": "AlignDevicesHook", "original_forward": "Qwen2MLP.forward"} for i in range(80)]},
        "attention_recompute": {"registered": True, "mask_is_sdpa_mask": True,
            "module_source_sha256": "1e6054688156ebcd0cbe54ba07aaab5e0174e24ac588be1e161f3b809981dde3"},
        "detached_cache_vjp_policy": admission.VJP_POLICY,
        "detached_cache_vjp_counters": {
            "receiver_backward_calls": 0, "receiver_leaf_groups": 0,
            "receiver_leaf_tensors": 0, "cotangent_tensors_cpu": 0,
            "mapper_replay_chunks": 0, "mapper_vjp_calls": 0,
            "live_mapper_chunks": 0, "max_live_mapper_chunks": 0,
        },
    }


def _make_arm(
    tmp_path: Path,
    budget: int = 8192,
    parent_info: tuple[Path, str, dict[str, torch.Tensor]] | None = None,
    source_provenance: dict[str, str] | None = None,
    capacity_done_sha256: str = "a" * 64,
    mode: str = "train",
    started: float = 100.0,
    public_capacity: dict | None = None,
    preparation_bindings: dict[str, str] | None = None,
) -> tuple[Path, Path, str, dict[str, torch.Tensor], dict[str, str]]:
    parent_path, parent_sha, parent_state = parent_info or _parent(tmp_path)
    arm = tmp_path / f"{mode}-{budget:05d}"
    provenance = source_provenance or {
        name: (str(index) * 64)[:64]
        for index, name in enumerate(sorted(admission.RUNTIME_SOURCE_FILES), 1)
    }
    if source_provenance is None:
        provenance["run_training_v8.py"] = admission.TRAINING_RUNNER_SHA256
        provenance["attention_recompute_v1.py"] = "1e6054688156ebcd0cbe54ba07aaab5e0174e24ac588be1e161f3b809981dde3"
    attention_policy = {
        "schema": "scale72-attention-recompute-policy/v1",
        "alias": "sdpa_recompute_kv",
        "transformers_version": "4.57.3",
        "checkpoint_use_reentrant": False,
        "checkpoint_boundary": "attention-interface-after-cache-update",
        "scope": "qwen-target-only",
        "module_source_sha256": provenance["attention_recompute_v1.py"],
    }
    capacity_done = capacity_done_sha256
    frozen = {
        name: admission.tensor_sha256(tensor)
        for name, tensor in parent_state.items()
        if name not in admission.TRAINABLE_FIELDS
    }
    reservation = {
        "schema_version": admission.TRAINING_SCHEMA,
        "mode": mode,
        "budget": budget,
        "token_chunk_size": 1024,
        "started_at": started,
        "parent_sha256": parent_sha,
        "parent_transfer": {
            "parent_sha256": parent_sha,
            "choice": "selected_mapper_continuations",
        },
        "runtime_source_provenance": provenance,
        "numerical_policy": admission.NUMERICAL_POLICY,
        "execution_policy": admission.EXECUTION_POLICY,
        "expected_target_device_map": admission.target_device_map(),
        "capacity_admission_policy": {
            "capacity_runner_sha256": admission.CAPACITY_RUNNER_SHA256,
            "capacity_source_manifest_sha256": admission.CAPACITY_SOURCE_MANIFEST_SHA256,
            "canonical_qualification_done_sha256": admission.CANONICAL_QUALIFICATION_DONE_SHA256,
            "vjp_qualification_done_sha256": admission.VJP_QUALIFICATION_DONE_SHA256,
            "capacity_done_sha256": capacity_done,
        },
        "public_capacity": public_capacity or {"capacity_done_sha256": capacity_done},
        **{field: "b" * 64 for field in admission.PREPARATION_RECEIPT_FIELDS},
    }
    if public_capacity is not None:
        reservation["public_model_manifest_sha256"] = public_capacity["capacity_public_manifest_sha256"]
    reservation.update(preparation_bindings or {})
    _write_json(arm / "RESERVED.json", reservation)
    before = _state_report(parent_state, frozen)
    models = {
        "schema_version": admission.TRAINING_SCHEMA,
        "reservation_sha256": admission.sha256_file(arm / "RESERVED.json"),
        "parent_metadata": {
            "step": 512,
            "source": "tiny-source",
            "target": "tiny-target",
            "rank": 64,
            "alignment": "overlap",
        },
        "runtime_source_provenance": provenance,
        "state_before": before,
        "runtime_binding": runtime_binding(),
    }
    _write_json(arm / "MODELS.json", models)
    rows = []
    final_state = None
    for update in range(1, (64 if mode == "train" else 1) + 1):
        state = {
            "down": torch.full_like(parent_state["down"], float(update)),
            "up": torch.full_like(parent_state["up"], float(-update)),
        }
        final_state = state
        checkpoint = arm / "checkpoints" / f"update-{update:05d}.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": admission.TRAINING_SCHEMA,
                "parent_sha256": parent_sha,
                "update": update,
                "budget": budget,
                "state_dict": state,
            },
            checkpoint,
        )
        post = _state_report({**parent_state, **state}, frozen)
        row = {
            "schema_version": admission.TRAINING_SCHEMA,
            "update": update,
            **_expected_inputs(mode)[update - 1],
            "objective": {"contexts": 4, "questions": 32, "supervised_tokens": 64,
                          "ce": 1., "mse": 1., "hinge": 1., "loss": 1.15, "gradient_norm": .5},
            "attention_recompute_counters": admission.ATTENTION_COUNTERS,
            "attention_recompute_policy": attention_policy,
            "detached_cache_vjp_counters": admission.expected_vjp_counters([8, 8, 8, 8]),
            "detached_cache_vjp_policy": admission.VJP_POLICY,
            "runtime_binding_unchanged": True,
            "post_step_state": post,
            "checkpoint": f"checkpoints/update-{update:05d}.pt",
            "checkpoint_sha256": admission.sha256_file(checkpoint),
        }
        _write_json(arm / "updates" / f"update-{update:05d}.json", row)
        rows.append(row)
    assert final_state is not None
    done = {
        "schema_version": admission.TRAINING_SCHEMA,
        "status": "complete",
        "mode": mode,
        "budget": budget,
        "updates": 64 if mode == "train" else 1,
        "reservation_sha256": admission.sha256_file(arm / "RESERVED.json"),
        "models_sha256": admission.sha256_file(arm / "MODELS.json"),
        "final_checkpoint_sha256": rows[-1]["checkpoint_sha256"],
        "runtime_source_provenance": provenance,
        "attention_recompute_updates_sha256": admission.hash_json(
            [row["attention_recompute_counters"] for row in rows]
        ),
        "attention_recompute_policy": attention_policy,
        "detached_cache_vjp_updates_sha256": admission.hash_json(
            [row["detached_cache_vjp_counters"] for row in rows]
        ),
        "detached_cache_vjp_policy": admission.VJP_POLICY,
        "runtime_binding_unchanged": True,
        "residual_state_changed": {"down": True, "up": True},
        "numerical_policy": reservation["numerical_policy"],
        "execution_policy": admission.EXECUTION_POLICY,
        "state_after": _state_report({**parent_state, **final_state}, frozen),
        "finished_at": started + 1.,
    }
    _write_json(arm / "DONE.json", done)
    return arm, parent_path, parent_sha, parent_state, provenance


def _verify(fixture: tuple[Path, Path, str, dict[str, torch.Tensor], dict[str, str]]) -> admission.AdmittedArm:
    arm, _, parent_sha, parent_state, provenance = fixture
    return admission.verify_training_arm(
        arm,
        budget=8192,
        parent_sha256=parent_sha,
        parent_state=parent_state,
        expected_source_provenance=provenance,
        expected_updates=_expected_inputs("train"),
    )


def _rewrite_final_checkpoint(
    fixture: tuple[Path, Path, str, dict[str, torch.Tensor], dict[str, str]],
    mutate,
) -> None:
    arm, _, _, _, _ = fixture
    checkpoint = arm / "checkpoints/update-00064.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    mutate(payload)
    torch.save(payload, checkpoint)
    row_path = arm / "updates/update-00064.json"
    row = json.loads(row_path.read_text())
    row["checkpoint_sha256"] = admission.sha256_file(checkpoint)
    if isinstance(payload.get("state_dict"), dict) and set(payload["state_dict"]) == admission.TRAINABLE_FIELDS:
        row["post_step_state"]["trainable_state_sha256"] = {
            name: admission.tensor_sha256(payload["state_dict"][name]) for name in sorted(admission.TRAINABLE_FIELDS)
        }
    _write_json(row_path, row)
    done_path = arm / "DONE.json"
    done = json.loads(done_path.read_text())
    done["final_checkpoint_sha256"] = row["checkpoint_sha256"]
    if isinstance(payload.get("state_dict"), dict) and set(payload["state_dict"]) == admission.TRAINABLE_FIELDS:
        done["state_after"]["trainable_state_sha256"] = copy.deepcopy(
            row["post_step_state"]["trainable_state_sha256"]
        )
    _write_json(done_path, done)


def _materialize_actual_source_inventory(
    tmp_path: Path, *, capacity_done_sha256: str
) -> tuple[Path, Path, str, dict[str, str]]:
    deployment = json.loads((HERE / "training-template-v8-deployment.json").read_text())
    template = tmp_path / "training-template-v8"
    for relative, contents in deployment["files"].items():
        path = template / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    assert admission.sha256_file(template / "source-manifest.json") == deployment["source_manifest_sha256"]
    template_manifest = json.loads((template / "source-manifest.json").read_text())

    resolved = tmp_path / "training-src-v8"
    resolved_files: dict[str, str] = {}
    sentinel = "CAPACITY_DONE_SHA256: str | None = None"
    replacement = f'CAPACITY_DONE_SHA256: str | None = "{capacity_done_sha256}"'
    for relative in template_manifest["files"]:
        source = template / relative
        body = source.read_bytes()
        if relative == "verify_training_capacity_v4.py":
            text = body.decode()
            assert text.count(sentinel) == 1
            body = text.replace(sentinel, replacement).encode()
        destination = resolved / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(body)
        resolved_files[relative] = admission.sha256_file(destination)
    resolved_manifest = {
        "version": "training-src-v8-resolved",
        "template_manifest_sha256": deployment["source_manifest_sha256"],
        "capacity_done_sha256": capacity_done_sha256,
        "files": dict(sorted(resolved_files.items())),
    }
    _write_json(resolved / "source-manifest.json", resolved_manifest)
    provenance = {
        basename: resolved_files[relative]
        for basename, relative in admission.RUNTIME_SOURCE_PATHS.items()
    }
    return template, resolved, admission.sha256_file(resolved / "source-manifest.json"), provenance


def _authorize_tiny_parent(
    parent_info: tuple[Path, str, dict[str, torch.Tensor]], monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_path, parent_sha, _ = parent_info
    parent_path.chmod(0o400)
    monkeypatch.setattr(admission, "PARENT_SHA256", parent_sha)
    monkeypatch.setattr(admission, "PARENT_BYTES", parent_path.stat().st_size)
    monkeypatch.setattr(admission, "PARENT_DESTINATION_PATH", str(parent_path))
    approval = {
        "recorded_at": 1.0,
        "user_message": "start it all",
        "responding_to": "test",
        "source_host": admission.PARENT_SOURCE_HOST,
        "destination_host": admission.PARENT_DESTINATION_HOST,
        "authorized_source_manifest_sha256": admission.PARENT_AUTHORIZED_SOURCE_MANIFEST_SHA256,
        "authorized_parent_source": admission.PARENT_SOURCE_PATH,
        "authorized_parent_destination": str(parent_path),
        "authorized_parent_bytes": parent_path.stat().st_size,
        "authorized_parent_sha256": parent_sha,
        "scope": "test",
        "choice": "selected_mapper_continuations",
        "prior_automatic_review_denials_disclosed": True,
    }
    approval_path = parent_path.parent / "USER-APPROVAL.json"
    _write_json(approval_path, approval)
    approval_sha = admission.sha256_file(approval_path)
    monkeypatch.setattr(admission, "USER_APPROVAL_SHA256", approval_sha)
    receipt = {
        "schema": "selected-parent-transfer-v1",
        "status": "complete",
        "source_host": admission.PARENT_SOURCE_HOST,
        "destination_host": admission.PARENT_DESTINATION_HOST,
        "source_path": admission.PARENT_SOURCE_PATH,
        "destination_path": str(parent_path),
        "bytes": parent_path.stat().st_size,
        "sha256": parent_sha,
        "approval_sha256": approval_sha,
        "source_verified_epoch": 2.0,
        "destination_verified_epoch": 3.0,
        "source_preserved": True,
        "transfer_method": "scp-3-selected-file-only",
        "destination_machine_sha256": admission.A100_MACHINE_SHA256,
        "mode": "0400",
    }
    receipt_path = parent_path.parent / "TRANSFER-VERIFIED.json"
    _write_json(receipt_path, receipt)
    monkeypatch.setattr(admission, "TRANSFER_RECEIPT_SHA256", admission.sha256_file(receipt_path))
    assert stat.S_IMODE(parent_path.stat().st_mode) == 0o400


def test_verifies_all_updates_and_returns_hash_only_proof(tmp_path: Path) -> None:
    fixture = _make_arm(tmp_path)
    arm = _verify(fixture)
    proof = arm.public_proof()
    assert arm.budget == 8192
    assert arm.checkpoint_path.name == "update-00064.pt"
    assert set(proof["residual_state_sha256"]) == admission.TRAINABLE_FIELDS
    assert "state_dict" not in json.dumps(proof)


def test_rejects_wrong_parent_even_when_outer_hashes_are_rewritten(tmp_path: Path) -> None:
    fixture = _make_arm(tmp_path)
    _rewrite_final_checkpoint(fixture, lambda payload: payload.__setitem__("parent_sha256", "f" * 64))
    with pytest.raises(ValueError, match="checkpoint contract"):
        _verify(fixture)


@pytest.mark.parametrize("mode", ["missing", "extra"])
def test_rejects_missing_or_extra_residual_tensors(tmp_path: Path, mode: str) -> None:
    fixture = _make_arm(tmp_path)

    def mutate(payload: dict[str, object]) -> None:
        state = payload["state_dict"]
        assert isinstance(state, dict)
        if mode == "missing":
            state.pop("down")
        else:
            state["unexpected"] = torch.tensor([1.0])

    _rewrite_final_checkpoint(fixture, mutate)
    with pytest.raises(ValueError, match="checkpoint contract"):
        _verify(fixture)


@pytest.mark.parametrize("key,value", [("budget", 16384), ("update", 63)])
def test_rejects_wrong_checkpoint_budget_or_update(tmp_path: Path, key: str, value: int) -> None:
    fixture = _make_arm(tmp_path)
    _rewrite_final_checkpoint(fixture, lambda payload: payload.__setitem__(key, value))
    with pytest.raises(ValueError, match="checkpoint contract"):
        _verify(fixture)


def test_rejects_tampered_update_and_terminal_links(tmp_path: Path) -> None:
    fixture = _make_arm(tmp_path)
    arm = fixture[0]
    row_path = arm / "updates/update-00017.json"
    row = json.loads(row_path.read_text())
    row["checkpoint_sha256"] = "0" * 64
    _write_json(row_path, row)
    with pytest.raises(ValueError, match="checkpoint bytes"):
        _verify(fixture)


@pytest.mark.parametrize(
    "mutation",
    ("counter", "prefix_geometry", "policy", "runtime_identity", "terminal_hash"),
)
def test_independently_recomputes_each_vjp_update_and_terminal_chain(
    tmp_path: Path, mutation: str
) -> None:
    fixture = _make_arm(tmp_path)
    arm = fixture[0]
    row_path = arm / "updates/update-00017.json"
    row = json.loads(row_path.read_text())
    if mutation == "counter":
        row["detached_cache_vjp_counters"]["mapper_vjp_calls"] += 1
    elif mutation == "prefix_geometry":
        row["target_prefix_tokens"][0] = 1025
    elif mutation == "policy":
        row["detached_cache_vjp_policy"]["replay_order"] = "changed"
    elif mutation == "runtime_identity":
        row["runtime_binding_unchanged"] = False
    else:
        done_path = arm / "DONE.json"
        done = json.loads(done_path.read_text())
        done["detached_cache_vjp_updates_sha256"] = "f" * 64
        _write_json(done_path, done)
        with pytest.raises(ValueError, match="terminal receipt differs"):
            _verify(fixture)
        return
    _write_json(row_path, row)
    with pytest.raises(ValueError, match="prepared input" if mutation == "prefix_geometry" else "VJP update receipt differs"):
        _verify(fixture)

    fixture = _make_arm(tmp_path / "terminal")
    done_path = fixture[0] / "DONE.json"
    done = json.loads(done_path.read_text())
    done["reservation_sha256"] = "0" * 64
    _write_json(done_path, done)
    with pytest.raises(ValueError, match="terminal receipt"):
        _verify(fixture)


def test_rejects_syntactically_valid_but_changed_frozen_state_receipt(tmp_path: Path) -> None:
    fixture = _make_arm(tmp_path)
    row_path = fixture[0] / "updates/update-00017.json"
    row = json.loads(row_path.read_text())
    row["post_step_state"]["frozen_state_sha256"]["frozen_weight"] = "f" * 64
    _write_json(row_path, row)
    with pytest.raises(ValueError, match="frozen mapper state changed"):
        _verify(fixture)


def test_full_parent_reset_and_residual_only_overlay_between_arms(tmp_path: Path) -> None:
    fixture = _make_arm(tmp_path)
    admitted = _verify(fixture)
    _, parent_path, parent_sha, parent_state, _ = fixture
    mapper = TinyMapper()
    frozen_weight = dict(mapper.named_parameters())["frozen_weight"]
    with torch.no_grad():
        frozen_weight.fill_(999)
        mapper.down.fill_(777)
        mapper.up.fill_(-777)
    overlay = admission.reset_and_apply_configuration(
        mapper,
        parent_path=parent_path,
        parent_sha256=parent_sha,
        arm=admitted,
    )
    assert overlay["full_parent_reset"] is True
    assert overlay["frozen_state_unchanged"] is True
    assert torch.equal(frozen_weight, parent_state["frozen_weight"])
    assert torch.equal(mapper.down, torch.full_like(mapper.down, 64.0))
    assert torch.equal(mapper.up, torch.full_like(mapper.up, -64.0))

    untouched = admission.reset_and_apply_configuration(
        mapper,
        parent_path=parent_path,
        parent_sha256=parent_sha,
        arm=None,
    )
    assert untouched["configuration"] == "untouched-parent"
    assert untouched["residual_checkpoint_sha256"] is None
    assert torch.equal(mapper.down, parent_state["down"])
    assert torch.equal(mapper.up, parent_state["up"])
    assert overlay["parent_residual_state_sha256"] == untouched["residual_state_sha256"]


def test_parent_inventory_and_production_gate_fail_closed(tmp_path: Path) -> None:
    parent_path, parent_sha, _ = _parent(tmp_path)
    mapper = TinyMapper()
    mapper.register_buffer("extra", torch.tensor(1.0))
    with pytest.raises(ValueError, match="inventory"):
        admission.reset_and_apply_configuration(
            mapper,
            parent_path=parent_path,
            parent_sha256=parent_sha,
            arm=None,
        )
    half_mapper = TinyMapper().half()
    with pytest.raises(ValueError, match="inventory or shape"):
        admission.reset_and_apply_configuration(
            half_mapper,
            parent_path=parent_path,
            parent_sha256=parent_sha,
            arm=None,
        )
    missing = admission.required_production_evidence(
        tmp_path / "mapper-training-v4",
        controller_done=tmp_path / "controller/DONE.json",
        supervisor_done=tmp_path / "supervisor/DONE.json",
        deployment_config=tmp_path / "deployment.json",
    )
    assert len(missing) == 8
    with pytest.raises(RuntimeError, match="admission remains closed"):
        admission.admit_complete_campaign(
            tmp_path / "mapper-training-v4",
            parent_path=parent_path,
            controller_done=tmp_path / "controller/DONE.json",
            supervisor_done=tmp_path / "supervisor/DONE.json",
            deployment_config=tmp_path / "deployment.json",
            expected_terminal_sha256={key: "a" * 64 for key in admission.TERMINAL_KEYS},
        )


def test_unresolved_controller_or_template_pin_keeps_admission_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_path, _parent_sha, _state = _parent(tmp_path / "parent")
    monkeypatch.setattr(admission, "TEMPLATE_MANIFEST_SHA256", None)
    with pytest.raises(RuntimeError, match="deployment pins unresolved"):
        admission.admit_complete_campaign(
            tmp_path / "mapper-training-v4",
            parent_path=parent_path,
            controller_done=tmp_path / "controller/DONE.json",
            supervisor_done=tmp_path / "supervisor/DONE.json",
            deployment_config=tmp_path / "deployment.json",
            expected_terminal_sha256={
                key: "a" * 64 for key in admission.TERMINAL_KEYS
            },
        )


def _failed_predecessor_fixture(root, controller_source, controller_output, monkeypatch):
    """Synthetic public failure metadata, never copied old private payloads."""
    text = controller_source.read_text()
    assignment = next(node for node in ast.parse(text).body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "FAILED_PREDECESSOR_SHA256" for target in node.targets))
    expected = ast.literal_eval(assignment.value)
    snapshots = {}
    for relative, previous in expected.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"fixture": "preserved public failure", "artifact": relative}) + "\n")
        snapshots[relative] = admission.sha256_file(path)
        text = text.replace(previous, snapshots[relative])
    for relative in ("mapper-training-v3/RESERVED.json", "mapper-training-supervisor-v3/RESERVED.json",
                     "mapper-training-supervisor-v3/ADMITTED.json"):
        _write_json(root / relative, {"fixture": "immutable admission metadata"})
    controller_source.write_text(text)
    monkeypatch.setattr(admission, "CONTROLLER_SHA256", admission.sha256_file(controller_source))
    proof = {"schema": admission.CONTROLLER_SCHEMA, "artifact_sha256": snapshots,
        "processes_exited": True, "phase_outputs_absent": True, "failure_before_phase_reservation": True}
    _write_json(controller_output / "FAILED-PREDECESSOR.json", proof)


@pytest.mark.parametrize("mutation", ["none", "receipt", "log", "phase", "missing"])
def test_failed_predecessor_is_preserved_and_bound_by_new_controller(tmp_path, monkeypatch, mutation):
    controller = tmp_path / "controller.py"
    controller.write_bytes((HERE / "pending_training_controller_v4.py").read_bytes())
    output = tmp_path / "pending-training-controller-v4"
    _failed_predecessor_fixture(tmp_path, controller, output, monkeypatch)
    receipt = output / "FAILED-PREDECESSOR.json"
    digest = admission.sha256_file(receipt)
    if mutation == "receipt":
        value = json.loads(receipt.read_text()); value["phase_outputs_absent"] = 1
        _write_json(receipt, value); digest = admission.sha256_file(receipt)
    elif mutation == "log":
        (tmp_path / "mapper-training-supervisor-v3/smoke-08192.log").write_text("changed")
    elif mutation == "phase":
        (tmp_path / "mapper-training-v3/smoke-08192").mkdir()
    elif mutation == "missing":
        (tmp_path / "mapper-training-supervisor-v3/FAILED.json").unlink()
    if mutation == "none":
        assert len(admission.verify_failed_predecessor(tmp_path, controller, receipt, digest)) == 9
    else:
        with pytest.raises(ValueError, match="predecessor|externally verified|unexpected successor"):
            admission.verify_failed_predecessor(tmp_path, controller, receipt, digest)


def _complete_campaign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, Any]]:
    """Synthetic terminal evidence, actual immutable source bytes, tiny tensors only."""
    from test_verify_training_capacity_v4 import _build_complete_capacity, _build_budget
    from gpu_lease_supervisor import GPU_UUIDS

    parent_info = _parent(tmp_path / "selected-parent-v1")
    _authorize_tiny_parent(parent_info, monkeypatch)
    config = json.loads((HERE / "pending-training-deployment-config-v4.json").read_text().replace(
        "/home/ubuntu/cross-family-long-context-training-20261009", str(tmp_path)))
    capacity_root = Path(config["capacity_root"])
    cap_source = Path(config["capacity_source"]).parent
    deployment = json.loads((HERE / "public-capacity-src-v9-deployment.json").read_text())
    for name, body in deployment["files"].items():
        path = cap_source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    manifest = json.loads((cap_source / "source-manifest.json").read_text())
    assert admission.sha256_file(cap_source / "source-manifest.json") == admission.CAPACITY_SOURCE_MANIFEST_SHA256
    _build_complete_capacity(capacity_root)
    reserved = json.loads((capacity_root / "RESERVED.json").read_text())
    for name, record in reserved["source_sha256"].items():
        relative = admission.RUNTIME_SOURCE_PATHS.get(name) or next(
            k for k in manifest["files"] if Path(k).name == name)
        record["path"] = str(cap_source / relative)
    for key in ("source_sha256", "current_runtime_source_sha256"):
        for name, record in reserved["canonical_qualification"][key].items():
            record["path"] = reserved["source_sha256"][name]["path"]
    _write_json(capacity_root / "RESERVED.json", reserved)
    cap_done = json.loads((capacity_root / "DONE.json").read_text())
    cap_done.update(source_sha256=reserved["source_sha256"],
                    canonical_qualification=reserved["canonical_qualification"],
                    reservation_sha256=admission.sha256_file(capacity_root / "RESERVED.json"))
    for item in cap_done["completed_budgets"]:
        budget = item["budget"]
        _build_budget(capacity_root, budget, cap_done["reservation_sha256"],
                      reserved["source_sha256"]["attention_recompute_v1.py"]["sha256"])
        stage = capacity_root / f"budget-{budget:05d}"
        item.update(done_sha256=admission.sha256_file(stage / "DONE.json"),
                    result_sha256=admission.sha256_file(stage / "RESULT.json"))
    _write_json(capacity_root / "DONE.json", cap_done)
    capacity_done = admission.sha256_file(capacity_root / "DONE.json")
    monkeypatch.setattr(admission, "COMPLETED_CAPACITY_DONE_SHA256", capacity_done)
    config["capacity_done_sha256"] = capacity_done
    template, resolved, resolved_sha, provenance = _materialize_actual_source_inventory(
        tmp_path, capacity_done_sha256=capacity_done)
    config.update(template=str(template), resolved_source=str(resolved))
    resolved_manifest = json.loads((resolved / "source-manifest.json").read_text())
    # Synthetic numerical reports are not a real GPU qualification. Exercise the
    # frozen capacity payload verifier, and stub only its historical VJP replay
    # and the process boundary. Real subprocess origin tests are separate below.
    verifier = admission._load_pinned_python(resolved / "verify_training_capacity_v4.py",
        resolved_manifest["files"]["verify_training_capacity_v4.py"])
    def verify_fixture_vjp(proof):
        assert proof == cap_done["vjp_qualification"]
    monkeypatch.setattr(verifier, "_replay_vjp_qualification", verify_fixture_vjp)
    def synthetic_child(command, **kwargs):
        request = json.loads(kwargs["input"])
        assert kwargs["cwd"] == resolved
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        try:
            proof = verifier.verify_training_capacity(
                capacity_root=Path(request["capacity_root"]),
                capacity_source=Path(request["capacity_source"]),
                capacity_source_manifest=Path(request["capacity_source_manifest"]))
        except ValueError as error:
            return subprocess.CompletedProcess(command, 1, "", str(error))
        envelope = {"schema": "scale72-capacity-replay-subprocess/v1",
            **{key: request[key] for key in ("resolved_manifest_sha256", "verifier_sha256", "capacity_done_sha256")},
            "cuda_initialized": False, "proof": proof}
        return subprocess.CompletedProcess(command, 0, json.dumps(envelope), "")
    monkeypatch.setattr(admission.subprocess, "run", synthetic_child)
    capacity = admission.replay_capacity(config, resolved_manifest)
    _, preparation_bindings = _prepared_fixture(tmp_path)
    campaign = Path(config["training_output"])
    for index, (mode, budget) in enumerate((m, b) for m in ("smoke", "train") for b in admission.BUDGETS):
        _make_arm(campaign, budget, parent_info, provenance, capacity_done, mode=mode,
                  started=100. + index * 10, public_capacity=capacity,
                  preparation_bindings=preparation_bindings)
    controller = tmp_path / "pending-training-controller-v4"
    controller_source = tmp_path / "pending-training-controller-src-v4/pending_training_controller_v4.py"
    controller_source.parent.mkdir()
    controller_source.write_bytes((HERE / controller_source.name).read_bytes())
    _failed_predecessor_fixture(tmp_path, controller_source, controller, monkeypatch)
    qualification = Path(config["qualification_done"])
    qualification.parent.mkdir()
    qualification.write_bytes((HERE / "remote-evidence-v1/canonical-qualification-v3/DONE.json").read_bytes())
    cap_supervisor = Path(config["capacity_supervisor"])
    for name, value in {
        "RESERVED.json": {"pid": config["capacity_supervisor_pid"]}, "ADMITTED.json": {"time": 2.},
        "public-capacity-started.json": {"pid": config["capacity_worker_pid"]},
        "public-capacity-exit.json": {"exit_code": 0, "ended": 4.},
        "DONE.json": {"completed": 5., "phases": 1},
    }.items():
        _write_json(cap_supervisor / name, value)
    _write_json(Path(config["capacity_launch_receipt"]), {"pid": config["capacity_supervisor_pid"]})
    _write_json(Path(config["capacity_phase_manifest"]), {"fixture": "public capacity"})
    config["capacity_launch_receipt_sha256"] = admission.sha256_file(Path(config["capacity_launch_receipt"]))
    config["capacity_phase_manifest_sha256"] = admission.sha256_file(Path(config["capacity_phase_manifest"]))
    cap_links = {
        "capacity_launch_receipt_sha256": Path(config["capacity_launch_receipt"]),
        "capacity_phase_manifest_sha256": Path(config["capacity_phase_manifest"]),
        "capacity_supervisor_reservation_sha256": cap_supervisor / "RESERVED.json",
        "capacity_supervisor_admitted_sha256": cap_supervisor / "ADMITTED.json",
        "capacity_worker_started_sha256": cap_supervisor / "public-capacity-started.json",
        "capacity_worker_exit_sha256": cap_supervisor / "public-capacity-exit.json",
        "capacity_supervisor_done_sha256": cap_supervisor / "DONE.json",
        "capacity_done_sha256": capacity_root / "DONE.json",
    }
    _write_json(controller / "CAPACITY-TERMINAL.json", {
        "schema": admission.CONTROLLER_SCHEMA, "capacity_processes_exited": True,
        "capacity_supervisor_pid": config["capacity_supervisor_pid"],
        "capacity_worker_pid": config["capacity_worker_pid"],
        "completed_budgets": cap_done["completed_budgets"],
        **{key: admission.sha256_file(path) for key, path in cap_links.items()},
    })
    source_resolved = {"resolved_manifest_sha256": resolved_sha, "capacity_done_sha256": capacity_done}
    _write_json(controller / "SOURCE-RESOLVED.json", source_resolved)
    config_path = tmp_path / "pending-training-deployment-config-v4.json"
    _write_json(config_path, config)
    config_sha = admission.sha256_file(config_path)
    monkeypatch.setattr(admission, "DEPLOYMENT_CONFIG_SHA256", config_sha)
    _write_json(controller / "RESERVED.json", {
        "schema": admission.CONTROLLER_SCHEMA, "deployment_config_sha256": config_sha,
        "template_manifest_sha256": admission.TEMPLATE_MANIFEST_SHA256,
        "capacity_launch_receipt_sha256": config["capacity_launch_receipt_sha256"], "gpu_work_launched": False})
    parent_transfer = {"parent_sha256": parent_info[1], "choice": "selected_mapper_continuations"}
    proof = {"qualification_configurations": 12, "cuda_initialized": False,
        "execution_policy": admission.EXECUTION_POLICY, "resolved_manifest_sha256": resolved_sha,
        "runtime_source_provenance": provenance, "capacity_done_sha256": capacity_done,
        "vjp_qualification": capacity["capacity_vjp_qualification"],
        "parent_transfer": parent_transfer,
        **{key: preparation_bindings[key] for key in ("preparation_done_sha256", "freshness_done_sha256")}}
    proof["capacity_source_sha256"] = {
        name: {"path": str(resolved / Path(record["path"]).relative_to(cap_source)),
               "sha256": record["sha256"]}
        for name, record in capacity["capacity_result_source_inventory"].items()}
    diagnostic = {"exit_code": 0, "deployment_config_sha256": config_sha,
        "resolved_manifest_sha256": resolved_sha, "command": ["fixture CPU only"],
        "stdout": json.dumps(proof) + "\n", "stderr": ""}
    import hashlib
    for field in ("stdout", "stderr"):
        diagnostic[field + "_sha256"] = hashlib.sha256(diagnostic[field].encode()).hexdigest()
    _write_json(controller / "CPU-ADMISSION-SUBPROCESS.json", diagnostic)
    _write_json(controller / "CPU-ADMISSION.json", {
        "schema": admission.CONTROLLER_SCHEMA, "proof": proof, "command": diagnostic["command"],
        "stdout_sha256": diagnostic["stdout_sha256"], "stderr_sha256": diagnostic["stderr_sha256"],
        "subprocess_diagnostic_sha256": admission.sha256_file(controller / "CPU-ADMISSION-SUBPROCESS.json")})
    supervisor = Path(config["training_supervisor"])
    phases = config["phases"]
    phase_path = Path(config["training_phase_manifest"])
    launch_path = Path(config["training_launch_receipt"])
    _write_json(phase_path, {"source": str(resolved), "source_manifest_sha256": resolved_sha, "phases": phases})
    phase_sha = admission.sha256_file(phase_path)
    _write_json(launch_path, {"schema": admission.CONTROLLER_SCHEMA, "pid": 1234, "started": 10.,
        "phases": 10, "one_attempt_only": True, "phase_manifest_sha256": phase_sha,
        "source_manifest_sha256": resolved_sha, "capacity_done_sha256": capacity_done})
    _write_json(supervisor / "RESERVED.json", {"pid": 1234, "started": 11.,
        "phase_manifest_sha256": phase_sha, "source_manifest_sha256": resolved_sha})
    _write_json(supervisor / "ADMITTED.json", {"time": 12., "processes": "",
        "gpus": "\n".join(f"{i}, {uuid}, NVIDIA A100-SXM4-40GB, 0, 40300" for i, uuid in enumerate(GPU_UUIDS)),
        "lock_inodes": {**{str(tmp_path / "campaign.lock"): 100}, **{f"/tmp/onetriangle-gpu-{i}.lock": i + 1 for i in range(8)}}})
    for i, phase in enumerate(phases):
        _write_json(supervisor / f"{phase['name']}-started.json", {
            "command": phase["command"], "pid": 2000 + i, "started": 99. + i * 10})
        _write_json(supervisor / f"{phase['name']}-exit.json", {"exit_code": 0, "ended": 102. + i * 10})
    _write_json(supervisor / "DONE.json", {"completed": 200., "phases": 10})
    _write_json(controller / "DONE.json", {"schema": admission.CONTROLLER_SCHEMA,
        "status": "training_supervisor_admitted", "completed": 15., "training_supervisor_pid": 1234,
        "capacity_terminal_sha256": admission.sha256_file(controller / "CAPACITY-TERMINAL.json"),
        "source_resolved_sha256": admission.sha256_file(controller / "SOURCE-RESOLVED.json"),
        "cpu_admission_sha256": admission.sha256_file(controller / "CPU-ADMISSION.json"),
        "failed_predecessor_sha256": admission.sha256_file(controller / "FAILED-PREDECESSOR.json"),
        "training_phase_manifest_sha256": phase_sha,
        "training_launch_receipt_sha256": admission.sha256_file(launch_path),
        "training_supervisor_reservation_sha256": admission.sha256_file(supervisor / "RESERVED.json"),
        "training_supervisor_admitted_sha256": admission.sha256_file(supervisor / "ADMITTED.json")})
    return campaign, dict(parent_path=parent_info[0], controller_done=controller / "DONE.json",
        supervisor_done=supervisor / "DONE.json", deployment_config=config_path,
        expected_terminal_sha256={"controller_done": admission.sha256_file(controller / "DONE.json"),
            "supervisor_done": admission.sha256_file(supervisor / "DONE.json"),
            "training_launch_receipt": admission.sha256_file(launch_path)})


def test_complete_runtime_chain_admits_all_five_arms(tmp_path, monkeypatch):
    campaign, kwargs = _complete_campaign(tmp_path, monkeypatch)
    result = admission.admit_complete_campaign(campaign, **kwargs)
    assert set(result.arms) == set(admission.BUDGETS)
    assert result.public_proof()["recipe"] == admission.RECIPE
    assert result.public_proof()["training_launch_receipt_sha256"] == kwargs["expected_terminal_sha256"]["training_launch_receipt"]
    assert not __import__("torch").cuda.is_initialized()


def _subprocess_fixture(tmp_path, monkeypatch, *, sibling_failure=False):
    source = tmp_path / "training-src-v8"
    source.mkdir()
    sibling = source / "verify_vjp_qualification_v2.py"
    sibling.write_text("from pathlib import Path\n"
        "def verify():\n"
        "    assert Path(__file__).resolve().parent == Path.cwd()\n"
        + ("    raise ValueError('fixture failure')\n" if sibling_failure else
           "    return str(Path(__file__).resolve())\n"))
    verifier = source / "verify_training_capacity_v4.py"
    verifier.write_text("import importlib\nfrom pathlib import Path\n"
        f"CAPACITY_DONE_SHA256 = {'a' * 64!r}\n"
        f"CAPACITY_RUNNER_SHA256 = {admission.CAPACITY_RUNNER_SHA256!r}\n"
        f"CAPACITY_SOURCE_MANIFEST_SHA256 = {admission.CAPACITY_SOURCE_MANIFEST_SHA256!r}\n"
        "def verify_training_capacity(**kwargs):\n"
        "    sibling = importlib.import_module('verify_vjp_qualification_v2')\n"
        "    assert Path(sibling.__file__).resolve() == Path.cwd() / 'verify_vjp_qualification_v2.py'\n"
        "    origin = sibling.verify()\n"
        "    return {'capacity_done_sha256': CAPACITY_DONE_SHA256, 'capacity_only': True,\n"
        "        'capacity_result_source_inventory': {'sibling': {'path': origin}},\n"
        f"        'capacity_budget_receipts': {{budget: {{'done_sha256': {'b' * 64!r}, 'result_sha256': {'c' * 64!r}}} for budget in {admission.BUDGETS!r}}}}}\n")
    manifest = {"capacity_done_sha256": "a" * 64, "files": {verifier.name: admission.sha256_file(verifier)}}
    _write_json(source / "source-manifest.json", manifest)
    manifest_sha = admission.sha256_file(source / "source-manifest.json")
    def verify_source(**kwargs):
        if admission.sha256_file(source / "source-manifest.json") != manifest_sha:
            raise ValueError("source changed")
        assert kwargs["source_resolved"]["resolved_manifest_sha256"] == manifest_sha
        return manifest, {}
    monkeypatch.setattr(admission, "verify_resolved_source_bundle", verify_source)
    config = {"resolved_source": str(source), "capacity_root": str(tmp_path / "capacity"),
        "capacity_source": str(tmp_path / "capacity-source.py"),
        "capacity_source_manifest": str(tmp_path / "capacity-source-manifest.json")}
    return config, manifest


def test_capacity_replay_uses_fresh_resolved_namespace_not_parent_modules(tmp_path, monkeypatch):
    config, manifest = _subprocess_fixture(tmp_path, monkeypatch)
    poison = tmp_path / "evaluation-src"
    poison.mkdir()
    for name in ("verify_training_capacity_v4", "verify_vjp_qualification_v2"):
        (poison / f"{name}.py").write_text("raise RuntimeError('poisoned parent source')\n")
        module = ModuleType(name)
        module.__file__ = str(poison / f"{name}.py")
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.syspath_prepend(str(poison))
    monkeypatch.setenv("PYTHONPATH", str(poison))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    proof = admission.replay_capacity(config, manifest)
    assert proof["capacity_result_source_inventory"]["sibling"]["path"] == str(
        Path(config["resolved_source"]) / "verify_vjp_qualification_v2.py")
    assert set(proof["capacity_budget_receipts"]) == set(admission.BUDGETS)
    assert sys.modules["verify_vjp_qualification_v2"].__file__ == str(poison / "verify_vjp_qualification_v2.py")
    assert not torch.cuda.is_initialized()


def test_capacity_replay_preserves_subprocess_failure_without_private_stderr(tmp_path, monkeypatch):
    config, manifest = _subprocess_fixture(tmp_path, monkeypatch, sibling_failure=True)
    with pytest.raises(ValueError, match="isolated capacity replay failed.*stderr_sha256=") as error:
        admission.replay_capacity(config, manifest)
    assert "fixture failure" not in str(error.value)


@pytest.mark.parametrize("output", ["not json", "[]", '{"a":1,"a":2}', '{"proof":NaN}',
    '{"cuda_initialized":false,"proof":{}}'])
def test_capacity_subprocess_result_requires_strict_bound_json(tmp_path, monkeypatch, output):
    config, manifest = _subprocess_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(admission.subprocess, "run", lambda command, **_:
        subprocess.CompletedProcess(command, 0, output, ""))
    with pytest.raises(ValueError, match="isolated capacity replay"):
        admission.replay_capacity(config, manifest)


def _rewrite_update(fixture, mutate):
    arm = fixture[0]
    path = arm / "updates/update-00017.json"
    row = json.loads(path.read_text())
    mutate(row)
    _write_json(path, row)
    done_path = arm / "DONE.json"
    done = json.loads(done_path.read_text())
    done["detached_cache_vjp_updates_sha256"] = admission.hash_json([
        json.loads(item.read_text())["detached_cache_vjp_counters"]
        for item in sorted((arm / "updates").glob("*.json"))])
    _write_json(done_path, done)


@pytest.mark.parametrize("mutation", ["reviewer_repro", "bounded_prefix", "source", "order", "base", "duplicate"])
def test_update_metadata_must_match_independently_prepared_inputs(tmp_path, mutation):
    fixture = _make_arm(tmp_path)
    def mutate(row):
        if mutation == "reviewer_repro":
            row.update(target_prefix_tokens=[8193] * 4, source_tokens=[-100] * 4,
                context_names=["original"] * 4, base_id_sha256="not-an-identity")
        elif mutation == "bounded_prefix":
            row["target_prefix_tokens"] = [1025] * 4
        elif mutation == "source":
            row["source_tokens"] = [9] * 4
        elif mutation == "order":
            row["context_names"] = list(reversed(admission.CONTEXT_ORDER))
        else:
            row["base_id_sha256"] = "a" * 64 if mutation == "base" else _expected_inputs("train")[0]["base_id_sha256"]
        row["detached_cache_vjp_counters"] = admission.expected_vjp_counters(row["target_prefix_tokens"])
    _rewrite_update(fixture, mutate)
    with pytest.raises(ValueError, match="input.*differs|prepared input"):
        _verify(fixture)


@pytest.mark.parametrize("field,value", [("max_live_mapper_chunks", True), ("receiver_backward_calls", 32.0)])
def test_vjp_counter_types_cannot_be_coherently_rebound(tmp_path, field, value):
    fixture = _make_arm(tmp_path)
    _rewrite_update(fixture, lambda row: row["detached_cache_vjp_counters"].__setitem__(field, value))
    with pytest.raises(ValueError, match="VJP update receipt"):
        _verify(fixture)


def test_vjp_policy_false_is_not_integer_zero(tmp_path):
    fixture = _make_arm(tmp_path)
    _rewrite_update(fixture, lambda row: row["detached_cache_vjp_policy"].__setitem__("source_offload", 0))
    with pytest.raises(ValueError, match="VJP update receipt"):
        _verify(fixture)


def test_prepared_geometry_uses_named_train_smoke_only_and_reserves_all_questions(tmp_path, monkeypatch):
    config, proof = _prepared_fixture(tmp_path)
    original = Path.open
    def guarded_open(path, *args, **kwargs):
        if path.name in {"development-cases.jsonl", "final-cases.jsonl"}:
            pytest.fail("held-out private path accessed")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded_open)
    expected, bindings, snapshots = admission.load_prepared_update_geometry(config, proof)
    assert bindings == proof
    for budget in admission.BUDGETS:
        assert expected[("train", budget)] == _expected_inputs("train")
        assert expected[("smoke", budget)] == _expected_inputs("smoke")
    assert {path.name for path in snapshots if path.parent.name == "private"} == {"train-cases.jsonl", "smoke-cases.jsonl"}


def _rebind_prepared_fixture(config, proof, mutate):
    preparation = Path(config["preparation_arguments"]["preparation"])
    path = preparation / "private/train-cases.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mutate(rows)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    projection_path = preparation / "projection.json"
    projection = json.loads(projection_path.read_text())
    projection["private_artifacts_sha256"]["private/train-cases.jsonl"] = admission.sha256_file(path)
    _write_json(projection_path, projection)
    done_path = preparation / "DONE.json"
    done = json.loads(done_path.read_text())
    done.update(private_artifacts_sha256=projection["private_artifacts_sha256"], projection_sha256=admission.sha256_file(projection_path))
    _write_json(done_path, done)
    proof.update(preparation_done_sha256=admission.sha256_file(done_path), projection_sha256=admission.sha256_file(projection_path))


@pytest.mark.parametrize("field,value", [("total_token_budget", True), ("bucket", 16384),
    ("bucket", 8192.0), ("source_tokens", 131073),
    ("source_tokens", -100), ("target_prefix_tokens", 8193), ("target_prefix_tokens", True),
    ("max_question_suffix_tokens", 8177), ("max_question_suffix_tokens", False),
    ("max_new_tokens", 7), ("max_new_tokens", 8.0), ("unused_budget_tokens", -1),
    ("unused_budget_tokens", True), ("unused_budget_tokens", 8171),
    ("context_name", "permuted"), ("base_id", "not-the-prepared-identity")])
def test_prepared_geometry_refuses_invalid_bound_metadata(tmp_path, field, value):
    config, proof = _prepared_fixture(tmp_path)
    _rebind_prepared_fixture(config, proof, lambda rows: rows[0].__setitem__(field, value))
    with pytest.raises(ValueError, match="prepared training|training update input"):
        admission.load_prepared_update_geometry(config, proof)


def test_prepared_arrays_must_match_actual_cpu_admitted_terminal(tmp_path):
    config, proof = _prepared_fixture(tmp_path)
    original_proof = dict(proof)
    _rebind_prepared_fixture(config, proof, lambda rows: rows.reverse())
    with pytest.raises(ValueError, match="externally verified"):
        admission.load_prepared_update_geometry(config, original_proof)
    with pytest.raises(ValueError, match="order/coverage"):
        admission.load_prepared_update_geometry(config, proof)


@pytest.mark.parametrize("mutation", ["missing", "changed", "unexpected"])
def test_actual_template_inventory_rejects_resolved_source_drift(
    tmp_path: Path, mutation: str
) -> None:
    template, resolved, resolved_sha, _ = _materialize_actual_source_inventory(
        tmp_path, capacity_done_sha256=admission.COMPLETED_CAPACITY_DONE_SHA256
    )
    config = {"template": str(template), "resolved_source": str(resolved)}
    proof = {"resolved_manifest_sha256": resolved_sha, "capacity_done_sha256": admission.COMPLETED_CAPACITY_DONE_SHA256}
    manifest, provenance = admission.verify_resolved_source_bundle(
        config=config, source_resolved=proof
    )
    assert manifest["version"] == "training-src-v8-resolved"
    assert provenance["cross_family_alignment_fast.py"] == manifest["files"][
        "research/router/research/real_kv_transfer/cross_family_alignment_fast.py"
    ]

    if mutation == "missing":
        (resolved / "canonical_mapper.py").unlink()
    elif mutation == "changed":
        (resolved / "research/router/research/real_kv_transfer/cross_family_multigpu.py").write_text("changed")
    else:
        (resolved / "unexpected.py").write_text("pass\n")
    with pytest.raises(ValueError, match="source"):
        admission.verify_resolved_source_bundle(config=config, source_resolved=proof)


def test_selected_parent_transfer_chain_is_checked_before_parent_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_info = _parent(tmp_path / "selected-parent-v1")
    _authorize_tiny_parent(parent_info, monkeypatch)
    parent_path = parent_info[0]
    proof = admission.verify_selected_parent_transfer(parent_path)
    assert proof["parent_sha256"] == parent_info[1]
    receipt_path = parent_path.parent / "TRANSFER-VERIFIED.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["source_preserved"] = False
    receipt_path.chmod(0o600)
    _write_json(receipt_path, receipt)
    with pytest.raises(ValueError, match="authorization/transfer"):
        admission.verify_selected_parent_transfer(parent_path)


def test_capacity_done_must_match_actual_inventory_controller_launch_and_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    capacity_root = tmp_path / "public-capacity-v9"
    _write_json(capacity_root / "DONE.json", {"status": "complete"})
    actual = admission.sha256_file(capacity_root / "DONE.json")
    monkeypatch.setattr(admission, "COMPLETED_CAPACITY_DONE_SHA256", actual)
    template, resolved, resolved_sha, _ = _materialize_actual_source_inventory(
        tmp_path / "matching", capacity_done_sha256=actual
    )
    source_proof = {
        "resolved_manifest_sha256": resolved_sha,
        "capacity_done_sha256": actual,
    }
    manifest, _ = admission.verify_resolved_source_bundle(
        config={"template": str(template), "resolved_source": str(resolved)},
        source_resolved=source_proof,
    )
    assert admission.verify_capacity_done_chain(
        resolved_manifest=manifest,
        source_resolved=source_proof,
        cpu_proof={"capacity_done_sha256": actual},
        launch_receipt={"capacity_done_sha256": actual},
        arm_capacity_policy={"capacity_done_sha256": actual},
        capacity_done_path=capacity_root / "DONE.json",
    ) == actual

    template, resolved, resolved_sha, _ = _materialize_actual_source_inventory(
        tmp_path / "mismatch", capacity_done_sha256="b" * 64
    )
    source_proof = {
        "resolved_manifest_sha256": resolved_sha,
        "capacity_done_sha256": "b" * 64,
    }
    with pytest.raises(ValueError, match="template/resolved source manifest contract"):
        admission.verify_resolved_source_bundle(
            config={"template": str(template), "resolved_source": str(resolved)},
            source_resolved=source_proof,
        )


@pytest.mark.parametrize("pins", [{}, {"controller_done": None},
    {key: "invalid" for key in admission.TERMINAL_KEYS}])
def test_terminal_pins_cannot_be_inferred_from_local_files(tmp_path, monkeypatch, pins):
    monkeypatch.setattr(admission, "_read_json", lambda *_: pytest.fail("read before terminal pin admission"))
    with pytest.raises(ValueError, match="externally verified"):
        admission.admit_complete_campaign(tmp_path, parent_path=tmp_path / "parent.pt",
            controller_done=tmp_path / "controller.json", supervisor_done=tmp_path / "supervisor.json",
            deployment_config=tmp_path / "config.json", expected_terminal_sha256=pins)


@pytest.mark.parametrize("field", ["controller_done", "supervisor_done", "training_launch_receipt"])
def test_changed_externally_pinned_terminal_refuses_before_tensor_load(tmp_path, monkeypatch, field):
    campaign, kwargs = _complete_campaign(tmp_path, monkeypatch)
    kwargs["expected_terminal_sha256"][field] = "0" * 64
    monkeypatch.setattr(torch, "load", lambda *_a, **_k: pytest.fail("tensor load before terminal proof"))
    with pytest.raises(ValueError, match="externally verified"):
        admission.admit_complete_campaign(campaign, **kwargs)


@pytest.mark.parametrize("mutation,match", [
    ("capacity_failure", "isolated capacity replay failed"),
    ("controller_source", "externally verified"),
    ("false_exit", "supervisor phase differs"),
    ("overlapping_phases", "supervisor phase differs"),
])
def test_upstream_failures_refuse_before_any_checkpoint_payload(tmp_path, monkeypatch, mutation, match):
    campaign, kwargs = _complete_campaign(tmp_path, monkeypatch)
    if mutation == "capacity_failure":
        _write_json(tmp_path / "public-capacity-v9/budget-65536/update-02/FAILED.json", {"failed": True})
    elif mutation == "controller_source":
        (tmp_path / "pending-training-controller-src-v4/pending_training_controller_v4.py").write_text("raise RuntimeError('changed')")
    elif mutation == "false_exit":
        path = tmp_path / "mapper-training-supervisor-v4/train-65536-exit.json"
        value = json.loads(path.read_text())
        value["exit_code"] = False
        _write_json(path, value)
    else:
        path = tmp_path / "mapper-training-supervisor-v4/train-65536-started.json"
        value = json.loads(path.read_text())
        value["started"] = 1.
        _write_json(path, value)
    monkeypatch.setattr(torch, "load", lambda *_a, **_k: pytest.fail("checkpoint read before upstream admission"))
    with pytest.raises(ValueError, match=match):
        admission.admit_complete_campaign(campaign, **kwargs)


@pytest.mark.parametrize("mutation,match", [
    ("missing_update", "inventory differs"),
    ("smoke_failure", "failure/partial"),
    ("native_mlp", "runtime binding differs"),
    ("placement", "runtime binding differs"),
])
def test_all_phases_and_native_placement_are_required(tmp_path, monkeypatch, mutation, match):
    campaign, kwargs = _complete_campaign(tmp_path, monkeypatch)
    if mutation == "missing_update":
        (campaign / "train-65536/checkpoints/update-00017.pt").unlink()
    elif mutation == "smoke_failure":
        _write_json(campaign / "smoke-49152/FAILED.json", {"status": "failed"})
    else:
        phase = campaign / "train-65536"
        path = phase / "MODELS.json"
        value = json.loads(path.read_text())
        if mutation == "native_mlp":
            value["runtime_binding"]["qwen_mlp"]["chunk_wrapper_installed"] = True
        else:
            value["runtime_binding"]["actual_target_device_map"]["model.layers.0"] = 2
        _write_json(path, value)
        done = json.loads((phase / "DONE.json").read_text())
        done["models_sha256"] = admission.sha256_file(path)
        _write_json(phase / "DONE.json", done)
    with pytest.raises(ValueError, match=match):
        admission.admit_complete_campaign(campaign, **kwargs)


@pytest.mark.parametrize("kind", ["shape", "dtype", "nonfinite"])
def test_residual_shape_dtype_and_finiteness_are_not_replaced_by_byte_hashes(tmp_path, kind):
    fixture = _make_arm(tmp_path)

    def mutate(payload):
        tensor = payload["state_dict"]["down"]
        if kind == "shape":
            payload["state_dict"]["down"] = tensor.reshape(-1)
        elif kind == "dtype":
            payload["state_dict"]["down"] = tensor.half()
        else:
            tensor[0, 0] = float("nan")

    _rewrite_final_checkpoint(fixture, mutate)
    with pytest.raises(ValueError, match="checkpoint tensor differs"):
        _verify(fixture)


def test_frozen_source_pins_and_parent_authorization_are_distinct():
    assert admission.sha256_file(HERE / "run_training_v8.py") == admission.TRAINING_RUNNER_SHA256
    assert admission.sha256_file(HERE / "pending_training_controller_v4.py") == admission.CONTROLLER_SHA256
    assert admission.sha256_file(HERE / "pending-training-deployment-config-v4.json") == admission.DEPLOYMENT_CONFIG_SHA256
    assert admission.PARENT_AUTHORIZED_SOURCE_MANIFEST_SHA256 == "046693ee164ff2e629dfaa69e2ad0253e90bdb75ac2d7ad83d396e610d6cfb27"
    assert admission.PARENT_AUTHORIZED_SOURCE_MANIFEST_SHA256 != admission.CAPACITY_SOURCE_MANIFEST_SHA256
    assert {"long_context_runtime_v6.py", "long_context_runtime_v7.py"} <= admission.RUNTIME_SOURCE_FILES
    assert len(admission.RUNTIME_SOURCE_FILES) == 10
    assert "long_context_runtime_v3.py" not in admission.RUNTIME_SOURCE_FILES
