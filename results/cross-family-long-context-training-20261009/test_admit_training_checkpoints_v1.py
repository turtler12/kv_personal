from __future__ import annotations

import copy
import json
from pathlib import Path
import stat

import pytest
import torch

import admit_training_checkpoints_v1 as admission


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


def _make_arm(
    tmp_path: Path,
    budget: int = 8192,
    parent_info: tuple[Path, str, dict[str, torch.Tensor]] | None = None,
    source_provenance: dict[str, str] | None = None,
    capacity_done_sha256: str = "a" * 64,
) -> tuple[Path, Path, str, dict[str, torch.Tensor], dict[str, str]]:
    parent_path, parent_sha, parent_state = parent_info or _parent(tmp_path)
    arm = tmp_path / f"train-{budget:05d}"
    provenance = source_provenance or {
        name: (str(index) * 64)[:64]
        for index, name in enumerate(sorted(admission.RUNTIME_SOURCE_FILES), 1)
    }
    if source_provenance is None:
        provenance["run_training_v5.py"] = admission.TRAINING_RUNNER_SHA256
    attention_policy = {
        "schema": "scale72-attention-recompute-policy/v1",
        "alias": "sdpa_recompute_kv",
        "transformers_version": "4.57.3",
        "checkpoint_use_reentrant": False,
        "checkpoint_boundary": "attention-interface-after-cache-update",
        "scope": "qwen-target-only",
    }
    capacity_done = capacity_done_sha256
    frozen = {
        name: admission.tensor_sha256(tensor)
        for name, tensor in parent_state.items()
        if name not in admission.TRAINABLE_FIELDS
    }
    reservation = {
        "schema_version": admission.TRAINING_SCHEMA,
        "mode": "train",
        "budget": budget,
        "token_chunk_size": 1024,
        "started_at": 100.0,
        "parent_sha256": parent_sha,
        "parent_transfer": {
            "parent_sha256": parent_sha,
            "choice": "selected_mapper_continuations",
        },
        "runtime_source_provenance": provenance,
        "numerical_policy": admission.NUMERICAL_POLICY,
        "capacity_admission_policy": {
            "capacity_runner_sha256": admission.CAPACITY_RUNNER_SHA256,
            "capacity_source_manifest_sha256": admission.CAPACITY_SOURCE_MANIFEST_SHA256,
            "canonical_qualification_done_sha256": admission.CANONICAL_QUALIFICATION_DONE_SHA256,
            "capacity_done_sha256": capacity_done,
        },
        "public_capacity": {"capacity_done_sha256": capacity_done},
        **{field: "b" * 64 for field in admission.PREPARATION_RECEIPT_FIELDS},
    }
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
    }
    _write_json(arm / "MODELS.json", models)
    rows = []
    final_state = None
    for update in range(1, 65):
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
            "context_names": ["a", "b", "c", "d"],
            "source_tokens": [8, 8, 8, 8],
            "target_prefix_tokens": [8, 8, 8, 8],
            "objective": {"contexts": 4, "questions": 32},
            "attention_recompute_counters": admission.ATTENTION_COUNTERS,
            "attention_recompute_policy": attention_policy,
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
        "mode": "train",
        "budget": budget,
        "updates": 64,
        "reservation_sha256": admission.sha256_file(arm / "RESERVED.json"),
        "models_sha256": admission.sha256_file(arm / "MODELS.json"),
        "final_checkpoint_sha256": rows[-1]["checkpoint_sha256"],
        "runtime_source_provenance": provenance,
        "attention_recompute_updates_sha256": admission.hash_json(
            [row["attention_recompute_counters"] for row in rows]
        ),
        "attention_recompute_policy": attention_policy,
        "residual_state_changed": {"down": True, "up": True},
        "numerical_policy": reservation["numerical_policy"],
        "state_after": _state_report({**parent_state, **final_state}, frozen),
        "finished_at": 200.0,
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
    deployment = json.loads((HERE / "training-template-v5-deployment.json").read_text())
    template = tmp_path / "training-template-v5"
    for relative, contents in deployment["files"].items():
        path = template / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    assert admission.sha256_file(template / "source-manifest.json") == deployment["source_manifest_sha256"]
    template_manifest = json.loads((template / "source-manifest.json").read_text())

    resolved = tmp_path / "training-src-v5"
    resolved_files: dict[str, str] = {}
    sentinel = "CAPACITY_DONE_SHA256: str | None = None"
    replacement = f'CAPACITY_DONE_SHA256: str | None = "{capacity_done_sha256}"'
    for relative in template_manifest["files"]:
        source = template / relative
        body = source.read_bytes()
        if relative == "verify_training_capacity_v2.py":
            text = body.decode()
            assert text.count(sentinel) == 1
            body = text.replace(sentinel, replacement).encode()
        destination = resolved / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(body)
        resolved_files[relative] = admission.sha256_file(destination)
    resolved_manifest = {
        "version": "training-src-v5-resolved",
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
        "authorized_source_manifest_sha256": admission.CAPACITY_SOURCE_MANIFEST_SHA256,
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
        tmp_path / "mapper-training-v1",
        controller_done=tmp_path / "controller/DONE.json",
        supervisor_done=tmp_path / "supervisor/DONE.json",
        deployment_config=tmp_path / "deployment.json",
    )
    assert len(missing) == 8
    with pytest.raises(RuntimeError, match="admission remains closed"):
        admission.admit_complete_campaign(
            tmp_path / "mapper-training-v1",
            parent_path=parent_path,
            controller_done=tmp_path / "controller/DONE.json",
            supervisor_done=tmp_path / "supervisor/DONE.json",
            deployment_config=tmp_path / "deployment.json",
        )


def test_complete_runtime_chain_admits_all_five_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent_info = _parent(tmp_path / "selected-parent-v1")
    parent_path, parent_sha, _, = parent_info
    _authorize_tiny_parent(parent_info, monkeypatch)
    capacity_root = tmp_path / "public-capacity-v3"
    _write_json(capacity_root / "DONE.json", {"status": "complete"})
    capacity_done = admission.sha256_file(capacity_root / "DONE.json")
    template, resolved, resolved_manifest_sha, provenance = _materialize_actual_source_inventory(
        tmp_path, capacity_done_sha256=capacity_done
    )
    campaign = tmp_path / "mapper-training-v1"
    for budget in admission.BUDGETS:
        _make_arm(campaign, budget, parent_info, provenance, capacity_done)

    supervisor = tmp_path / "mapper-training-supervisor-v1"
    phase_manifest_path = tmp_path / "mapper-training-phases-v1.json"
    launch_receipt_path = tmp_path / "mapper-training-launch-v1.json"
    phases = [
        {"name": f"smoke-{budget:05d}", "command": ["python", "runner", str(budget)]}
        for budget in admission.BUDGETS
    ] + [
        {"name": f"train-{budget:05d}", "command": ["python", "runner", str(budget)]}
        for budget in admission.BUDGETS
    ]
    _write_json(
        phase_manifest_path,
        {"source": str(resolved), "source_manifest_sha256": resolved_manifest_sha, "phases": phases},
    )
    phase_sha = admission.sha256_file(phase_manifest_path)
    _write_json(
        launch_receipt_path,
        {
            "phase_manifest_sha256": phase_sha,
            "source_manifest_sha256": resolved_manifest_sha,
            "capacity_done_sha256": capacity_done,
        },
    )
    _write_json(supervisor / "RESERVED.json", {"phase_manifest_sha256": phase_sha})
    _write_json(supervisor / "ADMITTED.json", {"admitted": 1.0})
    for phase in phases:
        _write_json(supervisor / f"{phase['name']}-started.json", {"command": phase["command"]})
        _write_json(supervisor / f"{phase['name']}-exit.json", {"exit_code": 0})
    _write_json(supervisor / "DONE.json", {"completed": 2.0, "phases": 10})

    controller = tmp_path / "pending-training-controller-v1"
    source_resolved = {
        "resolved_manifest_sha256": resolved_manifest_sha,
        "capacity_done_sha256": capacity_done,
    }
    cpu_admission = {
        "proof": {
            "resolved_manifest_sha256": resolved_manifest_sha,
            "runtime_source_provenance": provenance,
            "parent_transfer": {
                "parent_sha256": parent_sha,
                "choice": "selected_mapper_continuations",
            },
            "capacity_done_sha256": capacity_done,
        }
    }
    _write_json(controller / "SOURCE-RESOLVED.json", source_resolved)
    _write_json(controller / "CPU-ADMISSION.json", cpu_admission)
    config = {
        "phases": phases,
        "training_phase_manifest": str(phase_manifest_path),
        "training_launch_receipt": str(launch_receipt_path),
        "training_output": str(campaign),
        "resolved_source": str(resolved),
        "template": str(template),
        "parent_transfer_receipt": str(parent_path.parent / "TRANSFER-VERIFIED.json"),
        "capacity_root": str(capacity_root),
    }
    config_path = tmp_path / "pending-training-deployment-config-v1.json"
    _write_json(config_path, config)
    config_sha = admission.sha256_file(config_path)
    monkeypatch.setattr(admission, "DEPLOYMENT_CONFIG_SHA256", config_sha)
    _write_json(controller / "RESERVED.json", {"deployment_config_sha256": config_sha})
    _write_json(
        controller / "DONE.json",
        {
            "schema": admission.CONTROLLER_SCHEMA,
            "status": "training_supervisor_admitted",
            "source_resolved_sha256": admission.sha256_file(controller / "SOURCE-RESOLVED.json"),
            "cpu_admission_sha256": admission.sha256_file(controller / "CPU-ADMISSION.json"),
            "training_phase_manifest_sha256": phase_sha,
            "training_launch_receipt_sha256": admission.sha256_file(launch_receipt_path),
            "training_supervisor_reservation_sha256": admission.sha256_file(supervisor / "RESERVED.json"),
            "training_supervisor_admitted_sha256": admission.sha256_file(supervisor / "ADMITTED.json"),
        },
    )

    result = admission.admit_complete_campaign(
        campaign,
        parent_path=parent_path,
        controller_done=controller / "DONE.json",
        supervisor_done=supervisor / "DONE.json",
        deployment_config=config_path,
    )
    assert set(result.arms) == set(admission.BUDGETS)
    assert result.public_proof()["recipe"] == admission.RECIPE


@pytest.mark.parametrize("mutation", ["missing", "changed", "unexpected"])
def test_actual_template_inventory_rejects_resolved_source_drift(
    tmp_path: Path, mutation: str
) -> None:
    template, resolved, resolved_sha, _ = _materialize_actual_source_inventory(
        tmp_path, capacity_done_sha256="a" * 64
    )
    config = {"template": str(template), "resolved_source": str(resolved)}
    proof = {"resolved_manifest_sha256": resolved_sha, "capacity_done_sha256": "a" * 64}
    manifest, provenance = admission.verify_resolved_source_bundle(
        config=config, source_resolved=proof
    )
    assert manifest["version"] == "training-src-v5-resolved"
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
    tmp_path: Path,
) -> None:
    capacity_root = tmp_path / "public-capacity-v3"
    _write_json(capacity_root / "DONE.json", {"status": "complete"})
    actual = admission.sha256_file(capacity_root / "DONE.json")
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
    manifest, _ = admission.verify_resolved_source_bundle(
        config={"template": str(template), "resolved_source": str(resolved)},
        source_resolved=source_proof,
    )
    with pytest.raises(ValueError, match="capacity DONE digest"):
        admission.verify_capacity_done_chain(
            resolved_manifest=manifest,
            source_resolved=source_proof,
            cpu_proof={"capacity_done_sha256": actual},
            launch_receipt={"capacity_done_sha256": actual},
            arm_capacity_policy={"capacity_done_sha256": actual},
            capacity_done_path=capacity_root / "DONE.json",
        )
