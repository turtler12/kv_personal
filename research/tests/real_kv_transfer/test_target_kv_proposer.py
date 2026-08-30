from __future__ import annotations

import hashlib
import json

import pytest
import torch

from router.research.real_kv_transfer.target_kv_proposer import (
    GatedTargetKVCrossAttention,
    TargetKVProposerConfig,
    blockwise_teacher_loss,
    cli,
    load_proposer_checkpoint,
    save_proposer_checkpoint,
    validate_proposer_metadata,
)


def small_config() -> TargetKVProposerConfig:
    return TargetKVProposerConfig(
        draft_hidden_size=16,
        target_kv_width=8,
        attention_size=8,
        num_attention_heads=2,
        selected_target_layers=(1, 3),
    )


def inputs():
    torch.manual_seed(7)
    return torch.randn(2, 3, 16), torch.randn(2, 2, 2, 2, 3, 4)


def test_default_adapter_is_near_five_million_parameters() -> None:
    model = GatedTargetKVCrossAttention()
    assert model.trainable_parameter_count == 4_718_596


def test_zero_gate_is_identity_and_branch_gets_gradient_after_gate_step() -> None:
    model = GatedTargetKVCrossAttention(small_config())
    hidden, kv = inputs()
    output = model(hidden, kv)
    assert torch.equal(output, hidden)
    output.sum().backward()
    assert model.gate.grad is not None
    assert model.gate.grad.abs() > 0


def test_tensor_contract_fails_closed() -> None:
    model = GatedTargetKVCrossAttention(small_config())
    hidden, kv = inputs()
    with pytest.raises(ValueError, match="layer"):
        model(hidden, kv[:, :1])
    with pytest.raises(ValueError, match="kv_mask"):
        model(hidden, kv, torch.ones(2, 5))
    with pytest.raises(ValueError, match="position-aligned"):
        model(hidden[:, :2], kv)


def test_aligned_sequence_attention_is_causal() -> None:
    model = GatedTargetKVCrossAttention(small_config())
    model.gate.data.fill_(1.0)
    hidden = torch.randn(1, 3, 16)
    kv = torch.randn(1, 2, 2, 2, 3, 4)
    changed = kv.clone()
    changed[:, :, :, :, 2, :] += 1000
    output = model(hidden, kv)
    changed_output = model(hidden, changed)
    assert torch.allclose(output[:, :2], changed_output[:, :2], atol=1e-5, rtol=1e-5)


def test_aligned_sequence_attention_respects_bounded_window() -> None:
    config = TargetKVProposerConfig(
        draft_hidden_size=16,
        target_kv_width=8,
        attention_size=8,
        num_attention_heads=2,
        selected_target_layers=(1, 3),
        kv_window=1,
    )
    model = GatedTargetKVCrossAttention(config)
    model.gate.data.fill_(1.0)
    hidden = torch.randn(1, 3, 16)
    kv = torch.randn(1, 2, 2, 2, 3, 4)
    changed = kv.clone()
    changed[:, :, :, :, 0, :] += 1000
    output = model(hidden, kv)
    changed_output = model(hidden, changed)
    assert torch.allclose(output[:, 1:], changed_output[:, 1:], atol=1e-5, rtol=1e-5)


def test_config_rejects_nonpositive_window() -> None:
    with pytest.raises(ValueError, match="kv_window"):
        TargetKVProposerConfig(kv_window=0)
    with pytest.raises(ValueError, match="inference_candidate_topk"):
        TargetKVProposerConfig(inference_candidate_topk=0)
    with pytest.raises(ValueError, match="inference_margin_threshold"):
        TargetKVProposerConfig(inference_margin_threshold=-0.1)
    with pytest.raises(ValueError, match="inference_switch_margin"):
        TargetKVProposerConfig(inference_switch_margin=-0.1)


def test_concatenated_target_layers_preserve_contract_and_gradient() -> None:
    config = TargetKVProposerConfig(
        draft_hidden_size=16,
        target_kv_width=8,
        attention_size=8,
        num_attention_heads=2,
        selected_target_layers=(1, 3),
        kv_window=1,
        concatenate_target_layers=True,
    )
    model = GatedTargetKVCrossAttention(config)
    hidden, kv = inputs()
    output = model(hidden, kv)
    assert torch.equal(output, hidden)
    output.sum().backward()
    assert model.gate.grad is not None and model.gate.grad.abs() > 0
    assert model.v_proj.in_features == 32


def test_blockwise_teacher_objective_masks_and_backpropagates() -> None:
    student = torch.randn(2, 3, 11, requires_grad=True)
    teacher = torch.randn_like(student)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    loss, metrics = blockwise_teacher_loss(student, teacher, block_mask=mask, temperature=2.0)
    loss.backward()
    assert loss.isfinite()
    assert set(metrics) == {"loss", "teacher_kl", "top1_ce", "top1_agreement"}
    assert student.grad is not None
    assert torch.count_nonzero(student.grad[:, 2]) == 0


def test_checkpoint_requires_and_round_trips_provenance(tmp_path) -> None:
    model = GatedTargetKVCrossAttention(small_config())
    path = tmp_path / "adapter.pt"
    metadata = {
        "draft_model_id": "draft",
        "draft_revision": "abc",
        "target_model_id": "target",
        "target_revision": "def",
        "capture_manifest_hash": "1" * 64,
        "data_manifest_hash": "2" * 64,
    }
    save_proposer_checkpoint(path, model, metadata=metadata)
    loaded, loaded_metadata = load_proposer_checkpoint(path)
    assert loaded.config == model.config
    assert loaded_metadata == metadata
    capture = tmp_path / "capture.json"
    data = tmp_path / "data.json"
    capture.write_text("capture")
    data.write_text("data")
    checked = {
        **metadata,
        "capture_manifest_hash": hashlib.sha256(capture.read_bytes()).hexdigest(),
        "data_manifest_hash": hashlib.sha256(data.read_bytes()).hexdigest(),
    }
    validate_proposer_metadata(
        checked,
        draft_model_id="draft",
        draft_revision="abc",
        target_model_id="target",
        target_revision="def",
        capture_manifest=capture,
        data_manifest=data,
    )
    with pytest.raises(ValueError, match="draft_revision"):
        validate_proposer_metadata(
            checked,
            draft_model_id="draft",
            draft_revision="wrong",
            target_model_id="target",
            target_revision="def",
            capture_manifest=capture,
            data_manifest=data,
        )
    with pytest.raises(ValueError, match="data_manifest_hash"):
        save_proposer_checkpoint(path, model, metadata={k: v for k, v in metadata.items() if k != "data_manifest_hash"})


def test_offline_cpu_cli_train_and_eval(tmp_path, capsys) -> None:
    # CLI production geometry is retained, but this is a one-row short-sequence smoke.
    torch.manual_seed(9)
    bundle = tmp_path / "bundle.pt"
    torch.save(
        {
            "draft_hidden": torch.randn(1, 2, 1024),
            "target_kv": torch.randn(1, 1, 2, 8, 2, 128),
            "teacher_logits": torch.randn(1, 2, 17),
            "lm_head_weight": torch.randn(17, 1024),
            "block_mask": torch.ones(1, 2, dtype=torch.bool),
        },
        bundle,
    )
    capture = tmp_path / "capture.json"
    data = tmp_path / "data.json"
    capture.write_text(json.dumps({"rope_stripped": True}))
    data.write_text(json.dumps({"selector": "pinned"}))
    checkpoint = tmp_path / "adapter.pt"
    common = ["--bundle", str(bundle), "--checkpoint", str(checkpoint), "--capture-manifest", str(capture), "--data-manifest", str(data), "--device", "cpu", "--selected-layers", "0"]
    assert cli(["train", *common, "--steps", "1", "--kv-window", "1"]) == 0
    assert checkpoint.exists()
    adapter, _ = load_proposer_checkpoint(checkpoint)
    assert adapter.config.kv_window == 1
    assert cli(["eval", *common]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert all("teacher_kl" in json.loads(line) for line in lines)
