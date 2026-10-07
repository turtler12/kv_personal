# pyright: reportMissingImports=false
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


DEMO = Path(__file__).parents[1]
ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(DEMO))
sys.path.insert(0, str(ROOT / "research"))
PATH = DEMO / "domain_ablation_train.py"
SPEC = importlib.util.spec_from_file_location("domain_ablation_train", PATH)
assert SPEC and SPEC.loader
trainer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = trainer
SPEC.loader.exec_module(trainer)


def _row(row_id: str, split: str = "train", group: str | None = None) -> dict[str, object]:
    return {
        "id": row_id,
        "domain": "G",
        "split": split,
        "group_id": group or f"group-{row_id}",
        "prefix_token_ids": [1, 2, 3, 4],
        "continuation_token_ids": list(range(5, 5 + trainer.CONTINUATION_TOKENS)),
        "source_sha256": "a" * 64,
    }


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (path.parent / "metadata.json").write_text(json.dumps({"schema": "test-data-v1"}) + "\n")


def _tiny_model(layers: int, seed: int) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=256,
        eos_token_id=255,
        pad_token_id=255,
    )
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)


def test_jsonl_manifest_contract_and_global_group_split(tmp_path: Path) -> None:
    train_path = tmp_path / "G.train.jsonl"
    dev_path = tmp_path / "G.dev.jsonl"
    _write_manifest(train_path, [_row("train")])
    _write_manifest(dev_path, [_row("dev", "dev")])
    manifest = trainer.load_manifest([train_path, dev_path])
    assert manifest["schema"] == trainer.MANIFEST_SCHEMA
    assert [row["split"] for row in manifest["rows"]] == ["train", "dev"]
    assert len(manifest["semantic_sha256"]) == 64
    assert len(manifest["files"]) == 2

    cross = tmp_path / "cross.dev.jsonl"
    _write_manifest(cross, [_row("cross", "dev", group="group-train")])
    with pytest.raises(ValueError, match="crosses train/dev/test"):
        trainer.load_manifest([train_path, cross])

    malformed = _row("bad")
    malformed["extra"] = True
    bad_path = tmp_path / "bad.jsonl"
    _write_manifest(bad_path, [malformed])
    with pytest.raises(ValueError, match="fields mismatch"):
        trainer.load_manifest(bad_path)


def test_manifest_exact_128_continuation_and_sealed_test_gate(tmp_path: Path) -> None:
    too_short = _row("short")
    too_short["continuation_token_ids"] = [1] * 127
    path = tmp_path / "short.jsonl"
    _write_manifest(path, [too_short])
    with pytest.raises(ValueError, match="exactly 128"):
        trainer.load_manifest(path)

    test_path = tmp_path / "G.test.jsonl"
    _write_manifest(test_path, [_row("sealed", "test")])
    manifest = trainer.load_manifest(test_path)
    with pytest.raises(PermissionError, match="sealed test"):
        trainer.select_rows(manifest, ["test"])
    assert trainer.select_rows(manifest, ["test"], allow_sealed_test=True)[0]["id"] == "sealed"


def test_raw_continuation_shift_and_cache_boundaries_are_exact() -> None:
    row = _row("shift")
    batch = trainer.forced_continuation_batch(row)
    continuation = row["continuation_token_ids"]
    assert batch["input_ids"].shape == (1, 128)
    assert batch["input_ids"][0, 0].item() == row["prefix_token_ids"][-1]
    assert batch["input_ids"][0, 1:].tolist() == continuation[:-1]
    assert batch["labels"][0].tolist() == continuation
    assert batch["labels"].ne(-100).sum().item() == 128
    assert trainer.cache_boundaries(row) == {
        "manifest_prefix_tokens": 4,
        "captured_prefix_tokens": 3,
        "receiver_suffix_tokens": 1,
        "receiver_suffix_token_id": 4,
        "continuation_tokens": 128,
        "supervised_positions": 128,
    }


def test_neutral_rank64_init_is_deterministic_and_seeded() -> None:
    first, first_hash = trainer.neutral_mapper(
        source_layers=2, source_width=16, target_layers=3, target_width=16, seed=20261006
    )
    repeat, repeat_hash = trainer.neutral_mapper(
        source_layers=2, source_width=16, target_layers=3, target_width=16, seed=20261006
    )
    other, other_hash = trainer.neutral_mapper(
        source_layers=2, source_width=16, target_layers=3, target_width=16, seed=20261007
    )
    assert first_hash == repeat_hash
    assert first_hash != other_hash
    assert torch.equal(first.down, repeat.down)
    assert not torch.equal(first.down, other.down)
    for mapper in (first, repeat, other):
        assert mapper.down.shape[-1] == 64
        assert torch.count_nonzero(mapper.weight) == 0
        assert torch.count_nonzero(mapper.bias) == 0
        assert torch.count_nonzero(mapper.up) == 0
        assert torch.all(mapper.x_scale == 1) and torch.all(mapper.y_scale == 1)
    with pytest.raises(ValueError, match="seed must be"):
        trainer.neutral_mapper(
            source_layers=2, source_width=16, target_layers=3, target_width=16, seed=1
        )


def test_capture_budget_is_per_record_and_disk_reserve_is_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = SimpleNamespace(
        num_hidden_layers=2, num_key_value_heads=2, num_attention_heads=4,
        hidden_size=16, head_dim=4,
    )
    target = SimpleNamespace(
        num_hidden_layers=3, num_key_value_heads=2, num_attention_heads=4,
        hidden_size=16, head_dim=4,
    )
    rows = [_row(str(index)) for index in range(100)]
    budget = trainer.enforce_capture_budget(rows, source, target, 64.0)
    assert budget["total_disk_tensor_bytes"] == 100 * budget["max_record_tensor_bytes"]
    assert budget["max_resident_gib"] == 64.0
    monkeypatch.setattr(trainer.shutil, "disk_usage", lambda _path: SimpleNamespace(total=1000, free=900))
    assert trainer.enforce_disk_reserve(tmp_path, 700)["required_free_reserve_bytes"] == 200
    with pytest.raises(OSError, match="20% disk reserve"):
        trainer.enforce_disk_reserve(tmp_path, 701)


def test_fresh_output_and_resume_are_explicit(tmp_path: Path) -> None:
    output = tmp_path / "run"
    assert trainer._prepare_train_output(output, None) == output
    (output / "evidence.json").write_text("{}")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        trainer._prepare_train_output(output, None)
    assert trainer._prepare_train_output(output, str(output / "step.pt")) == output
    with pytest.raises(FileNotFoundError, match="does not exist"):
        trainer._prepare_train_output(tmp_path / "missing", "step.pt")


def _write_capture_store(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    captures = tmp_path / "captures"
    records = captures / "records"
    records.mkdir(parents=True)
    row = _row("capture")
    payload = {
        "schema": trainer.CAPTURE_SCHEMA,
        "row": row,
        "source": torch.zeros(2, 3, 16, dtype=torch.bfloat16),
        "target": torch.zeros(3, 3, 16, dtype=torch.bfloat16),
        "boundaries": trainer.cache_boundaries(row),
    }
    record_path = records / "capture.pt"
    torch.save(payload, record_path)
    entry = {
        "id": row["id"],
        "domain": row["domain"],
        "split": row["split"],
        "group_id": row["group_id"],
        "file": "records/capture.pt",
        "sha256": trainer.sha256_file(record_path),
        "boundaries": payload["boundaries"],
        "source_shape": [2, 3, 16],
        "target_shape": [3, 3, 16],
        "dtype": "torch.bfloat16",
    }
    index = {
        "schema": trainer.CAPTURE_SCHEMA,
        "source_model_id": trainer.SOURCE_ID,
        "source_revision": trainer.SOURCE_REVISION,
        "target_model_id": trainer.TARGET_ID,
        "target_revision": trainer.TARGET_REVISION,
        "source_layers": 2,
        "source_width": 16,
        "target_layers": 3,
        "target_width": 16,
        "test_accessed": False,
        "records": [entry],
    }
    index["semantic_sha256"] = trainer._sha256_value(index)
    (captures / "index.json").write_text(json.dumps(index) + "\n")
    return captures, index


def test_capture_index_and_payload_identity_are_independently_verified(tmp_path: Path) -> None:
    captures, index = _write_capture_store(tmp_path)
    loaded = trainer._capture_index(captures)
    assert trainer._load_capture(captures, loaded["records"][0])["row"]["id"] == "capture"

    changed = dict(index)
    changed["records"] = [dict(index["records"][0], domain="C")]
    (captures / "index.json").write_text(json.dumps(changed) + "\n")
    with pytest.raises(ValueError, match="semantic SHA-256 mismatch"):
        trainer._capture_index(captures)

    changed["semantic_sha256"] = trainer._sha256_value(
        {key: value for key, value in changed.items() if key != "semantic_sha256"}
    )
    (captures / "index.json").write_text(json.dumps(changed) + "\n")
    relabeled = trainer._capture_index(captures)
    with pytest.raises(ValueError, match="identity mismatch"):
        trainer._load_capture(captures, relabeled["records"][0])


def test_target_loader_validates_capture_revision_snapshot_before_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM

    index = {
        "target_revision": trainer.TARGET_REVISION,
        "target_layers": 3,
        "target_width": 16,
    }
    config = SimpleNamespace(
        num_hidden_layers=3, num_key_value_heads=2, num_attention_heads=4,
        hidden_size=16, head_dim=4,
    )
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *_args, **_kwargs: config)
    monkeypatch.setattr(
        AutoModelForCausalLM,
        "from_pretrained",
        lambda *_args, **_kwargs: pytest.fail("weights loaded before snapshot validation"),
    )

    def reject(path: str, revision: str, name: str) -> None:
        assert (path, revision, name) == ("target", trainer.TARGET_REVISION, "target")
        raise ValueError("not pinned snapshot")

    monkeypatch.setattr(trainer, "_validate_snapshot", reject)
    args = SimpleNamespace(
        target="target", allow_nonstandard_models=False, device="cuda:0",
        target_split_layer=1,
    )
    with pytest.raises(ValueError, match="not pinned snapshot"):
        trainer._target_from_index(index, args)


def test_smoke_persists_failure_and_raises_without_finite_improvement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captures = tmp_path / "captures"
    captures.mkdir()
    (captures / "index.json").write_text("{}\n")
    index = {
        "test_accessed": False,
        "records": [{"id": "train", "split": "train"}],
    }
    mapper = torch.nn.Linear(1, 1, bias=False)
    target = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
    monkeypatch.setattr(trainer, "_capture_index", lambda _path: index)
    monkeypatch.setattr(trainer, "_target_from_index", lambda _index, _args: target)
    monkeypatch.setattr(trainer, "_new_mapper", lambda _index, _seed, _device: (mapper, "b" * 64))
    monkeypatch.setattr(trainer, "_load_capture", lambda *_args: {"row": {"id": "train"}})
    calls = iter((1.0, 1.0, 1.0))

    def flat_objective(current, *_args, **_kwargs):
        value = next(calls)
        loss = current.weight.sum() * 10.0 + value
        return loss, {
            "loss": value,
            "teacher_kl": value,
            "normalized_cache_mse": 0.0,
            "supervised_tokens": 128,
        }

    monkeypatch.setattr(trainer, "objective_losses", flat_objective)
    output = tmp_path / "smoke"
    args = SimpleNamespace(
        output=str(output), captures=str(captures), target="target", seed=20261006,
        device="cpu", lr=1e-3, max_grad_norm=1.0,
        token_chunk_size=16, smoke_steps=2,
    )
    with pytest.raises(RuntimeError, match="smoke gate failed"):
        trainer.run_smoke(args)
    evidence = json.loads((output / "SMOKE.json").read_text())
    assert evidence["status"] == "failed-no-finite-improvement"
    assert evidence["training_loss_improved"] is False
    assert evidence["all_step_losses_finite"] is True
    assert evidence["learning_rate"] == 1e-3
    assert all(row["gradient_norm_before_clip"] > 1.0 for row in evidence["updates"])
    assert all(row["gradient_norm_after_clip"] <= 1.000001 for row in evidence["updates"])
    assert trainer._finite_smoke_losses({"loss": 1.0}, {"loss": float("nan")}) is False


def test_resume_requires_exact_latest_checkpoint_and_log_boundary(tmp_path: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    checkpoint = output / "step-000002.pt"
    checkpoint.write_bytes(b"checkpoint")
    (output / "latest.json").write_text(
        json.dumps({"step": 2, "checkpoint": checkpoint.name, "sha256": trainer.sha256_file(checkpoint)}) + "\n"
    )
    (output / "training-metrics.jsonl").write_text(
        json.dumps({"step": 1}) + "\n" + json.dumps({"step": 2}) + "\n"
    )
    (output / "dev-evaluations.json").write_text(json.dumps([{"step": 2}]) + "\n")
    trainer._validate_resume_evidence(output, checkpoint, completed_steps=2)

    with (output / "training-metrics.jsonl").open("a") as stream:
        stream.write(json.dumps({"step": 3}) + "\n")
    with pytest.raises(ValueError, match="does not end exactly"):
        trainer._validate_resume_evidence(output, checkpoint, completed_steps=2)


def test_training_saves_step0_dev_baseline_and_can_select_untrained_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captures = tmp_path / "captures"
    captures.mkdir()
    (captures / "index.json").write_text("{}\n")
    index = {
        "test_accessed": False,
        "semantic_sha256": "a" * 64,
        "source_model_id": trainer.SOURCE_ID,
        "source_revision": trainer.SOURCE_REVISION,
        "target_model_id": trainer.TARGET_ID,
        "target_revision": trainer.TARGET_REVISION,
        "source_layers": 1,
        "source_width": 1,
        "target_layers": 1,
        "target_width": 1,
        "records": [
            {"id": "train", "domain": "G", "split": "train"},
            {"id": "dev", "domain": "G", "split": "dev"},
        ],
    }
    mapper = torch.nn.Linear(1, 1, bias=False)
    target = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
    monkeypatch.setattr(trainer, "_capture_index", lambda _path: index)
    monkeypatch.setattr(trainer, "_target_from_index", lambda _index, _args: target)
    monkeypatch.setattr(trainer, "_new_mapper", lambda _index, _seed, _device: (mapper, "b" * 64))
    monkeypatch.setattr(trainer, "_load_capture", lambda *_args: {})

    def objective(current, *_args, **_kwargs):
        loss = current.weight.sum() * 0.01 + 1.0
        return loss, {
            "loss": float(loss.detach()),
            "teacher_kl": 1.0,
            "normalized_cache_mse": 0.0,
            "supervised_tokens": 128,
        }

    dev_losses = iter((0.5, 0.7))

    def evaluate(*_args, **_kwargs):
        value = next(dev_losses)
        return {
            "records": 1,
            "supervised_tokens": 128,
            "token_weighted_teacher_kl": value,
            "token_weighted_normalized_cache_mse": 0.0,
            "token_weighted_loss": value,
            "continuation_windows": {},
            "by_domain": {},
            "rows": [],
        }

    monkeypatch.setattr(trainer, "objective_losses", objective)
    monkeypatch.setattr(trainer, "evaluate_entries", evaluate)
    output = tmp_path / "run"
    args = SimpleNamespace(
        captures=str(captures), output=str(output), resume=None,
        target="target", device="cpu", target_split_layer=1,
        allow_nonstandard_models=True, seed=20261006, steps=1,
        lr=1e-6, max_grad_norm=1.0, eval_every=1,
        checkpoint_every=1, token_chunk_size=16,
    )
    result = trainer.run_train(args)
    assert result["best_step"] == 0
    assert result["best_is_untrained"] is True
    assert (output / "step-000000.pt").is_file()
    evaluations = json.loads((output / "dev-evaluations.json").read_text())
    assert [item["step"] for item in evaluations] == [0, 1]
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    assert best["metadata"]["step"] == 0
    assert best["metadata"]["selected_dev_step"] == 0
    assert best["metadata"]["training_recipe"] == {
        "optimizer": "AdamW",
        "learning_rate": 1e-6,
        "weight_decay": 0.0,
        "max_gradient_norm": 1.0,
        "total_steps": 1,
        "eval_every": 1,
        "checkpoint_every": 1,
        "token_chunk_size": 16,
    }


def test_tiny_objective_has_128_shifted_tokens_gradients_and_no_gold_ce() -> None:
    source = _tiny_model(2, 1)
    target = _tiny_model(3, 2)
    row = _row("tiny")
    source_content, source_forwards = trainer._capture_prefix(source, row)
    target_content, target_forwards = trainer._capture_prefix(target, row)
    assert source_forwards == target_forwards == [3]
    capture = {
        "row": row,
        "source": source_content,
        "target": target_content,
        "boundaries": trainer.cache_boundaries(row),
    }
    mapper, init_hash = trainer.neutral_mapper(
        source_layers=2, source_width=16, target_layers=3, target_width=16, seed=20261006
    )
    before = trainer.state_dict_sha256(mapper)
    loss, metrics = trainer.objective_losses(
        mapper, target, capture, token_chunk_size=16, include_tensor_stats=True
    )
    assert before == init_hash
    assert metrics["supervised_tokens"] == 128
    assert metrics["target_forward_lengths"] == [128, 128]
    assert metrics["cache_tensor_stats"]["source_rms"] > 0
    assert metrics["cache_tensor_stats"]["native_rms"] > 0
    assert metrics["cache_tensor_stats"]["prediction_rms"] == 0
    assert metrics["continuation_nll"] > 0
    assert metrics["teacher_kl"] >= 0
    assert metrics["normalized_cache_mse"] > 0
    assert metrics["loss"] == pytest.approx(
        metrics["teacher_kl"] + trainer.MSE_WEIGHT * metrics["normalized_cache_mse"], rel=1e-5
    )
    loss.backward()
    assert trainer._gradient_norm(mapper) > 0
    assert all(parameter.grad is None for parameter in source.parameters())
    assert all(parameter.grad is None for parameter in target.parameters())

    diagnostics = trainer.continuation_diagnostics(
        mapper, target, capture, token_chunk_size=16
    )
    assert diagnostics["all"]["tokens"] == 128
    assert diagnostics["early_0_32"]["tokens"] == 32
    assert diagnostics["late_32_128"]["tokens"] == 96
    assert diagnostics["all"]["mapped_nll"] > 0


def test_cli_has_four_stages_and_fixed_objective() -> None:
    parser = trainer.build_arg_parser()
    smoke = parser.parse_args(
        [
            "smoke", "--captures", "captures", "--output", "out", "--target", "target",
        ]
    )
    assert smoke.func is trainer.run_smoke
    assert trainer.KL_WEIGHT == 1.0
    assert trainer.MSE_WEIGHT == 0.02
    assert trainer.RANK == 64
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "train", "--captures", "captures", "--output", "out", "--target", "target",
                "--seed", "1", "--steps", "4",
            ]
        )
