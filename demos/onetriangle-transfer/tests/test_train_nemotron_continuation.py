# pyright: reportMissingImports=false
from __future__ import annotations

import copy
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import sys
from typing import Any

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


DEMO = Path(__file__).parents[1]
ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(DEMO))
sys.path.insert(0, str(ROOT / "research"))

PATH = DEMO / "train_nemotron_continuation.py"
SPEC = importlib.util.spec_from_file_location("train_nemotron_continuation", PATH)
assert SPEC and SPEC.loader
trainer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = trainer
SPEC.loader.exec_module(trainer)

from learned_mapper import LoadedMapper  # noqa: E402
from nemotron_continuation_data import token_sha256  # noqa: E402
from router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402
    CacheTranslator,
)


EOS = 63


def _model(layers: int, seed: int) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        eos_token_id=EOS,
        pad_token_id=EOS,
    )
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)


def _row(uuid: str, mode: str, offset: int = 0) -> dict[str, object]:
    prefix = [1 + offset, 2 + offset, 3 + offset, 4 + offset]
    suffix = [10 + offset, 11 + offset]
    continuation = [20 + offset, 21 + offset, EOS]
    return {
        "uuid": uuid,
        "mode": mode,
        "prefix_token_ids": prefix,
        "prefix_tokens": len(prefix),
        "prefix_token_sha256": token_sha256(prefix),
        "suffix_token_ids": suffix,
        "suffix_tokens": len(suffix),
        "suffix_token_sha256": token_sha256(suffix),
        "continuation_token_ids": continuation,
        "continuation_tokens": len(continuation),
        "continuation_token_sha256": token_sha256(continuation),
        "full_session_tokens": len(prefix) + len(suffix) + len(continuation),
    }


def _selection() -> dict[str, Any]:
    return {
        "policy": {
            "train_records": 2,
            "dev_records": 2,
            "min_prefix_tokens": 1,
            "max_prefix_tokens": 8,
            "min_continuation_tokens": 1,
            "max_continuation_tokens": 8,
            "max_session_tokens": 20,
        },
        "selection_semantic_sha256": "a" * 64,
        "train": [_row("train-off", "reasoning_off"), _row("train-on", "reasoning_on", 1)],
        "dev": [_row("dev-off", "reasoning_off", 2), _row("dev-on", "reasoning_on", 3)],
    }


def test_forced_continuation_shift_supervises_every_token_and_eos_once() -> None:
    row = _row("x", "reasoning_on")
    batch = trainer.forced_continuation_batch(row, EOS)
    assert batch["input_ids"].tolist() == [[10, 11, 20, 21]]
    assert batch["labels"].tolist() == [[-100, 20, 21, EOS]]
    assert int(batch["labels"].eq(EOS).sum()) == 1
    assert int(batch["labels"].ne(-100).sum()) == row["continuation_tokens"]

    duplicate = copy.deepcopy(row)
    duplicate["continuation_token_ids"] = [20, EOS, EOS]
    with pytest.raises(ValueError, match="exactly one terminal EOS"):
        trainer.forced_continuation_batch(duplicate, EOS)

    tokenizer = SimpleNamespace(
        eos_token_id=EOS, get_vocab=lambda: {str(index): index for index in range(64)}
    )
    trainer._validate_model_token_ids([row], tokenizer)
    out_of_range = copy.deepcopy(row)
    out_of_range["prefix_token_ids"] = [64]
    with pytest.raises(ValueError, match="out-of-vocabulary"):
        trainer._validate_model_token_ids([out_of_range], tokenizer)


def test_frozen_cohort_and_two_pass_schedule_do_not_select_or_drop_records() -> None:
    selection = _selection()
    train, dev = trainer._validate_cohort(selection, expected_train=2, expected_dev=2)
    schedule = trainer.training_schedule(train, epochs=2, seed=17)
    assert len(schedule) == 4
    assert sorted(row["uuid"] for row in schedule) == [
        "train-off",
        "train-off",
        "train-on",
        "train-on",
    ]
    assert {row["uuid"] for row in train}.isdisjoint(row["uuid"] for row in dev)

    changed = copy.deepcopy(selection)
    changed["dev"][0]["uuid"] = "train-off"
    changed["dev"][0]["mode"] = "reasoning_off"
    with pytest.raises(ValueError, match="overlap"):
        trainer._validate_cohort(changed, expected_train=2, expected_dev=2)

    cross_mode = copy.deepcopy(selection)
    cross_mode["dev"][1]["uuid"] = "train-off"
    with pytest.raises(ValueError, match="UUIDs overlap"):
        trainer._validate_cohort(cross_mode, expected_train=2, expected_dev=2)

    bad_session = copy.deepcopy(selection)
    bad_session["train"][0]["full_session_tokens"] += 1
    with pytest.raises(ValueError, match="token partition"):
        trainer._validate_cohort(bad_session, expected_train=2, expected_dev=2)


def test_cli_requires_receipt_and_rejects_nonfinite_hyperparameters(tmp_path: Path) -> None:
    parser = trainer.build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--source", "source", "--target", "target", "--manifest", "selection.json",
                "--initial-checkpoint", "v4.pt", "--output", str(tmp_path / "out"),
            ]
        )
    args = parser.parse_args(
        [
            "--source", "source", "--target", "target", "--manifest", "selection.json",
            "--receipt", "receipt.json", "--initial-checkpoint", "v4.pt",
            "--output", str(tmp_path / "out"), "--lr", "nan",
        ]
    )
    assert math.isnan(args.lr)
    with pytest.raises(ValueError, match="invalid continuation-training hyperparameters"):
        trainer._validate_hyperparameters(args)


def test_production_recipe_is_exact_unless_nonstandard_test_mode(tmp_path: Path) -> None:
    parser = trainer.build_arg_parser()
    base = [
        "--source", "source", "--target", "target", "--manifest", "selection.json",
        "--receipt", "receipt.json", "--initial-checkpoint", "v4.pt",
        "--output", str(tmp_path / "out"),
    ]
    args = parser.parse_args(base)
    trainer._validate_production_protocol(args)
    for option, value in (
        ("--epochs", "3"), ("--eval-every", "32"), ("--lr", "0.000004"),
        ("--weight-decay", "0.1"), ("--max-grad-norm", "2"),
        ("--kl-weight", "0.9"), ("--ce-weight", "0.1"),
        ("--token-chunk-size", "16"), ("--seed", "7"),
    ):
        changed = parser.parse_args([*base, option, value])
        with pytest.raises(ValueError, match="production continuation protocol mismatch"):
            trainer._validate_production_protocol(changed)
        changed.allow_nonstandard_models = True
        trainer._validate_production_protocol(changed)


def test_output_and_warm_start_sha_fail_before_model_loading(
    tmp_path: Path, monkeypatch
) -> None:
    from transformers import AutoConfig

    monkeypatch.setattr(
        AutoConfig,
        "from_pretrained",
        lambda *_args, **_kwargs: pytest.fail("model config loaded before launch guards"),
    )
    output = tmp_path / "run"
    output.mkdir()
    (output / "best.pt").write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        trainer.run_training(SimpleNamespace(output=str(output)))

    checkpoint = tmp_path / "not-v4.pt"
    checkpoint.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        trainer.run_training(
            SimpleNamespace(
                output=str(tmp_path / "empty"),
                initial_checkpoint=str(checkpoint),
            )
        )


def test_production_layout_contracts(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    three = SimpleNamespace(
        layout="three-gpu",
        source_device="cuda:0",
        target_devices="cuda:1,cuda:2",
        target_split_layer=32,
        offload_source_after_capture=True,
    )
    assert trainer._validate_production_layout(three) == {
        torch.device("cuda:1"),
        torch.device("cuda:2"),
    }
    two = SimpleNamespace(
        layout="two-gpu",
        source_device="cuda:0",
        target_devices="cuda:0,cuda:1",
        target_split_layer=32,
        offload_source_after_capture=True,
    )
    assert trainer._validate_production_layout(two) == {
        torch.device("cuda:0"),
        torch.device("cuda:1"),
    }
    two.offload_source_after_capture = False
    with pytest.raises(ValueError, match="requires source offload"):
        trainer._validate_production_layout(two)


def test_capture_guard_uses_exact_production_bf16_geometry() -> None:
    source = SimpleNamespace(
        num_hidden_layers=36,
        num_key_value_heads=8,
        num_attention_heads=64,
        hidden_size=4096,
        head_dim=128,
    )
    target = SimpleNamespace(
        num_hidden_layers=64,
        num_key_value_heads=8,
        num_attention_heads=64,
        hidden_size=5120,
        head_dim=128,
    )
    rows = [{"prefix_tokens": 4096}] * 160
    estimate = trainer.estimate_capture_bytes(rows, source, target)
    assert estimate["bf16_tensor_bytes"] == 160 * 4096 * 409_600
    assert estimate["guard_bytes_with_10pct_overhead"] == 275 * 1024**3


def test_tiny_qwen_full_continuation_updates_only_mapper_and_folded_eval() -> None:
    source = _model(2, 1)
    target = _model(3, 2)
    capture_kwargs: list[dict[str, Any]] = []
    hook = source.register_forward_pre_hook(
        lambda _module, _args, kwargs: capture_kwargs.append(dict(kwargs)), with_kwargs=True
    )
    capture = trainer.capture_records(source, target, [_row("tiny", "reasoning_on")])[0]
    hook.remove()
    assert capture_kwargs[0]["logits_to_keep"] == 1
    mapper = CacheTranslator(2, 32, 3, 32, rank=4)
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=1e-3, weight_decay=0)
    before = {name: value.detach().clone() for name, value in mapper.named_parameters()}

    smoke = trainer.gradient_memory_smoke(
        mapper,
        target,
        capture,
        token_chunk_size=2,
        eos_token_id=EOS,
        ce_weight=0,
        kl_weight=1,
    )
    assert smoke["status"] == "passed"
    assert smoke["kl"] > 0
    assert smoke["mapper_gradient_norm"] > 0
    assert smoke["forward_audit"]["target_prefix_forward_lengths_during_loss"] == []

    metrics = trainer.train_step(
        mapper,
        target,
        capture,
        optimizer,
        token_chunk_size=2,
        eos_token_id=EOS,
        ce_weight=0,
        kl_weight=1,
        max_grad_norm=1,
    )
    assert metrics["supervised_tokens"] == 3
    assert metrics["kl"] > 0
    assert any(
        not torch.equal(before[name], value)
        for name, value in mapper.named_parameters()
    )
    assert all(parameter.grad is None for parameter in source.parameters())
    assert all(parameter.grad is None for parameter in target.parameters())

    dev = trainer.evaluate_folded(
        mapper,
        target,
        [capture],
        token_chunk_size=2,
        eos_token_id=EOS,
    )
    assert dev["records"] == 1
    assert dev["supervised_tokens"] == 3
    assert dev["token_weighted_kl"] >= 0
    assert dev["serving_mapper"] == "folded-bfloat16-layer-chunk-8"


def test_gradient_smoke_rejects_infinite_mapper_gradient(monkeypatch) -> None:
    class InfiniteBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value * 0 + 1

        @staticmethod
        def backward(ctx, *grad_outputs):
            return torch.full_like(grad_outputs[0], float("inf"))

    mapper = torch.nn.Linear(1, 1, bias=False)
    target = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)

    def fake_losses(*_args, **_kwargs):
        loss = InfiniteBackward.apply(mapper.weight.sum())
        return loss, loss, 1, {}

    monkeypatch.setattr(trainer, "_distillation_losses", fake_losses)
    with pytest.raises(RuntimeError, match="finite nonzero mapper gradient"):
        trainer.gradient_memory_smoke(
            mapper, target, {"row": {"uuid": "infinite"}},
            token_chunk_size=1, eos_token_id=EOS, ce_weight=0, kl_weight=1,
        )


def test_saved_checkpoint_remains_runtime_loader_compatible(tmp_path: Path) -> None:
    source = _model(2, 3)
    target = _model(3, 4)
    mapper = CacheTranslator(2, 32, 3, 32, rank=4)
    base = {
        "source_model_id": trainer.SOURCE_ID,
        "source_revision": trainer.SOURCE_REVISION,
        "target_model_id": trainer.TARGET_ID,
        "target_revision": trainer.TARGET_REVISION,
        "source_layers": 2,
        "source_width": 32,
        "target_layers": 3,
        "target_width": 32,
        "rank": 4,
        "step": 512,
    }
    args = SimpleNamespace(
        selection_file_sha256="b" * 64,
        receipt_file_sha256="d" * 64,
        kl_weight=1.0,
        ce_weight=0.0,
        token_chunk_size=32,
        lr=3e-6,
        weight_decay=0.0,
        max_grad_norm=1.0,
        epochs=2,
        total_updates=256,
    )
    dev = {
        "records": 2,
        "supervised_tokens": 6,
        "token_weighted_ce": 4.0,
        "token_weighted_kl": 0.2,
        "serving_mapper": "folded-bfloat16-layer-chunk-8",
    }
    metadata = trainer._metadata(
        base, args, _selection(), "c" * 64, 64, dev, 1000
    )
    path = tmp_path / "best.pt"
    trainer._atomic_checkpoint(path, mapper, metadata)
    loaded = LoadedMapper(
        path,
        source,
        target,
        "cpu",
        source_identity=(trainer.SOURCE_ID, trainer.SOURCE_REVISION),
        target_identity=(trainer.TARGET_ID, trainer.TARGET_REVISION),
        layer_chunk_size=2,
    )
    assert loaded.metadata["continuation_step"] == 64
    assert loaded.metadata["objective"]["native_to_mapped_full_vocabulary_kl"] == 1.0
    assert loaded.metadata["parent_checkpoint_sha256"] == "c" * 64


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_tiny_two_gpu_sharded_receiver_backpropagates_to_mapper(
    tmp_path: Path,
) -> None:
    from transformers import AutoModelForCausalLM

    source = _model(2, 5).to("cuda:0")
    target_path = tmp_path / "target"
    _model(4, 6).save_pretrained(target_path)
    device_map = trainer._target_device_map(4, ("cuda:0", "cuda:1"), 2)
    target = AutoModelForCausalLM.from_pretrained(
        target_path,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).eval().requires_grad_(False)
    capture = trainer.capture_records(source, target, [_row("two-gpu", "reasoning_on")])[0]
    source.to("cpu")
    mapper = CacheTranslator(2, 32, 4, 32, rank=4).to("cuda:0")
    smoke = trainer.gradient_memory_smoke(
        mapper,
        target,
        capture,
        token_chunk_size=2,
        eos_token_id=EOS,
        ce_weight=0,
        kl_weight=1,
    )
    assert smoke["mapper_gradient_norm"] > 0
    assert set(smoke["cuda_peak_allocated_bytes"]) == {"cuda:0", "cuda:1"}
    assert {parameter.device for parameter in target.parameters()} >= {
        torch.device("cuda:0"),
        torch.device("cuda:1"),
    }
    assert all(parameter.grad is None for parameter in target.parameters())
