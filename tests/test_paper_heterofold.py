"""CPU contracts for the standalone HeteroFold paper reproduction."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import weakref

import pytest
import torch
from torch import nn


MODULE_PATH = Path(__file__).parents[1] / "research" / "paper_replication" / "heterofold.py"
SPEC = importlib.util.spec_from_file_location("paper_heterofold", MODULE_PATH)
assert SPEC and SPEC.loader
heterofold = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = heterofold
SPEC.loader.exec_module(heterofold)


def test_layer_and_shared_character_boundary_alignment_match_paper_example() -> None:
    assert heterofold.depth_neighbors(3, 5)[0] == [0, 0, 2]
    assert heterofold.depth_neighbors(3, 5)[-1] == [0, 2, 2]
    sender = [(0, 3), (3, 16), (16, 23), (23, 24)]
    receiver = [(0, 3), (3, 9), (9, 12), (12, 16), (16, 23), (23, 24)]
    assert heterofold.shared_boundary_alignment(sender, receiver) == [0, 0, 0, 1, 2, 3]


def test_shared_boundary_falls_back_to_first_sender_before_first_match() -> None:
    sender = [(0, 4), (4, 8)]
    receiver = [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert heterofold.shared_boundary_alignment(sender, receiver) == [0, 0, 0, 1]


def test_tekken_byte_split_inside_unicode_uses_only_complete_character_boundaries() -> None:
    class Raw:
        def encode(self, _text: str, *, bos: bool, eos: bool) -> list[int]:
            assert not bos and not eos
            return [1, 2]

        def id_to_byte_piece(self, token: int) -> bytes:
            return {1: b"\xc3", 2: b"\xa9"}[token]

    class Instruct:
        tokenizer = Raw()

    class Middle:
        instruct_tokenizer = Instruct()

    class Tokenizer:
        tokenizer = Middle()

        def __call__(self, *_args, **_kwargs):
            raise ValueError("no offsets")

    ids, offsets = heterofold.encode_with_offsets(Tokenizer(), "é")
    assert ids == [1, 2]
    assert offsets == [(0, 0), (0, 1)]


def test_streaming_recolor_matches_receiver_mean_and_covariance() -> None:
    torch.manual_seed(3)
    x = torch.randn(2048, 6, dtype=torch.float64) @ torch.randn(6, 6, dtype=torch.float64)
    y = torch.randn(2048, 3, dtype=torch.float64) @ torch.randn(3, 3, dtype=torch.float64) + 2.5
    moments = heterofold.StreamingMoments(6, 3)
    for start in range(0, len(x), 137):
        moments.update(x[start:start + 137], y[start:start + 137])
    rms, affine, bias, metrics = heterofold.recolor_from_moments(moments, epsilon=1e-10)
    prediction = (x.float() / rms) @ affine + bias
    assert torch.allclose(prediction.mean(0), y.float().mean(0), atol=2e-4, rtol=2e-4)
    pred_cov = torch.cov(prediction.T, correction=0)
    target_cov = torch.cov(y.float().T, correction=0)
    assert torch.allclose(pred_cov, target_cov, atol=2e-3, rtol=2e-3)
    assert metrics["covariance_relative_error"] < 1e-5


def test_rank_correction_folds_exactly_into_affine_map() -> None:
    torch.manual_seed(7)
    mapping = heterofold.AffineCorrection(7, 5, rank=3)
    mapping.initialize_recolor(torch.tensor(1.7), torch.randn(7, 5), torch.randn(5))
    mapping.right.data.normal_()
    x = torch.randn(19, 7)
    assert torch.allclose(mapping(x), mapping.folded_forward(x), atol=2e-6, rtol=2e-6)
    folded = {"rms": mapping.rms, "affine": mapping.folded()[0],
              "bias": mapping.folded()[1]}
    assert torch.allclose(mapping(x), heterofold.apply_folded_map(folded, x),
                          atol=2e-6, rtol=2e-6)


def test_attention_losses_are_zero_for_native_cache_and_stop_key_gradient_in_value() -> None:
    torch.manual_seed(11)
    tokens, probes, query_heads, kv_heads, head_dim = 9, 3, 4, 2, 4
    queries = torch.randn(probes, query_heads, head_dim)
    keys = torch.randn(tokens, kv_heads, head_dim)
    values = torch.randn(tokens, kv_heads, head_dim)
    output_weight = torch.randn(12, query_heads * head_dim)
    mapped_keys = keys.clone().requires_grad_()
    mapped_values = values.clone().requires_grad_()
    key, value, metrics = heterofold.attention_calibration_losses(
        queries=queries, native_keys=keys, native_values=values,
        mapped_keys=mapped_keys, mapped_values=mapped_values,
        output_weight=output_weight, query_positions=torch.tensor([6, 7, 8]),
        scale=head_dim ** -0.5)
    assert abs(float(key.detach())) < 1e-7
    assert abs(float(value.detach())) < 1e-7
    assert max(abs(amount) for amount in metrics.values()) < 1e-7

    perturbed_values = (values + 0.1 * torch.randn_like(values)).requires_grad_()
    _, value_only, _ = heterofold.attention_calibration_losses(
        queries=queries, native_keys=keys, native_values=values,
        mapped_keys=mapped_keys, mapped_values=perturbed_values,
        output_weight=output_weight, query_positions=torch.tensor([6, 7, 8]),
        scale=head_dim ** -0.5)
    value_only.backward()
    assert mapped_keys.grad is None
    assert perturbed_values.grad is not None and perturbed_values.grad.abs().sum() > 0


def test_attention_calibration_promotes_real_bf16_captures_to_float32() -> None:
    torch.manual_seed(19)
    queries = torch.randn(2, 4, 4, dtype=torch.bfloat16)
    native_keys = torch.randn(6, 2, 4, dtype=torch.bfloat16)
    native_values = torch.randn(6, 2, 4, dtype=torch.bfloat16)
    mapped_keys = torch.randn(6, 2, 4, dtype=torch.bfloat16, requires_grad=True)
    mapped_values = torch.randn(6, 2, 4, dtype=torch.bfloat16, requires_grad=True)
    key, value, metrics = heterofold.attention_calibration_losses(
        queries=queries, native_keys=native_keys, native_values=native_values,
        mapped_keys=mapped_keys, mapped_values=mapped_values,
        output_weight=torch.randn(12, 16, dtype=torch.bfloat16),
        query_positions=torch.tensor([4, 5]), scale=0.5)
    assert key.dtype == torch.float32 and value.dtype == torch.float32
    assert all(math.isfinite(amount) for amount in metrics.values())
    (key + value).backward()
    assert mapped_keys.grad is not None and torch.isfinite(mapped_keys.grad.float()).all()
    assert mapped_values.grad is not None and torch.isfinite(mapped_values.grad.float()).all()


def test_cli_defaults_are_paper_settings_and_smoke_is_disclosed() -> None:
    parser = heterofold.build_parser()
    args = parser.parse_args([
        "--data", "data.jsonl", "--sender-model", "sender", "--receiver-model", "receiver",
        "--output-dir", "out",
    ])
    assert (args.train_size, args.heldout_size, args.epochs, args.rank) == (1600, 400, 4, 16)
    assert (args.learning_rate, args.weight_decay, args.grad_clip) == (3e-4, 1e-4, 1.0)
    assert heterofold.deviations(args) == []
    args.train_size = 2
    args.token_sample_cap = 32
    assert any("train_size=2" in item for item in heterofold.deviations(args))
    assert any("token_sample_cap=32" in item for item in heterofold.deviations(args))


def test_ministral_query_only_long_context_scaling() -> None:
    frozen = object.__new__(heterofold.FrozenDecoder)
    frozen.config = SimpleNamespace(rope_parameters={
        "llama_4_scaling_beta": 0.25,
        "original_max_position_embeddings": 16384,
    })
    positions = torch.tensor([0, 16384, 32768])
    expected = 1 + 0.25 * torch.log1p(torch.tensor([0.0, 1.0, 2.0]))
    assert torch.allclose(frozen.query_position_scale(positions), expected)


def test_bf16_query_scaling_occurs_after_rotary_with_native_rounding() -> None:
    frozen = object.__new__(heterofold.FrozenDecoder)
    frozen.config = SimpleNamespace(rope_parameters={
        "llama_4_scaling_beta": 0.37,
        "original_max_position_embeddings": 4,
    })
    frozen.device = torch.device("cpu")
    frozen.dtype = torch.bfloat16
    frozen.query_heads = 1
    frozen.head_dim = 4
    frozen.layers = [SimpleNamespace(self_attn=SimpleNamespace(q_norm=None))]
    cos = torch.tensor([[[0.6015625, 0.6015625, 0.796875, 0.796875],
                         [0.30078125, 0.30078125, 0.953125, 0.953125]]],
                       dtype=torch.bfloat16)
    sin = torch.tensor([[[0.796875, 0.796875, 0.6015625, 0.6015625],
                         [0.953125, 0.953125, 0.30078125, 0.30078125]]],
                       dtype=torch.bfloat16)
    frozen._rope = lambda _length, _positions: (cos, sin)
    raw = torch.tensor([[0.333984375, -0.77734375, 1.234375, -1.6796875],
                        [0.94140625, -1.1171875, 0.2578125, 1.5078125]],
                       dtype=torch.bfloat16)
    positions = torch.tensor([4, 8])
    actual = frozen.transform_queries(raw, 0, positions)
    query = raw.reshape(1, 2, 1, 4).transpose(1, 2)
    expected = query * cos[:, None] + heterofold.rotate_half(query) * sin[:, None]
    expected.mul_(frozen.query_position_scale(positions)[None, None, :, None])
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected[0].transpose(0, 1))

    wrong_order = query.clone()
    wrong_order.mul_(frozen.query_position_scale(positions)[None, None, :, None])
    wrong_order = (wrong_order * cos[:, None]
                   + heterofold.rotate_half(wrong_order) * sin[:, None])
    assert not torch.equal(actual, wrong_order[0].transpose(0, 1))


def test_split_accepts_dev_and_validation_aliases() -> None:
    base = {"question": "q", "dataset": "d"}
    rows = [dict(base, id="t", text="train", split="train"),
            dict(base, id="d", text="dev", split="dev"),
            dict(base, id="v", text="validation", split="validation"),
            dict(base, id="e", text="eval", split="eval")]
    train, heldout, evaluation = heterofold.split_rows(rows, 1, 2, 1)
    assert [row["id"] for row in train] == ["t"]
    assert [row["id"] for row in heldout] == ["d", "v"]
    assert [row["id"] for row in evaluation] == ["e"]


def test_split_rejects_id_or_text_leakage() -> None:
    rows = [
        {"id": "same", "text": "a", "question": "q", "dataset": "d", "split": "train"},
        {"id": "same", "text": "b", "question": "q", "dataset": "d", "split": "dev"},
    ]
    with pytest.raises(ValueError, match="duplicate example ids"):
        heterofold.split_rows(rows, 1, 1, 0)
    rows[1]["id"] = "dev"
    rows[1]["text"] = "a"
    with pytest.raises(ValueError, match="data leakage"):
        heterofold.split_rows(rows, 1, 1, 0)


def test_folded_mapper_native_cache_reinjection_matches_tiny_qwen_full_forward() -> None:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(13)
    config = transformers.Qwen3Config(
        vocab_size=101, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128,
    )
    frozen = heterofold.FrozenDecoder(transformers.Qwen3ForCausalLM(config).eval())
    mapper = heterofold.HeteroFoldMapper(2, 2, frozen.kv_width, frozen.kv_width, rank=4)
    # Each three-layer input is [lower, proportional, upper].  Select only the
    # proportional (middle) block so the folded transfer is exactly identity.
    for maps in (mapper.k_maps, mapper.v_maps):
        for item in maps:
            item.rms.fill_(1)
            item.affine.zero_()
            item.affine[frozen.kv_width:2 * frozen.kv_width].copy_(
                torch.eye(frozen.kv_width))
            item.bias.zero_()
            item.right.data.zero_()
    prefix = [3, 7, 12, 19, 23, 31]
    suffix = [5, 11, 17]
    full_logits, _ = frozen.forward(prefix + suffix)
    raw = frozen.capture(prefix)
    mapped = mapper.translate(raw, list(range(len(prefix))), folded=True)
    split_logits, _ = frozen.forward(suffix, frozen.native_cache(mapped))
    # The paper stores transferred cache features in BF16, including this
    # identity fixture, while the tiny CPU model itself runs in FP32.
    assert torch.allclose(split_logits, full_logits[:, -len(suffix):], atol=6e-4, rtol=6e-4)


def test_real_bf16_native_split_cache_equals_raw_reconstructed_cache() -> None:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(31)
    config = transformers.Qwen3Config(
        vocab_size=101, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=128,
    )
    frozen = heterofold.FrozenDecoder(
        transformers.Qwen3ForCausalLM(config).eval().to(torch.bfloat16))
    prefix, suffix = [3, 7, 12, 19, 23, 31], [5, 11, 17]
    _, native_cache = frozen.forward(prefix)
    native_logits, _ = frozen.forward(suffix, native_cache)
    raw = frozen.capture(prefix)
    reconstructed_logits, _ = frozen.forward(suffix, frozen.native_cache(raw))
    assert native_logits.dtype == reconstructed_logits.dtype == torch.bfloat16
    assert torch.equal(native_logits, reconstructed_logits)


def test_receiver_wrapper_selects_language_component() -> None:
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=31, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, max_position_embeddings=32,
    )
    causal = transformers.Qwen3ForCausalLM(config)

    class ModelShell(nn.Module):
        def __init__(self, decoder: nn.Module):
            super().__init__()
            self.language_model = decoder

    class OuterShell(nn.Module):
        def __init__(self, original: nn.Module):
            super().__init__()
            self.model = ModelShell(original.model)
            self.lm_head = original.lm_head

    wrapped = heterofold.FrozenDecoder(OuterShell(causal))
    assert wrapped.decoder is causal.model


def test_disk_capture_is_immutable_and_layer_lazy(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, max_position_embeddings=32,
    )
    sender = heterofold.FrozenDecoder(transformers.Qwen3ForCausalLM(config).eval())
    receiver = heterofold.FrozenDecoder(transformers.Qwen3ForCausalLM(config).eval())
    mapper = heterofold.HeteroFoldMapper(2, 2, 16, 16, rank=2)

    class CharacterTokenizer:
        def __call__(self, text: str, **_kwargs):
            return {"input_ids": [ord(char) % 64 for char in text],
                    "offset_mapping": [(index, index + 1) for index in range(len(text))]}

        def decode(self, ids, **_kwargs):
            inverse = {ord(char) % 64: char for char in "ab\n?"}
            return "".join(inverse[token] for token in ids)

    tokenizer = CharacterTokenizer()
    row = {"id": "one", "text": "ab", "question": "?", "split": "train", "dataset": "d"}
    args = SimpleNamespace(sender_model="sender", receiver_model="receiver", separator="\n",
                           capture_cache_dir=tmp_path, output_dir=tmp_path)
    framing = heterofold.ChatFraming((1,), ())
    paths = heterofold._prepare_capture_cache(
        [row], sender, receiver, tokenizer, tokenizer, framing, mapper, args)
    root = paths["one"]
    assert (root / "metadata.pt").exists()
    assert sorted(path.name for path in root.glob("layer-*.pt")) == ["layer-000.pt", "layer-001.pt"]
    layer = heterofold._load_capture(row, paths, 1)
    assert set(layer["native"]) == {"q", "k", "v"}
    assert layer["features"]["k"].shape == (2, 48)
    question_q = layer["native"]["q"]
    assert question_q.untyped_storage().nbytes() == question_q.numel() * question_q.element_size()
    metadata = heterofold._load_capture(row, paths)
    for tensors in metadata["native_front"].values():
        for tensor in tensors:
            assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()

    def recapture_forbidden(*_args, **_kwargs):
        raise AssertionError("immutable capture should have been reused")

    sender.capture = recapture_forbidden
    heterofold._prepare_capture_cache(
        [row], sender, receiver, tokenizer, tokenizer, framing, mapper, args)


def test_cloned_capture_slice_serializes_without_full_backing_storage(tmp_path: Path) -> None:
    full = torch.arange(1_000_000, dtype=torch.bfloat16)
    logical = full[500_000:500_004].clone()
    path = tmp_path / "compact.pt"
    heterofold._atomic_torch_save({"q": logical}, path)
    restored = torch.load(path, map_location="cpu", weights_only=True)["q"]
    torch.testing.assert_close(restored, full[500_000:500_004])
    assert restored.untyped_storage().nbytes() == restored.numel() * restored.element_size()
    assert path.stat().st_size < 10_000


def test_capture_compactor_rewrites_only_committed_views_atomically(tmp_path: Path) -> None:
    compact_path = (Path(__file__).parents[1] / "research" / "paper_replication"
                    / "compact_captures.py")
    compact_spec = importlib.util.spec_from_file_location("compact_captures", compact_path)
    assert compact_spec and compact_spec.loader
    compact = importlib.util.module_from_spec(compact_spec)
    compact_spec.loader.exec_module(compact)

    committed = tmp_path / "committed"
    committed.mkdir()
    full_q = torch.arange(500_000, dtype=torch.bfloat16).reshape(125_000, 4)
    full_front = torch.arange(400_000, dtype=torch.bfloat16).reshape(100_000, 4)
    expected_q = full_q[100:103].clone()
    expected_front = full_front[:2].clone()
    torch.save({"native": {"q": full_q[100:103], "k": torch.ones(2, 4),
                            "v": torch.ones(2, 4)}, "features": {}, "lengths": {}},
               committed / "layer-000.pt")
    torch.save({"format": "heterofold-capture-v3", "signature": "sig",
                "native_front": {"k": [full_front[:2]], "v": [full_front[:2]]}},
               committed / "metadata.pt")
    before = sum(path.stat().st_size for path in committed.glob("*.pt"))

    partial = tmp_path / "partial"
    partial.mkdir()
    torch.save({"native": {"q": full_q[:1]}}, partial / "layer-000.pt")
    report = compact.compact_capture_root(tmp_path)
    by_name = {Path(item["path"]).name: item for item in report["results"]}
    assert by_name["partial"]["status"] == "skipped_without_commit_marker"
    assert by_name["committed"]["status"] == "compacted"
    assert by_name["committed"]["bytes_reclaimed"] > 1_000_000
    assert sum(path.stat().st_size for path in committed.glob("*.pt")) < before // 10

    layer = torch.load(committed / "layer-000.pt", weights_only=False)
    metadata = torch.load(committed / "metadata.pt", weights_only=False)
    torch.testing.assert_close(layer["native"]["q"], expected_q)
    for tensor in metadata["native_front"].values():
        torch.testing.assert_close(tensor[0], expected_front)
        assert tensor[0].untyped_storage().nbytes() == tensor[0].numel() * tensor[0].element_size()


def test_joint_calibration_uses_global_checkpoint_and_resumes(tmp_path: Path) -> None:
    torch.manual_seed(23)
    mapper = heterofold.HeteroFoldMapper(2, 2, 2, 2, rank=1)
    for maps in (mapper.k_maps, mapper.v_maps):
        for item in maps:
            item.affine.normal_()
    rows = [{"id": "a", "target": 0.2}, {"id": "b", "target": -0.1}]
    heldout = [{"id": "h", "target": 0.05}]
    args = SimpleNamespace(learning_rate=0.05, weight_decay=1e-4, epochs=2,
                           seed=7, grad_clip=1.0, output_dir=tmp_path,
                           resume=False, checkpoint_every=1,
                           run_identity={"fixture": "joint"})
    receiver = SimpleNamespace(device=torch.device("cpu"))
    original = heterofold._layer_loss

    def fake_layer_loss(current, layer, row, *_args):
        target = float(row["target"])
        key = (current.k_maps[layer].right - target).square().mean()
        value = (current.v_maps[layer].right + target).square().mean()
        amount = float((key + value).detach())
        return key, value, {"routing_kl": amount, "key_output_error": 0.0,
                            "value_output_error": 0.0}

    heterofold._layer_loss = fake_layer_loss
    try:
        report = heterofold._calibrate_joint(mapper, rows, heldout, receiver, {}, args)
        saved = torch.load(tmp_path / "calibration-progress.pt", weights_only=False)
        assert report["steps"] == 4
        assert len(report["history"]) == 2
        assert saved["complete"] is True
        assert set(saved["best_factors"]) == {"k", "v"}
        first_factors = heterofold._factor_state(mapper)

        resumed = heterofold.HeteroFoldMapper(2, 2, 2, 2, rank=1)
        args.resume = True
        resumed_report = heterofold._calibrate_joint(resumed, rows, heldout, receiver, {}, args)
        assert resumed_report["steps"] == 4
        for kind in ("k", "v"):
            for before, after in zip(first_factors[kind], heterofold._factor_state(resumed)[kind], strict=True):
                assert torch.equal(before["left"], after["left"])
                assert torch.equal(before["right"], after["right"])
    finally:
        heterofold._layer_loss = original


def test_real_model_native_cache_preflight_records_advancement(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, max_position_embeddings=64,
    )
    receiver = heterofold.FrozenDecoder(transformers.Qwen3ForCausalLM(config).eval())

    class CharacterTokenizer:
        def __call__(self, text: str, **_kwargs):
            return {"input_ids": [ord(char) % 64 for char in text],
                    "offset_mapping": [(index, index + 1) for index in range(len(text))]}

        def decode(self, ids, **_kwargs):
            inverse = {ord(char) % 64: char for char in "abc\n?"}
            return "".join(inverse[token] for token in ids)

    tokenizer = CharacterTokenizer()
    rows = [{"id": str(length), "text": "a" * length, "question": "?",
             "split": "eval", "dataset": "synthetic"} for length in (4, 8, 12)]
    args = SimpleNamespace(preflight_lengths="4,8,12", separator="\n",
                           preflight_atol=1e-3, preflight_kl_tolerance=1e-5,
                           preflight_length_tolerance=0.01, output_dir=tmp_path)
    report = heterofold._native_cache_preflight(
        rows, receiver, tokenizer, tokenizer, heterofold.ChatFraming((), ()),
        args, {"fixture": "tiny-native"})
    assert report["pass"] is True
    assert all(item["cache_advancement_pass"] for item in report["examples"])
    assert all(item["suffix_wide_top1_match"] for item in report["examples"])
    assert all("full_vs_native_split_final_kl_diagnostic" in item
               for item in report["examples"])
    assert report["gating_reference"].startswith("reconstructed raw cache versus native split")
    assert (tmp_path / "native-cache-preflight.json").exists()


def test_native_cache_preflight_gates_suffix_wide_top1_before_raise(tmp_path: Path) -> None:
    class Cache:
        def __init__(self, length: int, mode: str):
            self.length, self.mode = length, mode

        def get_seq_length(self):
            return self.length

    class Receiver:
        device = torch.device("cpu")

        def forward(self, ids, cache=None, *, logits_last=None):
            if cache is None:
                length = len(ids) if logits_last is None else logits_last
                logits = torch.tensor([[[0.001, 0.0]]]).expand(1, length, 2).clone()
                return logits, Cache(len(ids), "native")
            cache.length += len(ids)
            if cache.mode == "reconstructed":
                logits = torch.tensor([[[0.0, 0.001]]]).expand(1, len(ids), 2).clone()
            else:
                logits = torch.tensor([[[0.001, 0.0]]]).expand(1, len(ids), 2).clone()
            return logits, cache

        def capture(self, ids):
            return {"length": len(ids)}

        def native_cache(self, raw):
            return Cache(raw["length"], "reconstructed")

    class CharacterTokenizer:
        def __call__(self, text: str, **_kwargs):
            return {"input_ids": [ord(char) for char in text],
                    "offset_mapping": [(index, index + 1) for index in range(len(text))]}

        def decode(self, ids, **_kwargs):
            return "".join(chr(token) for token in ids)

    rows = [{"id": str(length), "text": "a" * length, "question": "?",
             "split": "eval", "dataset": "synthetic"} for length in (4, 8, 12)]
    args = SimpleNamespace(preflight_lengths="4,8,12", separator="\n",
                           preflight_atol=1.0, preflight_kl_tolerance=1.0,
                           preflight_length_tolerance=0.01, output_dir=tmp_path)
    with pytest.raises(RuntimeError, match="preflight failed"):
        heterofold._native_cache_preflight(
            rows, Receiver(), CharacterTokenizer(), CharacterTokenizer(),
            heterofold.ChatFraming((), ()), args, {"fixture": "top1-gate"})
    report = json.loads((tmp_path / "native-cache-preflight.json").read_text())
    assert report["pass"] is False
    assert all(item["suffix_wide_top1_match"] is False for item in report["examples"])


def test_recolor_streams_one_layer_capture_at_a_time(tmp_path: Path) -> None:
    mapper = heterofold.HeteroFoldMapper(1, 1, 1, 1, rank=1)
    rows = [{"id": str(index), "dataset": "d"} for index in range(4)]
    references = []
    original = heterofold._load_capture

    def fake_load(row, _paths, layer=None):
        if layer is None:
            return {"tokenized": {"alignment": list(range(6))}}
        assert not references or references[-1]() is None
        feature = torch.randn(6, 3)
        references.append(weakref.ref(feature))
        return {"features": {"k": feature, "v": feature.clone()},
                "native": {"k": torch.randn(6, 1), "v": torch.randn(6, 1)},
                "lengths": {"front": 0}}

    heterofold._load_capture = fake_load
    try:
        report = heterofold._recolor_one_layer(
            mapper, 0, rows, SimpleNamespace(kv_width=1, device=torch.device("cpu")), {},
            SimpleNamespace(token_sample_cap=None, seed=3, covariance_epsilon=1e-5))
    finally:
        heterofold._load_capture = original
    assert references[-1]() is None
    assert set(report) == {"k", "v"}
