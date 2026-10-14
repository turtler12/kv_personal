"""CPU contracts for the real HeteroFold Table 4 latency harness."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
from torch import nn


MODULE_PATH = (Path(__file__).parents[1] / "research" / "paper_replication"
               / "benchmark_latency.py")
SPEC = importlib.util.spec_from_file_location("benchmark_latency", MODULE_PATH)
assert SPEC and SPEC.loader
latency = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = latency
SPEC.loader.exec_module(latency)


class CharacterTokenizer:
    def __call__(self, text: str, **_kwargs):
        return {"input_ids": [ord(character) for character in text],
                "offset_mapping": [(index, index + 1) for index in range(len(text))]}

    def decode(self, ids, **_kwargs):
        return "".join(chr(token) for token in ids)


def test_fixture_has_two_exact_article_rows_per_length_with_public_provenance() -> None:
    public = [
        {"id": "alpha", "text": "Open alpha context.", "dataset": "d", "split": "train"},
        {"id": "beta", "text": "Open beta context.", "dataset": "d", "split": "train"},
    ]
    framing = latency.ChatFraming((10, 11), (12,))
    rows, metadata = latency.build_latency_fixture(
        public, CharacterTokenizer(), framing, [64, 128], "Question?", batch_size=2)

    assert len(rows) == 4
    for length in (64, 128):
        cohort = [row for row in rows
                  if row["construction"]["target_receiver_article_tokens"] == length]
        assert [row["construction"]["table4_batch_index"] for row in cohort] == [0, 1]
        assert all(len(latency.encode_with_offsets(CharacterTokenizer(), row["text"])[0]) == length
                   for row in cohort)
        assert all(row["construction"]["public_occurrences"] for row in cohort)
        assert all(row["construction"]["article_excludes_chat_and_question"] for row in cohort)
    assert metadata["paper_article_token_boundary"].startswith("article before")


def test_fixture_rejects_nonpaper_batch_size_and_too_few_rows() -> None:
    public = [{"id": "alpha", "text": "context"}]
    with pytest.raises(ValueError, match="batch size"):
        latency.build_latency_fixture(public, CharacterTokenizer(), latency.ChatFraming((), ()),
                                      [16], "q", batch_size=1)
    with pytest.raises(ValueError, match="at least two"):
        latency.build_latency_fixture(public, CharacterTokenizer(), latency.ChatFraming((), ()),
                                      [16], "q", batch_size=2)


def test_median_total_selects_an_observed_run_and_requires_odd_count() -> None:
    runs = [
        {"total_ms": 9.0, "stages": {"payload": 1.0}},
        {"total_ms": 3.0, "stages": {"payload": 2.0}},
        {"total_ms": 6.0, "stages": {"payload": 5.0}},
    ]
    selected = latency.median_total_run(runs)
    assert selected is runs[2]
    assert selected["stages"] == {"payload": 5.0}
    with pytest.raises(ValueError, match="odd"):
        latency.median_total_run(runs[:2])


def test_measurement_order_rotates_primary_methods_across_three_repetitions() -> None:
    assert latency.measurement_order(3) == [
        ("transfer", "native"),
        ("native", "transfer"),
        ("transfer", "native"),
    ]
    with pytest.raises(ValueError, match="positive"):
        latency.measurement_order(0)


def test_nvlink_parser_reads_selected_physical_pair() -> None:
    topology = """        GPU0    GPU1    GPU2    CPU Affinity
GPU0     X      NV18    SYS     0-31
GPU1    NV18     X      SYS     0-31
GPU2    SYS     SYS      X      32-63
"""
    assert latency.parse_nvlink(topology, 0, 1) == "NV18"
    assert latency.parse_nvlink(topology, 0, 2) == "SYS"
    assert latency.parse_nvlink(topology, 0, 8) is None


def test_nvlink_parser_strips_ansi_styling_from_real_h100_header() -> None:
    topology = (
        "\t\x1b[4mGPU0\tGPU1\tNIC0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n"
        "GPU0\t X \tNV18\tPHB\t0-51\t0\t\tN/A\n"
        "GPU1\tNV18\t X \tPHB\t0-51\t0\t\tN/A\n"
        "NIC0\tPHB\tPHB\t X \t\t\t\t\n"
    )
    assert latency.parse_nvlink(topology, 0, 1) == "NV18"
    assert latency.parse_nvlink(topology, 1, 0) == "NV18"
    assert latency.parse_nvlink(topology, 0, 2) is None


def _folded_checkpoint() -> dict:
    # Each map selects a transparent combination from its two neighboring layers.
    maps = {"k": [], "v": []}
    for _layer in range(2):
        for kind in maps:
            maps[kind].append({"rms": torch.tensor(2.0),
                               "affine": torch.arange(12, dtype=torch.float32).reshape(6, 2),
                               "bias": torch.tensor([0.5, -0.5])})
    return {"format": "heterofold-folded-v1",
            "geometry": {"source_layers": 3, "receiver_layers": 2,
                         "source_width": 3, "receiver_width": 2,
                         "rank": 16, "offsets": [-4, 0, 4]},
            "neighbors": [[0, 2], [1, 2]], "maps": maps}


def test_folded_batch_mapper_gathers_each_batch_alignment_and_matches_affine() -> None:
    mapper = latency.FoldedBatchMapper(_folded_checkpoint(), torch.device("cpu"), torch.float32)
    storage = mapper.storage_metadata()
    assert storage["checkpoint_dtypes"] == ["torch.float32"]
    assert storage["runtime_map_dtype"] == "torch.float32"
    assert storage["checkpoint_cast_at_load"] is False
    assert storage["checkpoint_parameter_bytes"] == storage["runtime_parameter_bytes"]
    raw = {kind: [torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
                  + layer * 100 + (1000 if kind == "v" else 0)
                  for layer in range(3)] for kind in ("k", "v")}
    alignment = torch.tensor([[0, 2], [3, 1]])
    actual = mapper.map_layer(raw, alignment, 0, "k")
    first = raw["k"][0].gather(1, alignment[:, :, None].expand(-1, -1, 3))
    second = raw["k"][2].gather(1, alignment[:, :, None].expand(-1, -1, 3))
    features = torch.cat((first, second), dim=-1)
    entry = _folded_checkpoint()["maps"]["k"][0]
    expected = (features / entry["rms"]) @ entry["affine"] + entry["bias"]
    torch.testing.assert_close(actual, expected)


def test_folded_mapper_reports_explicit_bfloat16_runtime_cast_and_size() -> None:
    mapper = latency.FoldedBatchMapper(
        _folded_checkpoint(), torch.device("cpu"), torch.bfloat16)
    storage = mapper.storage_metadata()
    assert storage["checkpoint_cast_at_load"] is True
    assert storage["runtime_map_dtype"] == "torch.bfloat16"
    assert storage["runtime_parameter_bytes"] * 2 == storage["checkpoint_parameter_bytes"]


class FakeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.k_proj = nn.Linear(4, 4, bias=False)
        self.v_proj = nn.Linear(4, 4, bias=False)
        self.k_norm = nn.Identity()


class FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = FakeAttention()


class FakeRotary(nn.Module):
    def forward(self, dummy, positions):
        shape = (*positions.shape, 2)
        return (torch.ones(shape, dtype=dummy.dtype, device=dummy.device),
                torch.zeros(shape, dtype=dummy.dtype, device=dummy.device))


class FakeDecoderModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 4)
        self.layers = nn.ModuleList([FakeLayer(), FakeLayer()])
        self.rotary_emb = FakeRotary()
        self.config = SimpleNamespace(num_key_value_heads=2, num_attention_heads=2,
                                      hidden_size=4, head_dim=2)

    def forward(self, input_ids, attention_mask=None, **_kwargs):
        hidden = self.embed(input_ids)
        for layer in self.layers:
            layer.self_attn.k_proj(hidden)
            layer.self_attn.v_proj(hidden)
        return SimpleNamespace(last_hidden_state=hidden)


class FakeOuter(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FakeDecoderModel()
        self.lm_head = nn.Linear(4, 32, bias=False)


class RecordingCache:
    def __init__(self):
        self.updates = []

    def update(self, keys, values, layer):
        self.updates.append((keys.clone(), values.clone(), layer))


def test_gpu_decoder_capture_stays_resident_and_cache_append_is_batched() -> None:
    decoder = latency.GPUDecoder(FakeOuter())
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    raw = decoder.capture_gpu(ids, torch.ones_like(ids))
    assert [tensor.shape for tensor in raw["k"]] == [(2, 3, 4), (2, 3, 4)]
    assert all(tensor.device == decoder.device for tensors in raw.values() for tensor in tensors)

    cache = RecordingCache()
    decoder.append_mapped_layer(cache, raw["k"][1], raw["v"][1], layer=1,
                                start_position=7)
    keys, values, layer = cache.updates[0]
    assert layer == 1
    assert keys.shape == values.shape == (2, 2, 3, 2)
    expected_keys = raw["k"][1].reshape(2, 3, 2, 2).transpose(1, 2)
    expected_values = raw["v"][1].reshape(2, 3, 2, 2).transpose(1, 2)
    torch.testing.assert_close(keys, expected_keys)
    torch.testing.assert_close(values, expected_values)


def test_source_cache_signature_detects_identity_shape_and_bytes() -> None:
    raw = {"k": [torch.zeros(2, 3, 4)], "v": [torch.ones(2, 3, 4)]}
    signature = latency.source_cache_signature(raw)
    assert signature["bytes"] == 2 * 2 * 3 * 4 * 4
    assert signature["shapes"]["k"] == [[2, 3, 4]]
    assert signature["data_ptrs"]["k"][0] == raw["k"][0].data_ptr()
    before = signature["content_sha256"]
    raw["k"][0][0, 0, 0] = 7
    after = latency.source_cache_signature(raw)
    assert after["data_ptrs"] == signature["data_ptrs"]
    assert after["content_sha256"] != before


def test_peak_wrapper_requires_in_run_baseline_and_reports_additional_memory() -> None:
    cpu = torch.device("cpu")
    measured = latency.run_with_cuda_peak(
        lambda mark: (mark() or {"total_ms": 1.0}), (cpu,), cpu)
    assert measured["receiver_memory"]["additional_peak_allocated_bytes"] == 0
    with pytest.raises(RuntimeError, match="did not mark"):
        latency.run_with_cuda_peak(lambda _mark: {"total_ms": 1.0}, (cpu,), cpu)


def test_native_control_is_suffix_wide_and_gates_cache_lengths_and_logits() -> None:
    native = torch.tensor([[[5.0, 1.0], [1.0, 5.0]], [[4.0, 0.0], [0.0, 4.0]]])
    close = native + 0.01
    passed = latency.native_control_metrics(
        native, close, reconstructed_prefix_cache_length=4098,
        native_prefix_cache_length=4098, expected_prefix=4098,
        reconstructed_final_cache_length=4102, native_final_cache_length=4102,
        expected_final=4102)
    assert passed["passed"] is True
    assert passed["suffix_wide_exact_argmax"] is True

    wrong_suffix = close.clone()
    wrong_suffix[0, 1] = torch.tensor([8.0, 0.0])
    failed = latency.native_control_metrics(
        native, wrong_suffix, reconstructed_prefix_cache_length=4098,
        native_prefix_cache_length=4098, expected_prefix=4098,
        reconstructed_final_cache_length=4101, native_final_cache_length=4102,
        expected_final=4102)
    assert failed["passed"] is False
    assert failed["suffix_wide_exact_argmax"] is False


def test_checkpoint_identity_matches_weights_and_framing(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "weights.safetensors").write_bytes(b"weights")

    class Config:
        _name_or_path = "fixture"
        _commit_hash = "commit"
        model_type = "fixture"

    class Frozen:
        outer = SimpleNamespace(config=Config())
        layers = [object(), object()]
        kv_width = 4

    source, target = Frozen(), Frozen()
    framing = latency.ChatFraming((1, 2), (3,))
    identity = latency._model_identity(str(model_path), source)
    checkpoint = {"identity": {
        "sender": identity, "receiver": identity,
        "protocol": {"front": [1, 2], "back": [3], "plain_text": False,
                     "separator": "\n\n"},
    }}
    evidence = latency.validate_checkpoint_identity(
        checkpoint, str(model_path), str(model_path), source, target, framing,
        plain_text=False)
    assert evidence["matched"] is True
    checkpoint["identity"]["protocol"]["back"] = [9]
    with pytest.raises(ValueError, match="framing"):
        latency.validate_checkpoint_identity(
            checkpoint, str(model_path), str(model_path), source, target, framing,
            plain_text=False)
