"""CPU parity, provenance, repair-position and accounting gates."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[1] / "research" / "paper_replication"))
from benchmark_latency import FoldedBatchMapper, GPUDecoder
from heterofold import ChatFraming, OffsetAlignmentError, encode_with_offsets
from optimized_runtime import (
    OptimizedTable4Benchmark, RequestMapper, append_with_rope, encode_token_ids,
    fast_encode_with_offsets, repair_boundaries,
)


def make_mapper(dtype=torch.bfloat16):
    generator = torch.Generator().manual_seed(17)
    neighbors = [[0, 0, 1], [0, 1, 2], [1, 2, 2]]
    checkpoint = {
        "format": "heterofold-folded-v1",
        "geometry": {"source_layers": 3, "receiver_layers": 3,
                     "source_width": 4, "receiver_width": 4},
        "neighbors": neighbors,
        "maps": {kind: [{"rms": torch.tensor(1.7),
                          "affine": torch.randn(12, 4, generator=generator),
                          "bias": torch.randn(4, generator=generator)}
                         for _ in neighbors] for kind in ("k", "v")},
    }
    return FoldedBatchMapper(checkpoint, torch.device("cpu"), dtype)


class RecordingCache:
    def __init__(self, prefix):
        self.prefix = prefix.clone()
        self.updates = []

    def update(self, keys, values, layer):
        self.updates.append((keys.clone(), values.clone(), layer))


class ToyTarget:
    def __init__(self):
        self.device = torch.device("cpu")
        self.dtype = torch.bfloat16
        self.kv_width, self.kv_heads, self.head_dim = 4, 2, 2
        self.layers = [SimpleNamespace(self_attn=SimpleNamespace(k_norm=nn.RMSNorm(2, dtype=self.dtype)))
                       for _ in range(3)]
        self.rope_calls = 0
        self.positions = []
        self.last_ids = None

    def _rope(self, length, positions, batch):
        self.rope_calls += 1
        self.positions.append(positions.clone())
        angles = positions[..., None].expand(batch, length, 2).float() * .1
        return angles.cos().to(self.dtype), angles.sin().to(self.dtype)

    def prefix_cache(self, ids):
        self.last_prefix = ids.clone()
        return RecordingCache(ids)

    def first_logits(self, ids, cache=None):
        self.last_ids = ids.clone()
        return torch.zeros(ids.shape[0], 1, 10)


class Tokenizer:
    def __init__(self):
        self.calls = []
        self.offset_calls = []
        self.decode_calls = []

    def __call__(self, text, **kwargs):
        self.calls.append(text)
        assert kwargs.get("add_special_tokens") is False
        result = {"input_ids": [ord(char) for char in text]}
        if kwargs.get("return_offsets_mapping"):
            self.offset_calls.append(text)
            result["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return result

    def decode(self, ids, **kwargs):
        self.decode_calls.append(list(ids))
        return "".join(chr(i) for i in ids)


class ToySource:
    device = torch.device("cpu")
    kv_width = 4
    layers = [None] * 3

    def capture_gpu(self, ids, mask):
        self.last_ids = ids.clone()
        return {kind: [ids[..., None].expand(-1, -1, 4).to(torch.bfloat16) + layer
                       for layer in range(3)] for kind in ("k", "v")}


def make_benchmark():
    return OptimizedTable4Benchmark(ToySource(), ToyTarget(), make_mapper(),
                                    Tokenizer(), Tokenizer(), ChatFraming((1, 2), (3,)))


def rows():
    return [{"text": "abcdefgh", "question": "Q"},
            {"text": "ijklmnop", "question": "Q"}]


def test_reused_gathers_preserve_bf16_map_bits_and_evict_last_use():
    mapper = make_mapper()
    raw = {kind: [torch.randn(2, 8, 4).bfloat16() for _ in range(3)] for kind in ("k", "v")}
    alignment = torch.tensor([[0, 0, 3, 7], [7, 5, 2, 1]])
    request = RequestMapper(mapper, raw, alignment)
    for layer in range(3):
        for kind in ("k", "v"):
            actual = request.map_layer(layer, kind)
            expected = mapper.map_layer(raw, alignment, layer, kind)
            assert torch.equal(actual, expected)
        if layer == 1:
            assert all(source != 0 for _, source in request.gathered)
    assert request.gathered == {}
    assert request.gather_count == 6  # one per unique source layer and K/V kind
    assert request.peak_entries <= 6


def test_shared_rope_cache_values_match_original_decoder_bitwise():
    target = ToyTarget()
    k, v = torch.randn(2, 5, 4).bfloat16(), torch.randn(2, 5, 4).bfloat16()
    original, reused = RecordingCache(torch.empty(2, 0)), RecordingCache(torch.empty(2, 0))
    positions = torch.arange(7, 12)[None].expand(2, -1)
    cos, sin = target._rope(5, positions, 2)
    for layer in range(3):
        GPUDecoder.append_mapped_layer(target, original, k, v, layer, 7)
        append_with_rope(target, reused, k, v, layer, cos, sin)
    for reference, actual in zip(original.updates, reused.updates, strict=True):
        assert reference[2] == actual[2]
        assert torch.equal(reference[0], actual[0])
        assert torch.equal(reference[1], actual[1])


def test_prepare_retains_source_metadata_without_receiver_work():
    benchmark = make_benchmark()
    raw, metadata = benchmark.prepare_source(rows())
    assert benchmark.receiver_tokenizer.calls == []
    assert metadata["source_offsets"] == [[(i, i + 1) for i in range(8)]] * 2
    assert metadata["source_ids"][0] == list(map(ord, "abcdefgh"))
    assert set(raw) == {"k", "v"}
    assert metadata["source_offsets_retained_at_capture"]


def test_transfer_rejects_changed_or_reordered_text_and_bare_cache():
    benchmark = make_benchmark()
    raw, _ = benchmark.prepare_source(rows())
    changed = rows()
    changed[0]["text"] = "ABCDEFGH"
    for invalid in (changed, list(reversed(rows()))):
        with pytest.raises(ValueError, match="hash mismatch"):
            benchmark.build_transfer_cache(invalid, raw)
    with pytest.raises(ValueError, match="producer tokenization"):
        benchmark.build_transfer_cache(rows(), dict(raw))
    raw["k"][0] = raw["k"][0][:, :-1]
    with pytest.raises(ValueError, match="geometry mismatch"):
        benchmark.build_transfer_cache(rows(), raw)


@pytest.mark.parametrize("anchor,replay,expected", [(0, 0, (0, 0)), (2, 3, (2, 3)),
                                                    (7, 7, (7, 1)), (99, 99, (8, 0)),
                                                    (0, 99, (0, 8))])
def test_repair_covers_context_once_with_correct_positions_and_token_accounting(anchor, replay, expected):
    benchmark = make_benchmark()
    raw, _ = benchmark.prepare_source(rows())
    source_calls = list(benchmark.source_tokenizer.calls)
    cache, suffix, detail = benchmark.build_transfer_cache(
        rows(), raw, anchor_tokens=anchor, replay_tokens=replay)
    assert benchmark.source_tokenizer.calls == source_calls
    a, r = expected
    end = 8 - r
    assert cache.prefix[0].tolist() == [1, 2] + list(map(ord, "abcdefgh"[:a]))
    assert suffix[0].tolist() == list(map(ord, "abcdefgh"[end:] + "\n\nQ")) + [3]
    metadata = detail["metadata"]
    assert (metadata["anchor_tokens"], metadata["replay_tokens"]) == expected
    assert metadata["receiver_context_prefill_tokens"] == a + r
    assert metadata["mapped_context_tokens"] + a + r == 8
    assert metadata["target_native_tokens_total"] == 2 + a + r + 4
    assert metadata["cache_prefix_tokens"] == 2 + end
    assert set(detail["stages"]) == {"tokenization_alignment_ms", "source_to_target_payload_ms",
                                      "mapping_cache_construction_ms"}
    assert all(value >= 0 for value in detail["stages"].values())
    if end > a:
        assert benchmark.target.rope_calls == 1
        assert benchmark.target.positions[0][0].tolist() == list(range(2 + a, 2 + end))
        assert all(item[0].shape[2] == end - a for item in cache.updates)
    else:
        assert benchmark.target.rope_calls == 0
        assert cache.updates == []
        assert metadata["payload_bytes"] == 0


@pytest.mark.parametrize("anchor,replay", [(-1, 0), (0, -1), (True, 0), (1.5, 0)])
def test_repair_rejects_invalid_counts(anchor, replay):
    with pytest.raises(ValueError, match="nonnegative integers"):
        repair_boundaries(8, anchor, replay)


def test_native_never_calls_source_tokenizer_and_charges_full_receiver_input():
    benchmark = make_benchmark()
    result = benchmark.native_once(rows())
    assert benchmark.source_tokenizer.calls == []
    assert benchmark.target.last_ids[0].tolist() == [1, 2] + list(map(ord, "abcdefgh\n\nQ")) + [3]
    assert set(result["stages"]) == {"tokenization_template_ms", "native_prefill_to_first_logit_ms"}
    assert result["total_ms"] == sum(result["stages"].values())


def test_fresh_source_total_includes_capture_repair_and_suffix_stages():
    benchmark = make_benchmark()
    marks = []
    result = benchmark.fresh_source_once(rows(), lambda: marks.append(True),
                                         anchor_tokens=2, replay_tokens=3)
    assert marks == [True]
    assert len(benchmark.source_tokenizer.calls) == 2
    assert result["metadata"]["receiver_context_prefill_tokens"] == 5
    assert "fresh_source_tokenization_prefill_ms" in result["stages"]
    assert "receiver_question_to_first_logit_ms" in result["stages"]
    assert result["total_ms"] == sum(result["stages"].values())


def test_real_decoder_cache_and_logits_match_reference_and_full_repair_native():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(23)
    config = LlamaConfig(vocab_size=128, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=2, max_position_embeddings=128)
    config._attn_implementation = "eager"
    source = GPUDecoder(LlamaForCausalLM(config))
    target = GPUDecoder(LlamaForCausalLM(config))
    benchmark = OptimizedTable4Benchmark(source, target, make_mapper(torch.float32),
                                         Tokenizer(), Tokenizer(), ChatFraming((1, 2), (3,)))
    batch = rows()
    raw, _ = benchmark.prepare_source(batch)
    actual_cache, suffix, _ = benchmark.build_transfer_cache(batch, raw)
    reference_cache = target.prefix_cache(torch.tensor([[1, 2]] * 2))
    alignment = torch.arange(8)[None].expand(2, -1)
    for layer in range(3):
        k = benchmark.mapper.map_layer(raw, alignment, layer, "k")
        v = benchmark.mapper.map_layer(raw, alignment, layer, "v")
        target.append_mapped_layer(reference_cache, k, v, layer, 2)
    assert actual_cache.get_seq_length() == reference_cache.get_seq_length() == 10
    for actual, expected in zip(actual_cache.layers, reference_cache.layers, strict=True):
        assert torch.equal(actual.keys, expected.keys)
        assert torch.equal(actual.values, expected.values)
    assert torch.equal(target.first_logits(suffix, actual_cache),
                       target.first_logits(suffix, reference_cache))

    # Both full anchor and full replay reduce to ordinary split native prefill.
    full = torch.tensor([[1, 2] + list(map(ord, row["text"] + "\n\nQ")) + [3]
                         for row in batch])
    native = target.first_logits(full)
    for anchor, replay in ((8, 0), (0, 8)):
        cache, repair_suffix, details = benchmark.build_transfer_cache(
            batch, raw, anchor_tokens=anchor, replay_tokens=replay)
        repaired = target.first_logits(repair_suffix, cache)
        torch.testing.assert_close(repaired, native, atol=1e-6, rtol=1e-5)
        assert details["metadata"]["mapped_context_tokens"] == 0
        assert cache.get_seq_length() == full.shape[1]


class FakeTekken:
    def __init__(self):
        self.encode_calls = []
        self.piece_calls = 0

    def encode(self, text, *, bos, eos):
        self.encode_calls.append((text, bos, eos))
        return list(text.encode("utf-8"))

    def id_to_byte_piece(self, token):
        self.piece_calls += 1
        return bytes([token])


class TekkenOnlyTokenizer:
    def __init__(self):
        self.raw = FakeTekken()
        self.tokenizer = SimpleNamespace(instruct_tokenizer=SimpleNamespace(tokenizer=self.raw))
        self.requests = []

    def __call__(self, text, **kwargs):
        self.requests.append(kwargs)
        raise NotImplementedError("use underlying Tekken encoding")


@pytest.mark.parametrize("text", ["ASCII text\nQuestion?", "café 中 🧪 e\u0301\n\n¿qué?"])
@pytest.mark.parametrize("factory", [Tokenizer, TekkenOnlyTokenizer])
def test_native_token_ids_match_offset_encoder_ascii_unicode_without_offset_work(text, factory):
    tokenizer = factory()
    reference, _ = encode_with_offsets(tokenizer, text)
    if isinstance(tokenizer, Tokenizer):
        tokenizer.offset_calls.clear()
        tokenizer.decode_calls.clear()
    else:
        tokenizer.requests.clear()
        tokenizer.raw.piece_calls = 0
    assert encode_token_ids(tokenizer, text) == reference
    if isinstance(tokenizer, Tokenizer):
        assert tokenizer.offset_calls == []
        assert tokenizer.decode_calls == []
    else:
        assert tokenizer.raw.piece_calls == 0
        assert all(not request.get("return_offsets_mapping") for request in tokenizer.requests)
        assert tokenizer.raw.encode_calls[-1] == (text, False, False)


@pytest.mark.parametrize("factory", [Tokenizer, TekkenOnlyTokenizer])
def test_native_tokenization_preserves_unicode_partitions_and_chat_without_source_work(factory):
    benchmark = make_benchmark()
    benchmark.receiver_tokenizer = factory()
    batch = [{"text": "café 中 🧪 e\u0301", "question": "What changed? ¿Por qué?"}]
    original = benchmark._receiver_tokens(batch)
    expected = ([1, 2] + original["receiver_ids"][0] + original["suffix_ids"][0])
    tokenizer = benchmark.receiver_tokenizer
    if isinstance(tokenizer, Tokenizer):
        tokenizer.calls.clear()
        tokenizer.offset_calls.clear()
        tokenizer.decode_calls.clear()
    else:
        tokenizer.requests.clear()
        tokenizer.raw.encode_calls.clear()
        tokenizer.raw.piece_calls = 0
    benchmark.native_once(batch)
    assert benchmark.target.last_ids[0].tolist() == expected
    assert benchmark.source_tokenizer.calls == []
    expected_partitions = [batch[0]["text"], "\n\n" + batch[0]["question"]]
    if isinstance(tokenizer, Tokenizer):
        assert tokenizer.calls == expected_partitions
        assert tokenizer.offset_calls == tokenizer.decode_calls == []
    else:
        assert [call[0] for call in tokenizer.raw.encode_calls] == expected_partitions
        assert tokenizer.raw.piece_calls == 0
        assert all(not request.get("return_offsets_mapping") for request in tokenizer.requests)


@pytest.mark.parametrize("batch,match", [
    ([], "empty receiver batch"),
    ([{"text": "a", "question": "q"}, {"text": "ab", "question": "q"}], "article lengths"),
    ([{"text": "ab", "question": "q"}, {"text": "cd", "question": "qq"}], "suffix lengths"),
])
def test_native_ids_only_path_retains_batch_shape_guards(batch, match):
    with pytest.raises(ValueError, match=match):
        make_benchmark().native_once(batch)


class PartitionedTekken:
    """Explicit byte partitions, including pieces splitting code points."""

    def __init__(self, text, pieces):
        self.text = text
        self.pieces = list(dict.fromkeys(pieces))
        self.ids = [self.pieces.index(piece) for piece in pieces]
        self.piece_calls = 0

    def encode(self, text, *, bos, eos):
        assert text == self.text
        assert bos is False and eos is False
        return self.ids

    def id_to_byte_piece(self, token):
        self.piece_calls += 1
        return self.pieces[token]


def partitioned_tokenizer(text, pieces):
    tokenizer = TekkenOnlyTokenizer()
    tokenizer.raw = PartitionedTekken(text, pieces)
    tokenizer.tokenizer.instruct_tokenizer.tokenizer = tokenizer.raw
    return tokenizer


def all_byte_partitions(payload):
    if not payload:
        yield []
        return
    for mask in range(1 << (len(payload) - 1)):
        boundaries = [0] + [index for index in range(1, len(payload)) if mask & (1 << (index - 1))]
        boundaries.append(len(payload))
        yield [payload[start:end] for start, end in zip(boundaries[:-1], boundaries[1:])]


@pytest.mark.parametrize("text", ["", "abc", "\x00\na", "é", "中", "🧪", "e\u0301", "aé中🧪"])
def test_fast_offsets_match_reference_for_every_utf8_token_partition(text):
    for pieces in all_byte_partitions(text.encode("utf-8")):
        tokenizer = partitioned_tokenizer(text, pieces)
        expected = encode_with_offsets(tokenizer, text)
        actual = fast_encode_with_offsets(tokenizer, text)
        assert actual == expected, pieces
        assert all(isinstance(point, int) for span in actual[1] for point in span)
        if actual[1]:
            assert actual[1][-1][1] == len(text)


def test_fast_offsets_preserve_zero_width_split_unicode_and_empty_pieces():
    text = "é🧪"
    pieces = [bytes([octet]) for octet in text.encode("utf-8")]
    tokenizer = partitioned_tokenizer(text, pieces)
    assert fast_encode_with_offsets(tokenizer, text)[1] == [
        (0, 0), (0, 1), (1, 1), (1, 1), (1, 1), (1, 2)]
    for text, pieces in [("", [b"", b""]), ("é", [b"", b"\xc3", b"", b"\xa9", b""])]:
        tokenizer = partitioned_tokenizer(text, pieces)
        assert fast_encode_with_offsets(tokenizer, text) == encode_with_offsets(tokenizer, text)


def test_fast_offsets_cache_repeated_vocabulary_pieces_across_requests():
    tokenizer = TekkenOnlyTokenizer()
    text = "Repeated café 🧪. " * 100
    expected = encode_with_offsets(tokenizer, text)
    tokenizer.raw.piece_calls = 0
    assert fast_encode_with_offsets(tokenizer, text) == expected
    unique_pieces = len(set(text.encode("utf-8")))
    assert tokenizer.raw.piece_calls == unique_pieces
    assert fast_encode_with_offsets(tokenizer, text) == expected
    assert tokenizer.raw.piece_calls == unique_pieces


def test_fast_offsets_do_not_reuse_pieces_after_backend_replacement():
    tokenizer = partitioned_tokenizer("ab", [b"a", b"b"])
    assert fast_encode_with_offsets(tokenizer, "ab") == ([0, 1], [(0, 1), (1, 2)])
    tokenizer.raw = PartitionedTekken("ab", [b"ab", b""])
    tokenizer.tokenizer.instruct_tokenizer.tokenizer = tokenizer.raw
    assert fast_encode_with_offsets(tokenizer, "ab") == ([0, 1], [(0, 2), (2, 2)])


@pytest.mark.parametrize("text,pieces", [("é", [b"wrong"]), ("a", []), ("", [b"extra"])])
def test_fast_offsets_reject_invalid_byte_roundtrip_like_reference(text, pieces):
    tokenizer = partitioned_tokenizer(text, pieces)
    for encoder in (encode_with_offsets, fast_encode_with_offsets):
        with pytest.raises(OffsetAlignmentError, match="do not reproduce input bytes"):
            encoder(tokenizer, text)


@pytest.mark.parametrize("piece", ["not bytes", None])
def test_fast_offsets_reject_nonbyte_piece_like_reference(piece):
    tokenizer = partitioned_tokenizer("a", [piece])
    for encoder in (encode_with_offsets, fast_encode_with_offsets):
        with pytest.raises(OffsetAlignmentError, match="pieces must be bytes"):
            encoder(tokenizer, "a")


def test_fast_offsets_preserve_hf_offset_and_roundtrip_validation():
    tokenizer = Tokenizer()
    text = "HF café 中 🧪"
    expected = encode_with_offsets(tokenizer, text)
    tokenizer.offset_calls.clear()
    tokenizer.decode_calls.clear()
    assert fast_encode_with_offsets(tokenizer, text) == expected
    assert tokenizer.offset_calls == [text]
    assert len(tokenizer.decode_calls) == 1


def test_fast_offsets_bound_backend_and_piece_cache_growth(monkeypatch):
    import optimized_runtime as runtime
    monkeypatch.setattr(runtime, "_TEKKEN_PIECE_CACHES", runtime.OrderedDict())
    monkeypatch.setattr(runtime, "_MAX_CACHED_PIECES", 2)
    for text in ("abc", "def", "ghi"):
        tokenizer = TekkenOnlyTokenizer()
        assert fast_encode_with_offsets(tokenizer, text) == encode_with_offsets(tokenizer, text)
    assert len(runtime._TEKKEN_PIECE_CACHES) == 2
    assert all(len(cache) == 2 for backend, cache in runtime._TEKKEN_PIECE_CACHES.values())
