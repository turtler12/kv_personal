from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


DEMO = Path(__file__).parents[1]
sys.path.insert(0, str(DEMO))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, DEMO / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


engine_module = _load("onetriangle_chat_test_engine", "engine.py")
transfer_module = _load("onetriangle_chat_test_transfer", "kv_transfer.py")
sys.modules.setdefault("kv_transfer", transfer_module)
decode_module = _load("onetriangle_chat_test_decode", "decode.py")


class TinyChatTokenizer:
    eos_token_id = 0

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return [1 + (ord(character) % 126) for character in text]

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
        return_tensors,
        enable_thinking=False,
    ):
        assert tokenize and add_generation_prompt and return_tensors is None
        assert enable_thinking is False
        wire = "".join(f"<{item['role']}>{item['content']}" for item in messages)
        wire += "<assistant>"
        return [1 + (ord(character) % 126) for character in wire]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces=False):
        del skip_special_tokens, clean_up_tokenization_spaces
        return " ".join(str(token) for token in ids)

    def get_vocab(self):
        return {str(index): index for index in range(128)}


def _runtime(alias: str, seed: int):
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        eos_token_id=0,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(config).eval()
    spec = engine_module.ModelSpec(alias, f"tiny/{alias}", str(seed) * 40, "cpu")
    return engine_module._Runtime(
        spec, TinyChatTokenizer(), model, torch.device("cpu"), torch.float32
    )


def _engine(*, mapped: bool = True):
    source = _runtime("source", 1)
    target = _runtime("target", 2)
    specs = {"source": source.spec, "target": target.spec}
    paths = {("source", "target"): "/tmp/fake.pt"} if mapped else {}
    engine = engine_module.TransferEngine(
        specs=specs,
        runtimes={"source": source, "target": target},
        mapper_paths=paths,
        dtype="float32",
        max_context_tokens=256,
        max_total_cache_bytes=8 * 1024**2,
    )
    if mapped:

        class IdentityPacked:
            def map(self, pairs):
                return tuple((key.clone(), value.clone()) for key, value in pairs)

        engine._mappers[("source", "target")] = engine_module._MapperRuntime(
            "source",
            "target",
            Path("/tmp/fake.pt"),
            None,
            IdentityPacked(),
            "0" * 64,
            "test-identity",
            {},
        )
    return engine


def _request(**overrides):
    request = {
        "model": "target",
        "messages": [{"role": "user", "content": "hello"}],
        "mode": "normal",
        "max_tokens": 3,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "seed": 0,
    }
    request.update(overrides)
    return request


def test_native_prefix_reinjection_matches_full_prompt_logits():
    runtime = _runtime("target", 7)
    ids = [4, 9, 2, 17, 8]
    full = decode_module.initial_target_forward(runtime, ids, prefix_pairs=None)
    prefix = transfer_module.prefill_prefix(runtime, ids[:-1])
    reinjected = decode_module.initial_target_forward(runtime, ids, prefix_pairs=prefix)
    torch.testing.assert_close(
        full.logits[:, -1].float(),
        reinjected.logits[:, -1].float(),
        rtol=1e-5,
        atol=1e-5,
    )


def test_teacher_forced_logits_match_after_native_reinjection():
    runtime = _runtime("target", 11)
    ids = [4, 9, 2, 17, 8]
    continuation = [3, 12, 6]
    native = decode_module.teacher_forced_logits(runtime, ids, continuation)
    prefix = transfer_module.prefill_prefix(runtime, ids[:-1])
    reinjected = decode_module.teacher_forced_logits(
        runtime, ids, continuation, injected_pairs=prefix
    )
    torch.testing.assert_close(native.float(), reinjected.float(), rtol=1e-5, atol=1e-5)


def test_explicit_semantic_suffix_boundary_matches_native_full_prompt():
    runtime = _runtime("target", 13)
    ids = [4, 9, 2, 17, 8, 21]
    prefix_length = 2
    full = decode_module.initial_target_forward(runtime, ids, prefix_pairs=None)
    prefix = transfer_module.prefill_prefix(runtime, ids[:prefix_length])
    observed = []

    def observe(_model, _args, kwargs):
        observed.append(
            {
                "input_ids": kwargs["input_ids"].tolist(),
                "positions": kwargs["cache_position"].tolist(),
                "position_ids": kwargs["position_ids"].tolist(),
                "mask_length": kwargs["attention_mask"].shape[-1],
                "cache_length": kwargs["past_key_values"].get_seq_length(),
            }
        )

    hook = runtime.model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        split = decode_module.initial_target_forward(
            runtime,
            ids,
            prefix_pairs=prefix,
            prefix_length=prefix_length,
        )
    finally:
        hook.remove()
    torch.testing.assert_close(
        full.logits[:, -1].float(), split.logits[:, -1].float(), rtol=1e-5, atol=1e-5
    )
    assert observed == [
        {
            "input_ids": [ids[prefix_length:]],
            "positions": list(range(prefix_length, len(ids))),
            "position_ids": [list(range(prefix_length, len(ids)))],
            "mask_length": len(ids),
            "cache_length": prefix_length,
        }
    ]


def test_explicit_prefix_length_validates_cache_and_arguments():
    runtime = _runtime("target", 14)
    ids = [4, 9, 2, 17]
    prefix = transfer_module.prefill_prefix(runtime, ids[:2])
    with pytest.raises(ValueError, match="prefix_length requires"):
        decode_module.initial_target_forward(
            runtime, ids, prefix_pairs=None, prefix_length=2
        )
    for invalid in (True, -1, len(ids)):
        with pytest.raises(ValueError, match="prefix_length"):
            decode_module.initial_target_forward(
                runtime, ids, prefix_pairs=prefix, prefix_length=invalid
            )
    with pytest.raises(ValueError, match="sequence length"):
        decode_module.initial_target_forward(
            runtime, ids, prefix_pairs=prefix, prefix_length=1
        )


def test_generation_after_semantic_suffix_starts_at_full_prompt_length():
    runtime = _runtime("target", 15)
    ids = [4, 9, 2, 17, 8]
    prefix_length = 2
    prefix = transfer_module.prefill_prefix(runtime, ids[:prefix_length])
    observed_positions = []

    def observe(_model, _args, kwargs):
        observed_positions.append(kwargs["cache_position"].tolist())

    hook = runtime.model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        result = decode_module.generate_tokens(
            runtime,
            ids,
            max_tokens=2,
            sampling={
                "mode": "greedy",
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "seed": None,
            },
            select_token=lambda logits, _sampling, _generator: int(
                logits.argmax().item()
            ),
            eos_ids=set(),
            injected_pairs=prefix,
            prefix_length=prefix_length,
        )
    finally:
        hook.remove()
    assert len(result.token_ids) == 2
    assert observed_positions == [
        list(range(prefix_length, len(ids))),
        [len(ids)],
    ]


def test_teacher_forced_explicit_boundary_matches_native():
    runtime = _runtime("target", 16)
    ids = [4, 9, 2, 17, 8]
    continuation = [3, 12, 6]
    prefix_length = 2
    native = decode_module.teacher_forced_logits(runtime, ids, continuation)
    prefix = transfer_module.prefill_prefix(runtime, ids[:prefix_length])
    split = decode_module.teacher_forced_logits(
        runtime,
        ids,
        continuation,
        injected_pairs=prefix,
        prefix_length=prefix_length,
    )
    torch.testing.assert_close(native.float(), split.float(), rtol=1e-5, atol=1e-5)


def test_mapped_boundary_is_one_token_and_normal_never_calls_source():
    engine = _engine()
    source_calls = []
    hook = engine._runtimes["source"].model.register_forward_pre_hook(
        lambda _module, args, kwargs: source_calls.append(
            kwargs.get("input_ids", args[0] if args else None).shape[-1]
        ),
        with_kwargs=True,
    )
    try:
        normal = engine.generate_chat(_request(mode="normal"))
        assert source_calls == []
        mapped = engine.generate_chat(_request(mode="mapped"))
    finally:
        hook.remove()
    assert normal["target_forward_lengths"][0] == normal["prompt_tokens"]
    assert mapped["target_forward_lengths"] == [1, 1, 1]
    assert source_calls == [mapped["prompt_tokens"] - 1]
    assert engine.health()["sessions"] == 0


def test_request_local_sampling_repeats_and_does_not_change_global_rng():
    engine = _engine()
    request = _request(temperature=0.7, top_p=0.9, top_k=16, seed=42, max_tokens=5)
    state = torch.random.get_rng_state().clone()
    first = engine.generate_chat(request)
    second = engine.generate_chat(request)
    assert first["token_ids"] == second["token_ids"]
    assert torch.equal(state, torch.random.get_rng_state())


def test_eos_on_first_token_stops_after_one_forward():
    engine = _engine(mapped=False)
    target = engine._runtimes["target"].model
    with torch.no_grad():
        target.lm_head.weight.zero_()
    result = engine.generate_chat(_request(max_tokens=8))
    assert result["token_ids"] == [0]
    assert result["completion_tokens"] == 1
    assert result["finish_reason"] == "stop"
    assert result["target_forward_lengths"] == [result["prompt_tokens"]]


@pytest.mark.parametrize("max_tokens", [0, 4097, True, "2"])
def test_invalid_token_limits_fail_before_inference(max_tokens):
    engine = _engine()
    with pytest.raises(ValueError, match="max_tokens"):
        engine.generate_chat(_request(max_tokens=max_tokens))


def test_mapped_request_requires_one_source_edge():
    engine = _engine(mapped=False)
    with pytest.raises(ValueError, match="exactly one configured source edge"):
        engine.generate_chat(_request(mode="mapped"))


def test_prepare_chat_requires_mapper_and_completion_uses_public_adapter():
    no_mapper = _engine(mapped=False)
    assert no_mapper.ready is False
    with pytest.raises(RuntimeError, match="at least one configured mapper"):
        no_mapper.prepare_chat()

    engine = _engine()
    assert engine.prepare_chat()["loaded_mappers"] == ["source->target"]
    response = engine.chat_completion(_request(mode="normal", max_tokens=1))
    assert response["object"] == "chat.completion"
    assert response["model"] == "target"
    assert response["usage"]["completion_tokens"] == 1


def test_one_token_prompt_has_no_source_prefix(monkeypatch):
    engine = _engine()
    monkeypatch.setattr(engine_module, "_chat_prompt_ids", lambda *_: [9])
    with engine_module._trace_forward_lengths(
        engine._runtimes["source"].model
    ) as calls:
        result = engine.generate_chat(_request(mode="mapped", max_tokens=1))
    assert calls == []
    assert result["target_forward_lengths"] == [1]
    assert result["prompt_tokens"] == 1


def test_positions_masks_and_cache_lengths_advance_exactly_once():
    engine = _engine()
    observed = []

    def observe(_model, _args, kwargs):
        cache = kwargs.get("past_key_values")
        observed.append(
            {
                "position": kwargs["cache_position"].tolist(),
                "position_ids": kwargs["position_ids"].tolist(),
                "mask_length": kwargs["attention_mask"].shape[-1],
                "cache_length": cache.get_seq_length() if cache is not None else 0,
            }
        )

    hook = engine._runtimes["target"].model.register_forward_pre_hook(
        observe, with_kwargs=True
    )
    try:
        result = engine.generate_chat(_request(mode="mapped", max_tokens=3))
    finally:
        hook.remove()
    start = result["prompt_tokens"] - 1
    assert observed == [
        {
            "position": [position],
            "position_ids": [[position]],
            "mask_length": position + 1,
            "cache_length": position,
        }
        for position in range(start, start + len(result["token_ids"]))
    ]


def test_even_single_token_target_work_during_mapping_is_rejected():
    engine = _engine()
    target = engine._runtimes["target"].model

    def invalid_mapper(pairs):
        with torch.inference_mode():
            target(input_ids=torch.tensor([[9]]), use_cache=True)
        return pairs

    engine._mappers[("source", "target")].packed.map = invalid_mapper
    with pytest.raises(RuntimeError, match="during source prefill or cache mapping"):
        engine.generate_chat(_request(mode="mapped"))
    assert engine.health()["sessions"] == 0
    # An error does not retain a request or poison subsequent native inference.
    assert (
        engine.generate_chat(_request(mode="normal", max_tokens=1))["completion_tokens"]
        == 1
    )


@pytest.mark.parametrize("bad_length", [0, 2, 4])
def test_injected_cache_must_have_exactly_n_minus_one_tokens(bad_length):
    runtime = _runtime("target", 7)
    ids = [4, 9, 2, 17]
    prefix = transfer_module.prefill_prefix(runtime, [4, 9, 2, 17])
    malformed = tuple((k[:, :, :bad_length], v[:, :, :bad_length]) for k, v in prefix)
    with pytest.raises(ValueError, match="sequence length"):
        decode_module.initial_target_forward(runtime, ids, prefix_pairs=malformed)


def test_mixed_layer_lengths_and_wrong_dtype_fail_before_target_forward():
    runtime = _runtime("target", 7)
    ids = [4, 9, 2, 17]
    prefix = transfer_module.prefill_prefix(runtime, ids[:-1])
    malformed = (prefix[0], (prefix[1][0][:, :, :1], prefix[1][1][:, :, :1]))
    with engine_module._trace_forward_lengths(runtime.model) as calls:
        with pytest.raises(ValueError, match="sequence length"):
            decode_module.initial_target_forward(runtime, ids, prefix_pairs=malformed)
        with pytest.raises(ValueError, match="dtype"):
            decode_module.initial_target_forward(
                runtime,
                ids,
                prefix_pairs=tuple((k.double(), v.double()) for k, v in prefix),
            )
    assert calls == []


def test_wrong_v4_checkpoint_hash_never_becomes_ready(monkeypatch):
    engine = _engine()
    edge = ("qwen3-8b", "qwen3-32b")
    mapper = engine._mappers.pop(("source", "target"))
    engine._mappers[edge] = mapper
    engine._mapper_paths = {edge: Path("/tmp/already-loaded-test-checkpoint.pt")}
    monkeypatch.setenv("ONETRIANGLE_CHAT_MAPPER_SHA256", "a" * 64)
    with pytest.raises(ValueError, match="approved checkpoint"):
        engine.prepare_chat()
    assert engine.ready is False
    assert engine.health()["ready"] is False
    assert "approved checkpoint" in engine.health()["error"]


def test_excessive_top_k_fails_before_model_work():
    engine = _engine()
    with engine_module._trace_forward_lengths(
        engine._runtimes["source"].model
    ) as source_calls:
        with engine_module._trace_forward_lengths(
            engine._runtimes["target"].model
        ) as target_calls:
            with pytest.raises(ValueError, match="vocabulary size"):
                engine.generate_chat(
                    _request(mode="mapped", temperature=0.5, top_k=129)
                )
    assert source_calls == target_calls == []


def test_context_contract_uses_exact_legacy_wire_in_both_modes():
    engine = _engine()
    request = _request(context="The owner is Ana.", mode="normal", max_tokens=2)
    target = engine._runtimes["target"]
    prefix = engine_module._canonical_context_ids(target.tokenizer, request["context"])
    suffix, _ = engine_module._decode_suffix_ids(
        target.tokenizer, "hello", thinking=False, close_thinking=True
    )
    seen = []
    hook = target.model.register_forward_pre_hook(
        lambda _m, _a, kw: seen.append(kw["input_ids"][0].tolist()), with_kwargs=True
    )
    try:
        with engine_module._trace_forward_lengths(engine._runtimes["source"].model) as calls:
            normal = engine.generate_chat(request)
        assert calls == []
        assert seen[0] == prefix + suffix
        seen.clear()
        mapped = engine.generate_chat({**request, "mode": "mapped"})
        assert seen[0] == suffix
    finally:
        hook.remove()
    assert normal["prompt_tokens"] == mapped["prompt_tokens"] == len(prefix) + len(suffix)
    assert normal["saved_target_prefill_tokens"] == 0
    assert mapped["saved_target_prefill_tokens"] == len(prefix)
    assert mapped["target_prompt_tokens"] == len(suffix)
    assert mapped["target_forward_lengths"][0] == len(suffix)
    assert all(n == 1 for n in mapped["target_forward_lengths"][1:])
    assert mapped["prompt_profile"] == "v4_context_query"
    assert mapped["prefill_boundary"] == "context"
    assert engine.health()["sessions"] == 0


def test_context_contract_rejects_history_before_forwards():
    engine = _engine()
    with engine_module._trace_forward_lengths(engine._runtimes["target"].model) as calls:
        with pytest.raises(ValueError, match="exactly one user query"):
            engine.generate_chat(_request(context="facts", messages=[
                {"role": "system", "content": "Brief"}, {"role": "user", "content": "Who?"}
            ]))
    assert calls == []
