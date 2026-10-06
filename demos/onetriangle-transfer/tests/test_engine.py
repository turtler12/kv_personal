from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


ENGINE_PATH = Path(__file__).parents[1] / "engine.py"
SPEC = importlib.util.spec_from_file_location(
    "onetriangle_transfer_engine", ENGINE_PATH
)
assert SPEC and SPEC.loader
engine_module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = engine_module
SPEC.loader.exec_module(engine_module)
sys.path.insert(0, str(ENGINE_PATH.parent))
ModelSpec = engine_module.ModelSpec
TransferEngine = engine_module.TransferEngine
Runtime = engine_module._Runtime
MapperRuntime = engine_module._MapperRuntime


class CharTokenizer:
    eos_token_id = 255

    def __init__(self) -> None:
        self.encoded: list[str] = []

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        self.encoded.append(text)
        return [ord(character) for character in text]

    def decode(
        self,
        ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        del skip_special_tokens, clean_up_tokenization_spaces
        return "".join(chr(token) for token in ids)

    def get_vocab(self) -> dict[str, int]:
        return {chr(index): index for index in range(256)}


def _runtime(alias: str, seed: int, *, layers: int = 2) -> Runtime:
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
        eos_token_id=255,
    )
    model = Qwen3ForCausalLM(config).eval()
    spec = ModelSpec(
        alias,
        f"tiny/{alias}",
        str(seed) * 40,
        "cpu",
        thinking=alias == "qwen3-thinking",
    )
    return Runtime(spec, CharTokenizer(), model, torch.device("cpu"), torch.float32)


@pytest.fixture()
def engine() -> TransferEngine:
    runtimes = {
        "qwen3-instruct": _runtime("qwen3-instruct", 1),
        "qwen3-thinking": _runtime("qwen3-thinking", 2),
    }
    specs = {alias: runtime.spec for alias, runtime in runtimes.items()}
    return TransferEngine(
        specs=specs,
        runtimes=runtimes,
        dtype="float32",
        max_context_tokens=512,
        max_sessions=12,
        max_total_cache_bytes=8 * 1024**2,
    )


def test_constructor_is_lazy_and_reports_pinned_models() -> None:
    engine = TransferEngine()
    assert engine.health() == {
        "status": "idle",
        "ready": False,
        "error": None,
        "loaded_models": [],
        "sessions": 0,
        "cache_bytes": 0,
        "loaded_mappers": [],
        "telemetry": {
            alias: {
                "prefill_tokens": 0,
                "transfer_native_tokens": 0,
                "transfer_refresh_tokens": 0,
                "decode_forward_tokens": 0,
            }
            for alias in ("qwen3-8b", "qwen3-32b")
        },
    }
    models = engine.models()["models"]
    assert [item["alias"] for item in models] == ["qwen3-8b", "qwen3-32b"]
    assert models[1]["device_map"]["model.layers.32"] == 2
    assert all(len(item["revision"]) == 40 for item in models)


def test_prefill_direct_transfer_and_repeatable_decode(engine: TransferEngine) -> None:
    prefill = engine.prefill("qwen3-instruct", "shared facts")
    assert prefill["context_tokens"] > 0
    assert prefill["cache_bytes"] > 0
    source = engine._sessions[prefill["id"]]
    original = tuple(pair[0].clone() for pair in source.pairs)

    handoff = engine.transfer(prefill["id"], "qwen3-thinking")
    assert handoff["source_id"] == prefill["id"]
    assert handoff["mode"] == "direct"
    assert handoff["approximate"] is True
    assert handoff["refreshed_tokens"] == 0

    first = engine.decode(handoff["id"], "What matters?", max_new_tokens=3)
    second = engine.decode(handoff["id"], "What matters?", max_new_tokens=3)
    explicit_greedy = engine.decode(
        handoff["id"],
        "What matters?",
        max_new_tokens=3,
        temperature=0,
        top_p=0.5,
        top_k=1,
        seed=99,
    )
    assert first["text"] == second["text"]
    assert first["generated_tokens"] == second["generated_tokens"]
    assert first["generation_token_ids"] == explicit_greedy["generation_token_ids"]
    assert (
        first["sampling_policy"]
        == explicit_greedy["sampling_policy"]
        == {
            "mode": "greedy",
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "seed": None,
        }
    )
    assert first["cache_tokens"] == prefill["context_tokens"]
    assert first["approximate"] is True
    assert first["decode_ms"] >= first["prepare_ms"]
    assert first["first_token_ms"] >= first["prepare_ms"]
    expected_suffix = [
        ord(character)
        for character in (
            "\n\nWhat matters?<|im_end|>\n<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )
    ]
    assert first["suffix_token_ids"] == expected_suffix
    assert first["suffix_token_sha256"] == engine_module._token_hash(expected_suffix)
    assert first["target_forward_lengths"][0] == len(expected_suffix)
    for before, after in zip(original, source.pairs, strict=True):
        assert torch.equal(before, after[0])


def test_seeded_sampling_is_order_independent_and_cache_immutable(
    engine: TransferEngine,
) -> None:
    cache = engine.prefill("qwen3-thinking", "sampled shared facts")
    session = engine._sessions[cache["id"]]
    original = tuple((key.clone(), value.clone()) for key, value in session.pairs)
    settings = {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 7,
    }
    global_rng = torch.random.get_rng_state().clone()
    first = engine.decode(cache["id"], "What matters?", max_new_tokens=8, **settings)
    engine.decode(
        cache["id"],
        "What matters?",
        max_new_tokens=8,
        temperature=0.9,
        top_p=0.8,
        top_k=8,
        seed=91,
    )
    repeated = engine.decode(cache["id"], "What matters?", max_new_tokens=8, **settings)
    assert first["generation_token_ids"] == repeated["generation_token_ids"]
    assert torch.equal(global_rng, torch.random.get_rng_state())
    assert first["sampling_policy"] == {
        "mode": "sample",
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 7,
    }
    for (before_key, before_value), (after_key, after_value) in zip(
        original, session.pairs, strict=True
    ):
        assert torch.equal(before_key, after_key)
        assert torch.equal(before_value, after_value)


def test_top_k_one_sampling_matches_argmax(engine: TransferEngine) -> None:
    cache = engine.prefill("qwen3-instruct", "top k facts")
    greedy = engine.decode(cache["id"], "Answer", max_new_tokens=8)
    sampled = engine.decode(
        cache["id"],
        "Answer",
        max_new_tokens=8,
        temperature=0.6,
        top_p=0.95,
        top_k=1,
        seed=123,
    )
    assert sampled["generation_token_ids"] == greedy["generation_token_ids"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"temperature": True}, "temperature"),
        ({"temperature": float("inf")}, "temperature"),
        ({"temperature": -0.1}, "temperature"),
        ({"top_p": True}, "top_p"),
        ({"top_p": 0}, "top_p"),
        ({"top_p": float("nan")}, "top_p"),
        ({"top_k": True}, "top_k"),
        ({"top_k": -1}, "top_k"),
        ({"temperature": 0.6, "top_k": 257}, "vocabulary size"),
        ({"seed": True}, "seed"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**63}, "seed"),
    ],
)
def test_sampling_validation_rejects_invalid_numbers(
    engine: TransferEngine, options: dict, message: str
) -> None:
    cache = engine.prefill("qwen3-instruct", "validation facts")
    with pytest.raises(ValueError, match=message):
        engine.decode(cache["id"], "Answer", max_new_tokens=1, **options)


def test_refresh_recomputes_only_requested_tail_and_native_is_control(
    engine: TransferEngine,
) -> None:
    prefill = engine.prefill("qwen3-instruct", "abcdefghij")
    refreshed = engine.transfer(
        prefill["id"], "qwen3-thinking", mode="refresh", refresh_tokens=4
    )
    assert refreshed["refreshed_tokens"] == 4
    assert refreshed["transfer_ms"] >= refreshed["refresh_ms"]
    assert refreshed["transfer_core_ms"] == pytest.approx(
        refreshed["transfer_ms"] - refreshed["refresh_ms"]
    )
    assert refreshed["saved_prefill_tokens"] == prefill["context_tokens"] - 4
    assert refreshed["approximate"] is True

    native = engine.transfer(prefill["id"], "qwen3-thinking", mode="native")
    assert native["refreshed_tokens"] == prefill["context_tokens"]
    assert native["saved_prefill_tokens"] == 0
    assert native["approximate"] is False

    with pytest.raises(ValueError, match="use mode='native'"):
        engine.transfer(
            prefill["id"],
            "qwen3-thinking",
            mode="refresh",
            refresh_tokens=prefill["context_tokens"],
        )


def test_thinking_defaults_to_explicit_closed_block(engine: TransferEngine) -> None:
    source = engine.prefill("qwen3-thinking", "context")
    tokenizer = engine._runtimes["qwen3-thinking"].tokenizer
    engine.decode(source["id"], "short answer", max_new_tokens=1)
    assert tokenizer.encoded[-2].endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )

    engine.decode(source["id"], "reason", max_new_tokens=1, thinking=True)
    assert tokenizer.encoded[-2].endswith("<|im_start|>assistant\n<think>\n")


def test_validation_and_deletion(engine: TransferEngine) -> None:
    with pytest.raises(ValueError, match="unknown model"):
        engine.prefill("other", "context")
    with pytest.raises(KeyError, match="unknown cache id"):
        engine.decode("missing", "query")

    cache = engine.prefill("qwen3-instruct", "context")["id"]
    assert engine.delete(cache) == {"id": cache, "deleted": True}
    with pytest.raises(KeyError, match="unknown cache id"):
        engine.delete(cache)


def test_cross_depth_direct_is_rejected_and_configured_mapper_is_used() -> None:
    source = _runtime("small", 3, layers=1)
    target = _runtime("big", 4, layers=3)
    target.spec = ModelSpec(
        "big",
        target.spec.model_id,
        target.spec.revision,
        "cpu",
        device_map={f"model.layers.{index}": "cpu" for index in range(3)},
    )
    engine = TransferEngine(
        specs={"small": source.spec, "big": target.spec},
        runtimes={"small": source, "big": target},
        dtype="float32",
        max_context_tokens=512,
        max_sessions=4,
        max_total_cache_bytes=8 * 1024**2,
    )
    cache = engine.prefill("small", "cross depth")["id"]
    with pytest.raises(ValueError, match="layer count"):
        engine.transfer(cache, "big", mode="direct")

    class Packed:
        def map(self, pairs):
            key, value = pairs[0]
            return tuple(
                SimpleNamespace(keys=key.clone(), values=value.clone())
                for _ in range(3)
            )

    artifact = SimpleNamespace(format_version="test-v1", metadata={"fit": "unit"})
    engine._mappers[("small", "big")] = MapperRuntime(
        "small", "big", Path("mapper.safetensors"), artifact, Packed(), "a" * 64
    )
    mapped = engine.transfer(cache, "big", mode="mapped")
    assert mapped["approximate"] is True
    assert mapped["mapper"]["sha256"] == "a" * 64
    assert len(engine._sessions[mapped["id"]].pairs) == 3
    assert all(
        key.device.type == "cpu" for key, _ in engine._sessions[mapped["id"]].pairs
    )
    assert mapped["target_prefill_tokens"] == 0
    assert mapped["target_forward_lengths"] == []
    assert engine.health()["telemetry"]["big"]["transfer_native_tokens"] == 0


def test_cache_budget_is_reserved_before_prefill_allocation() -> None:
    source = _runtime("small", 5, layers=1)
    target = _runtime("big", 6, layers=3)
    engine = TransferEngine(
        specs={"small": source.spec, "big": target.spec},
        runtimes={"small": source, "big": target},
        dtype="float32",
        max_context_tokens=512,
        max_sessions=4,
        max_total_cache_bytes=1,
    )
    with pytest.raises(ValueError, match="before allocation"):
        engine.prefill("small", "will not run")
    assert engine.health()["telemetry"]["small"]["prefill_tokens"] == 0


def test_engine_loads_pt_mapper_and_never_prefills_target_prefix(
    tmp_path: Path,
) -> None:
    from learned_mapper import checkpoint_metadata
    from router.research.real_kv_transfer.cross_family_prefill import CacheTranslator

    source = _runtime("small", 7, layers=1)
    target = _runtime("big", 8, layers=3)
    mapper = CacheTranslator(1, 32, 3, 32, rank=4)
    path = tmp_path / "learned.pt"
    torch.save(
        {
            "state_dict": mapper.state_dict(),
            "metadata": checkpoint_metadata(
                source_model_id=source.spec.model_id,
                source_revision=source.spec.revision,
                target_model_id=target.spec.model_id,
                target_revision=target.spec.revision,
                source_layers=1,
                source_width=32,
                target_layers=3,
                target_width=32,
                rank=4,
                normalize_keys=False,
            ),
        },
        path,
    )
    engine = TransferEngine(
        specs={"small": source.spec, "big": target.spec},
        runtimes={"small": source, "big": target},
        mapper_paths={("small", "big"): path},
        dtype="float32",
        max_context_tokens=512,
        max_sessions=4,
        max_total_cache_bytes=8 * 1024**2,
    )
    cache = engine.prefill("small", "mapped path")["id"]
    result = engine.transfer(cache, "big", mode="mapped")
    assert result["mapper"]["format"] == "learned-cache-translator-v1"
    assert result["target_prefill_tokens"] == 0
    assert result["target_forward_lengths"] == []
    assert len(engine._sessions[result["id"]].pairs) == 3


def test_prefill_audit_is_observed_and_hook_removed(engine):
    runtime = engine._runtimes["qwen3-instruct"]
    before = len(runtime.model._forward_pre_hooks)
    result = engine.prefill("qwen3-instruct", "Observed cache boundary")
    assert result["forward_lengths"] == [result["context_tokens"]]
    assert result["forward_audit"] == "model_forward_pre_hook"
    assert len(runtime.model._forward_pre_hooks) == before
