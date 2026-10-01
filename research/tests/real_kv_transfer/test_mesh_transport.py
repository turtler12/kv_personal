# pyright: reportMissingImports=false
"""Real tiny-architecture tests for strict mesh cache communication."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import (
    GraniteConfig,
    GraniteForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    Olmo2Config,
    Olmo2ForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    StableLmConfig,
    StableLmForCausalLM,
)

from router.research.real_kv_transfer.mesh_acceptance import expected_routes
from router.research.real_kv_transfer.mesh_adapter import (
    DirectedAdapter,
    PositionAwareAdapter,
    upgrade_adapter,
)
from router.research.real_kv_transfer.mesh_architectures import (
    cache_pairs,
    cache_to_content,
    content_to_cache,
    geometry,
)
from router.research.real_kv_transfer.mesh_transport import (
    cache_digest,
    cache_from_message,
    load_message,
    make_codec,
    make_message,
    save_message,
    transfer_message,
)
from router.research.real_kv_transfer import mesh_transport


def _llama() -> LlamaForCausalLM:
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _granite() -> GraniteForCausalLM:
    return GraniteForCausalLM(
        GraniteConfig(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            rope_theta=10_000_000.0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _olmo2() -> Olmo2ForCausalLM:
    return Olmo2ForCausalLM(
        Olmo2Config(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            rope_theta=500_000.0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _qwen3() -> Qwen3ForCausalLM:
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _phi3() -> Phi3ForCausalLM:
    return Phi3ForCausalLM(
        Phi3Config(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
            original_max_position_embeddings=32,
            rope_scaling={
                "type": "longrope",
                "short_factor": [1.0] * 4,
                "long_factor": [2.0] * 4,
            },
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def _stablelm() -> StableLmForCausalLM:
    return StableLmForCausalLM(
        StableLmConfig(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
            partial_rotary_factor=0.25,
            bos_token_id=1,
            eos_token_id=2,
        )
    ).eval()


FACTORIES: dict[str, Callable[[], Any]] = {
    "tinyllama": _llama,
    "qwen3": _qwen3,
    "phi3": _phi3,
    "stablelm": _stablelm,
}

CURRENT_FACTORIES: dict[str, Callable[[], Any]] = {
    "granite": _granite,
    "olmo2": _olmo2,
    "phi3": _phi3,
    "qwen3": _qwen3,
}


def _manifest() -> dict[str, Any]:
    return {
        "schema": "four-model-mesh/v1",
        "models": {
            alias: {
                "identity": f"example/{alias}@{'a' * 40}",
                "model_type": {
                    "tinyllama": "llama",
                    "qwen3": "qwen3",
                    "phi3": "phi3",
                    "stablelm": "stablelm",
                }[alias],
            }
            for alias in FACTORIES
        },
        "maximum_hops": 2,
    }


def _semantic_geometry(tokens: int = 5) -> dict[str, Any]:
    return {
        "schema_version": "mesh-render-geometry/v1",
        "character_count": tokens,
        "token_count": tokens,
        "region_count": 1,
        "regions": [
            {
                "name": "document",
                "kind": "semantic",
                "char_start": 0,
                "char_end": tokens,
                "token_pieces": [
                    {"token": index, "start": index, "end": index + 1}
                    for index in range(tokens)
                ],
                "added_points": [],
            }
        ],
    }


def _geometries() -> dict[str, Any]:
    return {alias: _semantic_geometry() for alias in FACTORIES}


def _native_cache(model: Any) -> Any:
    with torch.no_grad():
        return model(input_ids=torch.tensor([[1, 5, 7, 9, 11]]), use_cache=True).past_key_values


def _adapter(source: Any, target: Any) -> DirectedAdapter:
    source_spec, target_spec = geometry(source), geometry(target)
    result = DirectedAdapter(
        source_spec.layers,
        2 * source_spec.kv_heads * source_spec.head_dim,
        target_spec.layers,
        2 * target_spec.kv_heads * target_spec.head_dim,
        rank=8,
        residual_rank=4,
    ).eval()
    with torch.no_grad():
        result.decoder.normal_(std=0.01)
    return result


def _message(alias: str, model: Any, manifest: dict[str, Any]) -> dict[str, Any]:
    return make_message(_native_cache(model), alias, _geometries(), manifest, "b" * 64)


def _manifest_hash(manifest: dict[str, Any]) -> str:
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize("position_aware", [False, True])
@pytest.mark.parametrize("current_roster", [False, True])
def test_all_twelve_direct_architecture_pairs_produce_real_target_native_caches(
    position_aware: bool, current_roster: bool,
) -> None:
    torch.manual_seed(301)
    manifest = _manifest()
    models = {alias: factory() for alias, factory in FACTORIES.items()}
    if current_roster:
        for previous, alias, factory in (("tinyllama", "olmo2", _olmo2),
                                          ("stablelm", "granite", _granite)):
            model = factory()
            models.pop(previous)
            models[alias] = model
            manifest["models"][alias] = manifest["models"].pop(previous)
            manifest["models"][alias].update(model_type=model.config.model_type,
                                              identity=f"fixture/{alias}@{'d' * 40}")
    geometries = {alias: _semantic_geometry() for alias in models}
    route_count = 0
    for source_alias, source in models.items():
        message = make_message(_native_cache(source), source_alias, geometries, manifest, "b" * 64)
        for target_alias, target in models.items():
            if source_alias == target_alias:
                continue
            adapter = _adapter(source, target)
            if position_aware:
                adapter = upgrade_adapter(adapter)
                with torch.no_grad():
                    adapter.film_shift_weight.normal_(std=0.01)
            transferred = transfer_message(
                message,
                target_alias,
                adapter,
                source,
                target,
                "c" * 64,
                manifest,
                research=True,
            )
            assert transferred["metadata"]["path"] == [source_alias, target_alias]
            assert transferred["metadata"]["channel_kinds"] == ["learned_cache"]
            cache = cache_from_message(transferred, target, "cpu")
            spec = geometry(target)
            assert len(cache_pairs(cache)) == spec.layers
            assert all(pair[0].shape[1] == spec.kv_heads for pair in cache_pairs(cache))
            route_count += 1
    assert route_count == 12


def test_current_roster_v2_transport_covers_all_48_paths_without_native_reprefill(
    tmp_path: Path,
) -> None:
    torch.manual_seed(302)
    models = {alias: factory() for alias, factory in CURRENT_FACTORIES.items()}
    manifest = {
        "schema": "four-model-mesh/v1",
        "models": {
            alias: {
                "identity": f"fixture/{alias}@{'d' * 40}",
                "model_type": model.config.model_type,
            }
            for alias, model in models.items()
        },
        "maximum_hops": 2,
    }
    geometries = {alias: _semantic_geometry() for alias in models}
    forward_lengths: dict[str, list[int]] = {alias: [] for alias in models}
    for alias, model in models.items():
        model.register_forward_pre_hook(
            lambda _module, _args, kwargs, alias=alias: forward_lengths[alias].append(
                int(kwargs["input_ids"].shape[-1])
            ),
            with_kwargs=True,
        )
    origins = {
        alias: make_message(
            _native_cache(model), alias, geometries, manifest, "b" * 64
        )
        for alias, model in models.items()
    }
    assert all(lengths == [5] for lengths in forward_lengths.values())

    routes = expected_routes(tuple(models))
    kinds = {"direct": 0, "two_hop": 0, "roundtrip": 0}
    suffix = torch.tensor([[13, 17]])
    for route_index, route in enumerate(routes.values()):
        path = route["path"]
        message = origins[path[0]]
        final_before: dict[str, Any] | None = None
        for hop_index, (source_alias, target_alias) in enumerate(
            zip(path[:-1], path[1:], strict=True)
        ):
            adapter = upgrade_adapter(
                _adapter(models[source_alias], models[target_alias])
            ).eval()
            assert isinstance(adapter, PositionAwareAdapter)
            adapter_hash = hashlib.sha256(
                f"{route['route_id']}:{hop_index}".encode()
            ).hexdigest()
            transferred = transfer_message(
                message,
                target_alias,
                adapter,
                models[source_alias],
                models[target_alias],
                adapter_hash,
                manifest,
                research=True,
            )
            assert transferred["metadata"]["path"] == path[: hop_index + 2]
            assert transferred["metadata"]["current_alias"] == target_alias
            assert transferred["metadata"]["source_alias"] == path[0]
            assert transferred["metadata"]["identities"] == {
                alias: spec["identity"] for alias, spec in manifest["models"].items()
            }
            assert len(transferred["metadata"]["mapper_hashes"]) == hop_index + 1
            assert transferred["metadata"]["mapper_hashes"][-1] == adapter_hash
            saved_path = save_message(
                transferred, tmp_path / f"route-{route_index}-hop-{hop_index}.pt"
            )
            loaded = load_message(saved_path, manifest)
            assert cache_digest(loaded) == cache_digest(transferred)
            for before_layer, loaded_layer in zip(
                transferred["layers"], loaded["layers"], strict=True
            ):
                assert torch.equal(before_layer[0], loaded_layer[0])
                assert torch.equal(before_layer[1], loaded_layer[1])
            final_before = transferred
            message = loaded

        assert final_before is not None
        receiver = models[path[-1]]
        with torch.no_grad():
            before_logits = receiver(
                input_ids=suffix,
                past_key_values=cache_from_message(final_before, receiver, "cpu"),
                use_cache=True,
            ).logits
            loaded_logits = receiver(
                input_ids=suffix,
                past_key_values=cache_from_message(message, receiver, "cpu"),
                use_cache=True,
            ).logits
        assert torch.equal(before_logits, loaded_logits)
        assert message["metadata"]["path"] == path
        assert len(message["metadata"]["path"]) - 1 == len(
            message["metadata"]["mapper_hashes"]
        )
        kinds[route["route_kind"]] += 1

    assert kinds == {"direct": 12, "two_hop": 24, "roundtrip": 12}
    assert all(lengths.count(5) == 1 for lengths in forward_lengths.values())
    assert all(all(length in {2, 5} for length in lengths) for lengths in forward_lengths.values())


def test_manifest_defined_replacement_alias_has_no_transport_code_coupling() -> None:
    manifest = _manifest()
    manifest["models"]["smollm2"] = manifest["models"].pop("tinyllama")
    manifest["models"]["smollm2"]["identity"] = f"example/smollm2@{'b' * 40}"
    geometries = _geometries()
    geometries["smollm2"] = geometries.pop("tinyllama")
    source, target = _llama(), _qwen3()
    message = make_message(
        _native_cache(source), "smollm2", geometries, manifest, "b" * 64
    )
    transferred = transfer_message(
        message,
        "qwen3",
        _adapter(source, target),
        source,
        target,
        "c" * 64,
        manifest,
        research=True,
    )
    assert transferred["metadata"]["path"] == ["smollm2", "qwen3"]


@pytest.mark.parametrize("zero_source", [False, True], ids=["content", "source-zero"])
def test_opt_in_sparse_construction_preserves_default_transport_output(
    zero_source: bool,
) -> None:
    torch.manual_seed(302)
    manifest = _manifest()
    source, target = _llama(), _qwen3()
    adapter = _adapter(source, target)
    message = _message("tinyllama", source, manifest)
    if zero_source:
        message = {
            **message,
            "layers": tuple(
                (torch.zeros_like(key), torch.zeros_like(value))
                for key, value in message["layers"]
            ),
        }
    reference = transfer_message(
        message, "qwen3", adapter, source, target, "d" * 64, manifest,
        research=True,
    )
    sparse = transfer_message(
        message, "qwen3", adapter, source, target, "d" * 64, manifest,
        research=True, alignment_backend="sparse",
    )
    assert sparse["metadata"] == reference["metadata"]
    for reference_pair, sparse_pair in zip(
        reference["layers"], sparse["layers"], strict=True
    ):
        torch.testing.assert_close(sparse_pair[0], reference_pair[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(sparse_pair[1], reference_pair[1], rtol=1e-5, atol=1e-6)


def test_default_transport_never_selects_sparse_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("default transport selected sparse construction")

    monkeypatch.setattr(mesh_transport, "sparse_alignment_plan", reject)
    manifest = _manifest()
    source, target = _llama(), _qwen3()
    transfer_message(
        _message("tinyllama", source, manifest),
        "qwen3", _adapter(source, target), source, target, "e" * 64, manifest,
        research=True,
    )


def test_transport_rejects_unknown_alignment_backend_before_translation() -> None:
    manifest = _manifest()
    source, target = _llama(), _qwen3()
    with pytest.raises(ValueError, match="alignment_backend"):
        transfer_message(
            _message("tinyllama", source, manifest),
            "qwen3", _adapter(source, target), source, target, "f" * 64, manifest,
            research=True, alignment_backend="unknown",
        )


def test_reference_route_certificate_cannot_enable_sparse_construction() -> None:
    manifest = _manifest()
    source, target = _llama(), _qwen3()
    certificate = {
        "qualified": True,
        "passed": True,
        "manifest_sha256": _manifest_hash(manifest),
        "route_id": "direct:tinyllama->qwen3",
        "path": ["tinyllama", "qwen3"],
        "adapter_hash_chain": ["f" * 64],
        "native_fallback": False,
        "outcome": "pass",
        "channel_kind": "learned_cache",
    }
    with pytest.raises(PermissionError, match="research-only"):
        transfer_message(
            _message("tinyllama", source, manifest),
            "qwen3",
            _adapter(source, target),
            source,
            target,
            "f" * 64,
            manifest,
            certificate,
            alignment_backend="sparse",
        )


def test_two_hop_and_roundtrip_paths_convert_at_every_hop_and_stop_at_two() -> None:
    torch.manual_seed(303)
    manifest = _manifest()
    llama, qwen, phi = _llama(), _qwen3(), _phi3()
    origin = _message("tinyllama", llama, manifest)
    qwen_message = transfer_message(
        origin, "qwen3", _adapter(llama, qwen), llama, qwen, "1" * 64, manifest, research=True
    )
    two_hop = transfer_message(
        qwen_message, "phi3", _adapter(qwen, phi), qwen, phi, "2" * 64, manifest, research=True
    )
    assert two_hop["metadata"]["path"] == ["tinyllama", "qwen3", "phi3"]
    assert len(two_hop["metadata"]["mapper_hashes"]) == 2

    roundtrip = transfer_message(
        qwen_message,
        "tinyllama",
        _adapter(qwen, llama),
        qwen,
        llama,
        "3" * 64,
        manifest,
        research=True,
    )
    assert roundtrip["metadata"]["path"] == ["tinyllama", "qwen3", "tinyllama"]
    with pytest.raises(ValueError, match="maximum_hops"):
        transfer_message(
            two_hop,
            "stablelm",
            _adapter(phi, _stablelm()),
            phi,
            _stablelm(),
            "4" * 64,
            manifest,
            research=True,
        )


def test_serialization_is_exact_and_continuation_logits_match(tmp_path) -> None:
    torch.manual_seed(307)
    manifest = _manifest()
    source, target = _llama(), _qwen3()
    transferred = transfer_message(
        _message("tinyllama", source, manifest),
        "qwen3",
        _adapter(source, target),
        source,
        target,
        "5" * 64,
        manifest,
        research=True,
    )
    path = save_message(transferred, tmp_path / "message.pt")
    loaded = load_message(path, manifest)
    for before, after in zip(transferred["layers"], loaded["layers"], strict=True):
        assert torch.equal(before[0], after[0])
        assert torch.equal(before[1], after[1])
    suffix = torch.tensor([[13, 17]])
    transferred_digest = cache_digest(transferred)
    loaded_digest = cache_digest(loaded)
    with torch.no_grad():
        before_logits = target(
            input_ids=suffix,
            past_key_values=cache_from_message(transferred, target, "cpu"),
            use_cache=True,
        ).logits
        after_logits = target(
            input_ids=suffix,
            past_key_values=cache_from_message(loaded, target, "cpu"),
            use_cache=True,
        ).logits
    assert torch.equal(before_logits, after_logits)
    assert cache_digest(transferred) == transferred_digest
    assert cache_digest(loaded) == loaded_digest


@pytest.mark.parametrize("factory", FACTORIES.values())
def test_lightweight_codec_restores_each_native_architecture(factory: Callable[[], Any]) -> None:
    model = factory()
    codec = make_codec(model.config, model.dtype, "cpu")
    manifest = _manifest()
    alias = next(alias for alias, candidate in FACTORIES.items() if candidate is factory)
    message = _message(alias, model, manifest)
    restored = cache_from_message(message, codec, "cpu")
    for native, received in zip(cache_pairs(_native_cache(model)), cache_pairs(restored), strict=True):
        assert torch.equal(native[0], received[0])
        assert torch.equal(native[1], received[1])


@pytest.mark.parametrize("factory", [_olmo2, _granite])
def test_lightweight_codec_restores_candidate_native_architectures(
    factory: Callable[[], Any],
) -> None:
    torch.manual_seed(311)
    model = factory()
    native = _native_cache(model)
    codec = make_codec(model.config, model.dtype, "cpu")
    restored = content_to_cache(cache_to_content(native, model), codec)
    for (native_key, native_value), (received_key, received_value) in zip(
        cache_pairs(native), cache_pairs(restored), strict=True
    ):
        torch.testing.assert_close(received_key, native_key, rtol=2e-5, atol=4e-7)
        torch.testing.assert_close(received_value, native_value, rtol=0, atol=0)


def test_uncertified_default_refuses_smoke_and_accepts_exact_qualified_binding() -> None:
    manifest = _manifest()
    source, target = _llama(), _qwen3()
    message = _message("tinyllama", source, manifest)
    adapter = _adapter(source, target)
    with pytest.raises(PermissionError, match="uncertified"):
        transfer_message(message, "qwen3", adapter, source, target, "6" * 64, manifest)
    smoke = {
        "qualified": False,
        "passed": True,
        "manifest_sha256": _manifest_hash(manifest),
        "route_id": "direct:tinyllama->qwen3",
        "path": ["tinyllama", "qwen3"],
        "adapter_hash_chain": ["6" * 64],
        "native_fallback": False,
    }
    with pytest.raises(PermissionError, match="qualified"):
        transfer_message(
            message, "qwen3", adapter, source, target, "6" * 64, manifest, smoke
        )
    certificate = smoke | {"qualified": True, "outcome": "pass", "channel_kind": "learned_cache"}
    transferred = transfer_message(
        message, "qwen3", adapter, source, target, "6" * 64, manifest, certificate
    )
    assert transferred["metadata"]["certification"] == certificate


def test_cache_digest_is_transport_stable_and_value_sensitive(tmp_path: Path) -> None:
    manifest = _manifest()
    message = _message("tinyllama", _llama(), manifest)
    before = cache_digest(message)
    path = save_message(message, tmp_path / "message.pt")
    loaded = load_message(path, manifest)
    assert cache_digest(loaded) == before
    loaded["layers"][0][0][0, 0, 0, 0] += 1
    assert cache_digest(loaded) != before


def test_rejects_content_leaks_nonfinite_tensors_identity_drift_and_native_fallback(
    tmp_path: Path,
) -> None:
    manifest = _manifest()
    source, target = _llama(), _qwen3()
    geometries = _geometries()
    geometries["tinyllama"]["gold"] = "amber"
    with pytest.raises(ValueError, match="prohibited content"):
        make_message(_native_cache(source), "tinyllama", geometries, manifest, "7" * 64)

    message = _message("tinyllama", source, manifest)
    message["layers"][0][0][0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        save_message(message, tmp_path / "invalid.pt")

    message = _message("tinyllama", source, manifest)
    wrong_manifest = json.loads(json.dumps(manifest))
    wrong_manifest["models"]["qwen3"]["identity"] = f"example/qwen3@{'b' * 40}"
    path = tmp_path / "identity.pt"
    save_message(message, path)
    with pytest.raises(ValueError, match="different manifest"):
        load_message(path, wrong_manifest)

    certificate = {
        "qualified": True,
        "passed": True,
        "manifest_sha256": _manifest_hash(manifest),
        "route_id": "direct:tinyllama->qwen3",
        "path": ["tinyllama", "qwen3"],
        "adapter_hash_chain": ["8" * 64],
        "native_fallback": True,
    }
    with pytest.raises(PermissionError, match="native_fallback"):
        transfer_message(
            message,
            "qwen3",
            _adapter(source, target),
            source,
            target,
            "8" * 64,
            manifest,
            certificate,
        )
