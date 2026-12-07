"""Actual tiny HF Mini->Small ridge fit, state injection, and LM continuation.

CPU/eager random models only; this proves execution and boundary semantics,
not benchmark accuracy, released weights, quantization, TP, or serving latency.
"""

import copy
import importlib
import json
import shutil
import sys

import pytest
import torch

from scripts import inkling_ridge_apply as apply
from scripts import inkling_ridge_fit as fit
from scripts.inkling_state_bridge import STATE_NAMES, export_state, recorded_states, restore_state, start_recording


@pytest.fixture(scope="module")
def models():
    try:
        small_module = importlib.import_module("transformers.models.inkling2.modeling_inkling2")
        mini_module = importlib.import_module("transformers.models.inkling2_loop.modeling_inkling2_loop")
    except ImportError as exc:
        pytest.skip(f"real Inkling backend unavailable: {exc}")
    from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

    common = dict(vocab_size=32, unpadded_vocab_size=32, hidden_size=16, num_hidden_layers=4,
                  num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                  swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=8,
                  sliding_window_size=4, d_rel=2, rel_extent=4, conv_kernel_size=3,
                  n_layers_per_attn_res_block=1, moe_intermediate_size=16,
                  n_routed_experts=2, num_experts_per_tok=1, eos_token_id=2,
                  layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"])
    mini_config = Inkling2LoopTextConfig(**common, loop_layer_index_start=1, loop_layer_index_end=3,
                                        loop_num_passes=3, loop_gate_rank=4)
    small_config = Inkling2TextConfig(**{**common, "hidden_size": 24, "num_attention_heads": 4,
                                       "num_key_value_heads": 2, "swa_num_attention_heads": 4,
                                       "swa_num_key_value_heads": 2})
    mini_config._attn_implementation = small_config._attn_implementation = "eager"
    torch.manual_seed(45)
    mini = mini_module.Inkling2LoopForCausalLM(mini_config).eval()
    torch.manual_seed(67)
    small = small_module.Inkling2ForCausalLM(small_config).eval()
    return mini, small


def forward(model, ids, **kwargs):
    with torch.no_grad():
        return model(input_ids=ids, use_cache=True, **kwargs)


def recording(model, ids):
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=model.config)
    start_recording(cache)
    forward(model, ids, cache=cache)
    with torch.no_grad():
        embeddings = model.get_input_embeddings()(ids)
    return cache, embeddings


@pytest.fixture(scope="module")
def trained(models, tmp_path_factory):
    mini, small = models
    root = tmp_path_factory.mktemp("real-ridge-apply")
    provenance = {"mini": {"model": "tiny-hf-mini", "revision": "seed45"},
                  "small": {"model": "tiny-hf-small", "revision": "seed67"},
                  "tokenizer": {"id": "fixture-integer-tokens", "revision": "v1"},
                  "capture": {"revision": "real-upstream-cpu", "precision": "float32"}}
    manifest = {"format": fit.FORMAT, "provenance": provenance, "documents": [], "maps": []}
    for visit in range(small.config.num_hidden_layers):
        for name in STATE_NAMES:
            manifest["maps"].append({"id": f"{visit}.{name}", "state": name, "target_visit": visit,
                                     "source_visits": apply.nearest_source_visits(mini.config, small.config, visit),
                                     "shards": []})
    generator = torch.Generator().manual_seed(833)
    for doc_index in range(3):
        ids = torch.randint(1, 32, (1, 12), generator=generator)
        mini_cache, embeddings = recording(mini, ids)
        small_cache, _ = recording(small, ids)  # Offline teacher training only.
        source = {(v, state): rows[0] for v, _, state, rows in recorded_states(mini_cache, mini.config)}
        target = {(v, state): rows[0] for v, _, state, rows in recorded_states(small_cache, small.config)}
        previous = torch.cat((torch.zeros_like(embeddings[:, :1]), embeddings[:, :-1]), dim=1)
        doc_id, text_sha = f"train-{doc_index}", fit.digest(ids.tolist())
        shared = {"document_id": doc_id, "text_sha256": text_sha,
                  "mini_input_ids": ids[0], "small_input_ids": ids[0].clone(),
                  "positions": torch.arange(ids.shape[1]), "embeddings": torch.stack((embeddings[0], previous[0]), 1)}
        shared_path = root / f"{doc_id}.pt"
        torch.save(shared, shared_path)
        shared_ref = {"path": shared_path.name, "sha256": fit.file_digest(shared_path)}
        manifest["documents"].append({"id": doc_id, "split": "train", "text_sha256": text_sha, "shared": shared_ref})
        for spec in manifest["maps"]:
            paired = {"document_id": doc_id, "map_id": spec["id"], "shared_sha256": shared_ref["sha256"],
                      "state": spec["state"], "source_visits": spec["source_visits"], "target_visit": spec["target_visit"],
                      "mini_positions": shared["positions"], "small_positions": shared["positions"],
                      "mini": torch.stack([source[v, spec["state"]] for v in spec["source_visits"]], 1),
                      "small": target[spec["target_visit"], spec["state"]]}
            path = root / f"{doc_id}.{spec['id']}.pt"
            torch.save(paired, path)
            spec["shards"].append({"document_id": doc_id, "path": path.name, "sha256": fit.file_digest(path)})
    manifest["manifest_sha256"] = fit.digest(manifest)
    manifest_path = root / "features.json"
    manifest_path.write_text(json.dumps(manifest))
    output = root / "ridge"
    assert fit.fit(manifest_path, output, batch_rows=5)["complete"]
    return output, provenance


@pytest.mark.parametrize("context_length", [1, 3, 9])
def test_real_trained_ridge_injection_then_continuation_logits(models, trained, context_length):
    mini, small = models
    directory, provenance = trained
    ids = torch.arange(1, context_length + 3).unsqueeze(0)
    head = ids[:, :2]
    mini_cache, embeddings = recording(mini, ids)
    calls = []
    handle = small.register_forward_pre_hook(lambda module, args, kwargs: calls.append(kwargs["input_ids"].clone()),
                                              with_kwargs=True)
    try:
        native_head = forward(small, head).cache
        head_snapshot = export_state(native_head, small.config)
        translated, mask, receipt = apply.apply_ridge(directory, mini_cache, mini.config, head_snapshot, small.config,
                                                     mini_embeddings=embeddings, input_ids=ids, head_input_ids=head,
                                                     provenance=provenance, batch_rows=2)
        assert len(calls) == 1 and torch.equal(calls[0], head)
        assert receipt["receiver_context_forward_tokens"] == 0
        assert receipt["translated_context_tokens"] == context_length
        assert mask.shape == ids.shape and bool((mask == 1).all())
        for layer in translated.layers:
            assert int(layer.cumulative_length_linear) == ids.shape[1]
            assert layer.get_seq_length() == ids.shape[1]
        # Global opening state survives bit-for-bit; local/conv retention follows native eviction.
        torch.testing.assert_close(translated.layers[1].keys[:, :, :2], native_head.layers[1].keys, rtol=0, atol=0)
        assert translated.layers[0].keys.shape[-2] == min(ids.shape[1], 3)
        if context_length == 1:
            torch.testing.assert_close(translated.layers[0].conv_states[2][..., :-1],
                                       native_head.layers[0].conv_states[2][..., 1:], rtol=0, atol=0)
        # Check t-1 uses the last opening embedding at the context boundary.
        weights = torch.load(directory / "1.cached_k.pt", weights_only=True)["W"]
        sources = apply.nearest_source_visits(mini.config, small.config, 1)
        rows = [apply._rows(mini_cache, apply.logical_visits(mini.config), v, "cached_k", 2, 3) for v in sources]
        expected = torch.cat((*rows, embeddings[:, 2:3], embeddings[:, 1:2]), -1) @ weights
        torch.testing.assert_close(translated.layers[1].keys[:, :, 2:3].transpose(1, 2).flatten(2), expected)
        snapshot = export_state(translated, small.config, attention_mask=mask)
        restored = restore_state(snapshot, small.config)
        tail = torch.tensor([[20, 21]])
        full_mask = torch.cat((mask, torch.ones_like(tail)), 1)
        logits = forward(small, tail, cache=translated, attention_mask=full_mask).logits
        replay = forward(small, tail, cache=restored, attention_mask=full_mask).logits
        assert logits.shape == (1, 2, 32) and bool(torch.isfinite(logits).all())
        torch.testing.assert_close(logits, replay, rtol=0, atol=0)
        assert [call.shape[1] for call in calls] == [2, 2, 2]
        assert all(torch.equal(call, tail) for call in calls[1:])
    finally:
        handle.remove()


def test_alignment_and_checkpoint_guards(models, trained):
    mini, small = models
    directory, provenance = trained
    ids = torch.tensor([[1, 2, 3, 4]])
    cache, embeddings = recording(mini, ids)
    head = export_state(forward(small, ids[:, :2]).cache, small.config)
    kwargs = dict(mini_embeddings=embeddings, input_ids=ids, head_input_ids=ids[:, :2], provenance=provenance)
    for changes, match in [({"head_input_ids": torch.tensor([[2, 1]])}, "token IDs differ"),
                           ({"provenance": {}}, "provenance mismatch"),
                           ({"batch_rows": 0}, "batch_rows"),
                           ({"mini_embeddings": embeddings[:, :-1]}, "embeddings")]:
        with pytest.raises(ValueError, match=match):
            apply.apply_ridge(directory, cache, mini.config, head, small.config, **{**kwargs, **changes})
    bad_head = copy.deepcopy(head)
    bad_head["prefix_length"] = 4
    with pytest.raises(ValueError, match="only the nonempty native opening"):
        apply.apply_ridge(directory, cache, mini.config, bad_head, small.config, **kwargs)


@pytest.mark.parametrize("head_length", [0, 2])
def test_offline_cli_saves_native_receiver_snapshot(models, trained, tmp_path, monkeypatch, capsys, head_length):
    mini, small = models
    directory, provenance = trained
    ids = torch.tensor([[1, 2, 3, 4]])
    cache, embeddings = recording(mini, ids)
    bundle = {"mini_snapshot": export_state(cache, mini.config), "mini_config": mini.config.to_dict(),
              "small_head_snapshot": (export_state(forward(small, ids[:, :head_length]).cache, small.config)
                                      if head_length else None),
              "small_config": small.config.to_dict(), "input_ids": ids, "head_input_ids": ids[:, :head_length],
              "mini_embeddings": embeddings, "provenance": provenance}
    path, output = tmp_path / "bundle.pt", tmp_path / "translated.pt"
    torch.save(bundle, path)
    monkeypatch.setattr(sys, "argv", ["inkling_ridge_apply", "--bundle", str(path), "--checkpoint", str(directory),
                                      "--output", str(output), "--batch-rows", "2"])
    apply.main()
    result = torch.load(output, weights_only=True)
    restored = restore_state(result["snapshot"], small.config)
    assert restored.get_seq_length() == 4
    assert json.loads(capsys.readouterr().out) == {"prefix_length": 4, "maps": 24}


def test_wrong_attention_neighbor_rejected_even_with_valid_file_digest(models, trained, tmp_path):
    mini, small = models
    original, provenance = trained
    directory = tmp_path / "bad-ridge"
    shutil.copytree(original, directory)
    path = directory / "1.cached_k.pt"
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["metadata"]["map"]["source_visits"] = [0, 2]  # local sources for global target
    torch.save(checkpoint, path)
    index_path = directory / "index.json"
    index = json.loads(index_path.read_text())
    index["maps"]["1.cached_k"]["sha256"] = fit.file_digest(path)
    index_path.write_text(json.dumps(index))
    ids = torch.tensor([[1, 2, 3, 4]])
    cache, embeddings = recording(mini, ids)
    head = export_state(forward(small, ids[:, :2]).cache, small.config)
    with pytest.raises(ValueError, match="nearest compatible logical visits"):
        apply.apply_ridge(directory, cache, mini.config, head, small.config,
                          mini_embeddings=embeddings, input_ids=ids, head_input_ids=ids[:, :2], provenance=provenance)


@pytest.mark.parametrize("prefix_length", [1, 3, 9])
def test_raw_n_minus_one_transfer_has_zero_receiver_prefill(models, trained, prefix_length):
    mini, small = models
    directory, provenance = trained
    prompt = torch.arange(1, prefix_length + 2).unsqueeze(0)
    ids, final = prompt[:, :-1], prompt[:, -1:]
    donor, embeddings = recording(mini, ids)
    calls = []
    handle = small.register_forward_pre_hook(lambda module, args, kwargs: calls.append(kwargs["input_ids"].clone()),
                                              with_kwargs=True)
    try:
        cache, mask, receipt = apply.apply_ridge(directory, donor, mini.config, None, small.config,
                                                mini_embeddings=embeddings, input_ids=ids,
                                                head_input_ids=ids[:, :0], provenance=provenance, batch_rows=2)
        assert calls == []
        assert receipt["native_head_tokens"] == receipt["receiver_context_forward_tokens"] == 0
        assert receipt["translated_context_tokens"] == prompt.shape[1] - 1
        assert receipt["prefix_length"] == prefix_length
        for physical, slot in apply.logical_visits(small.config):
            layer = cache.layers[slot]
            capacity = prefix_length if small.config.layer_types[physical] == "hybrid" else 3
            assert layer.keys.shape[-2] == min(prefix_length, capacity)
            assert layer.get_seq_length() == int(layer.cumulative_length_linear) == prefix_length
            assert all(layer.has_previous_state.values())
            if prefix_length == 1:
                assert all(bool((state[..., :-1] == 0).all()) for state in layer.conv_states.values())
        # The first translated position uses zero t-1, never the last input embedding.
        weights = torch.load(directory / "1.cached_k.pt", weights_only=True)["W"]
        sources = apply.nearest_source_visits(mini.config, small.config, 1)
        rows = [apply._rows(donor, apply.logical_visits(mini.config), v, "cached_k", 0, 1) for v in sources]
        expected = torch.cat((*rows, embeddings[:, :1], torch.zeros_like(embeddings[:, :1])), -1) @ weights
        torch.testing.assert_close(cache.layers[1].keys[:, :, :1].transpose(1, 2).flatten(2), expected)
        logits = forward(small, final, cache=cache, attention_mask=torch.cat((mask, torch.ones_like(final)), 1)).logits
        assert len(calls) == 1 and torch.equal(calls[0], final)
        assert logits.shape == (1, 1, 32) and bool(torch.isfinite(logits).all())
        assert cache.get_seq_length() == prompt.shape[1]
    finally:
        handle.remove()


@pytest.mark.parametrize("prefix_length", [1, 3, 9])
def test_zero_head_identity_maps_match_native_cached_continuation(models, trained, tmp_path, prefix_length):
    """Exact synthetic identity maps isolate cache correctness from ridge error."""
    _, model = models
    original, provenance = trained
    ids = torch.arange(1, prefix_length + 1).unsqueeze(0)
    donor, embeddings = recording(model, ids)
    native = forward(model, ids).cache
    directory = tmp_path / "identity"
    directory.mkdir()
    index = json.loads((original / "index.json").read_text())
    for ref in index["maps"].values():
        checkpoint = torch.load(original / ref["path"], weights_only=True)
        spec = checkpoint["metadata"]["map"]
        visit, state = spec["target_visit"], spec["state"]
        spec["source_visits"] = apply.nearest_source_visits(model.config, model.config, visit)
        assert spec["source_visits"][0] == visit
        width = apply._rows(donor, apply.logical_visits(model.config), visit, state, 0, 1).shape[-1]
        weights = torch.zeros(2 * (width + model.config.hidden_size), width)
        weights[:width] = torch.eye(width)
        checkpoint["W"] = weights
        path = directory / ref["path"]
        torch.save(checkpoint, path)
        ref["sha256"] = fit.file_digest(path)
    (directory / "index.json").write_text(json.dumps(index))
    transferred, mask, _ = apply.apply_ridge(directory, donor, model.config, None, model.config,
                                             mini_embeddings=embeddings, input_ids=ids,
                                             head_input_ids=ids[:, :0], provenance=provenance, batch_rows=2)
    for expected, actual in zip(native.layers, transferred.layers, strict=True):
        torch.testing.assert_close(actual.keys, expected.keys, rtol=0, atol=0)
        torch.testing.assert_close(actual.values, expected.values, rtol=0, atol=0)
        assert actual.get_seq_length() == expected.get_seq_length()
        assert actual.get_mask_sizes(1) == expected.get_mask_sizes(1)
        for state in range(4):
            torch.testing.assert_close(actual.conv_states[state], expected.conv_states[state], rtol=0, atol=0)
    suffix = torch.tensor([[20, 21]])
    full_mask = torch.cat((mask, torch.ones_like(suffix)), 1)
    actual = forward(model, suffix, cache=transferred, attention_mask=full_mask).logits
    expected = forward(model, suffix, cache=native, attention_mask=full_mask).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("head_length", [0, 2])
def test_resident_mode_reuses_weights_without_disk_reads_and_closes(models, trained, monkeypatch, head_length):
    mini, small = models
    directory, provenance = trained
    ids = torch.tensor([[1, 2, 3, 4]])
    donor, embeddings = recording(mini, ids)
    head = export_state(forward(small, ids[:, :head_length]).cache, small.config) if head_length else None
    kwargs = dict(mini_embeddings=embeddings, input_ids=ids, head_input_ids=ids[:, :head_length], provenance=provenance,
                  batch_rows=2)
    reference, _, reference_receipt = apply.apply_ridge(directory, donor, mini.config, head, small.config, **kwargs)
    with apply.ResidentRidge(directory, provenance) as resident:
        assert resident.resident_bytes > 0 and resident.load_wall_seconds > 0
        monkeypatch.setattr(apply, "file_digest", lambda *_: pytest.fail("request hashed a resident map"))
        monkeypatch.setattr(torch, "load", lambda *_, **__: pytest.fail("request loaded a resident map"))
        monkeypatch.setattr(apply, "_check_index", lambda *_: pytest.fail("request read a resident index"))
        for _ in range(2):
            actual, _, receipt = apply.apply_ridge(resident, donor, mini.config, head, small.config, **kwargs)
            for expected_layer, actual_layer in zip(reference.layers, actual.layers, strict=True):
                torch.testing.assert_close(actual_layer.keys, expected_layer.keys, rtol=0, atol=0)
                for state in range(4):
                    torch.testing.assert_close(actual_layer.conv_states[state], expected_layer.conv_states[state],
                                               rtol=0, atol=0)
            assert receipt["mapper_mode"] == "resident" and receipt["mapper_device"] == "cpu"
            assert not receipt["mapper_weights_loaded_per_request"]
            assert receipt["application_wall_seconds"] > 0
            assert receipt["resident_load_wall_seconds"] == resident.load_wall_seconds
        assert reference_receipt["mapper_mode"] == "reference"
        assert reference_receipt["mapper_weights_loaded_per_request"]
    assert resident.closed and resident.resident_bytes == 0 and not resident._entries
    with pytest.raises(ValueError, match="closed"):
        apply.apply_ridge(resident, donor, mini.config, head, small.config, **kwargs)
