"""Measured CPU fixtures use real tiny random native HF text backbones."""
import importlib
import json

import pytest
import torch

from scripts import inkling_ridge_capture as capture
from scripts import inkling_ridge_fit as ridge
from scripts import inkling_state_bridge as bridge


def tiny_model(role):
    family, prefix = ("inkling2_loop", "Inkling2Loop") if role == "mini" else ("inkling2", "Inkling2")
    try:
        module = importlib.import_module(f"transformers.models.{family}.modeling_{family}")
        configs = importlib.import_module(f"transformers.models.{family}.configuration_{family}")
    except ImportError as exc:
        pytest.skip(f"native HF runtime unavailable: {exc}")
    kwargs = dict(vocab_size=32, unpadded_vocab_size=32, hidden_size=8, num_hidden_layers=4,
                  num_attention_heads=2, num_key_value_heads=1, head_dim=4,
                  swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=4,
                  sliding_window_size=4, d_rel=2, rel_extent=4, conv_kernel_size=3,
                  n_layers_per_attn_res_block=1, moe_intermediate_size=8,
                  n_routed_experts=2, num_experts_per_tok=1, eos_token_id=2,
                  layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"])
    if role == "mini":
        kwargs.update(loop_layer_index_start=1, loop_layer_index_end=3, loop_num_passes=2, loop_gate_rank=4)
    config = getattr(configs, f"{prefix}TextConfig")(**kwargs)
    config._attn_implementation = "eager"
    torch.manual_seed(12 if role == "mini" else 21)
    return getattr(module, f"{prefix}TextModel")(config).eval()


def document(index=0, split="train", length=33):
    import hashlib
    prompt = f"fixture training document {index}"
    tokens = [(v + index) % 32 for v in range(length)]
    return {"id": f"doc-{index}", "split": split, "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "input_ids": tokens, "input_ids_sha256": ridge.digest(tokens), "tokenizer": "fixture@random"}


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("role", ["mini", "small"])
@pytest.mark.parametrize("length,chunk_size", [(1, 4), (9, 4), (33, 8)])
def test_sampled_updates_match_native_full_recording(role, length, chunk_size):
    from transformers.cache_utils import DynamicCache
    model = tiny_model(role)
    tokens = torch.tensor(document(length=length)["input_ids"])
    actual = capture.capture_states(model, tokens, stride=2, chunk_size=chunk_size, embeddings=True)
    cache = DynamicCache(config=model.config)
    bridge.start_recording(cache)
    with torch.no_grad():
        model(tokens.unsqueeze(0), cache=cache, use_cache=True)
    expected = {(visit, state): tensor[0, actual["positions"]]
                for visit, _, state, tensor in bridge.recorded_states(cache, model.config)}
    assert actual["states"].keys() == expected.keys()
    for key, tensor in expected.items():
        torch.testing.assert_close(actual["states"][key], tensor, rtol=3e-5, atol=3e-6)
        assert actual["states"][key].device.type == "cpu"
        assert not actual["states"][key].requires_grad
    assert not actual["embeddings"][0, 1].any()
    with torch.no_grad():
        expected_t = model.get_input_embeddings()(tokens[actual["positions"]])
    torch.testing.assert_close(actual["embeddings"][:, 0], expected_t)
    if len(tokens) > 1:
        with torch.no_grad():
            expected_previous = model.get_input_embeddings()(tokens[actual["positions"][1:] - 1])
        torch.testing.assert_close(actual["embeddings"][1:, 1], expected_previous)


def test_serial_capture_assemble_fit_matches_direct_ridge(tmp_path):
    rows = [document(), document(1), document(2, "select")]
    captures = tmp_path / "captures"
    for role in ("mini", "small"):
        model = tiny_model(role)
        for row in rows[:2]:
            capture.capture_document(model, row, captures, role=role,
                                     model_pin={"model": f"tiny-{role}", "revision": "random-seed"},
                                     stride=16, chunk_size=8)
        del model  # The second model is created only after the first is discarded.
    output = tmp_path / "features"
    manifest = capture.assemble(rows, captures, output)
    assert len(manifest["maps"]) == 24
    assert manifest["documents"][-1]["split"] == "selection"
    assert "shared" not in manifest["documents"][-1]
    result = ridge.fit(output / "features.json", tmp_path / "ridge", batch_rows=1)
    assert result["complete"]
    docs = {doc["id"]: doc for doc in manifest["documents"]}
    for spec in manifest["maps"]:
        xs, ys = [], []
        for ref in spec["shards"]:
            doc = docs[ref["document_id"]]
            paired = ridge.load_shard(output, ref, {})
            shared = ridge.load_shard(output, doc["shared"], {})
            x, y, embed = ridge.aligned_rows(shared, paired, doc, spec)
            xs.append(torch.cat((x.flatten(1), embed.flatten(1)), 1).double())
            ys.append(y.double())
        x, y = torch.cat(xs), torch.cat(ys)
        expected = torch.linalg.solve(x.T @ x + 0.01 * torch.eye(x.shape[1], dtype=torch.float64), x.T @ y)
        saved = torch.load(tmp_path / "ridge" / f"{spec['id']}.pt", weights_only=True)
        torch.testing.assert_close(saved["W"].double(), expected, rtol=1e-5, atol=1e-7)
        assert saved["training"]["training_rows"] == 6


def test_document_integrity_and_heldout_guards(tmp_path):
    row = document()
    path = tmp_path / "documents.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert capture.documents(path, length=33) == [row]
    with pytest.raises(ValueError, match="token length"):
        capture.documents(path)
    row["input_ids"][0] += 1
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="token digest"):
        capture.documents(path, length=33)
    with pytest.raises(ValueError, match="only train"):
        capture.capture_document(None, document(split="select"), tmp_path, role="mini", model_pin={})


def test_resume_verifies_settings_and_files(tmp_path, monkeypatch):
    model = tiny_model("mini")
    kwargs = dict(role="mini", model_pin={"model": "tiny", "revision": "random"}, stride=16, chunk_size=8)
    meta = capture.capture_document(model, document(), tmp_path, **kwargs)
    monkeypatch.setattr(capture, "capture_states", lambda *a, **k: pytest.fail("must not recapture"))
    assert capture.capture_document(model, document(), tmp_path, **kwargs) == meta
    with pytest.raises(ValueError, match="different settings"):
        capture.capture_document(model, document(), tmp_path, **dict(kwargs, stride=8))
    path = tmp_path / "mini" / ridge.digest(document()["id"]) / meta["shared"]["path"]
    with path.open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="file digest"):
        capture.capture_document(model, document(), tmp_path, **kwargs)


def test_nearest_compatible_visits():
    mini = [{"type": kind} for kind in ["sliding", "full", "sliding", "full", "sliding", "full"]]
    small = [{"type": kind} for kind in ["sliding", "full", "sliding", "full"]]
    assert capture.source_visits(mini, small, 0) == [0, 2]
    assert capture.source_visits(mini, small, 3) == [5, 3]
    with pytest.raises(ValueError, match="two compatible"):
        capture.source_visits(mini[:2], small, 0)


@pytest.mark.parametrize("role", ["mini", "small"])
def test_native_saved_text_model_reload(role, tmp_path):
    model = tiny_model(role)
    model.save_pretrained(tmp_path)
    reloaded = capture.load_model(str(tmp_path), revision="local-random-fixture", role=role)
    tokens = torch.tensor([1, 2, 3])
    first = capture.capture_states(model, tokens, stride=2, chunk_size=2)
    second = capture.capture_states(reloaded, tokens, stride=2, chunk_size=2)
    for key in first["states"]:
        torch.testing.assert_close(first["states"][key], second["states"][key], rtol=0, atol=0)


@pytest.mark.parametrize("role", ["mini", "small"])
def test_multimodal_text_namespace_reload(role, tmp_path):
    """Dense text tensors in the native multimodal namespace; no packed weights."""
    from safetensors.torch import load_file, save_file
    model = tiny_model(role)
    family, prefix = ("inkling2_loop", "Inkling2Loop") if role == "mini" else ("inkling2", "Inkling2")
    configs = importlib.import_module(f"transformers.models.{family}.configuration_{family}")
    full_config = getattr(configs, f"{prefix}Config")(text_config=model.config.to_dict(),
                                                        vision_config={"text_hidden_size": 8})
    full_config.save_pretrained(tmp_path)
    model.save_pretrained(tmp_path / "text")
    saved = load_file(tmp_path / "text" / "model.safetensors")
    save_file({f"model.language_model.{k}": v for k, v in saved.items()},
              tmp_path / "model.safetensors")
    reloaded = capture.load_model(str(tmp_path), revision="dense-text-namespace-fixture", role=role)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[key], value, rtol=0, atol=0)
