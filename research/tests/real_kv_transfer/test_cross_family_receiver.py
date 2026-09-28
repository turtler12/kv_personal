# pyright: reportMissingImports=false
"""Subprocess test for the standalone target-only transported-cache receiver."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from router.research.real_kv_transfer.cross_family_transport import export_cache


def _tiny_checkpoint(path: Path) -> tuple[Qwen3ForCausalLM, PreTrainedTokenizerFast]:
    vocabulary = {
        "<unk>": 0,
        "<pad>": 1,
        "<bos>": 2,
        "<eos>": 3,
        "record": 4,
        "red": 5,
        "question": 6,
        "?": 7,
        "blue": 8,
    }
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    config = Qwen3Config(
        vocab_size=len(vocabulary),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        bos_token_id=2,
        eos_token_id=3,
        pad_token_id=1,
    )
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        for token_id in range(len(vocabulary)):
            model.model.embed_tokens.weight[token_id, token_id] = 1.0
            model.lm_head.weight[token_id, token_id] = 1.0
        for layer in model.model.layers:
            layer.input_layernorm.weight.fill_(1.0)
            layer.post_attention_layernorm.weight.fill_(1.0)
            for index in range(16):
                layer.self_attn.v_proj.weight[index, index] = 1.0
                layer.self_attn.o_proj.weight[index, index] = 1.0
        model.model.norm.weight.fill_(1.0)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return model, tokenizer


def test_fresh_receiver_process_matches_direct_tiny_qwen3_logits(tmp_path) -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.manual_seed(53)
    checkpoint = tmp_path / "tiny-qwen3"
    model, tokenizer = _tiny_checkpoint(checkpoint)
    prefix_ids = torch.tensor([[2, 4]])
    suffix_text = "question ?"
    suffix_ids = torch.tensor(
        [tokenizer.encode(suffix_text, add_special_tokens=False)]
    )
    with torch.no_grad():
        prefix_output = model(input_ids=prefix_ids, use_cache=True)
    cache_path = export_cache(
        prefix_output.past_key_values,
        tmp_path / "translated-cache.pt",
        str(checkpoint),
        prefix_tokens=prefix_ids.shape[-1],
        metadata={"test": "fresh-receiver"},
    )
    reference_model = Qwen3ForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    with torch.no_grad():
        reference = reference_model(
            input_ids=suffix_ids,
            past_key_values=prefix_output.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        ).logits[:, -1:].float()

    suffix_path = tmp_path / "suffix.txt"
    suffix_path.write_text(suffix_text)
    output = tmp_path / "receiver-output"
    repository = Path(__file__).resolve().parents[3]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repository / "research")
    environment["OMP_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "router.research.real_kv_transfer.cross_family_receiver",
            "--target",
            str(checkpoint),
            "--cache",
            str(cache_path),
            "--suffix-file",
            str(suffix_path),
            "--output",
            str(output),
            "--device",
            "cpu",
            "--target-dtype",
            "float32",
            "--attention",
            "eager",
            "--max-new-tokens",
            "1",
        ],
        cwd=repository,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    received = torch.load(
        output / "first-token-logits.pt", map_location="cpu", weights_only=True
    )
    torch.testing.assert_close(received, reference, rtol=0, atol=0)
    assert tuple(received.shape) == (1, 1, len(tokenizer))

    result = json.loads((output / "result.json").read_text())
    assert result["prefix_cache_tokens"] == prefix_ids.shape[-1]
    assert result["suffix_tokens"] == suffix_ids.shape[-1]
    assert result["target_forward_lengths"] == [suffix_ids.shape[-1]]
    assert result["loaded_model"]["requested_identity"] == str(checkpoint)
    assert result["loaded_model"]["model_type"] == "qwen3"
    assert result["loaded_model"]["pid"] != os.getpid()

    provenance = json.loads((output / "config.json").read_text())
    assert provenance["pid"] == result["loaded_model"]["pid"]
    assert provenance["target_identity"] == str(checkpoint)
    assert provenance["target_config"]["model_type"] == "qwen3"
    assert provenance["input_cache_sha256"] == hashlib.sha256(
        cache_path.read_bytes()
    ).hexdigest()
    assert provenance["suffix_sha256"] == hashlib.sha256(
        suffix_path.read_bytes()
    ).hexdigest()
    assert (
        hashlib.sha256((output / "execution-source.py").read_bytes()).hexdigest()
        == provenance["receiver_sha256"]
    )
    assert (
        hashlib.sha256((output / "execution-transport.py").read_bytes()).hexdigest()
        == provenance["transport_sha256"]
    )
