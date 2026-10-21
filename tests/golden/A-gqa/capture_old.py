"""Golden values from the OLD code (``~/kvt_ref``, transformers 4.57.3) for ``tests/models_gqa``. Run in a separate
process with the old venv, from outside the repo:

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/A-gqa/capture_old.py

Writes next to this file:

* ``ministral3_old.safetensors`` -- fp32 logits of the old custom ``Ministral3ForCausalLM`` (``kvt/mistral3.py``:
  4.57 MistralForCausalLM + the Llama-4 query scaling, streamed weights) on ``ministral3/`` (written by
  ``make_ministral3.py`` with the new venv), for one 40-token sequence (positions >= 16 get the query scale).
* ``qwen3_tf4/`` -- a tiny random Qwen3 checkpoint built and saved by transformers 4.57 (bf16 weights, word-level
  tokenizer), and ``qwen3_old.safetensors`` -- on it, in bf16: ``rwridge.retrieval_attention_mass``,
  ``attn_calib._native_attention_capture`` (q, k, v, o of layers 0 and 2 at the last 6 positions) and
  ``arm.AttentionCapture`` (last-position o_proj inputs of every layer).
* ``fp8_old.safetensors`` -- ``mistral3.dequantize_fp8`` on synthetic FP8 weights (per-tensor and 4x4-block scales).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
VOCAB, N_SPECIAL = 97, 16


def ids(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(N_SPECIAL, VOCAB, (1, n), generator=g)


def ministral3() -> None:
    from kvt import mistral3 as m3

    snap = HERE / "ministral3"
    cfg = m3.mistral_config(m3.text_config_dict(snap / "config.json"))
    cfg._attn_implementation = "sdpa"
    model = m3.build_model(cfg, device="meta", dtype=torch.float32)
    dmap = {"model.embed_tokens": "cpu", "model.rotary_emb": "cpu", "model.layers": "cpu", "model.norm": "cpu",
            "lm_head": "cpu"}
    m3.load_weights(model, snap, dmap, dtype=torch.float32)
    model = m3._finish(model, dmap)
    seq = ids(40, 11)
    with torch.no_grad():
        logits = model(input_ids=seq).logits.float()
    meta = {"beta": str(cfg.llama_4_scaling_beta), "original_max": str(cfg.llama_4_original_max),
            "attention_scaling": str(float(model.model.rotary_emb.attention_scaling))}
    save_file({"ids": seq, "logits": logits.contiguous()}, str(HERE / "ministral3_old.safetensors"), metadata=meta)
    print("ministral3", meta, tuple(logits.shape))


def _write_tokenizer(path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    names = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    names += [f"<extra_{i}>" for i in range(len(names), N_SPECIAL)] + [f"t{i}" for i in range(N_SPECIAL, VOCAB)]
    tok = Tokenizer(models.WordLevel(vocab={t: i for i, t in enumerate(names)}, unk_token=names[0]))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token=names[0], eos_token=names[2], unk_token=names[0],
                            additional_special_tokens=names[1:N_SPECIAL]).save_pretrained(str(path))


def qwen3() -> None:
    from kvt.arm import run_native
    from kvt.attn_calib import _native_attention_capture
    from kvt.rwridge import RWRidgeConfig, retrieval_attention_mass
    from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

    path = HERE / "qwen3_tf4"
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256,
                      rope_theta=1_000_000.0, tie_word_embeddings=False, initializer_range=0.1, pad_token_id=0,
                      bos_token_id=None, eos_token_id=2)
    torch.manual_seed(21)
    model = Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).float())
    model.to(torch.bfloat16).save_pretrained(str(path))
    _write_tokenizer(path)
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    seq = ids(40, 12)
    rw = RWRidgeConfig(min_gap=5, query_every=3, sinks=1, query_block=4)
    mass = retrieval_attention_mass(model, [seq[0].tolist()], stride=2, config=rw)
    q, k, v, o = _native_attention_capture(model, seq, 6, layer_ids=[0, 2])
    nat = run_native(model, seq, capture_attention=True)
    out = {"ids": seq, "mass": mass.contiguous()}
    for j, layer in enumerate((0, 2)):
        out.update({f"q{layer}": q[j], f"k{layer}": k[j], f"v{layer}": v[j], f"o{layer}": o[j]})
    for layer, a in enumerate(nat.attentions):
        out[f"oproj_in{layer}"] = a
    meta = {"rw": json.dumps({"min_gap": rw.min_gap, "query_every": rw.query_every, "sinks": rw.sinks,
                              "query_block": rw.query_block, "stride": 2}), "tail": "6", "probe_layers": "0,2"}
    save_file({n: t.contiguous() for n, t in out.items()}, str(HERE / "qwen3_old.safetensors"), metadata=meta)
    print("qwen3", tuple(mass.shape), tuple(q[0].shape), q[0].dtype)


def fp8() -> None:
    from kvt.mistral3 import dequantize_fp8

    g = torch.Generator().manual_seed(3)
    w = (torch.randn(8, 12, generator=g) * 3).to(torch.float8_e4m3fn)
    s_tensor = torch.tensor(0.037, dtype=torch.bfloat16)
    s_block = (torch.rand(2, 3, generator=g) * 0.1 + 0.01).to(torch.float32)
    out = {"w": w, "s_tensor": s_tensor, "s_block": s_block,
           "per_tensor": dequantize_fp8(w, s_tensor, dtype=torch.bfloat16),
           "per_block": dequantize_fp8(w, s_block, dtype=torch.bfloat16),
           "per_tensor_fp32": dequantize_fp8(w, s_tensor.float(), dtype=torch.float32)}
    save_file(out, str(HERE / "fp8_old.safetensors"))
    print("fp8", {k: (tuple(v.shape), v.dtype) for k, v in out.items()})


if __name__ == "__main__":
    ministral3()
    qwen3()
    fp8()
