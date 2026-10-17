"""Pre-flight compatibility check of a source -> receivers set of pinned Qwen3 checkpoints (1017 receiver-size study).

No weights are loaded (config / tokenizer files + safetensors index only; CPU): for every model
* the registry pin's shape asserts (kvt.modeling.assert_expected_shape on the pinned config, as load_model does);
* RoPE / attention config: rope_theta, rope_scaling, max_position_embeddings, head_dim, num_key_value_heads, sliding
  window, q/k norm present (safetensors index), vocab_size; RoPE cos/sin of Qwen3RotaryEmbedding built from each config
  compared bitwise against the source's over positions [0, --positions);
* tokenizer identity: sha256 of tokenizer.json / vocab.json / merges.txt / tokenizer_config.json, chat template, the
  encodes of a sample text with every chat special token and of apply_chat_template (thinking on / off);
* the relative-depth nu band per target layer (kvt.layer_selection.relative_depth_scores) and the map shape / params.

    HF_HUB_OFFLINE=1 python tools/receiver_compat_check.py --source 1.7B --receivers 4B 14B 32B --nu 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FIELDS = ("num_hidden_layers", "num_key_value_heads", "head_dim", "hidden_size", "num_attention_heads", "rope_theta",
          "rope_scaling", "max_position_embeddings", "sliding_window", "use_sliding_window", "max_window_layers",
          "vocab_size", "tie_word_embeddings", "rms_norm_eps", "attention_bias", "hidden_act", "torch_dtype",
          "bos_token_id", "eos_token_id")
TOK_FILES = ("tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json")
SAMPLE = ("<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nKV cache transfer: 1.7B -> 32B, "
          "naïve café 東京 🙂 def f(x): return x**2<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nOK"
          "<|im_end|><|endoftext|>")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="1.7B")
    ap.add_argument("--receivers", nargs="+", default=["4B", "14B", "32B"])
    ap.add_argument("--nu", type=int, default=8)
    ap.add_argument("--positions", type=int, default=40960)
    a = ap.parse_args(argv)

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers
    from kvt.modeling import assert_expected_shape, infer_model_shape
    from kvt.registry import resolve

    names = [a.source, *a.receivers]
    problems: list[str] = []
    info: dict[str, dict] = {}
    for n in names:
        pin = resolve(n)
        snap = Path(snapshot_download(pin.model_id, revision=pin.revision, local_files_only=True))
        raw = json.loads((snap / "config.json").read_text())
        cfg = AutoConfig.from_pretrained(snap)
        assert_expected_shape(pin, infer_model_shape(cfg))  # raises on a mismatch (the load-time check)
        idx = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"] \
            if (snap / "model.safetensors.index.json").exists() else {}
        qk = all(f"model.layers.0.self_attn.{x}_norm.weight" in idx for x in ("q", "k")) if idx else None
        tok = AutoTokenizer.from_pretrained(snap)
        msgs = [{"role": "user", "content": "Summarise the document."}]
        info[n] = {
            "snap": str(snap), "config": {f: raw.get(f) for f in FIELDS}, "qk_norm": qk,
            "tok_sha": {f: hashlib.sha256((snap / f).read_bytes()).hexdigest()[:16] if (snap / f).exists() else None
                        for f in TOK_FILES},
            "chat_template_sha": hashlib.sha256(str(tok.chat_template).encode()).hexdigest()[:16],
            "len_tok": len(tok), "sample_ids": tok.encode(SAMPLE, add_special_tokens=False),
            "chat_on": tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True, tokenize=True),
            "chat_off": tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True),
            "rope": Qwen3RotaryEmbedding(config=cfg),
        }
        c = info[n]["config"]
        print(f"{n:>5} {pin.model_id}@{pin.revision[:10]}: layers {c['num_hidden_layers']} kv_heads "
              f"{c['num_key_value_heads']} head_dim {c['head_dim']} hidden {c['hidden_size']} q_heads "
              f"{c['num_attention_heads']} rope_theta {c['rope_theta']} rope_scaling {c['rope_scaling']} max_pos "
              f"{c['max_position_embeddings']} sliding {c['use_sliding_window']}/{c['sliding_window']} vocab "
              f"{c['vocab_size']} tied {c['tie_word_embeddings']} qk_norm {qk} | tokenizer {info[n]['tok_sha']} "
              f"template {info[n]['chat_template_sha']} len {info[n]['len_tok']}", flush=True)

    src = info[a.source]
    pos = torch.arange(a.positions)[None]
    ref = torch.zeros(1, a.positions, 1, dtype=torch.float32)
    cs0 = src["rope"](ref, pos)
    for n in a.receivers:
        r = info[n]
        for f in ("num_key_value_heads", "head_dim", "rope_theta", "rope_scaling", "max_position_embeddings",
                  "vocab_size", "use_sliding_window", "attention_bias", "hidden_act", "rms_norm_eps"):
            if r["config"][f] != src["config"][f]:
                problems.append(f"{n}: {f} {r['config'][f]!r} != {a.source} {src['config'][f]!r}")
        if r["qk_norm"] is not True:
            problems.append(f"{n}: q/k norm weights not found ({r['qk_norm']})")
        for key in ("tok_sha", "chat_template_sha", "len_tok", "sample_ids", "chat_on", "chat_off"):
            if r[key] != src[key]:
                problems.append(f"{n}: tokenizer {key} differs from {a.source}")
        cs = r["rope"](ref, pos)
        same = all(torch.equal(x, y) for x, y in zip(cs, cs0))
        print(f"{n:>5}: RoPE cos/sin over [0, {a.positions}) bitwise equal to {a.source}: {same}; tokenizer files / "
              f"template / sample + chat encodes equal: "
              f"{all(r[k] == src[k] for k in ('tok_sha', 'chat_template_sha', 'sample_ids', 'chat_on', 'chat_off'))}",
              flush=True)
        if not same:
            problems.append(f"{n}: RoPE cos/sin differ from {a.source}")

    S = src["config"]["num_hidden_layers"]
    fh = src["config"]["num_key_value_heads"] * src["config"]["head_dim"]
    for n in a.receivers:
        c = info[n]["config"]
        T, N = c["num_hidden_layers"], c["num_key_value_heads"] * c["head_dim"]
        sc = relative_depth_scores(S, T)
        bands = [tuple(sorted(select_top_k_source_layers(sc, target_layer=t, k=a.nu))) for t in range(T)]
        bad = [t for t, b in enumerate(bands) if len(set(b)) != a.nu or not all(0 <= s < S for s in b)
               or b != tuple(range(b[0], b[0] + a.nu))]
        if bad:
            problems.append(f"{n}: nu band not {a.nu} distinct contiguous in-range source layers at targets {bad}")
        params = T * 2 * a.nu * fh * N
        print(f"{n:>5}: {a.source}->{n} nu {a.nu}: {T} target layers x {{K,V}} = {2 * T} matrices of "
              f"{a.nu * fh:,} -> {N:,} ({c['num_key_value_heads']} heads x [{a.nu * fh}, {c['head_dim']}]); "
              f"{params / 1e9:.3f}B params ({params * 4 / 2**30:.2f} GiB fp32, {params * 2 / 2**30:.2f} GiB bf16); "
              f"bands first {bands[0]} mid {bands[T // 2]} last {bands[-1]}; distinct source layers used "
              f"{len({s for b in bands for s in b})}/{S}", flush=True)
        if n == a.receivers[-1] or T >= 64:
            print("       per-target band [lo..hi]: " + " ".join(f"{t}:{b[0]}-{b[-1]}" for t, b in enumerate(bands)))
    print("PROBLEMS:" if problems else "OK: no compatibility problems", *problems, sep="\n  ")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
