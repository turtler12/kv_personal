"""Golden capture for tests/models (agent P1-models): runs the OLD code (~/kvt_ref) in a separate process and dumps
reference values next to this file. Never imported by the test suite.

Two runs (the old GLM code ran on transformers 5.x, everything else on 4.57.3):

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/P1-models/capture_old.py tf4
    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kv_cache/.venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/P1-models/capture_old.py tf5

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/P1-models/capture_old.py pins

Outputs: ``pins.json`` (old registry pins / tables), ``placement.json`` (old ``glm5.balanced_device_map`` on fake
layer-byte lists), ``placement_glm5.json`` (old ``glm5.device_map_for`` of GLM-5.3 over GPUs 1-7),
``rope_<group>.safetensors`` + ``rope_<group>.json`` (old ``QwenRotaryAdapter.strip_keys`` / ``apply_keys`` on
each pinned model's own rotary module, random keys, fp32 + bf16, [T] and [B, T] positions) and ``chat_<group>.json``
(old ``kvt.chat`` format strings, stop ids and ``kvt.reason.build_ids`` ids for fixed items, thinking on / off,
with and without context). Needs the pinned config / tokenizer files in the default HF cache.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

OUT = Path(__file__).resolve().parent
PINS = {
    "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "ernie-0.3b": ("baidu/ERNIE-4.5-0.3B-PT", "b565cf6caebdb7a1eadf00100857b1ed5e044f12"),
    "ernie-21b": ("baidu/ERNIE-4.5-21B-A3B-PT", "87db95487941cb39592ee0abca3b9155a6d19c5c"),
    "ministral-3b": ("mistralai/Ministral-3-3B-Instruct-2512-BF16", "b6d637bef2393152b3da2b2fde72eecdee30557e"),
    "mistral-128b": ("mistralai/Mistral-Medium-3.5-128B", "22b2b868a15677cfa6061277ed2f653d1349a9ab"),
    "glm4.7-flash": ("zai-org/GLM-4.7-Flash", "7dd20894a642a0aa287e9827cb1a1f7f91386b67"),
    "glm5.3": ("zai-org/GLM-5.3", "ba32f8c19c8738e2c57c71798c601d477a7bf844"),
}
T = 6
POS2 = torch.tensor([list(range(T)), list(range(31490, 31490 + T))])


def cfg_path(name: str) -> str:
    repo, rev = PINS[name]
    return hf_hub_download(repo, "config.json", revision=rev, local_files_only=True)


def rotary_tf4(name: str):
    """(fake model for QwenRotaryAdapter, convention, rotary_dim, theta, scaling dict | None) under tf 4.57."""
    from transformers import AutoConfig

    if name.startswith("mistral") or name.startswith("ministral"):
        from kvt.mistral3 import mistral_config, text_config_dict
        from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding

        cfg = mistral_config(text_config_dict(Path(cfg_path(name))))
        cfg.model_type = "ministral3"
        rot = MistralRotaryEmbedding(config=cfg)
        return cfg, rot, dict(cfg.rope_scaling), float(cfg.rope_theta)
    cfg = AutoConfig.from_pretrained(str(Path(cfg_path(name)).parent))
    if cfg.model_type == "qwen3":
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as R
    elif cfg.model_type == "ernie4_5":
        from transformers.models.ernie4_5.modeling_ernie4_5 import Ernie4_5RotaryEmbedding as R
    else:
        from transformers.models.ernie4_5_moe.modeling_ernie4_5_moe import Ernie4_5_MoeRotaryEmbedding as R
    return cfg, R(config=cfg), None, float(cfg.rope_theta)


def rotary_tf5(name: str):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(Path(cfg_path(name)).parent))
    if cfg.model_type == "glm4_moe_lite":
        from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteRotaryEmbedding as R
    else:
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaRotaryEmbedding as R
    p = dict(cfg.rope_parameters)
    return cfg, R(config=cfg), None, float(p["rope_theta"])


def rope_cases(names, getter, slots):
    from kvt.modeling import QwenRotaryAdapter

    tensors, meta = {}, {}
    g = torch.Generator().manual_seed(0)
    for name in names:
        cfg, rot, scaling, theta = getter(name)
        adapter = QwenRotaryAdapter(SimpleNamespace(model=SimpleNamespace(rotary_emb=rot), config=cfg))
        conv = adapter.rope_convention
        for slot, heads, dim in slots(name):
            for dt in (torch.float32, torch.bfloat16):
                for pos_kind, pos in (("1d", torch.arange(T)), ("2d", POS2)):
                    key = f"{name}.{slot}.{str(dt)[6:]}.{pos_kind}"
                    x = torch.randn(2, heads, T, dim, generator=g).to(dt)
                    tensors[f"{key}.x"] = x
                    tensors[f"{key}.pos"] = pos.clone()
                    tensors[f"{key}.strip"] = adapter.strip_keys(x, pos)
                    tensors[f"{key}.apply"] = adapter.apply_keys(x, pos)
            cos, _ = rot(torch.zeros(1, 1, 1), torch.arange(2)[None])
            meta[f"{name}.{slot}"] = {"convention": "interleaved" if conv == "interleaved" else "half",
                                      "rotary_dim": int(cos.shape[-1]), "head_dim": dim, "theta": theta,
                                      "scaling": scaling, "attention_scaling": adapter.attention_scaling}
    return tensors, meta


def chat_dump(fmt_names, tokenizers):
    from kvt.reason import ReasonItem, build_ids

    from kvt import chat as C

    items = [ReasonItem(id="a", context="The committee met on 3 March 2019 in Geneva.\n\nIt voted 7-2.  ",
                        question="  How many members voted against?", answer="", meta={}),
             ReasonItem(id="b", context="Ctx text.", question="Q?", answer="", meta={}),
             ReasonItem(id="c", context="A user turn without a question.", question="", answer="", meta={})]
    out = {}
    for fam in fmt_names:
        fmt = C.FORMATS[fam]
        tok = tokenizers[fam]
        rec = {"head": fmt.head, "tail": fmt.tail, "no_think": fmt.no_think, "think_on": fmt.think_on,
               "stop_tokens": list(fmt.stop_tokens), "supports_thinking": fmt.supports_thinking,
               "start_tokens": list(fmt.start_tokens), "requires_bos": fmt.requires_bos,
               "think_open": fmt.think_open, "think_close": fmt.think_close,
               "stop_ids": sorted(fmt.stop_ids(tok)), "ids": {}}
        for it in items:
            for th in (True, False):
                for wc in (True, False):
                    ids, split = build_ids(tok, it, with_context=wc, thinking=th, chat=fmt)
                    rec["ids"][f"{it.id}|think={th}|ctx={wc}"] = {"ids": [int(i) for i in ids], "split": int(split)}
        out[fam] = rec
    return out


def tok_tf(repo_key: str):
    from transformers import AutoTokenizer

    repo, rev = PINS[repo_key]
    return AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)


def pins_dump() -> dict:
    """Old registry pins, custom loaders, tokenizer sources and GPU / chunk tables."""
    from kvt.registry import CUSTOM_LOADERS, REGISTRY

    from kvt import glm5, mistral3, reason

    return {"registry": {k: {"model_id": v.model_id, "revision": v.revision, "layers": v.expected_layers,
                             "kv_heads": v.expected_kv_heads, "head_dim": v.expected_head_dim,
                             "rope_theta": v.expected_rope_theta} for k, v in REGISTRY.items()},
            "custom_loaders": CUSTOM_LOADERS, "mistral_tokenizer_repo": list(mistral3.TOKENIZER_REPO),
            "glm5_tokenizer_name": glm5.TOKENIZER_NAME, "model_gpus": reason.MODEL_GPUS,
            "mistral_skip": list(mistral3._SKIP), "mistral_prefixes": [list(p) for p in mistral3._PREFIXES]}


def placement_dump() -> dict:
    """Old ``glm5.balanced_device_map`` on fake layer-byte lists."""
    from kvt.glm5 import balanced_device_map

    cases = []
    sizes_list = [[1.0] * 10, [3.0, 1.0, 1.0, 1.0, 5.0, 2.0, 2.0, 1.0], [2.0] * 88, [4.0] * 3 + [9.0] * 75]
    for sizes in sizes_list:
        for devs in (["cuda:0"], ["cuda:0", "cuda:1"], ["cuda:0", "cuda:1", "cuda:2"], [f"cuda:{i}" for i in range(1, 8)]):
            for share in (1.0, 0.6):
                for eb, hb in ((0.0, 0.0), (5.0, 5.0), (12.0, 0.0)):
                    dmap = balanced_device_map(sizes, devs, embed_bytes=eb, head_bytes=hb, first_share=share)
                    cases.append({"sizes": sizes, "devices": devs, "first_share": share, "embed_bytes": eb,
                                  "head_bytes": hb, "map": dmap})
    return {"cases": cases}


def main(group: str) -> None:
    torch.set_num_threads(4)
    if group == "pins":
        (OUT / "pins.json").write_text(json.dumps(pins_dump(), indent=1, sort_keys=True) + "\n")
        (OUT / "placement.json").write_text(json.dumps(placement_dump(), sort_keys=True) + "\n")
        return
    if group == "tf4":
        gqa = lambda n: [("k", 2, 128)]  # noqa: E731
        tensors, meta = rope_cases(["qwen3-8b", "ernie-0.3b", "ernie-21b", "ministral-3b", "mistral-128b"],
                                   rotary_tf4, gqa)
        from kvt.mistral3 import load_tokenizer as mistral_tok

        toks = {"qwen3": tok_tf("qwen3-8b"), "ernie4_5": tok_tf("ernie-0.3b"),
                "mistral3": mistral_tok(local_files_only=True)}
        chat = chat_dump(["qwen3", "ernie4_5", "mistral3"], toks)
    elif group == "tf5":
        from kvt.glm5 import device_map_for
        from transformers import AutoConfig

        glm_cfg = AutoConfig.from_pretrained(str(Path(cfg_path("glm5.3")).parent))
        glm_map = device_map_for(glm_cfg, [f"cuda:{i}" for i in range(1, 8)], fp8=True, first_share=1.0)
        (OUT / "placement_glm5.json").write_text(json.dumps({"devices": [f"cuda:{i}" for i in range(1, 8)],
                                                             "map": glm_map}, indent=0, sort_keys=True) + "\n")
        mla = lambda n: [("rope_k", 1, 64)] + ([("index", 1, 128)] if n == "glm5.3" else [])  # noqa: E731
        tensors, meta = rope_cases(["glm4.7-flash", "glm5.3"], rotary_tf5, mla)
        t5 = tok_tf("glm5.3")
        chat = chat_dump(["glm4_flash", "glm5_high", "glm5_max", "glm5_low"], {f: t5 for f in
                                                                             ("glm4_flash", "glm5_high", "glm5_max",
                                                                              "glm5_low")})
    else:
        raise SystemExit(f"unknown group {group}")
    import transformers

    meta["_env"] = {"transformers": transformers.__version__, "torch": torch.__version__}
    save_file({k: v.contiguous().clone() for k, v in tensors.items()}, str(OUT / f"rope_{group}.safetensors"))
    (OUT / f"rope_{group}.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    chat["_env"] = meta["_env"]
    (OUT / f"chat_{group}.json").write_text(json.dumps(chat, indent=1, sort_keys=True) + "\n")
    print(group, len(tensors), "tensors", sorted(k for k in meta if not k.startswith("_")))


if __name__ == "__main__":
    main(sys.argv[1])
