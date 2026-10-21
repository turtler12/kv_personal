"""Golden capture for tests/rope_audit: the OLD ``kvt.modeling.QwenRotaryAdapter`` strip / apply on each pinned model's
own rotary module (built from the pinned config.json, no weights), random keys, fp32 + bf16, at several position
sets including far / beyond-original-max positions. Never imported by the test suite. Run in separate processes:

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/rope_audit/capture_old.py tf4
    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kv_cache/.venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/rope_audit/capture_old.py tf5

tf4 (old production runtime for these): Qwen3, ERNIE-4.5, Ministral-3B / Mistral-Medium-3.5 (old kvt.mistral3
MistralConfig + MistralRotaryEmbedding). tf5 (the old GLM code ran on transformers 5.x): GLM-4.7-Flash, GLM-5.3.
Outputs ``old_<group>.safetensors`` + ``old_<group>.json``.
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
POSITIONS = {
    "1d": torch.arange(T),
    "2d": torch.tensor([list(range(T)), list(range(31490, 31490 + T))]),
    "far": torch.tensor([list(range(16381, 16381 + T)), list(range(262000, 262000 + T))]),
}


def cfg_path(name: str) -> str:
    repo, rev = PINS[name]
    return hf_hub_download(repo, "config.json", revision=rev, local_files_only=True)


def rotary_tf4(name: str):
    from transformers import AutoConfig

    if name.startswith(("mistral", "ministral")):
        from kvt.mistral3 import mistral_config, text_config_dict
        from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding

        cfg = mistral_config(text_config_dict(Path(cfg_path(name))))
        cfg.model_type = "ministral3"
        return cfg, MistralRotaryEmbedding(config=cfg)
    cfg = AutoConfig.from_pretrained(str(Path(cfg_path(name)).parent))
    if cfg.model_type == "qwen3":
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as R
    elif cfg.model_type == "ernie4_5":
        from transformers.models.ernie4_5.modeling_ernie4_5 import Ernie4_5RotaryEmbedding as R
    else:
        from transformers.models.ernie4_5_moe.modeling_ernie4_5_moe import Ernie4_5_MoeRotaryEmbedding as R
    return cfg, R(config=cfg)


def rotary_tf5(name: str):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(Path(cfg_path(name)).parent))
    if cfg.model_type == "glm4_moe_lite":
        from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteRotaryEmbedding as R
    else:
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaRotaryEmbedding as R
    return cfg, R(config=cfg)


def slots(name: str):
    if name == "glm4.7-flash":
        return [("rope_k", 1, 64)]
    if name == "glm5.3":
        return [("rope_k", 1, 64), ("index", 1, 128)]
    return [("k", 2, 128)]


def main(group: str) -> None:
    from kvt.modeling import QwenRotaryAdapter

    names = ["glm4.7-flash", "glm5.3"] if group == "tf5" else \
        ["qwen3-8b", "ernie-0.3b", "ernie-21b", "ministral-3b", "mistral-128b"]
    getter = rotary_tf5 if group == "tf5" else rotary_tf4
    g = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, object] = {}
    for name in names:
        cfg, rot = getter(name)
        adapter = QwenRotaryAdapter(SimpleNamespace(model=SimpleNamespace(rotary_emb=rot), config=cfg))
        tensors[f"{name}.inv_freq"] = rot.inv_freq.detach().clone().float()
        for slot, heads, dim in slots(name):
            for dt in (torch.float32, torch.bfloat16):
                for pk, pos in POSITIONS.items():
                    key = f"{name}.{slot}.{str(dt)[6:]}.{pk}"
                    x = torch.randn(2, heads, T, dim, generator=g).to(dt)
                    p = pos
                    tensors[f"{key}.x"] = x
                    tensors[f"{key}.pos"] = p.clone()
                    tensors[f"{key}.strip"] = adapter.strip_keys(x, p).contiguous()
                    tensors[f"{key}.apply"] = adapter.apply_keys(x, p).contiguous()
            meta[f"{name}.{slot}"] = {"convention": adapter.rope_convention, "head_dim": dim,
                                      "attention_scaling": adapter.attention_scaling,
                                      "rotary_dim": int(rot.inv_freq.numel() * 2)}
    import transformers

    meta["_env"] = {"transformers": transformers.__version__, "torch": torch.__version__}
    save_file(tensors, str(OUT / f"old_{group}.safetensors"))
    (OUT / f"old_{group}.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(group, len(tensors), "tensors")


if __name__ == "__main__":
    main(sys.argv[1])
