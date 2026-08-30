import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DATASET_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
OFFSET = 33200
DOCS = 64
SEQ = 64
CUT = 35
OUT = Path(
    "results/kv-transfer-speculative-20260830/mapping-recovery/"
    "shared-trunk-8b-final-layer-ablation.json"
)


def top1(model, hidden):
    return model.lm_head(model.model.norm(hidden)).argmax(-1)


tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    revision=REVISION,
    local_files_only=True,
    device_map={"": "cuda:1"},
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
).eval().requires_grad_(False)
dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    "sample-10BT",
    split="train",
    revision=DATASET_REVISION,
)
layer = model.model.layers[CUT]
intermediate = layer.mlp.gate_proj.weight.shape[0]
importance = (
    layer.mlp.gate_proj.weight.float().pow(2).sum(1).sqrt()
    * layer.mlp.up_proj.weight.float().pow(2).sum(1).sqrt()
    * layer.mlp.down_proj.weight.float().pow(2).sum(0).sqrt()
)
ranked = importance.argsort(descending=True)
fractions = [0.0, 0.125, 0.25, 0.5, 0.75, 1.0]
counts = {f: max(1, int(intermediate * f)) if f else 0 for f in fractions}
metrics = {
    "raw_exit": 0,
    "attention_only": 0,
    "mlp_only": 0,
    **{f"attention_plus_mlp_{f:.3f}": 0 for f in fractions},
    **{f"mlp_only_{f:.3f}": 0 for f in fractions},
}
total = 0
full_component_matches = 0
max_full_hidden_error = 0.0
index = OFFSET
captured = 0
with torch.inference_mode():
    while captured < DOCS:
        ids = tokenizer(
            dataset[index]["text"],
            return_tensors="pt",
            truncation=True,
            max_length=SEQ,
            add_special_tokens=True,
        ).input_ids
        index += 1
        if ids.shape[1] != SEQ:
            continue
        ids = ids.to("cuda:1")
        output = model(
            input_ids=ids,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        x = output.hidden_states[CUT]
        gold = model.lm_head(output.hidden_states[-1]).argmax(-1)
        positions = torch.arange(SEQ, device=x.device).unsqueeze(0)
        position_embeddings = model.model.rotary_emb(x, positions)
        mask = torch.full(
            (1, 1, SEQ, SEQ),
            torch.finfo(x.dtype).min,
            device=x.device,
            dtype=x.dtype,
        )
        mask = torch.triu(mask, diagonal=1)
        attn, _ = layer.self_attn(
            hidden_states=layer.input_layernorm(x),
            position_embeddings=position_embeddings,
            attention_mask=mask,
            cache_position=torch.arange(SEQ, device=x.device),
        )
        h_attn = x + attn
        mlp_in_attn = layer.post_attention_layernorm(h_attn)
        gate = torch.nn.functional.silu(layer.mlp.gate_proj(mlp_in_attn))
        up = layer.mlp.up_proj(mlp_in_attn)
        activation = gate * up
        full_hidden = h_attn + layer.mlp.down_proj(activation)
        max_full_hidden_error = max(
            max_full_hidden_error,
            float((model.model.norm(full_hidden) - output.hidden_states[-1]).abs().max()),
        )
        full_component_matches += int((top1(model, full_hidden) == gold).sum())
        metrics["raw_exit"] += int((top1(model, x) == gold).sum())
        metrics["attention_only"] += int((top1(model, h_attn) == gold).sum())
        h_mlp_only = x + layer.mlp(layer.post_attention_layernorm(x))
        metrics["mlp_only"] += int((top1(model, h_mlp_only) == gold).sum())
        mlp_input = layer.post_attention_layernorm(x)
        mlp_activation = (
            torch.nn.functional.silu(layer.mlp.gate_proj(mlp_input))
            * layer.mlp.up_proj(mlp_input)
        )
        for fraction in fractions:
            count = counts[fraction]
            if count == 0:
                hidden = h_attn
            elif count == intermediate:
                hidden = full_hidden
            else:
                selected = ranked[:count]
                partial = torch.nn.functional.linear(
                    activation[..., selected],
                    layer.mlp.down_proj.weight[:, selected],
                )
                hidden = h_attn + partial
            metrics[f"attention_plus_mlp_{fraction:.3f}"] += int(
                (top1(model, hidden) == gold).sum()
            )
            if count == 0:
                mlp_hidden = x
            elif count == intermediate:
                mlp_hidden = h_mlp_only
            else:
                selected = ranked[:count]
                partial = torch.nn.functional.linear(
                    mlp_activation[..., selected],
                    layer.mlp.down_proj.weight[:, selected],
                )
                mlp_hidden = x + partial
            metrics[f"mlp_only_{fraction:.3f}"] += int(
                (top1(model, mlp_hidden) == gold).sum()
            )
        total += gold.numel()
        captured += 1
        if captured % 8 == 0:
            print(
                "JCODE_PROGRESS "
                + json.dumps({"current": captured, "total": DOCS, "phase": "ablation"}),
                flush=True,
            )
payload = {
    "format": "shared-trunk-final-layer-ablation-v1",
    "model": MODEL,
    "revision": REVISION,
    "dataset_revision": DATASET_REVISION,
    "offset_start": OFFSET,
    "offset_end_exclusive": index,
    "documents": DOCS,
    "tokens": total,
    "cut_layers": CUT,
    "intermediate_width": intermediate,
    "fixed_weight_importance_ranking": "gate_row_l2 * up_row_l2 * down_column_l2",
    "selected_counts": {str(k): v for k, v in counts.items()},
    "agreement": {name: value / total for name, value in metrics.items()},
    "full_component_agreement": full_component_matches / total,
    "max_full_hidden_error": max_full_hidden_error,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload), flush=True)
