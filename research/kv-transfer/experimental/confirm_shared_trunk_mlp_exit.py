import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DATASET_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
OFFSET = 36000
DOCS = 256
SEQ = 64
CUT = 35
OUT = Path(
    "results/kv-transfer-speculative-20260830/mapping-recovery/"
    "shared-trunk-8b-mlp-exit-confirmation.json"
)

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
matched = total = captured = 0
index = OFFSET
per_document = []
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
        output = model(
            input_ids=ids.to("cuda:1"),
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        raw = output.hidden_states[CUT]
        exit_hidden = raw + layer.mlp(layer.post_attention_layernorm(raw))
        predicted = model.lm_head(model.model.norm(exit_hidden)).argmax(-1)
        expected = model.lm_head(output.hidden_states[-1]).argmax(-1)
        document_matched = int((predicted == expected).sum())
        matched += document_matched
        total += expected.numel()
        per_document.append(document_matched / expected.numel())
        captured += 1
        if captured % 32 == 0:
            print(
                "JCODE_PROGRESS "
                + json.dumps({"current": captured, "total": DOCS, "phase": "confirmation"}),
                flush=True,
            )
payload = {
    "format": "shared-trunk-mlp-exit-confirmation-v1",
    "model": MODEL,
    "revision": REVISION,
    "dataset": "HuggingFaceFW/fineweb-edu/sample-10BT",
    "dataset_revision": DATASET_REVISION,
    "offset_start": OFFSET,
    "offset_end_exclusive": index,
    "documents": DOCS,
    "sequence_tokens": SEQ,
    "tokens": total,
    "cut_layers": CUT,
    "frozen_exit": "skip final self-attention; retain exact final MLP, final norm, and LM head",
    "matched": matched,
    "micro_top1_agreement": matched / total,
    "macro_document_top1_agreement": sum(per_document) / len(per_document),
    "selection_policy": "architecture frozen before this confirmation run",
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload), flush=True)
