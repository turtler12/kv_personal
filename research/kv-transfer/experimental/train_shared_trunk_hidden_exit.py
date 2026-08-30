import json
import random
from pathlib import Path

import torch
from datasets import load_dataset
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DATASET_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
CUTS = [32, 34, 35]
RANK = 512
OUT = Path("results/kv-transfer-speculative-20260830/mapping-recovery/shared-trunk-8b-trained-exit.json")

class ResidualExit(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self, x):
        return x + self.up(torch.nn.functional.silu(self.down(x)))

torch.manual_seed(20260830)
random.seed(20260830)
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REVISION, local_files_only=True, device_map={"": "cuda:1"},
    torch_dtype=torch.bfloat16, attn_implementation="sdpa",
).eval()
dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu", "sample-10BT", split="train",
    revision=DATASET_REVISION,
)
# A fresh diagnostic offset, disjoint from earlier 22k selection work.
texts = [dataset[i]["text"] for i in range(30000, 30160)]
captures = {cut: [] for cut in CUTS}
targets = []
with torch.inference_mode():
    for index, text in enumerate(texts):
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=64, add_special_tokens=True).input_ids.to("cuda:1")
        if ids.shape[1] < 16:
            continue
        output = model(input_ids=ids, use_cache=False, output_hidden_states=True, return_dict=True)
        targets.append(output.hidden_states[-1][0].to("cpu", dtype=torch.float16))
        for cut in CUTS:
            normalized = model.model.norm(output.hidden_states[cut])[0]
            captures[cut].append(normalized.to("cpu", dtype=torch.float16))
        if (index + 1) % 20 == 0:
            print(f"JCODE_PROGRESS {json.dumps({'current': index + 1, 'total': len(texts), 'unit': 'captures'})}", flush=True)

lengths = [item.shape[0] for item in targets]
assert len(lengths) >= 128
# Split by document, never by token.
train_docs = 128
train_target = torch.cat(targets[:train_docs]).float()
eval_target = torch.cat(targets[train_docs:]).float()
results = []
for cut in CUTS:
    train_x = torch.cat(captures[cut][:train_docs]).float()
    eval_x = torch.cat(captures[cut][train_docs:]).float()
    adapter = ResidualExit(train_x.shape[1], RANK).to("cuda:0", dtype=torch.float32)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=3e-4, weight_decay=1e-4)
    best = None
    best_state = None
    batch = 256
    for epoch in range(30):
        order = torch.randperm(train_x.shape[0])
        adapter.train()
        total = 0.0
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            x = train_x[idx].to("cuda:0")
            y = train_target[idx].to("cuda:0")
            pred = adapter(x)
            loss = torch.nn.functional.mse_loss(pred, y) + 0.1 * (1 - torch.nn.functional.cosine_similarity(pred, y, dim=-1).mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        adapter.eval()
        with torch.inference_mode():
            sample = torch.arange(min(2048, eval_x.shape[0]))
            pred = adapter(eval_x[sample].to("cuda:0"))
            val = float(torch.nn.functional.mse_loss(pred, eval_target[sample].to("cuda:0")).item())
        if best is None or val < best:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    adapter.load_state_dict(best_state)
    adapter.eval()
    matches_base = matches_adapt = count = 0
    cosine_base = cosine_adapt = 0.0
    eval_batch = 128
    with torch.inference_mode():
        for start in range(0, eval_x.shape[0], eval_batch):
            x = eval_x[start : start + eval_batch].to("cuda:0")
            y = eval_target[start : start + eval_batch].to("cuda:0")
            z = adapter(x)
            cosine_base += float(torch.nn.functional.cosine_similarity(x, y, dim=-1).sum().item())
            cosine_adapt += float(torch.nn.functional.cosine_similarity(z, y, dim=-1).sum().item())
            # Move compact hidden batches to the model GPU only for frozen-head evaluation.
            base_top = model.lm_head(x.to("cuda:1", dtype=torch.bfloat16)).argmax(-1).to("cpu")
            adapt_top = model.lm_head(z.to("cuda:1", dtype=torch.bfloat16)).argmax(-1).to("cpu")
            target_top = model.lm_head(y.to("cuda:1", dtype=torch.bfloat16)).argmax(-1).to("cpu")
            matches_base += int((base_top == target_top).sum())
            matches_adapt += int((adapt_top == target_top).sum())
            count += len(x)
    results.append({
        "cut_layers": cut, "rank": RANK, "train_documents": train_docs,
        "eval_documents": len(targets) - train_docs, "eval_tokens": count,
        "baseline_hidden_cosine": cosine_base / count,
        "adapted_hidden_cosine": cosine_adapt / count,
        "baseline_top1_agreement": matches_base / count,
        "adapted_top1_agreement": matches_adapt / count,
        "best_validation_mse": best,
    })
    print(json.dumps(results[-1]), flush=True)
payload = {"format": "shared-trunk-trained-exit-v1", "model": MODEL, "revision": REVISION, "dataset_revision": DATASET_REVISION, "offset": 30000, "results": results}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps({"output": str(OUT), "results": len(results)}))
