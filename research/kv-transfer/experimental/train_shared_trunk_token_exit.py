# ruff: noqa

import json
from pathlib import Path

import torch
from datasets import load_dataset
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DATASET_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
CUT = 35
RANK = 1024
OUT = Path("results/kv-transfer-speculative-20260830/mapping-recovery/shared-trunk-8b-trained-exit-ce.json")

class ResidualExit(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self, x):
        return x + self.up(torch.nn.functional.silu(self.down(x)))

torch.manual_seed(20260830)
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REVISION, local_files_only=True, device_map={"": "cuda:1"},
    torch_dtype=torch.bfloat16, attn_implementation="sdpa",
).eval().requires_grad_(False)
dataset = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", revision=DATASET_REVISION)
xs, ys, labels = [], [], []
with torch.inference_mode():
    for index in range(30000, 30160):
        ids = tokenizer(dataset[index]["text"], return_tensors="pt", truncation=True, max_length=64, add_special_tokens=True).input_ids.to("cuda:1")
        if ids.shape[1] < 16:
            continue
        output = model(input_ids=ids, use_cache=False, output_hidden_states=True, return_dict=True)
        x = model.model.norm(output.hidden_states[CUT])[0]
        y = output.hidden_states[-1][0]
        label = model.lm_head(y).argmax(-1)
        xs.append(x.cpu().float()); ys.append(y.cpu().float()); labels.append(label.cpu())
        if (index - 29999) % 20 == 0:
            print(f"JCODE_PROGRESS {json.dumps({'current': index - 29999, 'total': 160, 'unit': 'captures'})}", flush=True)
assert len(xs) == 160
train_docs, val_docs = 112, 16
train_x, train_y, train_l = torch.cat(xs[:train_docs]), torch.cat(ys[:train_docs]), torch.cat(labels[:train_docs])
val_x, val_y, val_l = torch.cat(xs[train_docs:train_docs+val_docs]), torch.cat(ys[train_docs:train_docs+val_docs]), torch.cat(labels[train_docs:train_docs+val_docs])
eval_x, eval_y, eval_l = torch.cat(xs[train_docs+val_docs:]), torch.cat(ys[train_docs+val_docs:]), torch.cat(labels[train_docs+val_docs:])
adapter = ResidualExit(train_x.shape[1], RANK).to("cuda:1")
optimizer = torch.optim.AdamW(adapter.parameters(), lr=2e-4, weight_decay=1e-4)
best_score, best_state = -1.0, None
batch = 128
for epoch in range(20):
    adapter.train(); order = torch.randperm(train_x.shape[0])
    for start in range(0, len(order), batch):
        idx = order[start:start+batch]
        x = train_x[idx].to("cuda:1"); y = train_y[idx].to("cuda:1"); label = train_l[idx].to("cuda:1")
        z = adapter(x)
        logits = model.lm_head(z.to(torch.bfloat16)).float()
        loss = torch.nn.functional.cross_entropy(logits, label) + 0.03 * torch.nn.functional.mse_loss(z, y)
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    adapter.eval()
    with torch.inference_mode():
        matches = total = 0
        for start in range(0, len(val_x), batch):
            z = adapter(val_x[start:start+batch].to("cuda:1"))
            pred = model.lm_head(z.to(torch.bfloat16)).argmax(-1).cpu()
            gold = val_l[start:start+batch]
            matches += int((pred == gold).sum()); total += len(gold)
        score = matches / total
    print(json.dumps({"epoch": epoch, "validation_top1": score}), flush=True)
    if score > best_score:
        best_score = score; best_state = {k:v.detach().cpu().clone() for k,v in adapter.state_dict().items()}
adapter.load_state_dict(best_state); adapter.eval()
with torch.inference_mode():
    base_match = adapt_match = total = 0; base_cos = adapt_cos = 0.0
    for start in range(0, len(eval_x), batch):
        x=eval_x[start:start+batch].to("cuda:1"); y=eval_y[start:start+batch].to("cuda:1"); gold=eval_l[start:start+batch]
        z=adapter(x)
        base=model.lm_head(x.to(torch.bfloat16)).argmax(-1).cpu(); adapt=model.lm_head(z.to(torch.bfloat16)).argmax(-1).cpu()
        base_match += int((base==gold).sum()); adapt_match += int((adapt==gold).sum()); total += len(gold)
        base_cos += float(torch.nn.functional.cosine_similarity(x,y,dim=-1).sum()); adapt_cos += float(torch.nn.functional.cosine_similarity(z,y,dim=-1).sum())
result={"cut_layers":CUT,"rank":RANK,"train_documents":train_docs,"validation_documents":val_docs,"eval_documents":32,"eval_tokens":total,"best_validation_top1":best_score,"baseline_top1_agreement":base_match/total,"adapted_top1_agreement":adapt_match/total,"baseline_hidden_cosine":base_cos/total,"adapted_hidden_cosine":adapt_cos/total}
payload={"format":"shared-trunk-trained-exit-ce-v1","model":MODEL,"revision":REVISION,"dataset_revision":DATASET_REVISION,"offset":30000,"result":result}
OUT.write_text(json.dumps(payload,indent=2)+"\n"); print(json.dumps(result))
