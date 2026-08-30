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
WIDTH = 4096
COMPACT = 4096
SEQ = 64
TRAIN_DOCS = 1024
VAL_DOCS = 64
EVAL_DOCS = 64
OFFSET = 34000
OUT = Path("results/kv-transfer-speculative-20260830/mapping-recovery/shared-trunk-8b-compact-mlp-exit.json")
CHECKPOINT = OUT.with_suffix(".pt")


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width), requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps).to(x.dtype) * self.weight


class CompactMLPExit(nn.Module):
    def __init__(self, norm: nn.Module, teacher_mlp: nn.Module, selected: torch.Tensor) -> None:
        super().__init__()
        self.norm = RMSNorm(WIDTH, float(norm.variance_epsilon))
        self.norm.weight.data.copy_(norm.weight.detach().float().cpu())
        self.gate = nn.Linear(WIDTH, COMPACT, bias=False)
        self.up = nn.Linear(WIDTH, COMPACT, bias=False)
        self.down = nn.Linear(COMPACT, WIDTH, bias=False)
        self.gate.weight.data.copy_(teacher_mlp.gate_proj.weight[selected].detach().float().cpu())
        self.up.weight.data.copy_(teacher_mlp.up_proj.weight[selected].detach().float().cpu())
        self.down.weight.data.copy_(teacher_mlp.down_proj.weight[:, selected].detach().float().cpu())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.down(torch.nn.functional.silu(self.gate(h)) * self.up(h))


def final_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.float().pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(variance + eps).to(x.dtype) * weight


def evaluate(adapter, x, labels, lm_weight, norm_weight, norm_eps, batch=2):
    adapter.eval(); base = adapted = total = 0
    with torch.inference_mode():
        for start in range(0, len(x), batch):
            xb=x[start:start+batch].to("cuda:0",dtype=torch.float32)
            gold=labels[start:start+batch].to("cuda:0")
            base_logits=torch.nn.functional.linear(final_norm(xb,norm_weight,norm_eps).to(torch.bfloat16),lm_weight)
            adapt_logits=torch.nn.functional.linear(final_norm(adapter(xb),norm_weight,norm_eps).to(torch.bfloat16),lm_weight)
            base += int((base_logits.argmax(-1)==gold).sum())
            adapted += int((adapt_logits.argmax(-1)==gold).sum())
            total += gold.numel()
    return base/total, adapted/total


torch.manual_seed(20260830)
tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,local_files_only=True,device_map={"":"cuda:1"},torch_dtype=torch.bfloat16,attn_implementation="sdpa").eval().requires_grad_(False)
dataset=load_dataset("HuggingFaceFW/fineweb-edu","sample-10BT",split="train",revision=DATASET_REVISION)
layer=model.model.layers[CUT]
xs=[]; labels=[]; topids=[]; toplogits=[]
importance=torch.zeros(layer.mlp.gate_proj.weight.shape[0],device="cuda:1",dtype=torch.float64)
index=OFFSET; needed=TRAIN_DOCS+VAL_DOCS+EVAL_DOCS
with torch.inference_mode():
    while len(xs)<needed:
        ids=tokenizer(dataset[index]["text"],return_tensors="pt",truncation=True,max_length=SEQ,add_special_tokens=True).input_ids
        index+=1
        if ids.shape[1]!=SEQ: continue
        out=model(input_ids=ids.to("cuda:1"),use_cache=False,output_hidden_states=True,return_dict=True)
        x=out.hidden_states[CUT][0]
        logits=model.lm_head(out.hidden_states[-1][0]).float(); values,indices=logits.topk(32,dim=-1)
        if len(xs)<TRAIN_DOCS:
            h=layer.post_attention_layernorm(x)
            act=torch.nn.functional.silu(layer.mlp.gate_proj(h))*layer.mlp.up_proj(h)
            importance += act.abs().double().mean(0)*layer.mlp.down_proj.weight.float().pow(2).sum(0).sqrt().double()
        xs.append(x.cpu().half());labels.append(indices[:,0].cpu());topids.append(indices.cpu().int());toplogits.append(values.cpu().half())
        if len(xs)%64==0: print("JCODE_PROGRESS "+json.dumps({"phase":"capture","current":len(xs),"total":needed}),flush=True)
selected=importance.topk(COMPACT).indices
xall=torch.stack(xs); lall=torch.stack(labels); idsall=torch.stack(topids).long(); tlall=torch.stack(toplogits).float()
train_x=xall[:TRAIN_DOCS]; val_x=xall[TRAIN_DOCS:TRAIN_DOCS+VAL_DOCS]; eval_x=xall[-EVAL_DOCS:]
train_l=lall[:TRAIN_DOCS]; val_l=lall[TRAIN_DOCS:TRAIN_DOCS+VAL_DOCS]; eval_l=lall[-EVAL_DOCS:]
train_ids=idsall[:TRAIN_DOCS]; train_tl=tlall[:TRAIN_DOCS]
adapter=CompactMLPExit(layer.post_attention_layernorm,layer.mlp,selected).to("cuda:0",dtype=torch.float32)
lm_weight=model.lm_head.weight.detach().to("cuda:0",dtype=torch.bfloat16)
norm_weight=model.model.norm.weight.detach().to("cuda:0",dtype=torch.float32); norm_eps=float(model.model.norm.variance_epsilon)
optimizer=torch.optim.AdamW(adapter.parameters(),lr=2e-5,weight_decay=1e-3)
best=-1.0; best_state=None; stale=0; history=[]; temperature=2.0; batch=2
for epoch in range(12):
    adapter.train(); order=torch.randperm(TRAIN_DOCS); running=0.0
    for start in range(0,TRAIN_DOCS,batch):
        di=order[start:start+batch]; xb=train_x[di].to("cuda:0",dtype=torch.float32); gold=train_l[di].to("cuda:0")
        candidates=train_ids[di].to("cuda:0"); teacher=train_tl[di].to("cuda:0")
        z=final_norm(adapter(xb),norm_weight,norm_eps)
        logits=torch.nn.functional.linear(z.to(torch.bfloat16),lm_weight).float()
        hard=torch.nn.functional.cross_entropy(logits.view(-1,logits.shape[-1]),gold.view(-1))
        student=logits.gather(-1,candidates); teacher_p=torch.softmax(teacher/temperature,dim=-1)
        kl=torch.nn.functional.kl_div(torch.log_softmax(student/temperature,dim=-1),teacher_p,reduction="batchmean")*(temperature**2)/SEQ
        loss=.6*hard+.4*kl
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.0);optimizer.step();running+=float(loss.detach())*len(di)
    bv,av=evaluate(adapter,val_x,val_l,lm_weight,norm_weight,norm_eps,batch)
    row={"epoch":epoch,"loss":running/TRAIN_DOCS,"validation_baseline":bv,"validation_adapted":av};history.append(row);print("JCODE_PROGRESS "+json.dumps(row),flush=True)
    if av>best:
        best=av;best_state={k:v.detach().cpu().clone() for k,v in adapter.state_dict().items()};stale=0
    else:
        stale+=1
        if stale>=3: break
assert best_state is not None
adapter.load_state_dict(best_state);be,ae=evaluate(adapter,eval_x,eval_l,lm_weight,norm_weight,norm_eps,batch)
CHECKPOINT.parent.mkdir(parents=True,exist_ok=True);torch.save({"state_dict":best_state,"selected":selected.cpu(),"model":MODEL,"revision":REVISION},CHECKPOINT)
payload={"format":"shared-trunk-compact-mlp-exit-v1","model":MODEL,"revision":REVISION,"dataset_revision":DATASET_REVISION,"offset_start":OFFSET,"offset_end_exclusive":index,"split_by_document":{"train":TRAIN_DOCS,"validation":VAL_DOCS,"heldout":EVAL_DOCS},"sequence_tokens":SEQ,"cut_layers":CUT,"teacher_mlp_width":int(importance.numel()),"compact_mlp_width":COMPACT,"best_validation_top1":best,"heldout_tokens":int(eval_l.numel()),"heldout_baseline_top1":be,"heldout_adapted_top1":ae,"history":history,"checkpoint":str(CHECKPOINT)}
OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(payload,indent=2)+"\n");print(json.dumps(payload),flush=True)
