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
RANK = 1024
HEADS = 8
SEQ = 64
TRAIN_DOCS = 1024
VAL_DOCS = 64
EVAL_DOCS = 64
OFFSET = 32000
ROPE_THETA = 1_000_000.0
OUT = Path(
    "results/kv-transfer-speculative-20260830/mapping-recovery/"
    "shared-trunk-8b-rope-exit.json"
)
CHECKPOINT = OUT.with_suffix(".pt")


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps).to(x.dtype) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


class RoPEResidualExit(nn.Module):
    def __init__(self, width: int, rank: int, heads: int, seq: int) -> None:
        super().__init__()
        if rank % heads:
            raise ValueError("rank must be divisible by heads")
        self.heads = heads
        self.head_dim = rank // heads
        self.attn_norm = RMSNorm(width)
        self.q_proj = nn.Linear(width, rank, bias=False)
        self.k_proj = nn.Linear(width, rank, bias=False)
        self.v_proj = nn.Linear(width, rank, bias=False)
        self.o_proj = nn.Linear(rank, width, bias=False)
        self.mlp_norm = RMSNorm(width)
        self.gate_proj = nn.Linear(width, rank, bias=False)
        self.up_proj = nn.Linear(width, rank, bias=False)
        self.down_proj = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.o_proj.weight)
        nn.init.zeros_(self.down_proj.weight)
        frequencies = 1.0 / (
            ROPE_THETA
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        angles = torch.outer(torch.arange(seq, dtype=torch.float32), frequencies)
        embedding = torch.cat((angles, angles), dim=-1)
        self.register_buffer("rope_cos", embedding.cos()[None, None], persistent=False)
        self.register_buffer("rope_sin", embedding.sin()[None, None], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attn_norm(x)
        shape = (*h.shape[:2], self.heads, self.head_dim)
        q = self.q_proj(h).view(shape).transpose(1, 2)
        k = self.k_proj(h).view(shape).transpose(1, 2)
        v = self.v_proj(h).view(shape).transpose(1, 2)
        cos = self.rope_cos[:, :, : x.shape[1]]
        sin = self.rope_sin[:, :, : x.shape[1]]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attended = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )
        attended = attended.transpose(1, 2).reshape(*h.shape[:2], -1)
        z = x + self.o_proj(attended)
        h2 = self.mlp_norm(z)
        return z + self.down_proj(
            torch.nn.functional.silu(self.gate_proj(h2)) * self.up_proj(h2)
        )


def final_normalize(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.float().pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(variance + eps).to(x.dtype) * weight


def evaluate(
    adapter: nn.Module,
    x: torch.Tensor,
    labels: torch.Tensor,
    lm_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    batch: int = 2,
) -> tuple[float, float]:
    adapter.eval()
    base_matches = adapted_matches = total = 0
    with torch.inference_mode():
        for start in range(0, len(x), batch):
            xb = x[start : start + batch].to("cuda:0", dtype=torch.float32)
            gold = labels[start : start + batch].to("cuda:0")
            base_hidden = final_normalize(xb, norm_weight, norm_eps)
            adapted_hidden = final_normalize(adapter(xb), norm_weight, norm_eps)
            base = torch.nn.functional.linear(
                base_hidden.to(torch.bfloat16), lm_weight
            ).argmax(-1)
            adapted = torch.nn.functional.linear(
                adapted_hidden.to(torch.bfloat16), lm_weight
            ).argmax(-1)
            base_matches += int((base == gold).sum())
            adapted_matches += int((adapted == gold).sum())
            total += gold.numel()
    return base_matches / total, adapted_matches / total


torch.manual_seed(20260830)
tokenizer = AutoTokenizer.from_pretrained(
    MODEL, revision=REVISION, local_files_only=True
)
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
xs: list[torch.Tensor] = []
labels: list[torch.Tensor] = []
top_ids: list[torch.Tensor] = []
top_logits: list[torch.Tensor] = []
index = OFFSET
needed = TRAIN_DOCS + VAL_DOCS + EVAL_DOCS
with torch.inference_mode():
    while len(xs) < needed:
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
        x = output.hidden_states[CUT][0]
        logits = model.lm_head(output.hidden_states[-1][0]).float()
        values, indices = logits.topk(32, dim=-1)
        xs.append(x.cpu().to(torch.float16))
        labels.append(indices[:, 0].cpu())
        top_ids.append(indices.cpu().to(torch.int32))
        top_logits.append(values.cpu().to(torch.float16))
        if len(xs) % 64 == 0:
            print(
                "JCODE_PROGRESS "
                + json.dumps({"phase": "capture", "current": len(xs), "total": needed}),
                flush=True,
            )

x_all = torch.stack(xs)
label_all = torch.stack(labels)
top_id_all = torch.stack(top_ids).long()
top_logit_all = torch.stack(top_logits).float()
train_end = TRAIN_DOCS
val_end = TRAIN_DOCS + VAL_DOCS
train_x, val_x, eval_x = x_all[:train_end], x_all[train_end:val_end], x_all[val_end:]
train_l, val_l, eval_l = label_all[:train_end], label_all[train_end:val_end], label_all[val_end:]
train_ids = top_id_all[:train_end]
train_tlogits = top_logit_all[:train_end]

lm_weight = model.lm_head.weight.detach().to("cuda:0", dtype=torch.bfloat16)
norm_weight = model.model.norm.weight.detach().to("cuda:0", dtype=torch.float32)
norm_eps = float(model.model.norm.variance_epsilon)
adapter = RoPEResidualExit(WIDTH, RANK, HEADS, SEQ).to("cuda:0", dtype=torch.float32)
optimizer = torch.optim.AdamW(adapter.parameters(), lr=3e-5, weight_decay=1e-4)
best_score = -1.0
best_state: dict[str, torch.Tensor] | None = None
patience = 4
stale = 0
batch = 2
temperature = 2.0
history = []
for epoch in range(20):
    adapter.train()
    order = torch.randperm(TRAIN_DOCS)
    running = 0.0
    for start in range(0, TRAIN_DOCS, batch):
        doc_idx = order[start : start + batch]
        xb = train_x[doc_idx].to("cuda:0", dtype=torch.float32)
        gold = train_l[doc_idx].to("cuda:0")
        candidates = train_ids[doc_idx].to("cuda:0")
        teacher_candidate_logits = train_tlogits[doc_idx].to("cuda:0")
        z = final_normalize(adapter(xb), norm_weight, norm_eps)
        full_logits = torch.nn.functional.linear(z.to(torch.bfloat16), lm_weight).float()
        hard_loss = torch.nn.functional.cross_entropy(
            full_logits.view(-1, full_logits.shape[-1]), gold.view(-1)
        )
        candidate_logits = full_logits.gather(-1, candidates)
        teacher_p = torch.softmax(teacher_candidate_logits / temperature, dim=-1)
        candidate_kl = torch.nn.functional.kl_div(
            torch.log_softmax(candidate_logits / temperature, dim=-1),
            teacher_p,
            reduction="batchmean",
        ) * (temperature**2) / SEQ
        loss = 0.5 * hard_loss + 0.5 * candidate_kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()
        running += float(loss.detach()) * len(doc_idx)
    base_val, adapted_val = evaluate(
        adapter, val_x, val_l, lm_weight, norm_weight, norm_eps, batch
    )
    row = {
        "epoch": epoch,
        "train_loss": running / TRAIN_DOCS,
        "validation_baseline_top1": base_val,
        "validation_adapted_top1": adapted_val,
    }
    history.append(row)
    print("JCODE_PROGRESS " + json.dumps(row), flush=True)
    if adapted_val > best_score:
        best_score = adapted_val
        best_state = {
            name: value.detach().cpu().clone()
            for name, value in adapter.state_dict().items()
        }
        stale = 0
    else:
        stale += 1
        if stale >= patience:
            break

assert best_state is not None
adapter.load_state_dict(best_state)
base_eval, adapted_eval = evaluate(
    adapter, eval_x, eval_l, lm_weight, norm_weight, norm_eps, batch
)
CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
torch.save(
    {
        "state_dict": best_state,
        "model": MODEL,
        "revision": REVISION,
        "cut_layers": CUT,
        "rank": RANK,
        "heads": HEADS,
    },
    CHECKPOINT,
)
payload = {
    "format": "shared-trunk-rope-exit-v1",
    "model": MODEL,
    "revision": REVISION,
    "dataset": "HuggingFaceFW/fineweb-edu/sample-10BT",
    "dataset_revision": DATASET_REVISION,
    "offset_start": OFFSET,
    "offset_end_exclusive": index,
    "split_by_document": {
        "train": TRAIN_DOCS,
        "validation": VAL_DOCS,
        "heldout": EVAL_DOCS,
    },
    "sequence_tokens": SEQ,
    "cut_layers": CUT,
    "rank": RANK,
    "attention_heads": HEADS,
    "teacher_topk": 32,
    "temperature": temperature,
    "best_validation_top1": best_score,
    "heldout_tokens": int(eval_l.numel()),
    "heldout_baseline_top1": base_eval,
    "heldout_adapted_top1": adapted_eval,
    "history": history,
    "checkpoint": str(CHECKPOINT),
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload), flush=True)
