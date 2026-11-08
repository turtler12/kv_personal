"""Train a pinned Qwen3-1.7B student from sparse teacher distributions.

The module deliberately implements LoRA rather than depending on PEFT.  Heavy
imports and model downloads occur only in :func:`train`, so validation and math
helpers remain usable in CPU-only tooling and tests.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
TRANSFORMERS_PIN = "4.57.3"
LORA_TARGETS = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)
BASE_REQUIRED_FIELDS = frozenset(
    {"id", "domain", "split", "prompt", "reference", "task_type", "teacher_token_ids"}
)
CAMPAIGN_SPLITS = frozenset({"train", "val", "id_test", "ood_subject", "ood_task"})


def _local_snapshot() -> Path | None:
    slug = "models--" + MODEL_ID.replace("/", "--")
    roots = [
        Path(os.environ.get("HF_HOME", "")).expanduser() if os.environ.get("HF_HOME") else None,
        Path.home() / ".cache" / "huggingface",
    ]
    for root in roots:
        if root is None:
            continue
        candidate = root / "hub" / slug / "snapshots" / MODEL_REVISION
        if (candidate / "config.json").is_file():
            return candidate
    return None


@dataclasses.dataclass(frozen=True)
class TeacherRecord:
    id: str
    domain: str
    split: str
    prompt: str
    reference: str
    task_type: str
    teacher_token_ids: tuple[int, ...]
    teacher_topk_ids: tuple[tuple[int, ...], ...]
    teacher_topk_logprobs: tuple[tuple[float, ...], ...]


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    input: Path
    output: Path
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    lr: float = 2e-4
    kd_weight: float = 0.5
    kd_objective: str = "ce"
    epochs: int = 3
    max_steps: int | None = None
    effective_batch: int = 32
    micro_batch: int = 1
    max_length: int = 4096
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    seed: int = 17
    eval_every: int = 100
    patience: int = 5
    min_delta: float = 0.0
    train_domains: tuple[str, ...] | None = None
    resume: bool = False
    init_adapter: Path | None = None

    def __post_init__(self) -> None:
        if self.rank <= 0 or self.alpha <= 0 or self.lr <= 0:
            raise ValueError("rank, alpha, and lr must be positive")
        if not 0.0 <= self.dropout < 1.0 or not 0.0 <= self.kd_weight <= 1.0:
            raise ValueError("dropout must be in [0, 1) and kd_weight in [0, 1]")
        if self.kd_objective not in {"ce", "kl"}:
            raise ValueError("kd_objective must be 'ce' or 'kl'")
        if self.epochs <= 0 or self.eval_every <= 0 or self.patience <= 0:
            raise ValueError("epochs, eval_every, and patience must be positive")
        if self.resume and self.init_adapter is not None:
            raise ValueError("resume and init_adapter are mutually exclusive")


def validate_record(
    raw: Mapping[str, Any], *, line_number: int | None = None
) -> TeacherRecord:
    """Validate and normalize one teacher JSON object."""
    where = f"line {line_number}: " if line_number is not None else ""
    missing = BASE_REQUIRED_FIELDS - raw.keys()
    if missing:
        raise ValueError(f"{where}missing fields: {', '.join(sorted(missing))}")

    def text(name: str) -> str:
        value = raw[name]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{where}{name} must be a non-empty string")
        return value

    split = text("split")
    if split not in CAMPAIGN_SPLITS:
        allowed = ", ".join(sorted(CAMPAIGN_SPLITS))
        raise ValueError(f"{where}split must be one of {allowed}, got {split!r}")
    tokens = raw["teacher_token_ids"]
    packed_topk = raw.get("teacher_token_topk")
    if packed_topk is not None:
        if not isinstance(packed_topk, list) or any(
            not isinstance(row, dict) for row in packed_topk
        ):
            raise ValueError(f"{where}teacher_token_topk must be a list of objects")
        ids = [row.get("topk_token_ids") for row in packed_topk]
        lps = [row.get("topk_logprobs") for row in packed_topk]
    else:
        if "teacher_topk_ids" not in raw or "teacher_topk_logprobs" not in raw:
            raise ValueError(
                f"{where}missing teacher_token_topk "
                "(or legacy teacher_topk_ids/teacher_topk_logprobs)"
            )
        ids = raw["teacher_topk_ids"]
        lps = raw["teacher_topk_logprobs"]
    if (
        not isinstance(tokens, list)
        or not tokens
        or any(type(x) is not int or x < 0 for x in tokens)
    ):
        raise ValueError(
            f"{where}teacher_token_ids must be a non-empty list of non-negative integers"
        )
    if (
        not isinstance(ids, list)
        or not isinstance(lps, list)
        or len(ids) != len(tokens)
        or len(lps) != len(tokens)
    ):
        raise ValueError(
            f"{where}teacher top-k rows must align one-to-one with teacher_token_ids"
        )
    norm_ids: list[tuple[int, ...]] = []
    norm_lps: list[tuple[float, ...]] = []
    for i, (row_ids, row_lps) in enumerate(zip(ids, lps)):
        if (
            not isinstance(row_ids, list)
            or not row_ids
            or any(type(x) is not int or x < 0 for x in row_ids)
        ):
            raise ValueError(
                f"{where}teacher_topk_ids[{i}] must be non-empty non-negative integer IDs"
            )
        if not isinstance(row_lps, list) or len(row_lps) != len(row_ids):
            raise ValueError(
                f"{where}teacher top-k IDs/logprobs differ in width at response token {i}"
            )
        if any(
            not isinstance(x, (int, float)) or not math.isfinite(float(x))
            for x in row_lps
        ):
            raise ValueError(
                f"{where}teacher_topk_logprobs[{i}] contains a non-finite value"
            )
        if len(set(row_ids)) != len(row_ids):
            raise ValueError(
                f"{where}teacher_topk_ids[{i}] contains duplicate token IDs"
            )
        norm_ids.append(tuple(row_ids))
        norm_lps.append(tuple(float(x) for x in row_lps))
    return TeacherRecord(
        text("id"),
        text("domain"),
        split,
        text("prompt"),
        text("reference"),
        text("task_type"),
        tuple(tokens),
        tuple(norm_ids),
        tuple(norm_lps),
    )


def load_jsonl(path: str | Path) -> list[TeacherRecord]:
    records: list[TeacherRecord] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"line {line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(raw, dict):
                raise ValueError(f"line {line_number}: record must be a JSON object")
            record = validate_record(raw, line_number=line_number)
            if record.id in seen:
                raise ValueError(f"line {line_number}: duplicate id {record.id!r}")
            seen.add(record.id)
            records.append(record)
    if not records:
        raise ValueError("input JSONL contains no records")
    return records


def optimizer_steps(
    num_examples: int, epochs: int, effective_batch: int, max_steps: int | None = None
) -> int:
    """Number of optimizer updates, including a final partial effective batch."""
    if num_examples <= 0 or epochs <= 0 or effective_batch <= 0:
        raise ValueError("num_examples, epochs, and effective_batch must be positive")
    planned = math.ceil(num_examples * epochs / effective_batch)
    return min(planned, max_steps) if max_steps is not None else planned


def cosine_schedule(step: int, total_steps: int, warmup_steps: int) -> float:
    """Warmup then cosine multiplier. ``step`` is zero based."""
    if total_steps <= 0 or warmup_steps < 0:
        raise ValueError("invalid schedule dimensions")
    if warmup_steps and step < warmup_steps:
        return (step + 1) / warmup_steps
    if total_steps <= warmup_steps:
        return 1.0
    progress = min(1.0, max(0.0, (step - warmup_steps) / (total_steps - warmup_steps)))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def sparse_distillation_loss(
    student_logits: Any,
    topk_ids: Any,
    topk_logprobs: Any,
    mask: Any | None = None,
    *,
    objective: str = "ce",
) -> Any:
    """Sparse teacher CE or top-k-renormalized KL, averaged over unmasked tokens.

    The teacher log probabilities are normalized within the recorded top-k set.
    For KL, the student is likewise normalized over that set, making the loss a
    proper non-negative KL despite the omitted vocabulary tail.
    """
    import torch
    import torch.nn.functional as F

    if objective not in {"ce", "kl"}:
        raise ValueError("objective must be 'ce' or 'kl'")
    gathered = torch.gather(student_logits.float(), -1, topk_ids.long())
    teacher_logp = F.log_softmax(topk_logprobs.float(), dim=-1)
    teacher_p = teacher_logp.exp()
    if objective == "ce":
        student_logp = F.log_softmax(student_logits.float(), dim=-1)
        student_topk_logp = torch.gather(student_logp, -1, topk_ids.long())
        per_token = -(teacher_p * student_topk_logp).sum(-1)
    else:
        student_topk_logp = F.log_softmax(gathered, dim=-1)
        per_token = (teacher_p * (teacher_logp - student_topk_logp)).sum(-1)
    if mask is None:
        return per_token.mean()
    weights = mask.to(per_token.dtype)
    denom = weights.sum().clamp_min(1.0)
    return (per_token * weights).sum() / denom


def is_lora_target(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in LORA_TARGETS


def lora_target_names(model: Any) -> list[str]:
    """Return deterministic names of supported linear projection modules."""
    import torch

    return [
        name
        for name, module in model.named_modules()
        if is_lora_target(name) and isinstance(module, torch.nn.Linear)
    ]


def _parent_module(model: Any, dotted_name: str) -> tuple[Any, str]:
    parent = model
    parts = dotted_name.split(".")
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    return parent, parts[-1]


def apply_lora(
    model: Any,
    *,
    rank: int,
    alpha: float,
    dropout: float,
    state_dict: Mapping[str, Any] | None = None,
) -> Any:
    """Freeze ``model`` and replace Qwen projection linears with manual LoRA wrappers."""
    import torch

    if rank <= 0 or alpha <= 0 or not 0.0 <= dropout < 1.0:
        raise ValueError("rank/alpha must be positive and dropout in [0, 1)")

    class LoRALinear(torch.nn.Module):
        def __init__(self, base: Any, key: str) -> None:
            super().__init__()
            self.base = base
            self.rank, self.scaling = rank, alpha / rank
            self.dropout = torch.nn.Dropout(dropout)
            self.lora_A = torch.nn.Parameter(
                torch.empty(
                    rank,
                    base.in_features,
                    dtype=torch.float32,
                    device=base.weight.device,
                )
            )
            self.lora_B = torch.nn.Parameter(
                torch.zeros(
                    base.out_features,
                    rank,
                    dtype=torch.float32,
                    device=base.weight.device,
                )
            )
            torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            if state_dict is not None:
                self.lora_A.data.copy_(state_dict[f"{key}.lora_A"].float())
                self.lora_B.data.copy_(state_dict[f"{key}.lora_B"].float())

        def forward(self, x: Any) -> Any:
            base_out = self.base(x)
            update = (
                self.dropout(x).float() @ self.lora_A.t() @ self.lora_B.t()
            ) * self.scaling
            return base_out + update.to(base_out.dtype)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    names = lora_target_names(model)
    if not names:
        raise ValueError("model exposes none of the required LoRA projection targets")
    for name in names:
        parent, leaf = _parent_module(model, name)
        base = getattr(parent, leaf)
        setattr(parent, leaf, LoRALinear(base, name))
    return model


def adapter_state_dict(model: Any) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            state[f"{name}.lora_A"] = module.lora_A.detach().float().cpu().contiguous()
            state[f"{name}.lora_B"] = module.lora_B.detach().float().cpu().contiguous()
    if not state:
        raise ValueError("model has no LoRA adapters")
    return state


def save_adapter(
    model: Any, path: str | Path, metadata: Mapping[str, str] | None = None
) -> None:
    from safetensors.torch import save_file

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    try:
        save_file(adapter_state_dict(model), temporary, metadata=dict(metadata or {}))
        os.replace(temporary, destination)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def load_adapter(
    model: Any, path: str | Path, *, rank: int, alpha: float, dropout: float = 0.0
) -> Any:
    """Apply a saved adapter to a freshly loaded base model for evaluation."""
    from safetensors.torch import load_file

    return apply_lora(
        model,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        state_dict=load_file(str(path), device="cpu"),
    )


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def _encode(record: TeacherRecord, tokenizer: Any, max_length: int) -> dict[str, Any]:
    import torch

    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": record.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    response_ids = list(record.teacher_token_ids)
    if len(response_ids) != len(record.teacher_topk_ids):
        raise ValueError(f"record {record.id}: response/teacher length mismatch")
    overflow = max(0, len(prompt_ids) + len(response_ids) - max_length)
    prompt_ids = prompt_ids[overflow:]
    if len(prompt_ids) + len(response_ids) > max_length:
        response_ids = response_ids[:max_length]
    n = len(response_ids)
    if n == 0:
        raise ValueError(
            f"record {record.id}: no response tokens fit max_length={max_length}"
        )
    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + response_ids
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "prompt_len": len(prompt_ids),
        "topk_ids": record.teacher_topk_ids[:n],
        "topk_logprobs": record.teacher_topk_logprobs[:n],
    }


def _collate(items: Sequence[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    import torch

    max_len = max(len(x["input_ids"]) for x in items)
    max_k = max(len(row) for x in items for row in x["topk_ids"])
    b = len(items)
    input_ids = torch.full((b, max_len), pad_id, dtype=torch.long)
    labels = torch.full((b, max_len), -100, dtype=torch.long)
    attention = torch.zeros((b, max_len), dtype=torch.long)
    kd_ids = torch.zeros((b, max_len - 1, max_k), dtype=torch.long)
    kd_lps = torch.full((b, max_len - 1, max_k), -1e9, dtype=torch.float32)
    kd_mask = torch.zeros((b, max_len - 1), dtype=torch.bool)
    for i, item in enumerate(items):
        length, prompt_len = len(item["input_ids"]), item["prompt_len"]
        input_ids[i, :length], labels[i, :length], attention[i, :length] = (
            item["input_ids"],
            item["labels"],
            1,
        )
        for j, (ids, lps) in enumerate(zip(item["topk_ids"], item["topk_logprobs"])):
            position = prompt_len + j - 1
            if 0 <= position < max_len - 1:
                kd_ids[i, position, : len(ids)] = torch.tensor(ids)
                kd_lps[i, position, : len(lps)] = torch.tensor(lps)
                kd_mask[i, position] = True
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention,
        "kd_ids": kd_ids,
        "kd_logprobs": kd_lps,
        "kd_mask": kd_mask,
    }


def train(config: TrainConfig) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    import transformers
    from torch.utils.data import DataLoader

    if transformers.__version__ != TRANSFORMERS_PIN:
        raise RuntimeError(
            f"transformers=={TRANSFORMERS_PIN} required, found {transformers.__version__}"
        )
    if config.output.exists() and any(config.output.iterdir()) and not config.resume:
        raise FileExistsError(
            f"refusing to overwrite non-empty {config.output}; pass --resume"
        )
    if (
        config.effective_batch < config.micro_batch
        or config.effective_batch % config.micro_batch
    ):
        raise ValueError("effective_batch must be a multiple of micro_batch")
    records = load_jsonl(config.input)
    train_records = [
        r
        for r in records
        if r.split == "train"
        and (config.train_domains is None or r.domain in config.train_domains)
    ]
    val_records = [r for r in records if r.split == "val"]
    if not train_records or not val_records:
        raise ValueError("JSONL must contain at least one train and one val record")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    local_snapshot = _local_snapshot()
    source = str(local_snapshot) if local_snapshot is not None else MODEL_ID
    pin_kwargs = {} if local_snapshot is not None else {"revision": MODEL_REVISION}
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        source,
        trust_remote_code=False,
        local_files_only=True,
        **pin_kwargs,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = transformers.AutoModelForCausalLM.from_pretrained(
        source,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="sdpa",
        local_files_only=True,
        **pin_kwargs,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("training the bf16 Qwen student requires CUDA")
    model.cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    adapter_path = config.output / "adapter.safetensors"
    resume_adapter_path = config.output / "adapter-resume.safetensors"
    if config.resume:
        if not resume_adapter_path.exists():
            raise FileNotFoundError(f"resume adapter not found: {resume_adapter_path}")
        load_adapter(
            model,
            resume_adapter_path,
            rank=config.rank,
            alpha=config.alpha,
            dropout=config.dropout,
        )
    elif config.init_adapter is not None:
        load_adapter(
            model,
            config.init_adapter,
            rank=config.rank,
            alpha=config.alpha,
            dropout=config.dropout,
        )
    else:
        apply_lora(model, rank=config.rank, alpha=config.alpha, dropout=config.dropout)
    encoded_train = [_encode(r, tokenizer, config.max_length) for r in train_records]
    encoded_val = [_encode(r, tokenizer, config.max_length) for r in val_records]
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        encoded_train,
        batch_size=config.micro_batch,
        shuffle=True,
        generator=generator,
        collate_fn=lambda x: _collate(x, tokenizer.pad_token_id),
    )
    val_loader = DataLoader(
        encoded_val,
        batch_size=config.micro_batch,
        shuffle=False,
        collate_fn=lambda x: _collate(x, tokenizer.pad_token_id),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=config.lr, weight_decay=config.weight_decay
    )
    total = optimizer_steps(
        len(encoded_train), config.epochs, config.effective_batch, config.max_steps
    )
    warmup = int(total * config.warmup_ratio)
    start_step = 0
    best = float("inf")
    bad = 0
    checkpoint = config.output / "optimizer.pt"
    if config.resume:
        if not checkpoint.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        best, bad = state["best_val"], state["bad_evals"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
    config.output.mkdir(parents=True, exist_ok=True)
    grad_accum = config.effective_batch // config.micro_batch

    def loss_batch(batch: dict[str, Any]) -> Any:
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        logits = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).logits
        ce = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            batch["labels"][:, 1:].reshape(-1),
            ignore_index=-100,
        )
        kd = sparse_distillation_loss(
            logits[:, :-1],
            batch["kd_ids"],
            batch["kd_logprobs"],
            batch["kd_mask"],
            objective=config.kd_objective,
        )
        return (1.0 - config.kd_weight) * ce + config.kd_weight * kd

    def evaluate() -> float:
        model.eval()
        values = []
        with torch.no_grad():
            for batch in val_loader:
                values.append(float(loss_batch(batch)))
        model.train()
        return sum(values) / len(values)

    step = start_step
    micro = 0
    optimizer.zero_grad(set_to_none=True)
    model.train()
    stop = False
    for _epoch in range(config.epochs):
        for batch in loader:
            (loss_batch(batch) / grad_accum).backward()
            micro += 1
            if micro % grad_accum:
                continue
            lr_scale = cosine_schedule(step, total, warmup)
            for group in optimizer.param_groups:
                group["lr"] = config.lr * lr_scale
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            should_eval = step % config.eval_every == 0 or step >= total
            if should_eval:
                val = evaluate()
                if val < best - config.min_delta:
                    best, bad = val, 0
                    save_adapter(
                        model,
                        adapter_path,
                        {
                            "model_id": MODEL_ID,
                            "model_revision": MODEL_REVISION,
                            "rank": str(config.rank),
                            "alpha": str(config.alpha),
                        },
                    )
                else:
                    bad += 1
                save_adapter(
                    model,
                    resume_adapter_path,
                    {
                        "model_id": MODEL_ID,
                        "model_revision": MODEL_REVISION,
                        "rank": str(config.rank),
                        "alpha": str(config.alpha),
                    },
                )
                torch.save(
                    {
                        "optimizer": optimizer.state_dict(),
                        "step": step,
                        "best_val": best,
                        "bad_evals": bad,
                        "python_rng": random.getstate(),
                        "torch_rng": torch.get_rng_state(),
                    },
                    checkpoint.with_suffix(".tmp"),
                )
                os.replace(checkpoint.with_suffix(".tmp"), checkpoint)
                if bad >= config.patience:
                    stop = True
            if stop or step >= total:
                break
        if stop or step >= total:
            break
    if not stop and step < total and micro % grad_accum:
        partial = micro % grad_accum
        for parameter in params:
            if parameter.grad is not None:
                parameter.grad.mul_(grad_accum / partial)
        lr_scale = cosine_schedule(step, total, warmup)
        for group in optimizer.param_groups:
            group["lr"] = config.lr * lr_scale
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        val = evaluate()
        if val < best - config.min_delta:
            best, bad = val, 0
            save_adapter(
                model,
                adapter_path,
                {
                    "model_id": MODEL_ID,
                    "model_revision": MODEL_REVISION,
                    "rank": str(config.rank),
                    "alpha": str(config.alpha),
                },
            )
        else:
            bad += 1
        save_adapter(
            model,
            resume_adapter_path,
            {
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "rank": str(config.rank),
                "alpha": str(config.alpha),
            },
        )
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "step": step,
                "best_val": best,
                "bad_evals": bad,
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
            },
            checkpoint.with_suffix(".tmp"),
        )
        os.replace(checkpoint.with_suffix(".tmp"), checkpoint)
    digest = hashlib.sha256(config.input.read_bytes()).hexdigest()
    provenance = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "transformers": TRANSFORMERS_PIN,
        "input_sha256": digest,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "completed_steps": step,
        "best_val_loss": best,
        "stopped_early": stop,
        "config": {
            **dataclasses.asdict(config),
            "input": str(config.input),
            "output": str(config.output),
            "init_adapter": str(config.init_adapter) if config.init_adapter else None,
        },
    }
    _atomic_json(config.output / "provenance.json", provenance)
    return provenance


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--kd-weight", type=float, default=0.5)
    p.add_argument("--kd-objective", choices=("ce", "kl"), default="ce")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--effective-batch", type=int, default=32)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min-delta", type=float, default=0.0)
    p.add_argument(
        "--train-domains",
        type=lambda value: tuple(
            part.strip() for part in value.split(",") if part.strip()
        ),
        help="comma-separated domains for train rows; validation uses the full val split",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--init-adapter",
        type=Path,
        help="warm-start from adapter weights without restoring optimizer state",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = vars(build_parser().parse_args(argv))
    train(TrainConfig(**args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
