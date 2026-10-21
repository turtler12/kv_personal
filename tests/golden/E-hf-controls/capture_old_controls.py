"""Golden values from the OLD controls (transformers 4.57.3) for ``tests/controls/test_ctl_golden.py``. Run in a separate
process with the old venv, from outside the repo:

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/E-hf-controls/capture_old_controls.py

A tiny random fp32 Qwen3 pair (source 2 layers / hidden 32, receiver 3 layers / hidden 48, both 2 KV heads x 16).

* ``lora``: the A+LoRA task-mode loop of ``~/kvt_ref/kvt/reason_sft.py`` ``fit_task`` (lines 207-389) run with the
  old helpers (``add_lora``, ``task_stage2.teacher_rows``, ``distill.full_forward_kl``, ``distill._cosine_lr``,
  ``early_stop.PatienceTracker``) on trace items; the loop body is copied verbatim minus I/O, the flash-SDPA kernel
  swap and the per-layer checkpointing (both numerics-neutral). Saves the curve, the best step and the best LoRA.
* ``sft_full`` / ``sft_lora``: ``~/kvt_ref/kvt/sft_small.py`` ``train`` itself, with the model loads, the example
  builder, the CUDA-only calls and ``save_checkpoint`` mocked (the mock keeps the fp32 weights / LoRA tensors of every
  epoch instead of the merged bf16 file). ``sft_full``: full FT + KD; ``sft_lora``: LoRA rank 2 with dropout, no KD.

Writes ``old_controls.safetensors`` next to this file (weights of both models, results) with JSON metadata ``golden``.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
VOCAB, N_SPECIAL, HD, KV = 97, 16, 16, 2
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
TRACE = {"train": [(14, 4, 5), (11, 3, 6), (16, 5, 4), (12, 4, 5)], "val": [(13, 3, 5), (15, 4, 4)]}  # split,q,t
LORA = dict(rank=2, alpha=2.0, init_std=0.02, steps=6, eff_batch=2, lr=0.01, warmup_frac=0.2, lr_schedule="constant",
            weight_decay=0.0, grad_clip=1.0, eval_every=2, patience=100, seed=0)
SFT_DATA = [(10, 5), (12, 4), (9, 7), (11, 6), (13, 3)]          # (prompt length, answer length)
SFT = dict(lr=0.002, epochs=2, eff_batch=2, kd_weight=1.0, seed=0, rank=2, alpha=4.0, dropout=0.1)


def qwen3(layers: int, hidden: int, seed: int) -> torch.nn.Module:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=KV, head_dim=HD, max_position_embeddings=256,
                      rope_theta=1_000_000.0, tie_word_embeddings=False, initializer_range=0.1, pad_token_id=0,
                      bos_token_id=None, eos_token_id=2)
    cfg._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(cfg).float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def trace_items():
    from kvt.task_stage2 import TraceItem

    g = torch.Generator().manual_seed(21)
    out = {}
    for split, spec in TRACE.items():
        out[split] = []
        for j, (s, q, t) in enumerate(spec):
            ids = torch.randint(N_SPECIAL, VOCAB, (s + q + t,), generator=g).tolist()
            out[split].append(TraceItem(id=f"{split}{j}", doc_id=f"{split}{j}", ids=tuple(ids), split=s, q_len=q,
                                        t_len=t))
    return out


def run_lora(st, te, items) -> tuple[dict, dict[str, torch.Tensor]]:
    """reason_sft.fit_task's training loop (module doc)."""
    from kvt.distill import _cosine_lr, full_forward_kl
    from kvt.early_stop import PatienceTracker
    from kvt.reason_sft import add_lora
    from kvt.task_stage2 import teacher_rows

    hp = LORA
    cfg = SimpleNamespace(steps=hp["steps"], lr=hp["lr"], warmup_frac=hp["warmup_frac"],
                          lr_schedule=hp["lr_schedule"])
    train, val = items["train"], items["val"]
    n = len(train)
    torch.manual_seed(hp["seed"])
    state = add_lora(st, hp["rank"], hp["alpha"], hp["init_std"], torch.device("cpu"))
    params = [p for ab in state.values() for p in ab]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])

    def student_rows(it):
        x = torch.tensor([list(it.ids)], dtype=torch.long)
        return st(input_ids=x, use_cache=False, logits_to_keep=it.t_len + 1).logits[0, :-1]

    def item_kl(teacher, it):
        return full_forward_kl(teacher, student_rows(it))

    def val_kl() -> float:
        st.eval()
        with torch.no_grad():
            v = [float(item_kl(teacher_rows(te, it), it)) for it in val]
        st.train()
        return sum(v) / len(v)

    tracker = PatienceTracker(hp["patience"], 0.0)
    snap = lambda: {k: (x.detach().clone(), y.detach().clone()) for k, (x, y) in state.items()}  # noqa: E731
    best_state = None
    tracker.update(0, val_kl())
    st.train()
    for step in range(cfg.steps):
        lr = _cosine_lr(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad()
        for j in range(hp["eff_batch"]):
            di = (step * hp["eff_batch"] + j) % n
            loss = item_kl(teacher_rows(te, train[di]), train[di]) / hp["eff_batch"]
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, hp["grad_clip"])
        opt.step()
        if (step + 1) % hp["eval_every"] == 0 or step == cfg.steps - 1:
            if tracker.update(step + 1, val_kl()):
                best_state = snap()
            if tracker.exhausted:
                break
    tensors = {}
    for k, (x, y) in (best_state or {}).items():
        tensors[f"lora.lora.{k}.A"], tensors[f"lora.lora.{k}.B"] = x.contiguous(), y.contiguous()
    return {"curve": {str(k): v for k, v in tracker.curve.items()}, "best_step": tracker.best_step}, tensors


def run_sft(st, te, mode: str, kd: bool, data: list, tmp: str) -> tuple[dict, dict[str, torch.Tensor]]:
    import kvt.reason_sft as rs
    import kvt.sft_small as ss

    saved: dict[str, torch.Tensor] = {}
    meta: dict[str, object] = {}

    def save_checkpoint(model, name, rec, lora, scale):  # noqa: ANN001, ANN202
        ep = rec["epoch"]
        if lora:
            for lname, a, b in lora:
                saved[f"ep{ep}.lora.{lname}.A"] = a.detach().clone()
                saved[f"ep{ep}.lora.{lname}.B"] = b.detach().clone()
        else:
            for k, p in model.named_parameters():
                saved[f"ep{ep}.{k}"] = p.detach().float().clone()
        meta[f"ep{ep}"] = {"warmup_steps": rec["warmup_steps"], "steps_done": rec["steps_done"],
                           "log": rec["log"], "train_ids": rec["train_ids"]}

    for p in st.parameters():
        p.requires_grad_(True)
    a = argparse.Namespace(base="S", teacher="T", bench="qmsum", target="gold", mode=mode, lr=SFT["lr"],
                           epochs=SFT["epochs"], eff_batch=SFT["eff_batch"], rank=SFT["rank"], alpha=SFT["alpha"],
                           dropout=SFT["dropout"], kd=kd, kd_weight=SFT["kd_weight"], fold=None, seed=SFT["seed"],
                           out=f"x_{mode}", device="cpu", smoke_items=None, smoke_longest=False, smoke_ids=None,
                           finished_only=False, aug=None)
    load = lambda name, **kw: SimpleNamespace(model={"S": st, "T": te}[name], tokenizer=None)  # noqa: E731
    with mock.patch("kvt.registry.load_model", load), \
            mock.patch("kvt.taskdata.task_items", lambda b, s: [SimpleNamespace(id=i, context="") for i, *_ in data]), \
            mock.patch("kvt.taskdata.task_digest", lambda b: "x"), \
            mock.patch("kvt.cli._git_commit", lambda: "x"), \
            mock.patch.object(ss, "examples", lambda *args, **kw: list(data)), \
            mock.patch.object(ss, "save_checkpoint", save_checkpoint), \
            mock.patch.object(ss, "is_thinking", lambda b: False), \
            mock.patch.object(rs, "use_causal_sdpa", lambda m, *x: None), \
            mock.patch("torch.cuda.get_device_name", lambda *x: "cpu"), \
            mock.patch("torch.cuda.max_memory_allocated", lambda *x: 0), \
            mock.patch.dict(os.environ, {"KVT_SFT_ROOT": tmp}):
        ss.train(a)
    return meta, saved


def main() -> None:
    src, tgt = qwen3(2, 32, seed=1), qwen3(3, 48, seed=2)
    tensors = {f"src.{k}": v.clone() for k, v in src.state_dict().items()}
    tensors.update({f"tgt.{k}": v.clone() for k, v in tgt.state_dict().items()})
    items = trace_items()
    meta: dict[str, object] = {"lora_cfg": LORA, "sft_cfg": SFT, "targets": list(TARGETS),
                               "trace_items": {s: [{"id": it.id, "ids": list(it.ids), "split": it.split,
                                                    "q_len": it.q_len, "t_len": it.t_len} for it in xs]
                                               for s, xs in items.items()}}
    lmeta, ltensors = run_lora(src, tgt, items)
    meta["lora"] = lmeta
    tensors.update({f"lora_out.{k}": v for k, v in ltensors.items()})
    g = torch.Generator().manual_seed(33)
    data = []
    for i, (p, n) in enumerate(SFT_DATA):
        ids = torch.randint(N_SPECIAL, VOCAB, (p + n,), generator=g).tolist()
        data.append((f"s{i}", ids, n))
    meta["sft_data"] = [[i, ids, n] for i, ids, n in data]
    with tempfile.TemporaryDirectory() as tmp:
        for name, mode, kd in (("sft_full", "full", True), ("sft_lora", "lora", False)):
            student = qwen3(2, 32, seed=1)
            student.load_state_dict({k[4:]: v for k, v in tensors.items() if k.startswith("src.")})
            m, t = run_sft(student, tgt, mode, kd, data, tmp)
            meta[name] = m
            tensors.update({f"{name}.{k}": v for k, v in t.items()})
    out = HERE / "old_controls.safetensors"
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out), metadata={"golden": json.dumps(meta)})
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB); lora {lmeta}")


if __name__ == "__main__":
    main()
