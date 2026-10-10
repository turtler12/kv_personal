"""CONTROL for reasoning distillation: distil the 8B into the 1.7B directly (LoRA on A), with the SAME data and loss.

kvt/reason_distill.py trains only a KV map (A's cache -> B's cache space); B stays frozen and does all the reasoning.
The question this control answers: how much of that gain is just "task tuning on ZebraLogic-train traces"? Here the
student is A itself: a LoRA on every linear layer of A (q/k/v/o/gate/up/down) is trained with the identical objective
-- exact full-vocab forward KL from B (native, whole doc) at every continuation position of the same items
(chat prefix + question + B's own thinking trace, ``reason_distill.build_docs``), same steps / batch / lr / held-out
checkpoint selection -- and A then generates ALONE at evaluation (``kvt.reason`` arm ``A@lora:<name>``).
Parameter matching: the rank-16 map adapter has ~3.5M trainable parameters; a rank-3 LoRA on A's linear layers ~3.3M.

    python -m kvt.reason_sft --train-bench zebralogic_train --traces <B traces jsonl> --n-train 460 --n-heldout 40 \\
        --trace-tokens 1536 --rank 3 --steps 240 --eff-batch 8 --lr 3e-4 --out sft_A_r3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def lora_modules(model: Any) -> list[tuple[str, Any]]:
    return [(n, m) for n, m in model.named_modules() if n.split(".")[-1] in TARGETS]


def add_lora(model: Any, rank: int, alpha: float, init_std: float, device: Any) -> dict[str, tuple[Any, Any]]:
    """Wrap each target Linear: y = W x + (alpha / rank) * (x A) B, A ~ N(0, init_std), B = 0 (starts at A exactly)."""
    import torch

    scale = alpha / rank
    state = {}
    for name, lin in lora_modules(model):
        a = (torch.randn(lin.in_features, rank, device=device) * init_std).requires_grad_(True)
        b = torch.zeros(rank, lin.out_features, device=device).requires_grad_(True)
        state[name] = (a, b)
        orig = lin.forward

        def fwd(x: Any, _orig: Any = orig, _a: Any = a, _b: Any = b) -> Any:
            return _orig(x) + (scale * ((x.float() @ _a) @ _b)).to(x.dtype)

        lin.forward = fwd
    return state


def merge_lora(model: Any, path: Path) -> dict:
    """Fold a saved LoRA into A's weights in place (W += scale * (A B)^T) -> plain model for fast generation."""
    import torch
    from safetensors.torch import load_file

    meta = json.loads(path.with_suffix(".json").read_text())
    scale = meta["args"]["alpha"] / meta["args"]["rank"]
    t = load_file(str(path))
    with torch.no_grad():
        for name, lin in lora_modules(model):
            a, b = t[f"{name}.A"].to(lin.weight.device), t[f"{name}.B"].to(lin.weight.device)
            lin.weight += (scale * (a @ b)).T.to(lin.weight.dtype)
    return meta


def main(argv: list[str] | None = None) -> int:
    import torch
    from safetensors.torch import save_file

    from . import reason as R
    from .distill import _cosine_lr, DistillConfig, full_forward_kl
    from .reason_distill import build_docs
    from .registry import load_model

    ap = argparse.ArgumentParser(prog="python -m kvt.reason_sft")
    ap.add_argument("--student", default="1.7B")
    ap.add_argument("--teacher", default="8B")
    ap.add_argument("--train-bench", default=None)
    ap.add_argument("--traces", default=None, nargs="+")
    ap.add_argument("--docs-jsonl", default=None, nargs="+",
                    help="pre-built (ids, split) docs (kvt.qa_onpolicy): the same docs a --docs-jsonl map is trained on")
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--n-heldout", type=int, required=True)
    ap.add_argument("--trace-tokens", type=int, required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default = rank, i.e. scale 1)")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--eff-batch", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--init-std", type=float, default=0.02)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    a.alpha = float(a.rank) if a.alpha is None else a.alpha
    torch.manual_seed(a.seed)
    out = R.reason_mapper_path(a.out).with_suffix(".lora.safetensors")
    out.parent.mkdir(parents=True, exist_ok=True)

    st = load_model(a.student, device=a.device, dtype="bfloat16")
    te = load_model(a.teacher, device=a.device, dtype="bfloat16")
    for p in (*st.model.parameters(), *te.model.parameters()):
        p.requires_grad_(False)
    # non-reentrant: with every base weight frozen, reentrant checkpointing returns no grad path to the LoRA params
    st.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    st.model.config.use_cache = False
    if a.docs_jsonl:  # identical doc list / order / held-out rule as kvt.reason_distill --docs-jsonl
        docs, doc_ids = [], []
        for fp in a.docs_jsonl:
            for line in Path(fp).read_text().splitlines()[1:]:
                r = json.loads(line)
                docs.append((r["ids"], r["split"]))
                doc_ids.append(r["id"])
    elif a.train_bench and a.traces:
        docs, doc_ids = build_docs(te.tokenizer, a.train_bench, [Path(t) for t in a.traces], a.trace_tokens)
    else:
        raise SystemExit("pass --train-bench + --traces, or --docs-jsonl")
    ho = list(dict.fromkeys(doc_ids))
    ho_ids: list[str] = []
    for iid in ho:
        if sum(i in ho_ids for i in doc_ids) >= a.n_heldout:
            break
        ho_ids.append(iid)
    heldout = [d for d, i in zip(docs, doc_ids) if i in set(ho_ids)]
    train = [d for d, i in zip(docs, doc_ids) if i not in set(ho_ids)][:a.n_train]
    state = add_lora(st.model, a.rank, a.alpha, a.init_std, torch.device(a.device))
    params = [p for ab in state.values() for p in ab]
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    cfg = DistillConfig(steps=a.steps, lr=a.lr, eff_batch=a.eff_batch)
    memo: dict[int, Any] = {}
    all_docs = [*train, *heldout]
    nt = len(train)

    def loss_of(di: int) -> Any:
        ids, split = all_docs[di]
        cont = len(ids) - split
        x = torch.tensor([ids], device=a.device)
        if di not in memo:
            with torch.no_grad():
                memo[di] = te.model(input_ids=x, use_cache=False, logits_to_keep=cont).logits[0].detach().to("cpu")
        s = st.model(input_ids=x, use_cache=False, logits_to_keep=cont).logits[0]
        return full_forward_kl(memo[di].to(a.device), s)

    def heldout_kl() -> float:
        st.model.eval()
        with torch.no_grad():
            v = [float(loss_of(nt + j)) for j in range(len(heldout))]
        st.model.train()
        return sum(v) / len(v)

    snap = lambda: {k: (x.detach().clone(), y.detach().clone()) for k, (x, y) in state.items()}  # noqa: E731
    best = {"loss": heldout_kl(), "step": -1, "state": snap()}
    curve = [(-1, best["loss"])]
    print(f"[reason_sft] {a.out}: student {a.student} LoRA rank {a.rank} alpha {a.alpha} = {n_params / 1e6:.2f}M params; "
          f"base held-out KL(teacher || student) {best['loss']:.4f}; {nt} train / {len(heldout)} held-out", flush=True)
    t0 = time.time()
    st.model.train()
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = _cosine_lr(step, cfg)
        opt.zero_grad()
        tot = 0.0
        for j in range(a.eff_batch):
            di = (step * a.eff_batch + j) % nt
            loss = loss_of(di) / a.eff_batch
            loss.backward()
            tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            hk = heldout_kl()
            curve.append((step, hk))
            if hk < best["loss"]:
                best.update(loss=hk, step=step, state=snap())
            print(f"[reason_sft] step {step + 1}/{a.steps} train KL {tot:.4f} held-out KL {hk:.4f} "
                  f"(best {best['loss']:.4f} @ {best['step']}) {time.time() - t0:.0f}s", flush=True)
    tensors = {}
    for k, (x, y) in best["state"].items():
        tensors[f"{k}.A"], tensors[f"{k}.B"] = x.contiguous().cpu(), y.contiguous().cpu()
    save_file(tensors, str(out))
    out.with_suffix(".json").write_text(json.dumps({"args": vars(a), "n_params": n_params, "best_step": best["step"],
                                                     "best_heldout_kl": best["loss"], "curve": curve,
                                                     "heldout_ids": ho_ids}, indent=1))
    print(f"[reason_sft] saved {out} (best step {best['step']}, held-out KL {best['loss']:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
