#!/usr/bin/env python3
"""Profile kvt/reason_sft.py task mode on one GPU (dev tool): per-length cost of a training view (A + LoRA forward +
backward over the whole item, KL over 1,024 rows), a val view (no grad), and a teacher view (B, no grad), for the
variants in VARIANTS; which SDPA backend runs; and per-task item lengths (train / val), so the wall time of each real
fit can be estimated. Synthetic token ids (attention / matmul cost does not depend on content).

    python tools/profile_reason_sft.py [--lengths 2048 8192 16384 32768] [--ranks 3 32] [--keys ...]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def timed(fn, reps: int = 2) -> float:
    import torch

    fn()  # warm-up
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / reps


def main() -> int:
    import torch

    from kvt import reason_sft as S
    from kvt.distill import full_forward_kl
    from kvt.registry import load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[2048, 8192, 16384, 32768])
    ap.add_argument("--ranks", type=int, nargs="+", default=[3, 32])
    ap.add_argument("--keys", nargs="*", default=list(S.TASK_KEYS))
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-nockpt", type=int, default=16384)
    a = ap.parse_args()
    dev = torch.device(a.device)
    out: dict = {"gpu": torch.cuda.get_device_name(dev)}
    # ---- item lengths per task
    if a.keys:
        from kvt.registry import load_tokenizer
        from kvt.task_stage2 import load_trace_items

        tok = load_tokenizer("8B")
        for key in a.keys:
            rc_raw = json.loads(Path(f"sweeps/1013_task_{key}_kvlingo.json").read_text())["learned"]
            res = {}
            for split, n in (("train", rc_raw["n_train"]), ("val", rc_raw["n_heldout"])):
                items, info = load_trace_items(key, split, tok, "8B", rc_raw["trace_tokens"], expect=n)
                ls = [len(it.ids) for it in items]
                res[split] = {"used": len(items), "lens": ls, "mean": statistics.mean(ls), "max": max(ls),
                              "mean_t": statistics.mean(it.t_len for it in items)}
            out[f"lens/{key}"] = res
            print(key, {s: {k: v for k, v in r.items() if k != "lens"} for s, r in res.items()}, flush=True)
    st = load_model("1.7B", device=a.device, dtype="bfloat16")
    te = load_model("8B", device=a.device, dtype="bfloat16")
    for p in (*st.model.parameters(), *te.model.parameters()):
        p.requires_grad_(False)
    print("attn impl", st.model.config._attn_implementation, te.model.config._attn_implementation, flush=True)
    out["attn_impl"] = st.model.config._attn_implementation
    T = 1024
    vocab = te.model.config.vocab_size

    def ids(L: int):
        return torch.randint(1000, 100000, (1, L), device=dev)

    def set_attn(model, var: str) -> None:
        if var.startswith("hf"):
            model.config._attn_implementation = "sdpa"
        else:
            S.use_causal_sdpa(model, "cudnn" if var.startswith("cudnn") else "flash")

    # numerics: logits of the HF default path vs the causal-SDPA kernels (same model, same ids)
    x8 = ids(8192)
    with torch.no_grad():
        ref_lg = None
        for var in ("hf", "flash", "cudnn"):
            set_attn(st.model, var)
            lg = st.model(input_ids=x8, use_cache=False, logits_to_keep=T).logits[0].float()
            if ref_lg is None:
                ref_lg = lg
            else:
                kl = float(full_forward_kl(ref_lg, lg))
                out[f"numerics/{var}"] = {"max_abs_logit": float((lg - ref_lg).abs().max()), "kl_hf_vs": kl}
                print(f"numerics {var} vs hf @8k: max|dlogit| {out[f'numerics/{var}']['max_abs_logit']:.3e} "
                      f"KL {kl:.3e}", flush=True)
        del ref_lg, lg
    # teacher view: B whole item, logits of the continuation (~T + 40 rows) -> CPU (teacher_rows' path)
    for L in a.lengths:
        x = ids(L)

        def teacher():
            with torch.inference_mode():
                lg = te.model(input_ids=x, use_cache=False, logits_to_keep=T + 40).logits[0, 39:]
            return lg.to("cpu", copy=True)

        for var in ("hf", "flash", "cudnn"):
            set_attn(te.model, var)
            out[f"teacher/{var}/{L}"] = timed(teacher)
            print(f"teacher {var} L={L}: {out[f'teacher/{var}/{L}']:.2f}s", flush=True)
    torch.cuda.empty_cache()
    variants = a.variants or ["hf_ckpt", "flash_ckpt", "flash_nockpt", "cudnn_ckpt", "cudnn_nockpt"]
    for rank in a.ranks:
        state = S.add_lora(st.model, rank, float(rank), 0.02, dev)
        params = [p for ab in state.values() for p in ab]
        for _k, (aa, bb) in state.items():
            bb.data.normal_(0, 0.02)  # non-zero B (training state)
        for L in a.lengths:
            x = ids(L)
            teach = torch.randn(T, vocab, device=dev, dtype=torch.bfloat16)
            for var in variants:
                ckpt = var.endswith("_ckpt")
                set_attn(st.model, var)
                if not ckpt and L > a.max_nockpt:
                    continue
                if ckpt:
                    st.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                else:
                    st.model.gradient_checkpointing_disable()
                st.model.config.use_cache = False
                st.model.train()
                ctx = None

                def step():
                    import contextlib

                    with (ctx() if ctx else contextlib.nullcontext()):
                        s = st.model(input_ids=x, use_cache=False, logits_to_keep=T + 1).logits[0, :-1]
                        loss = full_forward_kl(teach, s) / 8
                        loss.backward()

                torch.cuda.reset_peak_memory_stats(dev)
                try:
                    t = timed(step)
                    pk = torch.cuda.max_memory_allocated(dev) / 1e9
                    out[f"train/{var}/r{rank}/{L}"] = {"s": t, "peak_gb": pk}
                    print(f"train {var} r{rank} L={L}: {t:.2f}s/view peak {pk:.1f} GB", flush=True)
                except Exception as e:  # noqa: BLE001
                    out[f"train/{var}/r{rank}/{L}"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
                    print(f"train {var} r{rank} L={L}: ERROR {type(e).__name__}: {str(e)[:300]}", flush=True)
                for p in params:
                    p.grad = None
                torch.cuda.empty_cache()
            st.model.eval()
            set_attn(st.model, "flash")

            def val():
                with torch.no_grad():
                    s = st.model(input_ids=x, use_cache=False, logits_to_keep=T + 1).logits[0, :-1]
                    return float(full_forward_kl(teach, s))

            out[f"val/r{rank}/{L}"] = timed(val)
            print(f"val r{rank} L={L}: {out[f'val/r{rank}/{L}']:.2f}s", flush=True)
        # remove the LoRA wrappers before the next rank
        for _name, lin in S.lora_modules(st.model):
            lin.forward = type(lin).forward.__get__(lin)
    print("PROFILE " + json.dumps({k: v for k, v in out.items() if not k.startswith("lens/")}), flush=True)
    Path("/workspace/lambda_OT/dev1013/lora/profile.json").write_text(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
