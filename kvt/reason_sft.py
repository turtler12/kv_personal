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

TASK MODE (1013 sweep, instructions/1013_sweep_lora.md): the LoRA arm matched to the KVLingo TASK map field by field.
Every number comes from the KVLingo task config (``--task-config sweeps/1013_task_<key>_kvlingo.json``, typed
``RunConfig``; ``rc.stage_configs()`` builds the DistillConfig exactly as ``kvt learn`` does): items =
``kvt.task_stage2.load_trace_items(key, "train"/"val", tok, "8B", trace_tokens, expect=n_train / n_heldout)`` (the
identical calls of ``kvt.reason_distill.distill_traces``), cycled ``di = (step * eff_batch + j) % n_used``; loss = per item
the mean full-vocab forward KL(B native || A + LoRA) over ``TraceItem.rows`` (the student reads the WHOLE item:
document + question + trace; ``logits_to_keep = t_len + 1`` minus the last row = the continuation's rows), / eff_batch;
AdamW (lr / wd / clip from the config), warmup then constant lr (``_cosine_lr``); early stopping by
``kvt.early_stop.PatienceTracker`` on the mean val-item trace KL (all val items; student A + unmerged LoRA, eval(),
no grad), checked at step 0 (= A: LoRA B = 0), every ``eval_every`` steps and at the cap; the best LoRA is kept.
Teachers: B native trace rows only (``task_stage2.teacher_rows``), memoised in host RAM (train: ``KVT_TEACHER_MEMO_GB``,
default 24; val: ``task_stage2.TraceKL``'s memo, ``KVT_TRACE_TEACHER_GB``) -- the same two memos the KVLingo task fit
holds. Only ``--rank`` is chosen (alpha = rank, scale 1). Refuses to overwrite ``<out>.lora.safetensors`` / ``.json``;
if early stopping selects step 0 the json says ``"selected_step_0": "A"`` and no safetensors is written.

THINKING-OFF generation tasks (``GEN_TASK_KEYS``: qmsum, deveval; 1014 generation benches): the same code with
"trace" = B's thinking-off RESPONSE -- ``load_trace_items`` already builds those items (``kvt.task_stage2``: the
eval's thinking-off prompt ``build_ids(thinking=False)``, the response file keyed by the bench's first-pass max_new,
stop token stripped, T = the config's trace_tokens = QMSum 512 / DevEval 1,024), so items, rows, loss, schedule and
stopping are again the KVLingo task map's (sweeps/1013_task_{qmsum,deveval}_kvlingo.json). The record adds
``"thinking": false``; the eval is ``kvt.task_configs.gen_eval_cmd`` with ``--arms A@lora:<name>`` (all rows,
first pass + out-of-budget retry; ``python -m kvt.task_configs lora-gen-jobs``).

    python -m kvt.reason_sft --task zebralogic --task-config sweeps/1013_task_zebralogic_kvlingo.json --rank 3 \\
        --out lora_r3_task_zebralogic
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


CAUSAL_SDPA = "kvt_causal_sdpa"
# Gradient checkpointing per decoder layer, sized per item: the first n layers keep their activations, the rest are
# recomputed in backward, n = the most that fit in KVT_LORA_ACT_GB (default 60) at ACT_BYTES_PER_TOKEN_LAYER (measured
# on an H200 with A 1.7B + B 8B resident: 16k tokens = 68 GB over 28 layers without checkpointing, LoRA r32 ~ r3).
# Same gradients either way (recomputation replays the identical forward); only speed and memory change.
ACT_BYTES_PER_TOKEN_LAYER = 152_000


def ckpt_layers(n_tokens: int, n_layers: int, budget_gb: float | None = None) -> int:
    """How many decoder layers (from the first) run WITHOUT checkpointing for an item of ``n_tokens``."""
    import os

    budget = float(os.environ.get("KVT_LORA_ACT_GB", "60") if budget_gb is None else budget_gb) * 1e9
    return max(0, min(n_layers, int(budget // (ACT_BYTES_PER_TOKEN_LAYER * max(1, n_tokens)))))


def use_causal_sdpa(model: Any, backend: str | None = None) -> None:
    """Attention of ``model`` = SDPA with ``is_causal=True`` and native GQA, no materialised mask.

    transformers 4.57 hands SDPA an explicit (1, 1, L, L) boolean causal mask here (is_causal=False), which rules out
    the flash kernel: the memory-efficient kernel runs on the repeated K/V instead (2.2x slower per layer at 32k on an
    H200, plus the L x L mask). Every forward of this module is ONE unpadded sequence (batch 1, query length = key
    length, no cache), for which the mask is exactly the causal one -- the same attention, a different kernel (bf16
    rounding-level differences only). ``backend`` "cudnn" puts the cuDNN kernel first ($KVT_LORA_SDPA)."""
    import os

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    backend = backend or os.environ.get("KVT_LORA_SDPA", "flash")
    order = {"flash": [SDPBackend.FLASH_ATTENTION], "cudnn": [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]}[
        backend]

    def attn(module: Any, query: Any, key: Any, value: Any, attention_mask: Any, dropout: float = 0.0,
             scaling: float | None = None, is_causal: bool | None = None, **kwargs: Any) -> tuple[Any, None]:
        if query.shape[0] != 1 or query.shape[2] != key.shape[2] or attention_mask is not None or dropout:
            raise ValueError(f"{CAUSAL_SDPA}: one unpadded causal sequence only (q {tuple(query.shape)}, k "
                             f"{tuple(key.shape)}, mask {attention_mask is not None}, dropout {dropout})")
        with sdpa_kernel(order, set_priority=True):
            out = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, is_causal=True, scale=scaling, enable_gqa=query.shape[1] != key.shape[1])
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register(CAUSAL_SDPA, attn)
    AttentionMaskInterface.register(CAUSAL_SDPA, lambda *args, **kwargs: None)
    model.config._attn_implementation = CAUSAL_SDPA


TASK_KEYS = ("zebralogic", "quality", "contractnli", "longhealth", "bamboo", "longbench2")  # the P1 task maps
GEN_TASK_KEYS = ("qmsum", "deveval")  # thinking-off generation task maps (B's responses; kvt.taskdata.nothink_budget)
TINY_TASK = ("longhealth", "bamboo", "longbench2")  # 2-4 val documents: early stopping is weak (sweep §3.2 flags)


def lora_paths(name: str) -> tuple[Path, Path]:
    """(<name>.lora.safetensors, <name>.lora.json) in the reasoning store (kvt.reason A@lora:<name> reads these)."""
    from .reason import reason_mapper_path

    out = reason_mapper_path(name).with_suffix(".lora.safetensors")
    return out, out.with_suffix(".json")


def refuse_overwrite(name: str) -> None:
    """A@lora results are keyed by the arm NAME (no digest): a refit under an existing name would silently reuse the
    old generations, so an existing LoRA (weights or record) is never replaced."""
    for p in lora_paths(name):
        if p.exists():
            raise SystemExit(f"[reason_sft] REFUSED: {p} exists -- LoRA names are unique per fit (A@lora results are "
                             "keyed by name); pick a new --out (never overwrite or delete a fitted LoRA)")


def task_settings(a: argparse.Namespace) -> tuple[Any, Any, dict]:
    """(RunConfig, DistillConfig, resolved hyperparameters) of --task / --task-config: every number from the KVLingo
    task config (the DistillConfig ``kvt learn`` builds from it); CLI copies of config fields must agree."""
    from .runconfig import DistillStage, RunConfig
    from .task_corpus import bench_of_corpus

    if not (a.task and a.task_config):
        raise SystemExit("task mode needs both --task <key> and --task-config sweeps/1013_task_<key>_kvlingo.json")
    if a.task not in TASK_KEYS + GEN_TASK_KEYS:
        raise SystemExit(f"--task {a.task!r}: one of {TASK_KEYS + GEN_TASK_KEYS}")
    rc = RunConfig.from_dict(json.loads(Path(a.task_config).read_text()))
    d = rc.learned
    if rc.method != "ridge_distill" or not isinstance(d, DistillStage) or d.data != "traces":
        raise SystemExit(f"{a.task_config}: not a KVLingo task-trace config (method {rc.method}, data "
                         f"{getattr(d, 'data', None)})")
    key = bench_of_corpus(rc.base.corpus)
    if key != a.task:
        raise SystemExit(f"{a.task_config} is the config of task {key!r}, not --task {a.task!r}")
    _attn, cfg = rc.stage_configs()
    if cfg.stopping != "early_stop" or cfg.lr_schedule != "constant" or cfg.trace_tokens < 1:
        raise SystemExit(f"{a.task_config}: needs stopping=early_stop, lr_schedule=constant, trace_tokens >= 1")
    for flag, want in (("n_train", d.n_train), ("n_heldout", d.n_heldout), ("trace_tokens", d.trace_tokens)):
        got = getattr(a, flag)
        if got is not None and got != want:
            raise SystemExit(f"--{flag.replace('_', '-')} {got} != the config's {want} (omit it under --task)")
    for flag in ("steps", "eff_batch", "lr", "init_std", "eval_every", "alpha", "train_bench", "traces", "docs_jsonl"):
        if getattr(a, flag) is not None:
            raise SystemExit(f"--{flag.replace('_', '-')}: not allowed under --task (taken from {a.task_config}; "
                             "alpha = rank)")
    if a.seed is not None and rc.seed is not None and a.seed != rc.seed:
        raise SystemExit(f"--seed {a.seed} != the config's seed {rc.seed}")
    hp = {"rank": int(a.rank), "alpha": float(a.rank), "steps": cfg.steps, "eff_batch": cfg.eff_batch, "lr": cfg.lr,
          "weight_decay": cfg.weight_decay, "grad_clip": cfg.grad_clip, "warmup_frac": cfg.warmup_frac,
          "lr_schedule": cfg.lr_schedule, "warmup_steps": max(1, int(cfg.warmup_frac * cfg.steps)),
          "init_std": cfg.distill_init_std, "trace_tokens": cfg.trace_tokens, "n_train": d.n_train,
          "n_heldout": d.n_heldout, "eval_every": cfg.eval_every, "es_patience": cfg.es_patience,
          "es_min_delta": cfg.es_min_delta, "seed": rc.seed if rc.seed is not None else (a.seed or 0)}
    if a.smoke_steps is not None:  # dev smoke: a short cap, a check after every step
        from dataclasses import replace

        cfg = replace(cfg, steps=int(a.smoke_steps), eval_every=1)
        hp.update(steps=cfg.steps, eval_every=1, warmup_steps=max(1, int(cfg.warmup_frac * cfg.steps)))
    return rc, cfg, hp


def fit_task(a: argparse.Namespace) -> int:
    """TASK MODE (module doc): the A + LoRA (task) arm of instructions/1013_sweep_lora.md."""
    import os

    import torch
    from safetensors.torch import save_file

    from .artifacts import sha256_file
    from .cli import _git_commit
    from .distill import _cosine_lr, full_forward_kl
    from .early_stop import PatienceTracker
    from .registry import load_model
    from .task_stage2 import TraceKL, load_trace_items, teacher_rows, trace_meta
    from .taskdata import EVAL_BENCH, nothink_budget, task_digest

    rc, cfg, hp = task_settings(a)
    key = a.task
    thinking = nothink_budget(key) is None  # False: targets = B's thinking-off responses (load_trace_items)
    if thinking == (key in GEN_TASK_KEYS):
        raise SystemExit(f"--task {key}: thinking {'on' if thinking else 'off'} does not match its key list")
    refuse_overwrite(a.out)  # before any model load
    out, rec_path = lora_paths(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    smoke = a.smoke_items is not None or a.smoke_steps is not None or a.smoke_longest
    t_start = time.time()
    torch.manual_seed(hp["seed"])
    dev = torch.device(a.device)
    st = load_model(a.student, device=a.device, dtype="bfloat16")
    te = load_model(a.teacher, device=a.device, dtype="bfloat16")
    for p in (*st.model.parameters(), *te.model.parameters()):
        p.requires_grad_(False)
    te.model.eval()
    sdpa = os.environ.get("KVT_LORA_SDPA", "flash")
    for m in (st.model, te.model):  # one unpadded sequence per forward: flash SDPA, no L x L mask (use_causal_sdpa)
        use_causal_sdpa(m, sdpa)
    st.model.config.use_cache = False
    # non-reentrant: with every base weight frozen, reentrant checkpointing returns no grad path to the LoRA params
    st.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = list(st.model.model.layers)
    if not all(hasattr(m, "gradient_checkpointing") for m in layers):
        raise RuntimeError("per-layer gradient checkpointing needs transformers' GradientCheckpointingLayer")

    def set_ckpt(n_tokens: int) -> None:
        free = ckpt_layers(n_tokens, len(layers))
        for i, m in enumerate(layers):
            m.gradient_checkpointing = i >= free

    # the identical calls (and lists, in order) of kvt.reason_distill.distill_traces
    train, tinfo = load_trace_items(key, "train", te.tokenizer, a.teacher, hp["trace_tokens"], expect=hp["n_train"])
    val, vinfo = load_trace_items(key, "val", te.tokenizer, a.teacher, hp["trace_tokens"], expect=hp["n_heldout"])
    if a.smoke_items is not None:
        k = int(a.smoke_items)
        train = sorted(train, key=lambda it: -len(it.ids))[:k] if a.smoke_longest else train[:k]
        val = val[:k]
        tinfo, vinfo = {**tinfo, "used": len(train)}, {**vinfo, "used": len(val)}
    n = len(train)
    views = cfg.steps * cfg.eff_batch
    state = add_lora(st.model, hp["rank"], hp["alpha"], hp["init_std"], dev)
    params = [p for ab in state.values() for p in ab]
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    # ---- teachers: B native over the whole item, trace rows only (kvt.task_stage2.teacher_rows), host RAM memos
    budget = float(os.environ.get("KVT_TEACHER_MEMO_GB", "24")) * 2**30
    memo: dict[int, Any] = {}
    memo_stats = {"bytes": 0, "hits": 0, "computed": 0, "teacher_s": 0.0}

    def teacher_train(di: int) -> Any:
        if di in memo:
            memo_stats["hits"] += 1
            return memo[di]
        t0 = time.time()
        t = teacher_rows(te.model, train[di])
        memo_stats["teacher_s"] += time.time() - t0
        memo_stats["computed"] += 1
        nbytes = t.numel() * t.element_size()
        if budget > 0 and memo_stats["bytes"] + nbytes <= budget:
            memo[di] = t
            memo_stats["bytes"] += nbytes
        return t

    scorer = TraceKL(st.model, te.model, val)  # only its val-teacher memo (KVT_TRACE_TEACHER_GB) is used

    def student_rows(it: Any) -> Any:
        """A + LoRA over the WHOLE item; the last t_len + 1 logits minus the last = the continuation's [it.rows]."""
        x = torch.tensor([list(it.ids)], device=dev, dtype=torch.long)
        return st.model(input_ids=x, use_cache=False, logits_to_keep=it.t_len + 1).logits[0, :-1]

    def item_kl(teacher: Any, it: Any) -> Any:
        s = student_rows(it)
        if s.shape[0] != teacher.shape[0] or s.shape[0] != it.t_len:
            raise RuntimeError(f"{it.id}: student rows {tuple(s.shape)} vs teacher {tuple(teacher.shape)}")
        return full_forward_kl(teacher.to(s.device), s)

    def val_kl() -> float:
        st.model.eval()
        with torch.no_grad():
            v = [float(item_kl(scorer.teacher(j), val[j])) for j in range(len(val))]
        st.model.train()
        return sum(v) / len(v)

    tracker = PatienceTracker(cfg.es_patience, cfg.es_min_delta)
    snap = lambda: {k: (x.detach().clone(), y.detach().clone()) for k, (x, y) in state.items()}  # noqa: E731
    best_state = None  # None = step 0 = A itself (LoRA B = 0)

    check_s: list[float] = []

    def check(step: int) -> bool:
        t0 = time.time()
        kl = val_kl()
        check_s.append(time.time() - t0)
        new = tracker.update(step, kl)
        print(f"[reason_sft] {a.out}: check step {step} ({step * cfg.eff_batch} item-views): val trace KL={kl:.5f} "
              f"(best {tracker.best:.5f} @ {tracker.best_step})", flush=True)
        return new

    t_load = time.time() - t_start
    check(0)
    print(f"[reason_sft] {a.out}: task {key} ({rc.run_hash()}), {a.student} + LoRA rank {hp['rank']} alpha {hp['alpha']}"
          f" on q/k/v/o/gate/up/down = {n_params:,} params; {n} train items ({views} item-views cap = "
          f"{views / n:.2f} passes/item), {len(val)} val items, steps cap {cfg.steps} x {cfg.eff_batch}, lr {cfg.lr} "
          f"({cfg.lr_schedule}, warmup {hp['warmup_steps']}), patience {cfg.es_patience} every {cfg.eval_every}"
          + (" [DEV SMOKE]" if smoke else ""), flush=True)
    st.model.train()
    stop_step = cfg.steps
    step_s: list[float] = []
    t_train = time.time()
    for step in range(cfg.steps):
        t0 = time.time()
        lr = _cosine_lr(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad()
        tot = 0.0
        for j in range(cfg.eff_batch):
            di = (step * cfg.eff_batch + j) % n
            teacher = teacher_train(di)
            set_ckpt(len(train[di].ids))
            loss = item_kl(teacher, train[di]) / cfg.eff_batch  # mean of per-item means (TraceObjective)
            loss.backward()
            tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        step_s.append(time.time() - t0)
        if (step + 1) % cfg.eval_every == 0 or step == cfg.steps - 1:
            if check(step + 1):
                best_state = snap()
            print(f"[reason_sft] step {step + 1}/{cfg.steps} lr={lr:.2e} train KL {tot:.5f} "
                  f"{sum(step_s) / len(step_s):.1f} s/step, {time.time() - t_train:.0f}s", flush=True)
            if tracker.exhausted:
                stop_step = step + 1
                print(f"[reason_sft] EARLY STOP at step {stop_step}: {tracker.bad} checks without a new best", flush=True)
                break
    peak = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else 0.0
    peak_res = torch.cuda.max_memory_reserved(dev) / 1e9 if dev.type == "cuda" else 0.0
    curve = {int(k): v for k, v in json.loads(tracker.curve_json()).items()}
    best = int(tracker.best_step) if tracker.best_step is not None else 0
    if (best == 0) != (best_state is None):
        raise RuntimeError(f"best step {best} vs best state {'none' if best_state is None else 'set'}")
    rec: dict[str, Any] = {
        "kind": "lora_task", "arm": f"A@lora:{a.out}", "task": key, "eval_bench": EVAL_BENCH[key],
        "student": a.student, "teacher": a.teacher, "dtype": "bfloat16",
        "args": {**hp, "task": key, "task_config": a.task_config, "out": a.out, "student": a.student,
                 "teacher": a.teacher, "device": a.device, "targets": list(TARGETS)},
        "task_config": a.task_config, "task_config_run_hash": rc.run_hash(), "task_config_slug": rc.slug(),
        "task_digest": task_digest(key), "n_params": n_params,
        "es_best_step": best, "es_stop_step": stop_step, "es_stopped_early": stop_step < cfg.steps,
        "es_budget_steps": cfg.steps, "es_items_per_step": cfg.eff_batch, "es_curve": tracker.curve_json(),
        "kl_step0": curve.get(0), "kl_selected": curve.get(best),
        "selection": "val-item trace KL (B native || A + unmerged LoRA, whole item, rows predicting the first "
                     "trace_tokens trace tokens, mean over all val items), PatienceTracker; step 0 = A",
        "train_items_used": len(train), "val_items_used": len(val), "item_views_cap": views,
        "passes_per_item_cap": views / max(1, len(train)),
        "item_views_seen": stop_step * cfg.eff_batch, "item_views_selected": best * cfg.eff_batch,
        "train_ids": [it.id for it in train], "val_ids": [it.id for it in val],
        **trace_meta("lora", tinfo, vinfo, views, hp["trace_tokens"]),
        "trace_files": {"train": tinfo["path"], "val": vinfo["path"]},
        "trace_sha256": {"train": tinfo["sha256"], "val": vinfo["sha256"]},
        "tiny_data": key in TINY_TASK,
        **({} if thinking else {"thinking": False}),  # thinking-on records keep their 1013 fields exactly
        "teacher_memo": {"train_gib": memo_stats["bytes"] / 2**30, "train_items": len(memo), "hits": memo_stats["hits"],
                         "computed": memo_stats["computed"], "val_gib": scorer.used / 2**30},
        "attention": f"{CAUSAL_SDPA}:{sdpa}", "act_budget_gb": float(os.environ.get("KVT_LORA_ACT_GB", "60")),
        "git_commit": _git_commit(), "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "wall_s": time.time() - t_start, "load_s": t_load, "train_s": time.time() - t_train,
        "s_per_step": (sum(step_s) / len(step_s)) if step_s else None, "step_s": [round(x, 2) for x in step_s],
        "check_s": [round(x, 2) for x in check_s], "train_teacher_s": memo_stats["teacher_s"],
        "peak_gpu_gb": peak, "peak_gpu_reserved_gb": peak_res,
        "smoke": ({"items": a.smoke_items, "longest": bool(a.smoke_longest), "steps": a.smoke_steps} if smoke
                  else None),
        "lora_safetensors": None, "lora_sha256": None,
    }
    if best == 0:
        rec["selected_step_0"] = "A"
        print(f"[reason_sft] {a.out}: early stopping selected step 0 = A (no LoRA improves the val trace KL); "
              f"writing {rec_path} only, NO safetensors (skip this arm's eval)", flush=True)
    else:
        tensors = {}
        for k, (x, y) in best_state.items():
            tensors[f"{k}.A"], tensors[f"{k}.B"] = x.contiguous().cpu(), y.contiguous().cpu()
        save_file(tensors, str(out), metadata={"kind": "lora_task", "task": key, "rank": str(hp["rank"]),
                                               "alpha": str(hp["alpha"]), "es_best_step": str(best)})
        rec["lora_safetensors"] = str(out)
        rec["lora_sha256"] = sha256_file(out)
    rec_path.write_text(json.dumps(rec, indent=1))
    print(f"[reason_sft] {a.out}: wrote {rec_path}" + (f" + {out} (selected step {best}, val trace KL "
          f"{curve.get(0):.5f} -> {curve.get(best):.5f})" if best else "") + f"; peak GPU {peak:.1f} GB allocated / "
          f"{peak_res:.1f} GB reserved; {rec['s_per_step'] or 0:.1f} s/step; wall {rec['wall_s'] / 60:.1f} min",
          flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.reason_sft")
    ap.add_argument("--student", default="1.7B")
    ap.add_argument("--teacher", default="8B")
    ap.add_argument("--train-bench", default=None)
    ap.add_argument("--traces", default=None, nargs="+")
    ap.add_argument("--docs-jsonl", default=None, nargs="+",
                    help="pre-built (ids, split) docs (kvt.qa_onpolicy): the same docs a --docs-jsonl map is trained on")
    ap.add_argument("--task", default=None, help="TASK MODE: a 1013 task key (zebralogic, quality, contractnli, "
                                                 "longhealth, bamboo, longbench2; thinking off: qmsum, deveval); "
                                                 "needs --task-config")
    ap.add_argument("--task-config", default=None, help="the KVLingo task run config sweeps/1013_task_<key>_kvlingo.json")
    ap.add_argument("--smoke-items", type=int, default=None, help="DEV SMOKE ONLY (task mode): cap train and val to the "
                                                                  "first N items (recorded; never for a real fit)")
    ap.add_argument("--smoke-longest", action="store_true", help="DEV SMOKE: take the N LONGEST train items instead")
    ap.add_argument("--smoke-steps", type=int, default=None, help="DEV SMOKE: step cap (checks every step)")
    ap.add_argument("--n-train", type=int, default=None, help="required without --task (task mode: must match the config)")
    ap.add_argument("--n-heldout", type=int, default=None)
    ap.add_argument("--trace-tokens", type=int, default=None)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default = rank, i.e. scale 1)")
    ap.add_argument("--steps", type=int, default=None, help="required without --task (task mode: from the config)")
    ap.add_argument("--eff-batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--init-std", type=float, default=None, help="default 0.02 (task mode: from the config)")
    ap.add_argument("--eval-every", type=int, default=None, help="default 20 (task mode: from the config)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=None, help="default 0 (task mode: the config's seed)")
    a = ap.parse_args(argv)
    if a.task or a.task_config:
        return fit_task(a)
    if a.smoke_items or a.smoke_longest or a.smoke_steps:
        raise SystemExit("--smoke-* apply to --task mode only")
    missing = [f"--{k.replace('_', '-')}" for k in ("n_train", "n_heldout", "trace_tokens", "steps", "eff_batch", "lr")
               if getattr(a, k) is None]
    if missing:
        raise SystemExit(f"without --task: {', '.join(missing)} required")
    a.init_std = 0.02 if a.init_std is None else a.init_std
    a.eval_every = 20 if a.eval_every is None else a.eval_every
    a.seed = 0 if a.seed is None else a.seed
    a.alpha = float(a.rank) if a.alpha is None else a.alpha
    return _fit_docs(a)


def _fit_docs(a: argparse.Namespace) -> int:
    """The original (10-10) control: build_docs / --docs-jsonl items, every continuation row, cosine lr, held-out best
    (step -1 = A). Unchanged."""
    import torch
    from safetensors.torch import save_file

    from . import reason as R
    from .distill import _cosine_lr, DistillConfig, full_forward_kl
    from .reason_distill import build_docs
    from .registry import load_model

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
