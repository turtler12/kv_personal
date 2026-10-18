"""Task-specific STAGE 2 on the big model's thinking traces (1013 sweep §3.2, §4.3 items 2-3).

One item (``TraceItem``) = a task training / val item in the thinking-on EVAL format (``kvt.reason.build_ids``):

    ids = [prefix: chat header + document + blank line]  (A prefills it; it is MAPPED into B)
          [question + end-of-turn + assistant header]    (B's own, native)
          [B's thinking trace, first ``trace_tokens`` tokens]  (B's own sampled trace; kvt.reason arm B on
                                                          ``<bench>_task_{train,val}``, re-tokenised)

Shared by both learned methods:

* :func:`load_trace_items` -- items of ``kvt.taskdata.task_items(bench, split)`` (seeded order) joined with B's
  traces (the unique ``<bench>_task_<split>`` native result file of the decode model at seed 0, ``max_new =
  trace_tokens + 64``); looped / missing traces are dropped and counted;
* :class:`TraceKL` -- the EARLY-STOPPING metric: mean over the val items of the full-vocabulary forward KL(B native ||
  B on the mapped cache) over the rows that predict the first ``trace_tokens`` trace tokens, through the EVALUATION
  path (A prefills the prefix, ``kvt.arm.bridge_cache`` maps it, B decodes question + trace on it; teacher = B over
  the whole item). One function for HeteroFold and KVLingo, step 0 (the stage-1 map) is always a candidate.

HeteroFold (:func:`calibrate_traces`): the attention-output calibration of kvt/attn_calib.py with the loss at the
TRACE positions -- queries = B's native queries at the trace tokens, keys/values = the mapped document K/V (with the
trainable rank-r correction, positions [0, split)) followed by B's native question/trace K/V (positions [split, end)),
teacher = B's native attention over the whole item. Same rank / lr / wd / clip / init / loss weights; batch 1; the
per-layer step budget is ``item_views`` (items cycled in their seeded order); (B, G) snapshotted every
``es_eval_every`` per-layer steps; afterwards the whole map at each snapshot is scored by :class:`TraceKL` in order with
the patience rule (kvt/early_stop.py) -- the same selection as stopping online. With the mapped span = the whole doc and
the queries at its tail, the per-layer training is EXACTLY kvt.attn_calib's (tests/kvt/test_task_stage2.py).

Captures (host RAM, layer groups within the host budget like kvt/attn_calib.py): per DOCUMENT the mapped content and
B's native K/V of the prefix (shared by every item of the document -- causal); per ITEM B's native K/V of question +
trace, queries and attention output at the trace positions.

THINKING-OFF task benches (instructions/1014_code_summ.md §3; ``<bench>_task_*`` registered with thinking=False,
:func:`kvt.taskdata.nothink_budget`): the same code path with "trace" = B's RESPONSE. The prompt is the eval's own
thinking-off template (``build_ids(..., thinking=False)``: question + header + empty think block), the response file is
the one generated at the bench's first-pass ``max_new`` (no margin), the stored stop token (<|im_end|>) is stripped
before tokenising, out-of-budget (truncated) responses are KEPT and counted, looped / empty ones dropped and counted.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

TRACE_MAX_NEW_MARGIN = 64  # traces are generated at max_new = trace_tokens + 64 (sweep §3.2)


@dataclass(frozen=True)
class TraceItem:
    id: str
    doc_id: str
    ids: tuple[int, ...]  # prefix + question/header + trace[:trace_tokens]
    split: int            # prefix length (mapped)
    q_len: int            # question + assistant-header tokens
    t_len: int            # trace tokens kept

    @property
    def rows(self) -> slice:
        """Continuation rows (logits of positions split + j) that predict the kept trace tokens."""
        return slice(self.q_len - 1, self.q_len - 1 + self.t_len)

    @property
    def q_positions(self) -> range:
        """Absolute positions of the kept trace tokens (HeteroFold's query positions)."""
        start = self.split + self.q_len
        return range(start, start + self.t_len)


# ----------------------------------------------------------------------------------------------- items + traces
def trace_file(bench: str, split: str, model: str, trace_tokens: int, target: str = "model") -> Path:
    """The unique native result file of ``model`` on ``<bench>_task_<split>`` at seed 0 and max_new = trace_tokens +
    TRACE_MAX_NEW_MARGIN; for a thinking-off bench max_new = the bench's first-pass budget
    (``kvt.taskdata.nothink_budget``; trace_tokens <= it). ``KVT_TASK_TRACES_<BENCH>_<SPLIT>`` overrides with an
    explicit path. ``target`` other than "model" (1015 T-gold / T-filt; DistillStage.trace_target) = the kvt/sft_small.py
    target file of that kind (gold answers, rejection-filtered 8B answers) instead of B's own seed-0 responses."""
    if target != "model":
        from .sft_small import target_path

        p = target_path(bench, split, target)
        if not p.exists():
            raise FileNotFoundError(f"{p} missing (python -m kvt.sft_small targets {bench} {target})")
        return p
    env = os.environ.get(f"KVT_TASK_TRACES_{bench.upper()}_{split.upper()}")
    if env:
        return Path(env)
    from .reason import _reason_root
    from .taskdata import nothink_budget

    root = _reason_root() / f"{bench}_task_{split}" / "native" / model
    budget = nothink_budget(bench)
    if budget is not None and trace_tokens > budget:
        raise ValueError(f"{bench}: trace_tokens {trace_tokens} > the responses' budget {budget}")
    want = budget if budget is not None else trace_tokens + TRACE_MAX_NEW_MARGIN
    hits = []
    for p in sorted(root.glob("full-*.jsonl")) if root.exists() else ():
        with p.open() as f:
            head = json.loads(f.readline() or "{}")
        st = head.get("settings", {})
        if st.get("seed") == 0 and st.get("max_new") == want and st.get("native") == "full":
            hits.append(p)
    if len(hits) != 1:
        gen = (f"--max-new {want} --batch auto --seed 0" if budget is not None
               else f"--max-new {want} --alloc-new 4096 --seed 0")
        raise FileNotFoundError(f"need exactly one {model} trace file for {bench}_task_{split} (seed 0, max_new {want}) "
                                f"under {root}; found {[str(h) for h in hits]} (generate: python -m kvt.reason --bench "
                                f"{bench}_task_{split} --prefill <A> --decode {model} --arms B {gen})")
    return hits[0]


STOP_TEXTS = ("<|im_end|>", "<|endoftext|>")  # kvt.reason's stop tokens; the stored text keeps the one that ended a row


def response_text(text: str) -> str:
    """A thinking-off response without its trailing stop token (the target rows exclude it)."""
    changed = True
    while changed:
        changed = False
        for stop in STOP_TEXTS:
            if text.endswith(stop):
                text, changed = text[:-len(stop)], True
    return text


def build_trace_items(tok: Any, items: list[Any], rows: dict[str, dict], trace_tokens: int, *, thinking: bool = True
                      ) -> tuple[list[TraceItem], dict[str, Any]]:
    """TraceItems in ``items`` order; looped / missing / empty traces are dropped (counted in the info dict).
    ``thinking=False`` (a thinking-off bench): the prompt is the eval's thinking-off template and the target = B's
    response without its stop token; out-of-budget (truncated) responses are kept and counted."""
    from .reason import build_ids

    out, missing, looped, short, oob = [], [], [], [], []
    for it in items:
        row = rows.get(it.id)
        if row is None:
            missing.append(it.id)
            continue
        if row.get("looped"):
            looped.append(it.id)
            continue
        text = row["text"] if thinking else response_text(row["text"])
        trace = tok.encode(text, add_special_tokens=False)[:trace_tokens]
        if not trace:
            short.append(it.id)
            continue
        if not row.get("finished", True):
            oob.append(it.id)
        ids, split = build_ids(tok, it) if thinking else build_ids(tok, it, thinking=False)
        out.append(TraceItem(id=it.id, doc_id=it.meta.get("doc_id", it.id), ids=tuple(ids + trace), split=split,
                             q_len=len(ids) - split, t_len=len(trace)))
    info = {"items": len(items), "used": len(out), "missing_trace": missing, "looped": looped, "empty": short,
            "out_of_budget": oob, "thinking": thinking,
            "mean_trace_tokens": (sum(t.t_len for t in out) / len(out)) if out else 0.0}
    return out, info


def load_trace_items(bench: str, split: str, tok: Any, model: str, trace_tokens: int, *, expect: int,
                     target: str = "model") -> tuple[list[TraceItem], dict[str, Any]]:
    """Items of ``taskdata.task_items(bench, split)`` (must be ``expect`` many: the config's explicit count) joined
    with ``model``'s traces. A missing trace is an error (generate the traces first); looped ones are dropped."""
    from .artifacts import sha256_file
    from .reason import read_results
    from .taskdata import nothink_budget, task_items

    items = task_items(bench, split)
    if len(items) != expect:
        raise ValueError(f"task:{bench} {split}: {len(items)} items in the task file, the run config says {expect}")
    path = trace_file(bench, split, model, trace_tokens, target)
    out, info = build_trace_items(tok, items, read_results(path), trace_tokens,
                                  thinking=nothink_budget(bench) is None)
    if info["missing_trace"]:
        raise ValueError(f"{path}: no trace for {len(info['missing_trace'])} {split} items (e.g. "
                         f"{info['missing_trace'][:3]}); finish the trace generation first")
    if not out:
        raise ValueError(f"task:{bench} {split}: no usable trace items")
    info.update(path=str(path), sha256=sha256_file(path), **({"target": target} if target != "model" else {}))
    return out, info


# ----------------------------------------------------------------------------------------------- the metric
def teacher_rows(target: Any, item: TraceItem) -> Any:
    """B's native logits (whole item, no grad) at the rows predicting the kept trace tokens, on CPU (model dtype)."""
    import torch

    from .decode import model_device

    cont = len(item.ids) - item.split
    with torch.inference_mode():
        out = target(input_ids=torch.tensor([list(item.ids)], device=model_device(target), dtype=torch.long),
                     use_cache=False, logits_to_keep=cont)
    return out.logits[0, -cont:, :][item.rows].to("cpu", copy=True)


def student_rows(source: Any, target: Any, artifact: Any, item: TraceItem, *, source_rope: Any,
                 target_rope: Any) -> Any:
    """B's logits at the same rows through the evaluation path: A prefills ids[:split], kvt.arm.bridge_cache maps
    it, B decodes ids[split:] on the mapped cache (kvt.decode.decode_boundary)."""
    import torch

    from .arm import bridge_cache
    from .decode import decode_boundary, model_device

    ids = list(item.ids)
    with torch.inference_mode():
        cache = source(input_ids=torch.tensor([ids[:item.split]], device=model_device(source), dtype=torch.long),
                       use_cache=True, logits_to_keep=1).past_key_values
        bridged = list(bridge_cache(source, target, artifact, cache, bridge="mapped", source_rope=source_rope,
                                    target_rope=target_rope))
        del cache
        logits = decode_boundary(target, torch.tensor([ids[item.split:]], device=model_device(target),
                                                      dtype=torch.long), bridged).logits[0]
    return logits[item.rows]


class TraceKL:
    """Mean val-item trace KL of a map (see the module doc). Teachers are computed once (memoised on CPU up to
    ``KVT_TRACE_TEACHER_GB``, default 64 GiB; beyond that recomputed per call -- the forward is deterministic)."""

    def __init__(self, source: Any, target: Any, items: list[TraceItem], teacher_model: Any = None) -> None:
        from .modeling import QwenRotaryAdapter

        self.source, self.target, self.items = source, target, items
        self.teacher_model = target if teacher_model is None else teacher_model  # 1017: another teacher (default B)
        self.srope, self.trope = QwenRotaryAdapter(source), QwenRotaryAdapter(target)
        self.budget = float(os.environ.get("KVT_TRACE_TEACHER_GB", "64")) * 2**30
        self.memo: dict[int, Any] = {}
        self.used = 0

    def teacher(self, j: int) -> Any:
        if j in self.memo:
            return self.memo[j]
        t = teacher_rows(self.teacher_model, self.items[j])
        nbytes = t.numel() * t.element_size()
        if self.used + nbytes <= self.budget:
            self.memo[j] = t
            self.used += nbytes
        return t

    def item_kl(self, artifact: Any, j: int) -> float:
        from .distill import full_forward_kl

        s = student_rows(self.source, self.target, artifact, self.items[j], source_rope=self.srope,
                         target_rope=self.trope)
        return float(full_forward_kl(self.teacher(j).to(s.device), s))

    def __call__(self, artifact: Any) -> float:
        vals = [self.item_kl(artifact, j) for j in range(len(self.items))]
        return sum(vals) / len(vals)


class TraceCE(TraceKL):
    """1015 T-ce early-stopping metric: mean over the val items of the cross-entropy of the kept target tokens under B
    on the mapped cache (the evaluation path of :func:`student_rows`); no teacher."""

    def item_kl(self, artifact: Any, j: int) -> float:  # the CE, under TraceKL's interface
        import torch

        it = self.items[j]
        s = student_rows(self.source, self.target, artifact, it, source_rope=self.srope, target_rope=self.trope)
        start = it.split + it.q_len
        tgt = torch.tensor(list(it.ids[start:start + it.t_len]), device=s.device, dtype=torch.long)
        return float(torch.nn.functional.cross_entropy(s.float(), tgt))


def trace_meta(prefix: str, train_info: dict, val_info: dict, n_views: int, trace_tokens: int) -> dict[str, str]:
    used = max(1, train_info["used"])
    return {
        f"{prefix}_data": "traces", f"{prefix}_trace_tokens": str(trace_tokens),
        f"{prefix}_train_items": str(train_info["used"]), f"{prefix}_val_items": str(val_info["used"]),
        f"{prefix}_item_views_cap": str(n_views), f"{prefix}_passes_per_item_cap": f"{n_views / used:.3f}",
        f"{prefix}_traces_train": f"{train_info['path']} sha256:{train_info['sha256'][:16]}",
        f"{prefix}_traces_val": f"{val_info['path']} sha256:{val_info['sha256'][:16]}",
        f"{prefix}_dropped_looped": json.dumps({"train": len(train_info["looped"]), "val": len(val_info["looped"])}),
        f"{prefix}_dropped_empty": json.dumps({"train": len(train_info.get("empty", [])),
                                              "val": len(val_info.get("empty", []))}),
        f"{prefix}_out_of_budget_kept": json.dumps({"train": len(train_info.get("out_of_budget", [])),
                                                   "val": len(val_info.get("out_of_budget", []))}),
        f"{prefix}_mean_trace_tokens": json.dumps({"train": round(train_info["mean_trace_tokens"], 1),
                                                  "val": round(val_info["mean_trace_tokens"], 1)}),
        **({f"{prefix}_targets": "responses (thinking off)"} if train_info.get("thinking") is False else {}),
    }


# ----------------------------------------------------------------------------------------------- HeteroFold
def _native_capture_at(model: Any, ids: Any, q_idx: Any, layer_ids: list[int]) -> tuple[list, list, list, list]:
    """kvt.attn_calib._native_attention_capture with the query positions ``q_idx`` (absolute, 1-D) instead of the
    tail: (q [n_heads, T, d], k_full [n_kv, S, d], v_full, o [T, d_model]) per layer of ``layer_ids``, on CPU."""
    import torch

    from .cache_adapter import to_legacy_cache
    from .modeling import QwenRotaryAdapter

    layers = model.model.layers
    rope = QwenRotaryAdapter(model)
    attn_in: dict[int, Any] = {}
    attn_out: dict[int, Any] = {}
    handles = []
    for i in layer_ids:
        def pre_hook(_m: Any, args: tuple, kwargs: dict, *, i: int = i) -> None:
            hs = args[0] if args else kwargs["hidden_states"]
            attn_in[i] = hs[:, q_idx, :].detach()

        def out_hook(_m: Any, _args: tuple, output: Any, *, i: int = i) -> None:
            out = output[0] if isinstance(output, tuple) else output
            attn_out[i] = out[:, q_idx, :].detach().cpu()

        handles.append(layers[i].self_attn.register_forward_pre_hook(pre_hook, with_kwargs=True))
        handles.append(layers[i].self_attn.register_forward_hook(out_hook))
    try:
        with torch.inference_mode():
            output = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    legacy = to_legacy_cache(output.past_key_values)
    q_out, k_full, v_full, o_out = [], [], [], []
    with torch.no_grad():
        for i in layer_ids:
            attn = layers[i].self_attn
            h = attn_in[i].clone()
            n_heads = attn.q_proj.weight.shape[0] // attn.head_dim
            q = attn.q_proj(h).view(1, h.shape[1], n_heads, attn.head_dim)
            q = attn.q_norm(q).transpose(1, 2)
            q = rope.apply_keys(q, q_idx)[0]
            q_out.append(q.cpu().clone())
            key, value = legacy[i]
            k_full.append(key[0].cpu().clone())
            v_full.append(value[0].cpu().clone())
            o_out.append(attn_out[i][0].cpu().clone())
    return q_out, k_full, v_full, o_out


def train_layers(*, base: Any, group: list[int], docs: dict[str, list[int]], items: list[TraceItem], cfg: Any,
                 source: Any, target: Any, train_dev: Any, rt_dtype: Any, inits: list, es_snaps: dict,
                 snap_all: Any = None) -> None:
    """Capture (this layer group) + train every layer of ``group`` on the trace items (see the module doc); writes
    (B_k, G_k, B_v, G_v) snapshots (CPU) at per-layer step 0, every cfg.es_eval_every steps and the last step into
    ``es_snaps[step][layer]``. ``snap_all(step, layer, params)`` (tests) receives every step's params."""
    import torch

    from .attn_calib import _reconstruct_layer_affine, _repeat_kv, apply_correction, calibration_loss
    from .decode import model_device
    from .mapper import map_source_cache_to_target_cache
    from .modeling import QwenRotaryAdapter
    from .rope import apply_rope
    from .cache_adapter import to_legacy_cache

    ordered = sorted(base.layer_maps, key=lambda m: m.target_layer)
    group_base = replace(base, layer_maps=tuple(ordered[li] for li in group))
    head_dim, n_kv = base.head_dim, base.source_kv_heads
    # ---- source pass: mapped (pre-RoPE) content per document, this group's layers
    src_dev = model_device(source)
    srope = QwenRotaryAdapter(source)
    y0k: dict[int, dict[str, Any]] = {li: {} for li in group}
    y0v: dict[int, dict[str, Any]] = {li: {} for li in group}
    for doc_id, prefix in docs.items():
        tokens = torch.tensor([prefix], device=src_dev, dtype=torch.long)
        with torch.inference_mode():
            out = source(input_ids=tokens, use_cache=True, logits_to_keep=1)
        legacy = to_legacy_cache(out.past_key_values)
        del out
        positions = torch.arange(len(prefix), device=src_dev)
        src = tuple((srope.strip_keys(k.float(), positions).to(rt_dtype), v.to(rt_dtype)) for k, v in legacy)
        del legacy
        mapped = map_source_cache_to_target_cache(src, group_base, positions=positions, source_rope=None,
                                                  target_rope=None)
        s = len(prefix)
        for li, layer in zip(group, mapped, strict=True):
            y0k[li][doc_id] = layer.keys[0].permute(1, 0, 2).reshape(s, -1).cpu().clone()
            y0v[li][doc_id] = layer.values[0].permute(1, 0, 2).reshape(s, -1).cpu().clone()
        del src, mapped
    # ---- target pass: native K/V (prefix once per document; question+trace per item), q / o at the trace positions
    tgt_dev = model_device(target)
    n_heads = target.config.num_attention_heads
    repeat = n_heads // n_kv
    scaling = head_dim ** -0.5
    w_o = {li: target.model.layers[li].self_attn.o_proj.weight.detach().float().cpu() for li in group}
    kdoc: dict[int, dict[str, Any]] = {li: {} for li in group}
    vdoc: dict[int, dict[str, Any]] = {li: {} for li in group}
    caps: dict[int, list[tuple]] = {li: [] for li in group}  # per item: (q, k_rest, v_rest, o)
    for it in items:
        ids = torch.tensor([list(it.ids)], device=tgt_dev, dtype=torch.long)
        q_idx = torch.tensor(list(it.q_positions), device=tgt_dev)
        q, kf, vf, o = _native_capture_at(target, ids, q_idx, group)
        for j, li in enumerate(group):
            if it.doc_id not in kdoc[li]:
                kdoc[li][it.doc_id] = kf[j][:, :it.split].clone()
                vdoc[li][it.doc_id] = vf[j][:, :it.split].clone()
            caps[li].append((q[j], kf[j][:, it.split:].clone(), vf[j][:, it.split:].clone(), o[j]))
        del q, kf, vf, o
    max_len = max(len(it.ids) for it in items)
    trope = QwenRotaryAdapter(target)
    trope.require_half_split("task stage 2 (attention calibration on traces)")
    ref = torch.zeros(1, n_kv, max_len, head_dim, device=tgt_dev)
    cos, sin = trope._cos_sin(ref, torch.arange(max_len, device=tgt_dev))
    cos, sin = cos[0].detach().to(train_dev), sin[0].detach().to(train_dev)
    n = len(items)
    views = int(cfg.item_views)
    warm = max(1, int(cfg.warmup_frac * views)) if cfg.warmup_frac > 0 else 0
    for li in group:
        layer_map = base.layer_maps[li]
        _xk, coef_k, _ymk = _reconstruct_layer_affine(layer_map.key_maps)
        d = coef_k.shape[-1]
        bk, bv = inits[li]
        gk = torch.zeros(cfg.rank, d, device=train_dev)
        gv = torch.zeros(cfg.rank, d, device=train_dev)
        bk, bv = bk.clone(), bv.clone()
        for p in (bk, gk, bv, gv):
            p.requires_grad_(True)
        opt = torch.optim.AdamW([bk, gk, bv, gv], lr=cfg.lr, weight_decay=cfg.weight_decay)
        wo_l = w_o[li].to(train_dev)
        t = {"y0k": y0k[li], "y0v": y0v[li], "kd": kdoc[li], "vd": vdoc[li], "it": caps[li]}
        if torch.device(train_dev).type == "cuda":  # this layer's tensors on the device once, when they fit
            need = sum(x.numel() * x.element_size() for name in ("y0k", "y0v", "kd", "vd") for x in t[name].values())
            need += sum(x.numel() * x.element_size() for tup in t["it"] for x in tup)
            free, _ = torch.cuda.mem_get_info(torch.device(train_dev))
            if need < 0.5 * free:
                t = {name: {k: x.to(train_dev) for k, x in t[name].items()} for name in ("y0k", "y0v", "kd", "vd")} | {
                    "it": [tuple(x.to(train_dev) for x in tup) for tup in t["it"]]}

        def item_loss(i: int) -> Any:
            it = items[i]
            s = it.split
            q, k_rest, v_rest, o = t["it"][i]
            y0kd = t["y0k"][it.doc_id].to(train_dev).float()
            y0vd = t["y0v"][it.doc_id].to(train_dev).float()
            k_content = apply_correction(y0kd, bk, gk).view(s, n_kv, head_dim).permute(1, 0, 2)
            k_map = apply_rope(k_content.unsqueeze(0), cos[:s], sin[:s])[0]
            v_map = apply_correction(y0vd, bv, gv).view(s, n_kv, head_dim).permute(1, 0, 2)
            k_rest = k_rest.to(train_dev).float()
            v_rest = v_rest.to(train_dev).float()
            k_nat = torch.cat([t["kd"][it.doc_id].to(train_dev).float(), k_rest], dim=1)
            v_nat = torch.cat([t["vd"][it.doc_id].to(train_dev).float(), v_rest], dim=1)
            return calibration_loss(
                q=q.to(train_dev).float(), k_native=_repeat_kv(k_nat, repeat), v_native=_repeat_kv(v_nat, repeat),
                k_mapped=_repeat_kv(torch.cat([k_map, k_rest], dim=1), repeat),
                v_mapped=_repeat_kv(torch.cat([v_map, v_rest], dim=1), repeat),
                o_native=o.to(train_dev).float(), w_o=wo_l, scaling=scaling,
                q_positions=torch.tensor(list(it.q_positions), device=train_dev), cfg=cfg)

        def _snap(step: int) -> None:
            es_snaps.setdefault(step, {})[li] = tuple(p.detach().to("cpu", copy=True) for p in (bk, gk, bv, gv))

        _snap(0)
        if snap_all is not None:
            snap_all(0, li, (bk, gk, bv, gv))
        loss = None
        for step in range(views):
            if warm:
                for g in opt.param_groups:
                    g["lr"] = cfg.lr * min(1.0, (step + 1) / warm)
            loss = item_loss(step % n)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([bk, gk, bv, gv], cfg.grad_clip)
            opt.step()
            if snap_all is not None:
                snap_all(step + 1, li, (bk, gk, bv, gv))
            if (step + 1) % cfg.es_eval_every == 0 or step + 1 == views:
                _snap(step + 1)
        print(f"calibrate(traces): layer {li + 1}/{len(base.layer_maps)} trained {views} item-views "
              f"(final train loss={float(loss.detach()) if loss is not None else float('nan'):.4f})", flush=True)
        t = None


def _trace_bytes_per_layer(docs: dict[str, list[int]], items: list[TraceItem], *, n_kv: int, head_dim: int,
                           n_heads: int, d_model: int, elem: int) -> float:
    per_doc = sum(4 * len(p) * n_kv * head_dim for p in docs.values())
    per_item = sum(2 * (len(it.ids) - it.split) * n_kv * head_dim + it.t_len * (n_heads * head_dim + d_model)
                   for it in items)
    return float((per_doc + per_item) * elem)


def _items_sha(train: list[TraceItem], val: list[TraceItem]) -> str:
    import hashlib

    h = hashlib.sha256()
    for block in (train, val):
        h.update(b"|block|")
        for it in block:
            h.update(json.dumps([it.id, it.doc_id, it.split, it.q_len, it.t_len]).encode())
            h.update(b"".join(int(t).to_bytes(4, "little") for t in it.ids))
    return h.hexdigest()


def calibrate_traces(prefill: str, decode: str, base: Any, *, spec: Any, cfg: Any, device: str, dtype: str,
                     items: tuple[list[TraceItem], list[TraceItem], dict, dict] | None = None,
                     on_check: Any = None, keep_resume: list | None = None) -> Any:
    """HeteroFold task stage 2 (module doc). ``items`` = (train, val, train_info, val_info) overrides the task files
    (tests / stub smokes); ``on_check(step, kl, artifact)`` (tests) sees every early-stopping check.

    Crash-resumable like kvt.attn_calib.calibrate_artifact (kvt/resume.py): the snapshots are saved before the
    early-stopping checks, every scored check's KL is recorded; a re-run with the same base, config, items and GPU model
    skips the training and re-scores only unrecorded checks. ``keep_resume``: see calibrate_artifact."""
    import torch

    from .attn_calib import _elem_size, _fold_layer_map, _layer_groups
    from .decode import empty_cuda, runtime_dtype
    from .early_stop import PatienceTracker
    from .registry import load_model
    from .task_corpus import bench_of

    if cfg.stopping != "early_stop" or cfg.item_views < 1 or cfg.trace_tokens < 1:
        raise ValueError("trace calibration needs stopping='early_stop', item_views >= 1, trace_tokens >= 1")
    rt_dtype = runtime_dtype(dtype)
    src = load_model(prefill, device=device, dtype=dtype)
    tgt = load_model(decode, device=device, dtype=dtype)
    for p in (*src.model.parameters(), *tgt.model.parameters()):
        p.requires_grad_(False)
    if items is None:
        bench = bench_of(spec.dataset)
        train, tinfo = load_trace_items(bench, "train", tgt.tokenizer, decode, cfg.trace_tokens, expect=cfg.cal_train)
        val, vinfo = load_trace_items(bench, "val", tgt.tokenizer, decode, cfg.trace_tokens, expect=cfg.cal_heldout)
    else:
        train, val, tinfo, vinfo = items
    docs: dict[str, list[int]] = {}
    for it in train:
        docs.setdefault(it.doc_id, list(it.ids[:it.split]))
    n_layers = len(base.layer_maps)
    tcfg = tgt.model.config
    per_layer = _trace_bytes_per_layer(docs, train, n_kv=base.source_kv_heads, head_dim=base.head_dim,
                                       n_heads=tcfg.num_attention_heads, d_model=tcfg.hidden_size,
                                       elem=_elem_size(rt_dtype))
    groups = _layer_groups(n_layers, per_layer)
    print(f"calibrate(traces) {prefill}->{decode}: {len(train)} train items on {len(docs)} docs, {len(val)} val items, "
          f"{cfg.item_views} item-views/layer ({cfg.item_views / len(train):.2f} passes/item), captures "
          f"{per_layer * n_layers / 2**30:.1f} GiB -> {len(groups)} layer group(s)", flush=True)
    train_dev = torch.device(device if torch.cuda.is_available() else "cpu")
    from .attn_calib import es_resume_state, load_es_snaps, save_es_snaps
    from .resume import crash_point, hexf, unhexf

    rs = es_resume_state(prefill, decode, base, kind="heterofold-traces-early-stop", cfg=cfg, spec=spec,
                         data_sha=_items_sha(train, val), dtype=dtype, device=device)
    es_snaps: dict[int, dict[int, tuple]] = load_es_snaps(rs) or {}
    if es_snaps:  # an interrupted run trained every layer already: straight to the early-stopping checks
        print(f"calibrate(traces) {prefill}->{decode}: resuming at the early-stop selection ({len(es_snaps)} snapshot "
              f"steps from {rs.dir}; training skipped)", flush=True)
    else:
        ordered = sorted(base.layer_maps, key=lambda m: m.target_layer)
        inits = []  # B ~ N(0, init_std^2) per layer and role in layer order -- the draws kvt.attn_calib makes
        for li in range(n_layers):
            d = int(torch.as_tensor(ordered[li].key_maps[0].weights).shape[-1]) * len(ordered[li].key_maps)
            inits.append((torch.randn(d, cfg.rank, device=train_dev) * cfg.init_std,
                          torch.randn(d, cfg.rank, device=train_dev) * cfg.init_std))
        for group in groups:
            train_layers(base=base, group=group, docs=docs, items=train, cfg=cfg, source=src.model, target=tgt.model,
                         train_dev=train_dev, rt_dtype=rt_dtype, inits=inits, es_snaps=es_snaps)
            empty_cuda()
        save_es_snaps(rs, es_snaps)
    # ---- early stopping: the whole map at each snapshot step, val trace KL, patience rule
    stored = {int(k): unhexf(v) for k, v in (rs.get("es_checks") or {}).items()}
    checks = {str(k): hexf(v) for k, v in stored.items()}
    scorer = TraceKL(src.model, tgt.model, val)
    tracker = PatienceTracker(cfg.es_patience, cfg.es_min_delta)
    best_maps = None
    for i, s in enumerate(sorted(es_snaps)):
        maps = [_fold_layer_map(base.layer_maps[li], *es_snaps[s][li], base.head_dim, train_dev)
                for li in range(n_layers)]
        art = base if s == 0 else replace(base, layer_maps=tuple(maps))  # step 0 = the Recolor base itself
        if s in stored:  # scored by an interrupted run (same map, same items): the stored value
            kl = stored[s]
        else:
            kl = scorer(art)
            checks[str(s)] = hexf(kl)
            rs.put("es_checks", dict(checks))
        if on_check is not None:
            on_check(s, kl, art)
        if tracker.update(s, kl):
            best_maps = list(art.layer_maps)
        print(f"calibrate(traces) {prefill}->{decode}: early-stop check {s} item-views: val trace KL={kl:.4f} "
              f"(best {tracker.best:.4f} @ {tracker.best_step})", flush=True)
        crash_point(f"early_stop:check{i}")
        if tracker.exhausted:
            break
    del src, tgt, scorer
    empty_cuda()
    if best_maps is None:
        raise RuntimeError(f"trace calibration: no finite val KL among checks {tracker.curve}")
    meta = dict(base.metadata)
    meta.update({"stage": "calibrated", "calib_rank": str(cfg.rank), "calib_epochs": "1",
                 "calib_stopping": "early_stop", "calib_es_best_step": str(tracker.best_step),
                 "calib_es_stop_step": str(max(tracker.curve)), "calib_es_budget_steps": str(cfg.item_views),
                 "calib_es_curve": tracker.curve_json(), "calib_es_patience": str(cfg.es_patience),
                 "calib_es_min_delta": str(cfg.es_min_delta), "calib_es_eval_every": str(cfg.es_eval_every),
                 "calib_es_continuation": str(cfg.trace_tokens), "calib_warmup_frac": str(cfg.warmup_frac),
                 "calib_selection": "val-item trace KL (first trace_tokens trace tokens) of the whole map, early "
                                    "stopping (patience rule); per-layer steps = item-views",
                 **trace_meta("calib", tinfo, vinfo, cfg.item_views, cfg.trace_tokens)})
    if keep_resume is not None:
        keep_resume.append(rs)
    else:
        rs.clear()
    return replace(base, layer_maps=tuple(best_maps), metadata=meta)
