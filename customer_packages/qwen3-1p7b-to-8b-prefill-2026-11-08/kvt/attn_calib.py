"""HeteroFold attention-output calibration (same model family).

On top of the closed-form Recolor base (:mod:`kvt.moment_match`), HeteroFold trains a rank-rho
low-rank correction per target layer+role so that, at tail/question-span query positions, the
*decode model's attention* over the mapped cache matches its native attention:

    key role:   KL(P* || P_hat)  +  || (P_hat - P*) V* W_O^T ||^2 / d_model
    value role: || O_hat - O* ||_F^2 / max(|| O* ||_F^2, eps)      (P_hat stop-grad)

with native queries Q*, native weights P*, native values V*, native attention output O* all
frozen (teacher), and only the correction's ``B, G`` trained. The correction is

    y_hat = y0 + (y0 @ B) @ G                       (y0 = Recolor base output)

which folds exactly into the base affine: ``coef <- coef @ (I + B@G)``, ``y_mean <- y_mean @
(I + B@G)`` — a plain centered affine, so the calibrated map stays a drop-in ``LinearHeadMap``.

The pure-tensor helpers (:func:`fold_low_rank`, :func:`attention_weights`,
:func:`attention_output`, :func:`calibration_loss`) are unit-tested on synthetic tensors; the
model-driven capture + per-layer training in :func:`calibrate_artifact` is exercised by the GPU
smoke on the cluster.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .mapper import (
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
    map_source_cache_to_target_cache,
)


@dataclass(frozen=True, slots=True)
class AttnCalibConfig:
    """Hyperparameters for the attention-output calibration (paper App. B.2 defaults)."""

    rank: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 4
    grad_clip: float = 1.0
    tail_window: int = 64          # query positions per doc (same-family analog of "question span")
    init_std: float = 0.02         # B ~ N(0, init_std^2); G initialised to zero
    key_kl_weight: float = 1.0
    key_out_weight: float = 1.0
    value_eps: float = 1e-6
    # Calibration documents are drawn from the base corpus; vs the mapper's train+selection docs per doc_overlap
    # (below): "exclude" (default) = disjoint by identity, "allow" = may share documents with Recolor.
    # cal_train docs train B,G; cal_heldout docs pick the best checkpoint.
    cal_train: int = 50
    cal_heldout: int = 25
    cal_seq_len: int | None = None  # calibration-doc length (tokens); None = the base preset's length
    # > cal_seq_len: calibration docs are drawn among docs reaching cal_draw_len tokens and truncated to cal_seq_len,
    # so configs differing only in cal_seq_len calibrate on the SAME docs (KVLingo's distill_draw_len). 0 = docs
    # must reach cal_seq_len (historical).
    cal_draw_len: int = 0
    max_train_docs: int | None = None  # cap cal_train docs (smoke); None = all
    # Stopping rule (kvt/early_stop.py). "fixed_best" = the historical per-layer best epoch by the per-layer held-out
    # attention loss (bit-for-bit unchanged). "early_stop" = every layer still trains the full budget (n_train x
    # epochs per-layer steps; layer by layer), (B, G) snapshotted every es_eval_every per-layer steps; afterwards the
    # WHOLE map at s = 0, es_eval_every, 2*es_eval_every, ... (+ the final step) is scored by the end-to-end held-out
    # continuation KL over the last es_continuation tokens of each held-out doc, with the patience rule; the best s
    # is returned (see calibrate_artifact).
    stopping: str = "fixed_best"
    es_patience: int = 3
    es_min_delta: float = 0.0
    es_eval_every: int = 80
    es_continuation: int = 128
    # Learned-stage docs vs the base fit's docs (kvt.calibration.disjoint_docs): "exclude" (historical: disjoint by
    # identity) | "allow" (the first docs of the corpus in key order, base docs included; 1013 sweep).
    doc_overlap: str = "exclude"
    # Linear lr warmup over the first warmup_frac of each layer's per-layer step budget (n_train x epochs), then
    # constant lr (KVLingo's "constant" schedule). 0 = no warmup (historical: constant lr from step 0, untouched).
    warmup_frac: float = 0.0
    # "corpus" (FineWeb / base-corpus documents, tail queries) | "traces" (task stage 2 on B's thinking traces:
    # kvt/task_stage2.py calibrate_traces; queries at the first trace_tokens trace positions, item_views per-layer
    # steps over the task's train items, early stopping by the val-item trace KL).
    data: str = "corpus"
    trace_tokens: int = 0
    item_views: int = 0
    # Captured activations are stored in their native (bf16) dtype and upcast to fp32 at use --
    # bit-identical to storing fp32, at half the host RAM (needed for cal_train ~500 docs).
    # FLAG (future): calibrating on longer contexts (e.g. a 4096-tok preset + larger tail_window)
    # would better match long-haystack retrieval; kept at the paper-default 1024/tail-64 for now.

    def __post_init__(self) -> None:
        from .early_stop import validate

        es = ("es_patience", "es_min_delta", "es_eval_every", "es_continuation")
        validate("AttnCalibConfig", self.stopping, self.es_patience, self.es_min_delta,
                 defaults={k: AttnCalibConfig.__dataclass_fields__[k].default for k in es},
                 values={k: getattr(self, k) for k in es})
        if self.stopping == "early_stop" and (self.es_eval_every < 1 or self.es_continuation < 1):
            raise ValueError("AttnCalibConfig: es_eval_every and es_continuation must be >= 1")
        from .calibration import DOC_OVERLAP

        if self.doc_overlap not in DOC_OVERLAP:
            raise ValueError(f"AttnCalibConfig: doc_overlap must be one of {DOC_OVERLAP}, got {self.doc_overlap!r}")
        if not 0.0 <= float(self.warmup_frac) < 1.0:
            raise ValueError(f"AttnCalibConfig: warmup_frac must be in [0, 1), got {self.warmup_frac}")
        if self.data not in ("corpus", "traces"):
            raise ValueError(f"AttnCalibConfig: data must be 'corpus' or 'traces', got {self.data!r}")

    @staticmethod
    def resolve(config: Any) -> "AttnCalibConfig":
        if config is None:
            return AttnCalibConfig()
        if isinstance(config, AttnCalibConfig):
            return config
        if isinstance(config, dict):
            return AttnCalibConfig(**config)
        raise TypeError("attn_calib_config must be None, AttnCalibConfig, or dict")


# --------------------------------------------------------------------------------------------
# Pure tensor helpers (unit-tested on synthetic data; no model dependency).
# --------------------------------------------------------------------------------------------

def fold_low_rank(coef: Any, y_mean: Any, b: Any, g: Any) -> tuple[Any, Any]:
    """Fold ``y0 + (y0 @ B) @ G`` into the base affine: return ``(coef @ (I+BG), y_mean @ (I+BG))``."""

    import torch

    d = coef.shape[-1]
    eye = torch.eye(d, dtype=coef.dtype, device=coef.device)
    m = eye + b @ g
    return coef @ m, y_mean @ m


def apply_correction(y0: Any, b: Any, g: Any) -> Any:
    """Apply the low-rank correction to a base output ``y0`` (``[..., d]``)."""

    return y0 + (y0 @ b) @ g


def _repeat_kv(x: Any, repeat: int) -> Any:
    """Expand ``[n_kv, S, d]`` to ``[n_kv*repeat, S, d]`` matching HF repeat_kv (contiguous)."""

    return x.repeat_interleave(repeat, dim=0) if repeat > 1 else x


def attention_weights(q: Any, k: Any, scaling: float, q_positions: Any) -> Any:
    """Causal softmax attention weights.

    ``q`` is ``[n_heads, T, d]`` (queries at ``q_positions``), ``k`` is ``[n_heads, S, d]``
    (keys at absolute positions ``0..S-1``). Returns ``P`` shaped ``[n_heads, T, S]``.
    """

    import torch

    scores = torch.einsum("htd,hsd->hts", q.float(), k.float()) * scaling
    s = k.shape[1]
    key_pos = torch.arange(s, device=q.device).view(1, 1, s)
    allowed = key_pos <= q_positions.view(1, -1, 1)
    scores = scores.masked_fill(~allowed, float("-inf"))
    return torch.softmax(scores, dim=-1)


def attention_output(p: Any, v: Any, w_o: Any) -> Any:
    """Attention output after o_proj. ``p`` ``[n_heads, T, S]``, ``v`` ``[n_heads, S, d]``,
    ``w_o`` ``[d_model, n_heads*d]``. Returns ``[T, d_model]``."""

    import torch

    context = torch.einsum("hts,hsd->thd", p, v.float())  # [T, n_heads, d]
    flat = context.reshape(context.shape[0], -1)           # [T, n_heads*d]
    return flat @ w_o.float().t()


def per_head_output_error(delta_p: Any, v: Any, w_o: Any) -> Any:
    """Mean per-head post-W_O output error ``E_{h,t}[ ||ΔO_h||^2 / d_model ]`` (paper App. B.2).

    ``delta_p`` ``[n_heads, T, S]`` (P_hat - P*), ``v`` ``[n_heads, S, d]`` native values, ``w_o``
    ``[d_model, n_heads*d]``. Each head's output error is normed SEPARATELY (no cross-head
    interference, with the 1/n_heads average), unlike :func:`attention_output` which sums heads.
    """

    import torch

    n_heads, _t, head_dim = v.shape[0], delta_p.shape[1], v.shape[2]
    ctx = torch.einsum("hts,hsd->htd", delta_p, v.float())          # [n_heads, T, d]
    wo = w_o.float().reshape(w_o.shape[0], n_heads, head_dim)        # [d_model, n_heads, d]
    delta_o = torch.einsum("htd,mhd->htm", ctx, wo)                 # [n_heads, T, d_model]
    return delta_o.pow(2).sum(-1).div(delta_o.shape[-1]).mean()     # mean over heads and tokens


def calibration_loss(
    *,
    q: Any,
    k_native: Any,
    v_native: Any,
    k_mapped: Any,
    v_mapped: Any,
    o_native: Any,
    w_o: Any,
    scaling: float,
    q_positions: Any,
    cfg: AttnCalibConfig,
) -> Any:
    """Combined key + value calibration loss at the tail query positions (one doc, one layer).

    ``k_native/v_native`` are the decode model's native (teacher) per-head keys/values; ``k_mapped
    /v_mapped`` are the mapped (student) keys/values carrying grad to ``B,G``. All keys/values are
    GQA-expanded to ``n_heads``. ``o_native`` ``[T, d_model]`` is the native attention output.
    """

    import torch

    p_native = attention_weights(q, k_native, scaling, q_positions).detach()
    p_mapped = attention_weights(q, k_mapped, scaling, q_positions)

    # Key role: KL(P* || P_hat) + key-induced output error, the latter normed PER HEAD then
    # averaged over heads and tokens (paper App. B.2), with native values fixed.
    eps = 1e-9
    kl = (p_native * (torch.log(p_native + eps) - torch.log(p_mapped + eps))).sum(-1).mean()
    key_out = per_head_output_error(p_mapped - p_native, v_native.detach(), w_o)

    # Value role: normalized attention-output error with P_hat stop-grad (only values update).
    o_hat = attention_output(p_mapped.detach(), v_mapped, w_o)
    denom = o_native.float().pow(2).sum().clamp_min(cfg.value_eps)
    value_loss = (o_hat - o_native.float()).pow(2).sum() / denom

    return cfg.key_kl_weight * kl + cfg.key_out_weight * key_out + value_loss


# --------------------------------------------------------------------------------------------
# Model-driven capture + per-layer training.
# --------------------------------------------------------------------------------------------

def _reconstruct_layer_affine(head_maps: tuple[LinearHeadMap, ...]) -> tuple[Any, Any, Any]:
    """Concatenate per-head (weights, y_mean) into the shared layer affine ``(x_mean, coef, y_mean)``."""

    import torch

    x_mean = head_maps[0].x_mean
    coef = torch.cat([torch.as_tensor(hm.weights) for hm in head_maps], dim=1)  # [p, n_kv*d]
    y_mean = torch.cat([torch.as_tensor(hm.y_mean) for hm in head_maps], dim=0)  # [n_kv*d]
    return x_mean, coef, y_mean


def _reslice_layer_affine(
    head_maps: tuple[LinearHeadMap, ...], coef: Any, y_mean: Any, head_dim: int
) -> tuple[LinearHeadMap, ...]:
    """Inverse of :func:`_reconstruct_layer_affine`: write folded ``coef, y_mean`` back per head."""

    out = []
    for head, hm in enumerate(head_maps):
        sl = slice(head * head_dim, (head + 1) * head_dim)
        out.append(replace(
            hm,
            weights=coef[:, sl].detach().cpu().contiguous(),
            y_mean=y_mean[sl].detach().cpu().contiguous(),
        ))
    return tuple(out)


def _native_attention_capture(model: Any, tokens: Any, tail: int,
                              layer_ids: list[int] | None = None) -> tuple[list, list, list, list]:
    """One native decode-model forward over ``tokens``; return per-layer tensors for the tail span.

    Returns (q_tail, k_full, v_full, o_tail): native queries at the last ``tail`` positions
    (post q_norm + RoPE), native cached keys/values over the full sequence (post k_norm + RoPE /
    raw), and the native attention output (post o_proj) at the tail positions -- for the decoder
    layers ``layer_ids`` (default all), in that order. The lm_head runs on the last position only
    (``logits_to_keep=1``; the logits are unused), so no [seq, vocab] tensor is materialised.
    """

    import torch

    from .cache_adapter import to_legacy_cache
    from .modeling import QwenRotaryAdapter

    layers = model.model.layers
    rope = QwenRotaryAdapter(model)
    seq = tokens.shape[1]
    tail_idx = torch.arange(seq - tail, seq, device=tokens.device)
    attn_in: list[Any] = [None] * len(layers)
    attn_out: list[Any] = [None] * len(layers)
    ids = list(range(len(layers))) if layer_ids is None else list(layer_ids)
    handles = []
    for i in ids:
        layer = layers[i]
        def pre_hook(_m: Any, args: tuple, kwargs: dict, *, i: int = i) -> None:
            # Qwen3DecoderLayer calls self_attn(hidden_states=..., ...) by keyword, so the hidden
            # states arrive in kwargs (args is empty); fall back to args[0] for positional callers.
            hs = args[0] if args else kwargs["hidden_states"]
            attn_in[i] = hs[:, -tail:, :].detach()  # post input_layernorm hidden states

        def out_hook(_m: Any, _args: tuple, output: Any, *, i: int = i) -> None:
            out = output[0] if isinstance(output, tuple) else output
            attn_out[i] = out[:, -tail:, :].detach().cpu()

        handles.append(layer.self_attn.register_forward_pre_hook(pre_hook, with_kwargs=True))
        handles.append(layer.self_attn.register_forward_hook(out_hook))
    try:
        with torch.inference_mode():
            output = model(input_ids=tokens, use_cache=True, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    legacy = to_legacy_cache(output.past_key_values)

    # Recompute Q* and collect K*/V*/O* OUTSIDE inference_mode under no_grad, cloning every tensor
    # so none keep the inference-mode flag (those cannot later feed the autograd-tracked loss).
    q_tail, k_full, v_full, o_tail = [], [], [], []
    with torch.no_grad():
        for i in ids:
            attn = layers[i].self_attn
            h = attn_in[i].clone()  # [1, tail, hidden]; clone drops the inference-tensor flag
            n_heads = attn.q_proj.weight.shape[0] // attn.head_dim
            q = attn.q_proj(h).view(1, h.shape[1], n_heads, attn.head_dim)
            q = attn.q_norm(q).transpose(1, 2)  # [1, n_heads, tail, d]
            q = rope.apply_keys(q, tail_idx)[0]  # [n_heads, tail, d]
            q_tail.append(q.cpu().clone())
            key, value = legacy[i]
            k_full.append(key[0].cpu().clone())      # [n_kv, seq, d]
            v_full.append(value[0].cpu().clone())
            o_tail.append(attn_out[i][0].cpu().clone())  # [tail, d_model]
    return q_tail, k_full, v_full, o_tail


HOST_BUDGET_CAP_GB = 256.0  # default ceiling for the calibration captures held in host RAM


def _elem_size(dtype: Any) -> int:
    import torch

    return torch.empty((), dtype=dtype).element_size()


def _host_budget_bytes() -> float:
    """Host-RAM budget for the calibration captures: ``KVT_CALIB_HOST_GB`` if set, else 75% of the queue job's
    ``mem=`` budget (``KVT_JOB_MEM_GB``, exported by tools/qmulti.py), else min(HOST_BUDGET_CAP_GB, half of
    MemAvailable) -- the last one depends on what else runs, so queue jobs should set one of the first two. Only
    decides the layer grouping -- never the result."""

    import os

    env = os.environ.get("KVT_CALIB_HOST_GB", "").strip()
    if env:
        print(f"calibrate: host budget {float(env):g} GiB (KVT_CALIB_HOST_GB)", flush=True)
        return float(env) * 2**30
    job = os.environ.get("KVT_JOB_MEM_GB", "").strip()
    if job and float(job) > 0:
        print(f"calibrate: host budget {0.75 * float(job):g} GiB (75% of the job's mem={job})", flush=True)
        return 0.75 * float(job) * 2**30
    avail = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = float(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    cap = HOST_BUDGET_CAP_GB * 2**30
    budget = cap if avail is None else min(cap, 0.5 * avail)
    print(f"calibrate: host budget {budget / 2**30:.0f} GiB (implicit: min(cap, MemAvailable/2); set "
          "KVT_CALIB_HOST_GB or a queue mem= for a fixed grouping)", flush=True)
    return budget


def _fold_layer_map(layer_map: TargetLayerMap, bk: Any, gk: Any, bv: Any, gv: Any, head_dim: int,
                    dev: Any) -> TargetLayerMap:
    """The calibrated target layer: (B, G) folded into the Recolor affine on ``dev`` (the train device) -- the
    one code path that builds both the returned map and every early-stopping candidate."""

    import torch

    _xk, coef_k, ym_k = _reconstruct_layer_affine(layer_map.key_maps)
    _xv, coef_v, ym_v = _reconstruct_layer_affine(layer_map.value_maps)
    with torch.no_grad():
        folded_coef_k, folded_ym_k = fold_low_rank(coef_k.to(dev), ym_k.to(dev), bk.to(dev), gk.to(dev))
        folded_coef_v, folded_ym_v = fold_low_rank(coef_v.to(dev), ym_v.to(dev), bv.to(dev), gv.to(dev))
    return TargetLayerMap(
        target_layer=layer_map.target_layer,
        source_layers=layer_map.source_layers,
        key_maps=_reslice_layer_affine(layer_map.key_maps, folded_coef_k, folded_ym_k, head_dim),
        value_maps=_reslice_layer_affine(layer_map.value_maps, folded_coef_v, folded_ym_v, head_dim),
    )


def e2e_teacher(target: Any, doc: list[int], cont: int) -> Any:
    """Teacher of the end-to-end held-out KL: the target's native logits over the last ``cont`` tokens of ``doc``
    (target over the whole doc; ``logits_to_keep``), on CPU in the model's dtype."""

    import torch

    from .decode import model_device

    with torch.inference_mode():
        out = target(input_ids=torch.tensor([doc], device=model_device(target), dtype=torch.long), use_cache=False,
                     logits_to_keep=cont)
    return out.logits[0, -cont:, :].to("cpu", copy=True)


def e2e_heldout_kl(source: Any, target: Any, artifact: TransferMapArtifact, doc: list[int], teacher: Any,
                   cont: int, *, source_rope: Any, target_rope: Any) -> float:
    """End-to-end held-out continuation KL of one doc through the EVALUATION path (tools/heldout_kl.py): the source
    prefills ``doc[:L-cont]``, its cache is bridged into the target by ``kvt.arm.bridge_cache`` (as
    evaluate_benchmark applies maps), the target decodes ``doc[L-cont:]`` on the mapped cache; full-vocab forward
    KL(teacher || student) averaged over the ``cont`` positions (kvt.distill.full_forward_kl)."""

    import torch

    from .arm import bridge_cache
    from .decode import decode_boundary, model_device
    from .distill import full_forward_kl

    split = len(doc) - cont
    with torch.inference_mode():
        cache = source(input_ids=torch.tensor([doc[:split]], device=model_device(source), dtype=torch.long),
                       use_cache=True, logits_to_keep=1).past_key_values
        bridged = bridge_cache(source, target, artifact, cache, bridge="mapped", source_rope=source_rope,
                               target_rope=target_rope)
        del cache
        student = decode_boundary(target, torch.tensor([doc[split:]], device=model_device(target),
                                                       dtype=torch.long), bridged).logits[0]
        return float(full_forward_kl(teacher.to(student.device), student))


def _early_stop_select(prefill: str, decode: str, base: TransferMapArtifact, snaps: dict[int, dict[int, tuple]],
                       heldout_docs: list[list[int]], cfg: AttnCalibConfig, *, device: str, dtype: str,
                       train_dev: Any, resume: Any = None) -> tuple[list[TargetLayerMap], Any]:
    """HeteroFold early stopping, evaluated AFTER the layer-by-layer training: the whole map at s = 0,
    es_eval_every, ... (every layer at the same per-layer step s, folded by :func:`_fold_layer_map`) is scored in
    order by the mean end-to-end held-out KL; stop scoring once the patience is exhausted; return (the best map's
    layer maps, the PatienceTracker). Same selection as stopping online (the checks are the same, in the same
    order); the training compute is not saved (the captures dominate it).

    ``resume`` (kvt/resume.py): every completed check's KL is recorded (float.hex); checks already recorded by an
    interrupted run are not re-scored (the models are loaded only if some check still needs scoring)."""

    from .early_stop import PatienceTracker
    from .resume import crash_point, hexf, unhexf

    cont = cfg.es_continuation
    if not heldout_docs:
        raise ValueError("stopping='early_stop' needs held-out docs (cal_heldout > 0)")
    if any(cont >= len(d) for d in heldout_docs):
        raise ValueError(f"es_continuation {cont} must be < the held-out doc length {len(heldout_docs[0])}")
    stored = {int(k): unhexf(v) for k, v in ((resume.get("es_checks") or {}) if resume is not None else {}).items()}
    if stored:
        print(f"calibrate {prefill}->{decode}: early-stop checks {sorted(stored)} already scored by an interrupted run "
              "-> reused", flush=True)
    scorer: dict[str, Any] = {}

    def _scorer() -> dict[str, Any]:
        if not scorer:
            from .modeling import QwenRotaryAdapter
            from .registry import load_model
            from .teachercache import teachers as _shared_teachers

            _log_gpu_before_reload(f"calibrate {prefill}->{decode}: early-stop selection", device)
            src = load_model(prefill, device=device, dtype=dtype).model
            tgt = load_model(decode, device=device, dtype=dtype).model
            scorer.update(src=src, tgt=tgt, srope=QwenRotaryAdapter(src), trope=QwenRotaryAdapter(tgt),
                          teachers=_shared_teachers(tgt, decode, heldout_docs, cont))  # once, on CPU; shared (exact)
        return scorer

    n_layers = len(base.layer_maps)
    tracker = PatienceTracker(cfg.es_patience, cfg.es_min_delta)
    best_maps: list[TargetLayerMap] | None = None
    checks: dict[str, str] = {str(k): hexf(v) for k, v in stored.items()}
    for i, s in enumerate(sorted(snaps)):
        if len(snaps[s]) != n_layers:
            raise RuntimeError(f"early-stop snapshot step {s}: only {len(snaps[s])}/{n_layers} layers")
        maps = [_fold_layer_map(base.layer_maps[li], *snaps[s][li], base.head_dim, train_dev) for li in range(n_layers)]
        if s in stored:
            kl = stored[s]
        else:
            sc = _scorer()
            art = replace(base, layer_maps=tuple(maps))
            vals = [e2e_heldout_kl(sc["src"], sc["tgt"], art, doc, t, cont, source_rope=sc["srope"],
                                   target_rope=sc["trope"])
                    for doc, t in zip(heldout_docs, sc["teachers"], strict=True)]
            kl = sum(vals) / len(vals)
            if resume is not None:
                checks[str(s)] = hexf(kl)
                resume.put("es_checks", dict(checks))
        if tracker.update(s, kl):
            best_maps = maps
        print(f"calibrate {prefill}->{decode}: early-stop check step {s}: heldout e2e KL={kl:.4f} "
              f"(best {tracker.best:.4f} @ step {tracker.best_step})", flush=True)
        crash_point(f"early_stop:check{i}")
        if tracker.exhausted:
            break
    scorer.clear()
    if best_maps is None:
        raise RuntimeError(f"early stop: no finite held-out KL among checks {tracker.curve}")
    return best_maps, tracker


def es_resume_state(prefill: str, decode: str, base: TransferMapArtifact, *, kind: str, cfg: Any, spec: Any,
                    data_sha: str, dtype: str, device: str) -> Any:
    """Resume state of a HeteroFold early-stopping calibration (kvt/resume.py): keyed by the base map's digest, the
    whole stage config, the base spec, the exact calibration data (token digest), dtype and GPU model."""
    import dataclasses

    import torch

    from .resume import ResumeState, device_identity

    acfg = dataclasses.asdict(cfg)
    if not acfg["cal_draw_len"]:  # added 2026-10-14: absent at its default, so existing resume keys are unchanged
        del acfg["cal_draw_len"]
    fields = {"kind": kind, "base_digest": base.digest(), "cfg": acfg, "spec": repr(spec),
              "data_sha": data_sha, "dtype": dtype, "gpu": device_identity(device),
              "torch": torch.__version__.split("+")[0]}
    import hashlib
    import json

    name = "hf-es-" + hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return ResumeState(prefill, decode, name, fields)


def save_es_snaps(rs: Any, snaps: dict[int, dict[int, tuple]]) -> None:
    """Persist every early-stopping snapshot ((B_k, G_k, B_v, G_v) per step and layer) before the selection."""
    tensors = {f"s{s}.l{li}.{j}": p for s, layers in snaps.items() for li, params in layers.items()
               for j, p in enumerate(params)}
    n_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    rs.save_tensors("es_snaps", tensors, steps=sorted(snaps), n_layers=len(next(iter(snaps.values()), {})))
    print(f"calibrate: early-stop snapshots saved for resume ({len(snaps)} steps, {n_bytes / 2**20:.0f} MiB) -> "
          f"{rs.dir}", flush=True)


def save_layer_snaps(rs: Any, snaps: dict[int, dict[int, tuple]], layers: list[int]) -> None:
    """Persist the early-stopping snapshots of ``layers`` (one finished layer group), every step."""
    tensors = {f"s{s}.l{li}.{j}": p for s, per in snaps.items() for li, params in per.items() if li in layers
               for j, p in enumerate(params)}
    rs.save_tensors(f"es_layers_{min(layers)}_{max(layers)}", tensors, layers=sorted(layers), steps=sorted(snaps))


def load_layer_snaps(rs: Any) -> dict[int, dict[int, tuple]]:
    """Every layer snapshot saved by :func:`save_layer_snaps` for this key ({} if none / changed)."""
    if not rs.resumed:
        return {}
    out: dict[int, dict[int, list]] = {}
    steps = None
    for name in [k[len("tensors:"):] for k in rs.entries if k.startswith("tensors:es_layers_")]:
        got = rs.load_tensors(name)
        if got is None:
            continue
        tensors, entry = got
        if steps is not None and entry.get("steps") != steps:  # every group must cover the same steps
            return {}
        steps = entry.get("steps")
        for nm, t in tensors.items():
            st, li, j = nm.split(".")
            out.setdefault(int(st[1:]), {}).setdefault(int(li[1:]), [None] * 4)[int(j)] = t
    return {st: {li: tuple(p) for li, p in sorted(per.items())} for st, per in sorted(out.items())}


def load_es_snaps(rs: Any) -> dict[int, dict[int, tuple]] | None:
    """The snapshots saved by :func:`save_es_snaps` for this key (None if absent / changed)."""
    if not rs.resumed:
        return None
    got = rs.load_tensors("es_snaps")
    if got is None:
        return None
    tensors, _entry = got
    snaps: dict[int, dict[int, list]] = {}
    for name, t in tensors.items():
        s, li, j = name.split(".")
        snaps.setdefault(int(s[1:]), {}).setdefault(int(li[1:]), [None] * 4)[int(j)] = t
    return {s: {li: tuple(p) for li, p in sorted(layers.items())} for s, layers in sorted(snaps.items())}


def _log_gpu_before_reload(what: str, device: str) -> int:
    """``gc.collect()`` + ``empty_cache()``, then print the CUDA memory still allocated on ``device`` right before a
    stage (re)loads both models (the 8B->32B early-stop selection OOMed with the capture-phase models still
    referenced). Returns the allocated bytes (0 off CUDA). Memory only."""

    import torch

    from .decode import empty_cuda

    empty_cuda()
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    alloc = torch.cuda.memory_allocated(dev)
    print(f"{what}: {alloc / 2**30:.2f} GiB CUDA allocated on {dev} before loading the models "
          f"(reserved {torch.cuda.memory_reserved(dev) / 2**30:.2f} GiB)", flush=True)
    return alloc


def _layer_groups(n_layers: int, bytes_per_layer: float, budget: float | None = None) -> list[list[int]]:
    """Consecutive target-layer groups whose captures fit the host budget (one group when everything fits)."""

    budget = _host_budget_bytes() if budget is None else budget
    per = n_layers if bytes_per_layer * n_layers <= budget else max(1, int(budget // max(bytes_per_layer, 1)))
    return [list(range(i, min(n_layers, i + per))) for i in range(0, n_layers, per)]


def calibrate_artifact(
    prefill: str,
    decode: str,
    base: TransferMapArtifact,
    *,
    k: int,
    calibration: Any,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    config: Any = None,
    snapshot: Any = None,
    snapshot_every: int = 0,
    keep_resume: list | None = None,
) -> TransferMapArtifact:
    """Calibrate the Recolor ``base`` map's attention output and return a folded, drop-in artifact.

    Early stopping is crash-resumable (kvt/resume.py): the snapshots are saved before the whole-map selection and
    every scored check's KL is recorded, so a re-run with the same base, config, docs and GPU model goes straight to
    the selection. The resume state is deleted before returning, unless ``keep_resume`` (a list) is passed: then it
    is appended there and the caller deletes it once the returned artifact is saved (``kvt.learn``).

    ``snapshot(step, heldout_loss, artifact)`` (optional, with ``snapshot_every`` > 0) receives the WHOLE map with
    every layer at the same number of optimizer steps (0 = the Recolor base, then every ``snapshot_every`` steps;
    layers train independently, one doc per step) and the held-out loss summed over layers at that step -- for
    trajectory studies (tools/trajectory.py). It does not change training or the returned (per-layer best) artifact.

    ``cfg.stopping == "early_stop"``: training is unchanged (layer by layer, every layer the full n_train x epochs
    per-layer steps; layer groups when host RAM is short), but each layer's (B, G) is snapshotted on CPU at step 0
    and every ``es_eval_every`` per-layer steps (+ the last step); the per-layer held-out attention loss is NOT used.
    After all layers are trained, :func:`_early_stop_select` scores the whole map at each snapshot step in order by
    the END-TO-END held-out continuation KL (``es_continuation`` tokens, the stage's held-out docs, through
    ``kvt.arm.bridge_cache``), applies the patience rule (kvt/early_stop.py) and returns the map at the best step
    (metadata ``calib_es_*``). This gives the same selection as stopping online; the training compute is NOT saved
    for HeteroFold (the captures dominate it).

    Captures, per calibration document: the Recolor base's mapped (pre-RoPE) K/V content (student),
    and the decode model's native queries/keys/values/attention-output at the tail window (teacher).
    Then trains a rank-rho correction per target layer+role (AdamW, ``cfg.epochs`` epochs) and folds
    it into the per-head affine maps. Both models are released before training.
    """

    import torch

    from .calibration import CALIBRATIONS, select_calibration_tokens
    from .decode import empty_cuda, model_device, runtime_dtype
    from .modeling import QwenRotaryAdapter
    from .registry import load_model

    cfg = AttnCalibConfig.resolve(config)
    spec = CALIBRATIONS[calibration] if isinstance(calibration, str) else calibration
    if cfg.data == "traces":  # task stage 2 on B's thinking traces (1013 §3.2)
        from .task_stage2 import calibrate_traces

        return calibrate_traces(prefill, decode, base, spec=spec, cfg=cfg, device=device, dtype=dtype,
                                keep_resume=keep_resume)
    rt_dtype = runtime_dtype(dtype)

    # ---- capture ---------------------------------------------------------------------------
    src = load_model(prefill, device=device, dtype=dtype)
    # Calibration docs (same corpus) vs the base fit's train+selection docs per cfg.doc_overlap: "exclude" (default)
    # = disjoint BY IDENTITY; "allow" = the first docs in key order, base docs included.
    # (Mappers fitted before 2026-10-07 14:00 UTC used train-block-first; their stored artifacts are unaffected.)
    from .calibration import disjoint_docs

    # Held-out block FIRST so the checkpoint-selection docs stay fixed as cal_train grows (docs sweeps nest).
    train_docs, heldout_docs = disjoint_docs(spec, src.tokenizer, length=cfg.cal_seq_len or spec.sequence_length,
                                             n_train=cfg.cal_train, n_heldout=cfg.cal_heldout, heldout_first=True,
                                             overlap=cfg.doc_overlap, draw_length=cfg.cal_draw_len)
    if cfg.max_train_docs is not None:
        train_docs = train_docs[: cfg.max_train_docs]
    n_train = len(train_docs)
    all_docs = [*train_docs, *heldout_docs]  # held-out docs drive checkpoint selection (paper B.2)
    seq = len(all_docs[0])
    tail = min(cfg.tail_window, seq - 1)
    src_dev = model_device(src.model)
    src_rotary = QwenRotaryAdapter(src.model)

    from .cache_adapter import to_legacy_cache

    n_layers = len(base.layer_maps)
    ordered_maps = sorted(base.layer_maps, key=lambda item: item.target_layer)
    head_dim = base.head_dim
    n_kv = base.source_kv_heads
    # The captures (per doc and target layer: mapped K/V content + native K/V, all over the full doc) are
    # held in host RAM for the whole per-layer training: ~4 * seq * n_kv*head_dim * 2 B per doc and layer
    # (75 docs x 36 layers at 32k tokens ~ 725 GB). When that exceeds the host budget the target layers are
    # processed in GROUPS: capture the group's tensors (one source + one target pass over all docs; the
    # models stay resident), train the group's layers, repeat. Every layer's training is independent and the
    # passes are deterministic, so the result is identical to the single-group run.
    groups = _layer_groups(n_layers, len(all_docs) * 4 * seq * n_kv * head_dim * _elem_size(rt_dtype))
    if len(groups) > 1:
        print(f"calibrate {prefill}->{decode}: captures exceed the host budget -> {len(groups)} layer groups "
              f"of <= {len(groups[0])} layers (one source + one target pass over the docs per group)", flush=True)
    tgt = None
    train_dev = torch.device(device if torch.cuda.is_available() else "cpu")
    inits: list[tuple[Any, Any]] | None = None
    new_maps: dict[int, TargetLayerMap] = {}
    # trajectory snapshots: step -> layer -> (params on CPU, held-out loss); per layer the fold inputs (kept once)
    snaps: dict[int, dict[int, tuple[tuple, float]]] = {}
    fold_inputs: dict[int, tuple] = {}
    # early_stop: step -> layer -> (B_k, G_k, B_v, G_v) on CPU, at 0, every es_eval_every per-layer steps and the end
    early = cfg.stopping == "early_stop"
    es_snaps: dict[int, dict[int, tuple]] = {}

    from .rope import apply_rope

    es_rs = None
    if early and snapshot is None:
        from .resume import tokens_sha

        es_rs = es_resume_state(prefill, decode, base, kind="heterofold-corpus-early-stop", cfg=cfg, spec=spec,
                                data_sha=f"{n_train}:{tokens_sha(all_docs)}", dtype=dtype, device=device)
        resumed = load_es_snaps(es_rs)
        if resumed is not None:  # an interrupted run trained every layer already: straight to the selection
            print(f"calibrate {prefill}->{decode}: resuming at the early-stop selection ({len(resumed)} snapshot "
                  f"steps from {es_rs.dir}; captures and training skipped)", flush=True)
            es_snaps.update(resumed)
            groups = []
            del src
            src = src_rotary = None
            empty_cuda()
        else:  # layers finished by an interrupted run (saved per layer group): train only the missing ones
            done = load_layer_snaps(es_rs)
            if done:
                done_layers = set(next(iter(done.values())))
                for st, layers in done.items():
                    es_snaps.setdefault(st, {}).update(layers)
                groups = [g for g in ([li for li in grp if li not in done_layers] for grp in groups) if g]
                print(f"calibrate {prefill}->{decode}: resuming -- {len(done_layers)}/{n_layers} layers already trained "
                      f"(from {es_rs.dir}); {sum(len(g) for g in groups)} left in {len(groups)} group(s)", flush=True)
                if not groups:
                    del src
                    src = src_rotary = None
                    empty_cuda()

    for gi, group in enumerate(groups):
        # Per-layer lists over docs of CPU tensors (keyed by layer index li).
        y0_key: dict[int, list[Any]] = {li: [] for li in group}
        y0_val: dict[int, list[Any]] = {li: [] for li in group}
        group_base = base if len(group) == n_layers else replace(
            base, layer_maps=tuple(ordered_maps[li] for li in group))
        if src is None:
            src = load_model(prefill, device=device, dtype=dtype)
            src_dev, src_rotary = model_device(src.model), QwenRotaryAdapter(src.model)
        for doc in all_docs:
            tokens = torch.tensor([doc], device=src_dev, dtype=torch.long)
            with torch.inference_mode():  # logits_to_keep=1: only the cache is used
                out = src.model(input_ids=tokens, use_cache=True, logits_to_keep=1)
            legacy = to_legacy_cache(out.past_key_values)
            del out
            positions = torch.arange(seq, device=src_dev)
            source = tuple(
                (src_rotary.strip_keys(key.float(), positions).to(rt_dtype), value.to(rt_dtype))
                for key, value in legacy
            )
            del legacy
            # LinearHeadMap.apply moves its weights onto the source device, so the base map's own
            # device is irrelevant here; target_rope=None keeps keys in content space (pre-RoPE).
            mapped = map_source_cache_to_target_cache(
                source, group_base, positions=positions, source_rope=None, target_rope=None
            )
            for li, layer in zip(group, mapped, strict=True):
                # .clone() (outside inference_mode) yields a normal tensor so y0 can feed the
                # autograd-tracked correction during training.
                y0_key[li].append(layer.keys[0].permute(1, 0, 2).reshape(seq, -1).cpu().clone())
                y0_val[li].append(layer.values[0].permute(1, 0, 2).reshape(seq, -1).cpu().clone())
            del source, mapped
        if len(groups) == 1:
            del src
            src = src_rotary = None  # the adapter holds src.model: drop it too, or the model stays on the GPU
            empty_cuda()

        if tgt is None:
            tgt = load_model(decode, device=device, dtype=dtype)
        tgt_dev = model_device(tgt.model)
        n_heads = tgt.model.config.num_attention_heads
        repeat = n_heads // n_kv
        scaling = head_dim ** -0.5
        tail_idx = torch.arange(seq - tail, seq, device=tgt_dev)
        w_o = {li: tgt.model.model.layers[li].self_attn.o_proj.weight.detach().float().cpu() for li in group}

        q_cap: dict[int, list[Any]] = {li: [] for li in group}
        k_cap: dict[int, list[Any]] = {li: [] for li in group}
        v_cap: dict[int, list[Any]] = {li: [] for li in group}
        o_cap: dict[int, list[Any]] = {li: [] for li in group}
        tgt_rotary = QwenRotaryAdapter(tgt.model)
        tgt_rotary.require_half_split("HeteroFold attention calibration")
        for doc in all_docs:
            tokens = torch.tensor([doc], device=tgt_dev, dtype=torch.long)
            q_tail, k_full, v_full, o_tail = _native_attention_capture(tgt.model, tokens, tail, layer_ids=group)
            for j, li in enumerate(group):
                q_cap[li].append(q_tail[j])
                k_cap[li].append(k_full[j])
                v_cap[li].append(v_full[j])
                o_cap[li].append(o_tail[j])
        # Precompute target RoPE cos/sin for positions 0..seq-1 (shared across docs) via the adapter.
        ref_key = torch.zeros(1, n_kv, seq, head_dim, device=tgt_dev)
        cos, sin = tgt_rotary._cos_sin(ref_key, torch.arange(seq, device=tgt_dev))
        cos, sin = cos[0].detach().cpu(), sin[0].detach().cpu()  # [seq, head_dim]
        del tgt_rotary, ref_key  # the adapter holds tgt.model (it kept B on the GPU through training)
        if gi == len(groups) - 1:
            del tgt
            tgt = None
            if src is not None:
                del src
                src = None
            src_rotary = None  # holds src.model
            empty_cuda()

        if inits is None:
            # B ~ N(0, init_std^2) per layer and role, drawn in layer order (key, then value) -- the same
            # draws as when each layer drew its own right before training (training consumes no RNG).
            inits = []
            for _li in range(n_layers):
                d = int(torch.as_tensor(ordered_maps[_li].key_maps[0].weights).shape[-1]) * len(ordered_maps[_li].key_maps)
                bk0 = torch.randn(d, cfg.rank, device=train_dev) * cfg.init_std
                bv0 = torch.randn(d, cfg.rank, device=train_dev) * cfg.init_std
                inits.append((bk0, bv0))

        # ---- per-layer training (this group) ---------------------------------------------------
        cos = cos.to(train_dev)
        sin = sin.to(train_dev)
        for li in group:
            layer_t = None  # release the previous layer's device copies before this layer's
            layer_map = base.layer_maps[li]
            x_k, coef_k, ym_k = _reconstruct_layer_affine(layer_map.key_maps)
            x_v, coef_v, ym_v = _reconstruct_layer_affine(layer_map.value_maps)
            d = coef_k.shape[-1]
            bk = inits[li][0]
            gk = torch.zeros(cfg.rank, d, device=train_dev)
            bv = inits[li][1]
            gv = torch.zeros(cfg.rank, d, device=train_dev)
            for p in (bk, gk, bv, gv):
                p.requires_grad_(True)
            opt = torch.optim.AdamW([bk, gk, bv, gv], lr=cfg.lr, weight_decay=cfg.weight_decay)
            wo_l = w_o[li].to(train_dev)
            q_pos = tail_idx.to(train_dev)
            # This layer's per-doc tensors move to the train device ONCE (stored dtype) instead of every step when they
            # fit in half the free device memory (same values, same per-step ops: .float() of the same tensor).
            layer_t = {"y0k": y0_key[li], "y0v": y0_val[li], "q": q_cap[li], "k": k_cap[li], "v": v_cap[li],
                       "o": o_cap[li]}
            if torch.device(train_dev).type == "cuda":
                need = sum(t.numel() * t.element_size() for ts in layer_t.values() for t in ts)
                free, _total = torch.cuda.mem_get_info(torch.device(train_dev))
                if need < 0.5 * free:
                    layer_t = {name: [t.to(train_dev) for t in ts] for name, ts in layer_t.items()}

            def doc_loss(di: int) -> Any:
                y0k = layer_t["y0k"][di].to(train_dev).float()   # [seq, d] pre-rope key content
                y0v = layer_t["y0v"][di].to(train_dev).float()
                k_content = apply_correction(y0k, bk, gk).view(seq, n_kv, head_dim).permute(1, 0, 2)
                k_mapped = apply_rope(k_content.unsqueeze(0), cos, sin)[0]  # [n_kv, seq, d]
                v_mapped = apply_correction(y0v, bv, gv).view(seq, n_kv, head_dim).permute(1, 0, 2)
                return calibration_loss(
                    q=layer_t["q"][di].to(train_dev).float(),
                    k_native=_repeat_kv(layer_t["k"][di].to(train_dev).float(), repeat),
                    v_native=_repeat_kv(layer_t["v"][di].to(train_dev).float(), repeat),
                    k_mapped=_repeat_kv(k_mapped, repeat),
                    v_mapped=_repeat_kv(v_mapped, repeat),
                    o_native=layer_t["o"][di].to(train_dev).float(),
                    w_o=wo_l, scaling=scaling, q_positions=q_pos, cfg=cfg,
                )

            def heldout_loss() -> float:
                if n_train >= len(all_docs):  # no held-out split (e.g. tiny smoke) -> can't select
                    return float("nan")
                with torch.no_grad():
                    vals = [float(doc_loss(di)) for di in range(n_train, len(all_docs))]
                return sum(vals) / len(vals)

            # Keep the checkpoint (B,G) with the lowest combined held-out loss across epochs (paper B.2).
            best = {"loss": float("inf"), "state": None, "epoch": -1}

            def _maybe_checkpoint(epoch: int) -> None:
                hl = heldout_loss()
                if hl == hl and hl < best["loss"]:  # hl==hl filters NaN (no held-out docs)
                    best.update(loss=hl, epoch=epoch,
                                state=tuple(p.detach().clone() for p in (bk, gk, bv, gv)))

            def _snap(step: int) -> None:
                snaps.setdefault(step, {})[li] = (tuple(p.detach().to("cpu", copy=True) for p in (bk, gk, bv, gv)),
                                                  heldout_loss())

            def _es_snap(step: int) -> None:
                es_snaps.setdefault(step, {})[li] = tuple(p.detach().to("cpu", copy=True) for p in (bk, gk, bv, gv))

            if early:  # the per-layer attention-loss selection is not used (end-to-end KL selects, after training)
                _es_snap(0)
            else:
                _maybe_checkpoint(-1)  # epoch -1 = the Recolor base (zero correction) is a valid candidate
            if snapshot is not None and snapshot_every > 0:
                fold_inputs[li] = (layer_map, coef_k.detach().cpu(), ym_k.detach().cpu(), coef_v.detach().cpu(),
                                   ym_v.detach().cpu())
                _snap(0)
            n_steps = 0
            warm = max(1, int(cfg.warmup_frac * n_train * cfg.epochs)) if cfg.warmup_frac > 0 else 0
            for epoch in range(cfg.epochs):
                for di in range(n_train):
                    if warm:  # linear warmup, then constant (== distill._cosine_lr with lr_schedule="constant")
                        for group_ in opt.param_groups:
                            group_["lr"] = cfg.lr * min(1.0, (n_steps + 1) / warm)
                    loss = doc_loss(di)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([bk, gk, bv, gv], cfg.grad_clip)
                    opt.step()
                    n_steps += 1
                    if snapshot is not None and snapshot_every > 0 and n_steps % snapshot_every == 0:
                        _snap(n_steps)
                    if early and n_steps % cfg.es_eval_every == 0:
                        _es_snap(n_steps)
                if not early:
                    _maybe_checkpoint(epoch)
            if early:
                if n_steps % cfg.es_eval_every:  # the budget's last step is always a check (like KVLingo's cap)
                    _es_snap(n_steps)
                print(f"calibrate {prefill}->{decode}: layer {li+1}/{n_layers} trained {n_steps} steps "
                      f"(final train loss={float(loss):.4f}; early_stop selects after all layers)", flush=True)
                continue

            if best["state"] is not None:  # restore the best held-out checkpoint
                bk, gk, bv, gv = best["state"]
            new_maps[li] = _fold_layer_map(layer_map, bk, gk, bv, gv, head_dim, train_dev)
            print(f"calibrate {prefill}->{decode}: layer {li+1}/{n_layers} "
                  f"best heldout loss={best['loss']:.4f} @ epoch {best['epoch']} "
                  f"(final train loss={float(loss):.4f})", flush=True)
        layer_t = None
        del y0_key, y0_val, q_cap, k_cap, v_cap, o_cap
        empty_cuda()
        if es_rs is not None:  # this group's layers are final: a crash later never retrains them
            from .resume import crash_point

            save_layer_snaps(es_rs, es_snaps, group)
            crash_point(f"calibrate:group{gi}")
    # The last layer's training state (optimizer, (B, G), W_o, loss) and the per-layer inits / RoPE tables live on the
    # train device; none is used past training (snapshots and folded maps are separate tensors).
    opt = bk = gk = bv = gv = wo_l = q_pos = loss = best = inits = cos = sin = tail_idx = None
    tracker = None
    if early:  # whole-map end-to-end held-out KL over the snapshots (models reloaded; captures already freed)
        if es_rs is not None and not es_rs.resumed:
            save_es_snaps(es_rs, es_snaps)
        new_layer_maps, tracker = _early_stop_select(prefill, decode, base, es_snaps, all_docs[n_train:], cfg,
                                                     device=device, dtype=dtype, train_dev=train_dev, resume=es_rs)
        empty_cuda()
    else:
        new_layer_maps = [new_maps[li] for li in range(n_layers)]

    if snapshot is not None and snapshot_every > 0:
        for step in sorted(snaps):
            if len(snaps[step]) != n_layers:  # every layer runs the same number of steps
                raise RuntimeError(f"snapshot step {step}: only {len(snaps[step])}/{n_layers} layers")
            maps = []
            for li in range(n_layers):
                (sbk, sgk, sbv, sgv), _ = snaps[step][li]
                layer_map, ck, yk, cv, yv = fold_inputs[li]
                fk, fyk = fold_low_rank(ck, yk, sbk, sgk)
                fv, fyv = fold_low_rank(cv, yv, sbv, sgv)
                maps.append(TargetLayerMap(
                    target_layer=layer_map.target_layer, source_layers=layer_map.source_layers,
                    key_maps=_reslice_layer_affine(layer_map.key_maps, fk, fyk, head_dim),
                    value_maps=_reslice_layer_affine(layer_map.value_maps, fv, fyv, head_dim)))
            snapshot(step, sum(v for _, v in snaps[step].values()), TransferMapArtifact(
                source_model_id=base.source_model_id, source_revision=base.source_revision,
                target_model_id=base.target_model_id, target_revision=base.target_revision,
                layer_maps=tuple(maps), source_kv_heads=base.source_kv_heads, head_dim=base.head_dim,
                metadata={**base.metadata, "stage": f"trajectory-step{step}"}))

    meta = dict(base.metadata)
    meta.update({"stage": "calibrated", "calib_rank": str(cfg.rank), "calib_epochs": str(cfg.epochs),
                 "calib_tail": str(tail)})
    if tracker is not None:  # (fixed_best metadata is unchanged: the artifact digest covers it)
        meta.update({
            "calib_stopping": "early_stop",
            "calib_es_best_step": str(tracker.best_step),  # per-layer optimizer steps at the best check (0 = base)
            "calib_es_stop_step": str(max(tracker.curve)),  # last check scored (the patience ran out here, or the end)
            "calib_es_budget_steps": str(n_train * cfg.epochs),  # every layer trained this many steps
            "calib_es_curve": tracker.curve_json(),  # {per-layer steps: mean end-to-end held-out KL}
            "calib_es_patience": str(cfg.es_patience), "calib_es_min_delta": str(cfg.es_min_delta),
            "calib_es_eval_every": str(cfg.es_eval_every), "calib_es_continuation": str(cfg.es_continuation),
            "calib_selection": "end-to-end held-out continuation KL of the whole map, early stopping (patience rule)",
        })
    if es_rs is not None:
        if keep_resume is not None:
            keep_resume.append(es_rs)
        else:
            es_rs.clear()
    return TransferMapArtifact(
        source_model_id=base.source_model_id,
        source_revision=base.source_revision,
        target_model_id=base.target_model_id,
        target_revision=base.target_revision,
        layer_maps=tuple(new_layer_maps),
        source_kv_heads=base.source_kv_heads,
        head_dim=base.head_dim,
        metadata=meta,
    )
