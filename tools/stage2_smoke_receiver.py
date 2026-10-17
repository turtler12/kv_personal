"""GPU memory / wall smoke of a run config's KVLingo stage 2 for ANY (prefill, decode) pair -- 1017 receiver-size study.

Runs ``kvt.distill.distill_artifact`` with the run config's DistillConfig UNCHANGED except the budget: ``--train-docs``
train docs (default 8 = one eff_batch, so every optimizer step sees 8 distinct docs), ``--heldout`` held-out docs and
``--steps`` optimizer steps, with one held-out check before training (step 0, as the real fit) and one at the end.
Representative peak memory:

* docs = the LONGEST prompts of the config's prompt set (train docs from the train rows, held-out docs from the held-out
  rows; the per-row thinking flags follow their rows);
* ``--turns synthetic`` (default): every supervised turn is exactly at its cap (tail + turn = ``continuation`` tokens,
  no stop token), i.e. the longest doc the real fit can see (prompt <= context - continuation, + continuation). Turn
  tokens are the prompt's own non-special tokens (memory / wall do not depend on token values). ``--turns generate``
  samples the decode model's real turns instead (written to the SCRATCH policy store, never the study's);
* base map: ``--base identity`` (default) = a correct-shape relative-depth nu-band map (nu = the config's kv_nu,
  uncentered, zero means): each target head copies the same head of its depth-matched source layer, every other weight
  0 -- the exact tensor shapes / dtypes of the real ridge base, no stage-1 fit needed; or ``--base <file>`` (a real
  1.7B->M base artifact).

Scratch only: KVT_POLICY_STORE := --policy-store (refuses the study's policy_cont), KVT_RESUME=off,
KVT_TEACHER_STORE=off; nothing is saved (no mapper, no store row). KVT_DISTILL_BATCH / KVT_DISTILL_EVAL_BATCH /
KVT_DISTILL_RECOMPUTE / KVT_TEACHER_MEMO_GPU_GB / KVT_HELDOUT_SRC_CACHE_GB pass through (printed) -- run with the env the
real fit will use. Prints per optimizer step: wall and torch.cuda.max_memory_allocated / reserved of that step, plus
the setup peak (model loads + held-out base check) and the overall peak.

    source /root/rs_env.sh; CUDA_VISIBLE_DEVICES=2 /opt/kv-venv/bin/python tools/stage2_smoke_receiver.py \
        --run-config sweeps/1017_receiver_sup1k.json --prefill 1.7B --decode 4B
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def identity_band_base(prefill: str, decode: str, nu: int):
    """Correct-shape relative-depth base (kvt.layer_selection.relative_depth_scores band of nu source layers per target
    layer, uncentered): target head h of layer t = head h of the depth-matched source layer (identity block)."""
    import torch

    from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact
    from kvt.registry import resolve

    sp, tp = resolve(prefill), resolve(decode)
    S, T = sp.expected_layers, tp.expected_layers
    kvh, hd = tp.expected_kv_heads, tp.expected_head_dim
    if (sp.expected_kv_heads, sp.expected_head_dim) != (kvh, hd):
        raise SystemExit(f"{prefill} / {decode}: kv heads x head_dim differ")
    scores = relative_depth_scores(S, T)
    fh = sp.expected_kv_heads * hd
    layer_maps = []
    for t in range(T):
        src = tuple(sorted(select_top_k_source_layers(scores, target_layer=t, k=nu)))
        center = 0.0 if T == 1 else t * (S - 1) / (T - 1)
        j = min(range(len(src)), key=lambda i: (abs(src[i] - center), src[i]))
        kinds = {}
        for kind in ("key", "value"):
            heads = []
            for h in range(kvh):
                w = torch.zeros(len(src) * fh, hd, dtype=torch.float32)
                w[j * fh + h * hd: j * fh + (h + 1) * hd] = torch.eye(hd)
                heads.append(LinearHeadMap(weights=w, x_mean=torch.zeros(len(src) * fh), y_mean=torch.zeros(hd),
                                           source_layers=src, target_layer=t, target_head=h, kind=kind))
            kinds[kind] = tuple(heads)
        layer_maps.append(TargetLayerMap(target_layer=t, source_layers=src, key_maps=kinds["key"],
                                         value_maps=kinds["value"]))
    return TransferMapArtifact(source_model_id=sp.model_id, source_revision=sp.revision, target_model_id=tp.model_id,
                               target_revision=tp.revision, layer_maps=tuple(layer_maps),
                               source_kv_heads=sp.expected_kv_heads, head_dim=hd,
                               metadata={"fit": "smoke-identity-band", "nu": str(nu), "center_ridge": "False"})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-config", default="sweeps/1017_receiver_sup1k.json")
    ap.add_argument("--prefill", default="1.7B")
    ap.add_argument("--decode", required=True)
    ap.add_argument("--train-docs", type=int, default=8)
    ap.add_argument("--heldout", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--base", default="identity", help="'identity' (correct-shape band map) or a base artifact file")
    ap.add_argument("--turns", choices=("synthetic", "generate"), default="synthetic")
    ap.add_argument("--policy-store", default="/root/rs/smoke_policy")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)

    if "policy_cont" in a.policy_store:
        raise SystemExit(f"--policy-store {a.policy_store}: refusing the study's policy store (scratch dir only)")
    os.environ["KVT_POLICY_STORE"] = a.policy_store
    os.environ["KVT_RESUME"] = "off"
    os.environ["KVT_TEACHER_STORE"] = "off"

    import torch

    import kvt.distill as D
    import kvt.reasoning_corpus as RCORP
    from kvt.registry import resolve
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(Path(a.run_config).read_text()))
    cfg0 = rc.stage_configs()[1]
    if not cfg0.data.startswith("reasoning:"):
        raise SystemExit(f"{cfg0.data}: this smoke picks the longest prompts of a chat prompt set (reasoning:*)")
    n_tr_full, n_he_full = cfg0.distill_docs, cfg0.heldout_docs
    cfg = dataclasses.replace(cfg0, distill_docs=a.train_docs, heldout_docs=a.heldout, steps=a.steps,
                              eval_every=10**6)  # checks: step 0 (base) + the last step only
    env = {k: os.environ.get(k) for k in ("KVT_DISTILL_BATCH", "KVT_DISTILL_EVAL_BATCH", "KVT_DISTILL_RECOMPUTE",
                                          "KVT_TEACHER_MEMO_GB", "KVT_TEACHER_MEMO_GPU_GB", "KVT_HELDOUT_SRC_CACHE_GB",
                                          "KVT_PREFILL_DEVICE", "CUDA_VISIBLE_DEVICES")}
    print(f"[smoke] {a.prefill}->{a.decode} rc-{rc.run_hash()} ({rc.slug()})\n[smoke] stage 2 unchanged except: "
          f"docs {a.train_docs}+{a.heldout} (longest prompts of {n_tr_full}+{n_he_full}), steps {a.steps}, checks at 0 "
          f"and {a.steps}; eff_batch {cfg.eff_batch}, context {cfg.distill_seq_len}, continuation "
          f"{cfg.continuation_len} ({cfg.continuation_mode}), rank {cfg.trainable_rank}; turns {a.turns}; env {env}",
          flush=True)

    # ---- longest prompts (train from the train rows, held-out from the held-out rows), flags follow their rows ----
    picked: dict[str, list[int]] = {}
    orig_docs, orig_flags = RCORP.distill_docs, RCORP.row_thinking

    def longest_docs(data, tok, *, n_train, n_heldout, **kw):
        tr, he, ctr, che = orig_docs(data, tok, n_train=n_tr_full, n_heldout=n_he_full, **kw)
        picked["train"] = sorted(range(len(tr)), key=lambda i: (-len(tr[i]), i))[:n_train]
        picked["heldout"] = sorted(range(len(he)), key=lambda i: (-len(he[i]), i))[:n_heldout]
        print(f"[smoke] picked train prompt lengths {[len(tr[i]) for i in picked['train']]}, held-out "
              f"{[len(he[i]) for i in picked['heldout']]} (max over all: train {max(map(len, tr))}, held-out "
              f"{max(map(len, he))})", flush=True)
        return ([tr[i] for i in picked["train"]], [he[i] for i in picked["heldout"]],
                [ctr[i] for i in picked["train"]], [che[i] for i in picked["heldout"]])

    def matching_flags(data, *, n_train, n_heldout):
        fl = orig_flags(data, n_train=n_tr_full, n_heldout=n_he_full)
        if fl is None:
            return None
        return [fl[0][i] for i in picked["train"]], [fl[1][i] for i in picked["heldout"]]

    RCORP.distill_docs, RCORP.row_thinking = longest_docs, matching_flags

    if a.turns == "synthetic":
        def synthetic_turns(model, decode, tokenizer, prompts, thinking, cont_len):
            tails, reqs = D.mixed_thinking_requests(tokenizer, prompts, thinking, cont_len)
            stop = D.chat_stop_ids(tokenizer)
            out = [None] * len(prompts)
            for r in reqs:
                for i in r["idx"]:
                    pool = [t for t in prompts[i] if t < 151643 and t not in stop] or [220]
                    out[i] = [pool[j % len(pool)] for j in range(r["cap"])]
            print(f"[smoke] synthetic turns at the cap: tail+turn lengths "
                  f"{sorted({len(t) + len(c) for t, c in zip(tails, out)})}", flush=True)
            return tails, out

        D.mixed_thinking_turns = synthetic_turns

    # ---- per-step wall + peak memory: AdamW zero_grad() opens a step, step() closes it ----
    rows: list[dict] = []
    dev = torch.device(a.device)
    real_adamw = torch.optim.AdamW

    class TimedAdamW(real_adamw):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            torch.cuda.synchronize(dev)
            print(f"[smoke] setup peak (model loads, policy turns, base map, trainable init): alloc "
                  f"{torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB reserved "
                  f"{torch.cuda.max_memory_reserved(dev) / 2**30:.1f} GiB", flush=True)
            torch.cuda.reset_peak_memory_stats(dev)
            self._t0 = None
            self._t_setup = time.perf_counter()

        def zero_grad(self, *args, **kw):
            torch.cuda.synchronize(dev)
            if self._t0 is None:  # the first window also covered the held-out teacher prefill + step-0 check
                print(f"[smoke] step-0 held-out check (+teacher prefill) peak: alloc "
                      f"{torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB, wall "
                      f"{time.perf_counter() - self._t_setup:.1f} s for {a.heldout} held-out docs (teacher + student "
                      f"forward each; later checks reuse memoised teachers)", flush=True)
            torch.cuda.reset_peak_memory_stats(dev)
            self._t0 = time.perf_counter()
            return super().zero_grad(*args, **kw)

        def step(self, *args, **kw):
            out = super().step(*args, **kw)
            torch.cuda.synchronize(dev)
            r = {"step": len(rows) + 1, "wall_s": round(time.perf_counter() - self._t0, 2),
                 "peak_alloc_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
                 "peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2**30, 2)}
            rows.append(r)
            print(f"[smoke] optimizer step {r['step']}: wall {r['wall_s']} s ({cfg.eff_batch} docs fwd+bwd), peak "
                  f"alloc {r['peak_alloc_gib']} GiB reserved {r['peak_reserved_gib']} GiB", flush=True)
            torch.cuda.reset_peak_memory_stats(dev)
            return out

    torch.optim.AdamW = TimedAdamW

    t0 = time.time()
    torch.cuda.set_device(dev)
    torch.zeros(1, device=dev)  # initialise the CUDA context (reset_peak_memory_stats needs it)
    torch.cuda.reset_peak_memory_stats(dev)
    if a.base == "identity":
        base = identity_band_base(a.prefill, a.decode, rc.kv_nu)
    else:
        from kvt.mapper import load_mapper_artifact

        base = load_mapper_artifact(a.base, device="cpu")
    tp = resolve(a.decode)
    n_params = sum(int(hm.weights.numel()) for lm in base.layer_maps for hm in (*lm.key_maps, *lm.value_maps))
    shapes = {tuple(hm.weights.shape) for lm in base.layer_maps for hm in (*lm.key_maps, *lm.value_maps)}
    if len(base.layer_maps) != tp.expected_layers:
        raise SystemExit(f"base has {len(base.layer_maps)} target layers, {a.decode} has {tp.expected_layers}")
    print(f"[smoke] base {a.base}: {len(base.layer_maps)} target layers x {{K,V}} x {len(base.layer_maps[0].key_maps)} "
          f"heads, head weight shapes {sorted(shapes)} -> per layer per kind {shapes.pop()[0]}->"
          f"{len(base.layer_maps[0].key_maps) * base.head_dim}; {n_params / 1e9:.3f}B map params", flush=True)
    art = D.distill_artifact(a.prefill, a.decode, base, k=rc.kv_nu, calibration=rc.calibration_spec(),
                             device=a.device, dtype="bfloat16", config=cfg)
    torch.cuda.synchronize(dev)
    wall = time.time() - t0
    print(f"[smoke] final held-out check (after step {a.steps}) peak: alloc "
          f"{torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB", flush=True)
    peak = max([r["peak_alloc_gib"] for r in rows] or [0.0])
    gpu = torch.cuda.get_device_name(dev)
    print(f"[smoke] DONE {a.prefill}->{a.decode} on {gpu}: {len(rows)} steps, train-step peak alloc {peak} GiB "
          f"(max reserved {max([r['peak_reserved_gib'] for r in rows] or [0.0])} GiB), step walls "
          f"{[r['wall_s'] for r in rows]} s, total {wall:.0f} s incl. loads; best step "
          f"{art.metadata.get('distill_best_step')}", flush=True)
    print("[smoke] JSON " + json.dumps({"pair": f"{a.prefill}->{a.decode}", "gpu": gpu, "steps": rows,
                                        "train_peak_alloc_gib": peak, "total_s": round(wall), "env": env,
                                        "turns": a.turns, "base": a.base}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
