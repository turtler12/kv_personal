"""1017 round 2, FUSION arm (scratchpads/1017_bigsmall_brainstorm.md I1 / #1): the 1.7B prefills its OWN cache and the 8B
prefills too (dual source "8B&1.7B", kvt/fusion.py). Per target layer t and kind, the linear map reads
[the 1.7B's own K/V of layer t ; the 8B's relative-depth band (nu 8 layers nearest t*35/27)]:

    K_hat_t = K_1.7B,t + x_8B,band A B          (W0 = identity on the own block, zeros on the 8B band; B = 0 at init)

so step 0 is exactly the native 1.7B cache, and the rank-r correction reads ONLY the 8B band (DistillConfig.adapter_skip
= the own block's 1,024 features: those rows of A are zero and frozen). Stage 2 is the big->small run config's verbatim
(same data, 8B-authored 1k turns, KL to the 8B teacher, lr / schedule / batch / early stop / seed); --rank overrides
the rank only (round-2 arm c).

Contrast: FUSION vs SELF (tools/self_control_1017.py) -- identical except the correction's input (the 8B band vs the
1.7B's own band), same parameter count (8,192 x r + r x 1,024 per layer and kind).

    python tools/fusion_1017.py --rc /root/bs/rc/bigsmall.json --name FUSE1017 [--rank 256]

Writes $KVT_REASON_MAPPER_ROOT/<name>.safetensors + .json; eval arms with --prefill '8B&1.7B' --decode 1.7B."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DUAL = "8B&1.7B"


def save_decoder_lora(name: str, extra: dict, record: dict) -> None:
    """<name>.lora.safetensors + <name>.lora.json (kvt.reason_sft.merge_lora format: {name}.A / {name}.B, args.rank /
    args.alpha) of a distill_artifact(extra_out=...) decoder LoRA."""
    from safetensors.torch import save_file

    from kvt.reason import reason_mapper_path

    r = int(extra["decoder_lora_rank"])
    tensors = {}
    for mod, (a_, b_) in extra["decoder_lora"].items():
        tensors[f"{mod}.A"] = a_.contiguous()
        tensors[f"{mod}.B"] = b_.contiguous()
    out = reason_mapper_path(name).with_suffix(".lora.safetensors")
    save_file(tensors, str(out), metadata={"kind": "decoder_lora_1017", "rank": str(r)})
    out.with_suffix(".json").write_text(json.dumps({"args": {"rank": r, "alpha": float(r)}, **record}, indent=1,
                                                   default=str))
    print(f"saved decoder LoRA {out} ({len(extra['decoder_lora'])} projections, rank {r})", flush=True)


def main(argv: list[str] | None = None) -> int:
    from transformers import AutoConfig

    from kvt.distill import distill_artifact
    from kvt.fusion import fusion_base
    from kvt.mapper import save_mapper_artifact
    from kvt.reason import reason_mapper_path
    from kvt.registry import DUAL as DUALS
    from kvt.registry import resolve
    from kvt.runconfig import RunConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--rc", required=True, help="the big->small run config (its stage 2 is reused verbatim)")
    ap.add_argument("--name", default="FUSE1017")
    ap.add_argument("--rank", type=int, default=None, help="override the correction rank (round-2 arm c)")
    ap.add_argument("--cw-eps", type=float, default=None, help="context-weighted KL (DistillConfig.cw_eps; FUSION-CW: .1)")
    ap.add_argument("--anchor-alpha", type=float, default=None, help="+ alpha KL(native 1.7B || student) (FUSION-anchor)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--adapter", default=None, choices=["linear", "mlp"], help="round 4: mlp = FUSER-MLP / SELF-MLP")
    ap.add_argument("--hidden", type=int, default=None, help="mlp adapter hidden width (= DistillConfig.distill_rank)")
    ap.add_argument("--decoder-lora", type=int, default=0, help="round 4: READER-LoRA rank on the decode model")
    ap.add_argument("--freeze-map", action="store_true", help="round 4: LoRA-only control (map frozen at its base)")
    ap.add_argument("--split-at-context", action="store_true", help="1018: SPLIT layout (map only the context piece)")
    ap.add_argument("--student-rollouts", action="store_true",
                    help="1017 GKD: on-policy continuations = the decode model's own turns on the base map's cache")
    a = ap.parse_args(argv)
    rc = RunConfig.from_dict(json.loads(Path(a.rc).read_text()))
    d = rc.stage_configs()[1]
    big, small = DUALS[DUAL]
    pb, ps = resolve(big), resolve(small)
    cb = AutoConfig.from_pretrained(pb.model_id, revision=pb.revision)
    cs = AutoConfig.from_pretrained(ps.model_id, revision=ps.revision)
    hd = getattr(cs, "head_dim", None) or cs.hidden_size // cs.num_attention_heads
    n_kv = cs.num_key_value_heads
    assert (cb.num_key_value_heads, getattr(cb, "head_dim", hd), cb.rope_theta) == (n_kv, hd, cs.rope_theta)
    d = dataclasses.replace(d, adapter_skip=n_kv * hd, **({"distill_rank": a.rank} if a.rank else {}),
                            **({"cw_eps": a.cw_eps} if a.cw_eps is not None else {}),
                            **({"anchor_alpha": a.anchor_alpha} if a.anchor_alpha else {}))
    if a.adapter == "mlp":  # FUSER-MLP / SELF-MLP: non-linear residual reading the whole feature (no skip)
        d = dataclasses.replace(d, adapter="mlp", adapter_skip=0, distill_rank=a.hidden or 1024)
    if a.decoder_lora or a.freeze_map:
        d = dataclasses.replace(d, decoder_lora_rank=a.decoder_lora, freeze_map=a.freeze_map)
    if a.split_at_context:
        d = dataclasses.replace(d, split_at_context=True)
    if a.student_rollouts:
        d = dataclasses.replace(d, continuation_source="student")
    if not d.teacher:
        raise SystemExit("the parent config has no teacher")
    if rc.seed is not None:  # as kvt learn seeds a fit
        import random

        import numpy as np
        import torch

        random.seed(rc.seed)
        np.random.seed(rc.seed)
        torch.manual_seed(rc.seed)
        torch.cuda.manual_seed_all(rc.seed)
    base = fusion_base(cb.num_hidden_layers, cs.num_hidden_layers, n_kv, hd, rc.kv_nu, pb.model_id, pb.revision,
                       ps.model_id, ps.revision)
    print(f"[fusion] base {DUAL}->{small}: {len(base.layer_maps)} target layers, own layer + nu {rc.kv_nu} band; "
          f"rank {d.distill_rank}, adapter_skip {d.adapter_skip}; stage 2 teacher {d.teacher}", flush=True)
    extra: dict = {}
    art = distill_artifact(DUAL, small, base, k=rc.kv_nu, calibration=rc.calibration_spec(), device=a.device,
                           dtype="bfloat16", config=d, extra_out=extra)
    art = dataclasses.replace(art, metadata={**art.metadata, "arm": f"{a.name}: FUSION (own cache + 8B-band correction)",
                                             "parent_run": f"rc-{rc.run_hash()}", "dual_source": DUAL})
    out = reason_mapper_path(a.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_mapper_artifact(art, out)
    rec = {"name": a.name, "prefill": DUAL, "decode": small, "teacher": d.teacher, "rank": d.distill_rank,
           "parent_run_config": rc.to_dict(), "stage2": dataclasses.asdict(d),
           "base": base.metadata["base"], "digest": art.digest(), "base_digest": base.digest(),
           "es_curve": art.metadata.get("distill_es_curve"), "best_step": art.metadata.get("distill_es_best_step"),
           "stop_step": art.metadata.get("distill_es_stop_step"),
           "env": {k: v for k, v in os.environ.items() if k.startswith("KVT_")}}
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=str))
    if extra.get("decoder_lora"):
        save_decoder_lora(a.name, extra, {"map": a.name, "map_digest": art.digest()})
    print(f"[fusion] saved {out} digest {art.digest()[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
