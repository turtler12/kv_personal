"""1017 SELF control for the big->small pilot (reports/1017_big_to_small.md): the 1.7B prefills its OWN cache, the SAME
rank-16 KVLingo correction (per target layer and kind, on the same 8-layer relative-depth feature band, c(t) = t) is
trained from an IDENTITY base (W0 picks the target layer's own K/V: the mapped cache at init = the native cache, up to the
bf16 RoPE strip / re-apply) with the SAME stage-2 recipe as the big->small run: same data (generic-selfstudy v1 prompts,
the same 8B-authored 1k turns from the policy store), KL to the 8B teacher (DistillConfig.teacher), rank, lr,
schedule, batch, early stopping, seed. It separates "the 8B's information helps" from "a KL-to-8B-trained cache adapter
steers the 1.7B".

    python tools/self_control_1017.py --rc /root/bs/rc/bigsmall.json --model 1.7B --name SELF1017 [--device cuda:0]

Writes $KVT_REASON_MAPPER_ROOT/<name>.safetensors + <name>.json (eval arms: kvt.reason 'A->B@file:<name>' and
`kvt evaluate-benchmark --mapper-file <name>`, pair <model>-><model>). Not a RunConfig run (the identity base is not
a stage-1 method); the record carries the parent run config, the stage-2 config and the base description."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def identity_artifact(n_layers: int, n_kv: int, hd: int, nu: int, model_id: str = "m", revision: str = "r"):
    """TransferMapArtifact model -> model: target layer t reads the nu layers nearest t (relative depth, c(t) = t; the
    first is t itself) and W0 = the identity on layer t's block (zeros elsewhere), no means."""
    import torch

    from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers
    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    scores = relative_depth_scores(n_layers, n_layers)
    maps = []
    for t in range(n_layers):
        src = tuple(select_top_k_source_layers(scores, target_layer=t, k=nu))
        assert src[0] == t, (t, src)
        heads = {}
        for kind in ("key", "value"):
            hm = []
            for h in range(n_kv):
                w = torch.zeros(nu * n_kv * hd, hd)
                w[h * hd:(h + 1) * hd, :] = torch.eye(hd)  # feature block 0 = layer t; head-major within a layer
                hm.append(LinearHeadMap(weights=w, x_mean=torch.zeros(nu * n_kv * hd), y_mean=torch.zeros(hd),
                                        source_layers=src, target_layer=t, target_head=h, kind=kind))
            heads[kind] = tuple(hm)
        maps.append(TargetLayerMap(target_layer=t, source_layers=src, key_maps=heads["key"], value_maps=heads["value"]))
    return TransferMapArtifact(source_model_id=model_id, source_revision=revision, target_model_id=model_id,
                               target_revision=revision, layer_maps=tuple(maps), source_kv_heads=n_kv, head_dim=hd,
                               metadata={"fit": "identity_base", "base": f"identity on layer t, band nu={nu} (c(t)=t)"})


def identity_base(model: str, nu: int):
    """:func:`identity_artifact` for a registry model (its pinned config)."""
    from transformers import AutoConfig

    from kvt.registry import resolve

    pin = resolve(model)
    cfg = AutoConfig.from_pretrained(pin.model_id, revision=pin.revision)
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return identity_artifact(cfg.num_hidden_layers, cfg.num_key_value_heads, hd, nu, pin.model_id, pin.revision)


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
    from kvt.distill import distill_artifact
    from kvt.mapper import save_mapper_artifact
    from kvt.reason import reason_mapper_path
    from kvt.runconfig import RunConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--rc", required=True, help="the big->small run config (its stage 2 is reused verbatim)")
    ap.add_argument("--model", default="1.7B")
    ap.add_argument("--name", default="SELF1017")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--adapter", default=None, choices=["linear", "mlp"], help="round 4: mlp = FUSER-MLP / SELF-MLP")
    ap.add_argument("--hidden", type=int, default=None, help="mlp adapter hidden width (= DistillConfig.distill_rank)")
    ap.add_argument("--decoder-lora", type=int, default=0, help="round 4: READER-LoRA rank on the decode model")
    ap.add_argument("--freeze-map", action="store_true", help="round 4: LoRA-only control (map frozen at its base)")
    ap.add_argument("--split-at-context", action="store_true", help="1018: SPLIT layout (map only the context piece)")
    ap.add_argument("--student-rollouts", action="store_true",
                    help="1017 GKD: on-policy continuations = the decode model's own turns on the base map's cache")
    ap.add_argument("--cw-eps", type=float, default=None, help="context-weighted KL (DistillConfig.cw_eps; SELF-CW)")
    a = ap.parse_args(argv)
    rc = RunConfig.from_dict(json.loads(Path(a.rc).read_text()))
    d = rc.stage_configs()[1]
    if a.cw_eps is not None:
        d = dataclasses.replace(d, cw_eps=a.cw_eps)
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
    base = identity_base(a.model, rc.kv_nu)
    print(f"[self] identity base {a.model}->{a.model}: {len(base.layer_maps)} target layers, nu {rc.kv_nu}; stage 2 = "
          f"{rc.learned.slug()} (teacher {d.teacher})", flush=True)
    extra: dict = {}
    art = distill_artifact(a.model, a.model, base, k=rc.kv_nu, calibration=rc.calibration_spec(), device=a.device,
                           dtype="bfloat16", config=d, extra_out=extra)
    art = dataclasses.replace(art, metadata={**art.metadata, "control": "SELF1017: own cache + KL-to-teacher adapter",
                                             "parent_run": f"rc-{rc.run_hash()}"})
    out = reason_mapper_path(a.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_mapper_artifact(art, out)
    rec = {"name": a.name, "model": a.model, "teacher": d.teacher, "parent_run_config": rc.to_dict(),
           "stage2": dataclasses.asdict(d), "base": "identity (layer t's own K/V), relative-depth band nu "
           f"{rc.kv_nu}, c(t)=t, no means", "digest": art.digest(), "base_digest": base.digest(),
           "es_curve": art.metadata.get("distill_es_curve"), "best_step": art.metadata.get("distill_es_best_step"),
           "stop_step": art.metadata.get("distill_es_stop_step"), "env": {k: v for k, v in os.environ.items()
                                                                          if k.startswith("KVT_")}}
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=str))
    if extra.get("decoder_lora"):
        save_decoder_lora(a.name, extra, {"map": a.name, "map_digest": art.digest()})
    print(f"[self] saved {out} digest {art.digest()[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
