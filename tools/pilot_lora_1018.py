"""1018 #2r / #Br: REPLACE-cache (8B -> 1.7B map, the pilot direction) + a decoder LoRA trained jointly.

    python tools/pilot_lora_1018.py --rc <run config json> --base-mapper <8B-to-1.7B safetensors> --name NAME \\
        --decoder-lora 32 [--split-at-context]

The base map is an existing 8B -> 1.7B artifact (the pilot's stage-1 ridge base or its distilled map); stage 2 = the
run config's learned stage verbatim (teacher 8B) + the rank-16 map correction + the decoder LoRA (+ the SPLIT layout
when asked). Writes $KVT_REASON_MAPPER_ROOT/<name>.safetensors (+ .json, + .lora.safetensors / .lora.json); eval arms
`--prefill 8B --decode 1.7B+lora:<name>` with `A->B@file:<name>`."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv: list[str] | None = None) -> int:
    from fusion_1017 import save_decoder_lora

    from kvt.distill import distill_artifact
    from kvt.mapper import load_mapper_artifact, save_mapper_artifact
    from kvt.reason import reason_mapper_path
    from kvt.runconfig import RunConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--rc", required=True)
    ap.add_argument("--base-mapper", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--decoder-lora", type=int, default=32)
    ap.add_argument("--split-at-context", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    rc = RunConfig.from_dict(json.loads(Path(a.rc).read_text()))
    d = rc.stage_configs()[1]
    d = dataclasses.replace(d, decoder_lora_rank=a.decoder_lora, split_at_context=a.split_at_context)
    if not d.teacher:
        raise SystemExit("the run config has no teacher")
    if rc.seed is not None:
        import random

        import numpy as np
        import torch

        random.seed(rc.seed)
        np.random.seed(rc.seed)
        torch.manual_seed(rc.seed)
        torch.cuda.manual_seed_all(rc.seed)
    base = load_mapper_artifact(a.base_mapper, device="cpu")
    print(f"[pilot-lora] base {a.base_mapper} digest {base.digest()[:16]}; decoder LoRA {a.decoder_lora}; split "
          f"{a.split_at_context}; data {d.data}", flush=True)
    extra: dict = {}
    art = distill_artifact("8B", "1.7B", base, k=rc.kv_nu, calibration=rc.calibration_spec(), device=a.device,
                           dtype="bfloat16", config=d, extra_out=extra)
    art = dataclasses.replace(art, metadata={**art.metadata, "arm": a.name, "parent_run": f"rc-{rc.run_hash()}",
                                             "base_mapper": a.base_mapper})
    out = reason_mapper_path(a.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_mapper_artifact(art, out)
    rec = {"name": a.name, "prefill": "8B", "decode": "1.7B", "teacher": d.teacher, "base_mapper": a.base_mapper,
           "base_digest": base.digest(), "parent_run_config": rc.to_dict(), "stage2": dataclasses.asdict(d),
           "digest": art.digest(), "es_curve": art.metadata.get("distill_es_curve"),
           "best_step": art.metadata.get("distill_es_best_step"), "stop_step": art.metadata.get("distill_es_stop_step"),
           "env": {k: v for k, v in os.environ.items() if k.startswith("KVT_")}}
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=str))
    if extra.get("decoder_lora"):
        save_decoder_lora(a.name, extra, {"map": a.name, "map_digest": art.digest()})
    print(f"[pilot-lora] saved {out} digest {art.digest()[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
