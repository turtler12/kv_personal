"""GPU smoke of a run config's KVLingo STAGE 2 on its real data path (CLAUDE.md rule 7): the run's own DistillConfig
(stage_configs()) shrunk to a few docs / one step -- distill_docs, heldout_docs, steps, eval_every, eff_batch,
max_train_docs overridden -- and distilled on top of an existing map file (any linear map of the same pair; the
smoke checks that the docs build, the layout is right and the loss / held-out KL run, not the result).

    KVT_SELFSTUDY_DIR=/root/r4/data python tools/stage2_smoke.py --run-config /root/r4/G2n8r1.json \\
        --base-map /root/r4/maps/G2n8.safetensors --train 4 --heldout 1
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--base-map", required=True)
    ap.add_argument("--train", type=int, default=4)
    ap.add_argument("--heldout", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    os.environ.setdefault("KVT_RESUME", "off")
    from kvt.distill import distill_artifact
    from kvt.mapper import load_mapper_artifact
    from kvt.registry import load_tokenizer
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(Path(a.run_config).read_text()))
    cfg = dataclasses.replace(rc.stage_configs()[1], distill_docs=a.train, heldout_docs=a.heldout, steps=1,
                              eval_every=1, eff_batch=min(a.train, 2), max_train_docs=a.train)
    if cfg.data.startswith("reasoning:"):  # show the layout of the docs the fit builds
        from kvt.reasoning_corpus import distill_docs

        tok = load_tokenizer("8B")
        tr, he, tc, hc = distill_docs(cfg.data, tok, n_train=a.train, n_heldout=a.heldout,
                                      cont_len=cfg.continuation_len, max_len=cfg.distill_seq_len,
                                      mode=cfg.continuation_mode, layout=cfg.chat_layout,
                                      draw_len=cfg.distill_draw_len, min_response=cfg.min_response)
        for d, c in zip([*he, *tr], [*hc, *tc]):
            print(f"[smoke] doc {len(d)} tokens, supervised {c}: prompt end {tok.decode(d[-c - 12:-c])!r} | "
                  f"supervised start {tok.decode(d[-c:][:24])!r} ... end {tok.decode(d[-8:])!r}", flush=True)
    base = load_mapper_artifact(a.base_map, device="cpu")
    art = distill_artifact("1.7B", "8B", base, k=0, calibration=rc.calibration_spec(), device=a.device,
                           dtype="bfloat16", config=cfg)
    m = art.metadata
    print("[smoke] OK:", {k: m.get(k) for k in ("distill_data", "distill_continuation_mode", "distill_docs",
                                                 "distill_es_curve", "distill_best_heldout_kl") if k in m}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
