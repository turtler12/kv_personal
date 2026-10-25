"""Q35-S2RUN step 2: fit map sup1k_s2 of qwen3.5-0.8b__qwen3.5-4b (kvlingo stage 2 on the nu = 2 h-feature stage-1
map) through kvt.fit.fit = the `kvt fit` / pipeline fit body. The stage-1 base is restored from the resume unit owned
by its stage1_key (copied from the S1FIX root). Every log line is prefixed with UTC time and suffixed with the CUDA
memory (allocated / peak GiB); the gated-delta dispatcher's kernel choice is logged at WARNING (stderr)."""
import argparse, json, logging, time
from dataclasses import replace

import torch

from kvt import paths
from kvt.config.schema import SpeedConfig
from kvt.fit import config_context, fit, fit_inputs

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
PAIR = "qwen3.5-0.8b__qwen3.5-4b"
ap = argparse.ArgumentParser()
ap.add_argument("--map", default="sup1k_s2")
ap.add_argument("--nu", type=int, default=2, help="expected stage1.nu of the map (checked)")
ap.add_argument("--recompute", choices=("auto", "on", "off"), default="auto",
                help="SpeedConfig.recompute (never keyed: exact either way)")
ap.add_argument("--src-cache-gb", default="auto", help="SpeedConfig.heldout_src_cache_gb")
args = ap.parse_args()
MAP = args.map


class NoStop:
    def requested(self) -> str:
        return "none"


def log(s: str) -> None:
    mem = ""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        mem = (f" [mem {torch.cuda.memory_allocated() / 2**30:.1f} / peak "
               f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB]")
    print(f"{time.strftime('%H:%M:%S', time.gmtime())} {s}{mem}", flush=True)


fi = fit_inputs(config_context((PAIR,)), PAIR, MAP)
s2 = fi.method.stage2
assert s2 is not None and fi.method.stage1.nu == args.nu, fi.method
log("FIT_INPUTS " + json.dumps({"stage1_key": fi.stage1_key, "run_key": fi.run_key,
                                "answers_key": fi.answers.answers_key, "stage2": str(s2)[:600]}))
speed = SpeedConfig().over(fi.pair.speed)
if args.recompute != "auto":
    speed = replace(speed, recompute=args.recompute == "on")
if args.src_cache_gb != "auto":
    speed = replace(speed, heldout_src_cache_gb=float(args.src_cache_gb))
log(f"speed recompute={speed.recompute} heldout_src_cache_gb={speed.heldout_src_cache_gb}")
rkey = fit(fi, speed=speed, stop=NoStop(), log=log)
log(f"RUN_KEY {rkey} MAP_DIR {paths.hot(paths.map_rel(PAIR, rkey))}")
