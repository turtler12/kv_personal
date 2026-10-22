#!/bin/bash
# GPU compatibility smoke for a fresh pod of a new GPU type (Blackwell B200 / B300, ...), after scripts/pod_setup.sh.
# About 5-15 min; prints one PASS / FAIL line per item and a summary; exit code = number of FAILs.
#
#   cd /root/kvc && source scripts/env.sh && bash scratchpads/cleanup/b300_smoke.sh [--skip-e2e]
#
# Needs the qwen3-0.6b and qwen3-1.7b weights (`kvt weights` / pod_setup.sh). Uses GPU 0 only. Items:
#   env       torch / CUDA / driver / devices (name, compute capability, memory) / triton / transformers
#   sdpa      each SDPA backend (cuDNN, flash, mem-efficient) on causal, lower-right GQA, masked and q/k != v shapes,
#             forward + backward vs math in fp32: the backends kvt keeps (kvt.models.base.sdpa_backends)
#   kernels   flash varlen (packed stage 2), Triton paged decode vs the gathered-keys reference, Inductor fusion,
#             fp32-out bf16 GEMM: each fast path's once-per-process check (kvt.models.kernels); FAIL = this GPU runs
#             that piece on its fallback (correct, slower)
#   graphs    qwen3-0.6b greedy decode, CUDA-graphed vs eager steps: same tokens, graphs captured
#   e2e       qwen3-0.6b -> qwen3-1.7b, method kvlingo-smoke on synthetic inputs (kvt perf's code paths): stage 1
#             (4 docs x 2k), stage 2 (4 steps), a choice eval and a generate eval (n = 4, budget 128), run twice in
#             fresh processes: with every fast path, and with every fast path forced to its fallback (math SDPA,
#             reference paged decode, eager, no graphs; the reference run trains stage 2 from the fast run's
#             stage-1 map): the stage-1 moments, the stage-2 map, the step-0 / best held-out KL and the eval rows must
#             agree at float tolerance. (The solved stage-1 maps are printed, not compared: a ridge solve on 4 tiny
#             synthetic docs is ill-conditioned, so float noise in the moments moves it far.)
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 99
PY="${PYTHON:-python}"
command -v "$PY" >/dev/null || PY=.venv/bin/python
OUT=$(mktemp -d /tmp/kvt-gpu-smoke.XXXXXX)
SKIP_E2E=0
[ "${1:-}" = "--skip-e2e" ] && SKIP_E2E=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

cat > "$OUT/smoke.py" <<'PYEOF'
"""kvt GPU smoke items (b300_smoke.sh); each prints `RESULT <PASS|FAIL> <item>: <detail>`."""
import dataclasses
import json
import logging
import sys
import time
from pathlib import Path

import torch

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


def result(ok: bool, item: str, detail: str) -> None:
    print(f"RESULT {'PASS' if ok else 'FAIL'} {item}: {detail}", flush=True)


def env() -> None:
    import transformers
    import os
    import subprocess
    try:
        import triton
        tv = triton.__version__
        ptxas = os.environ.get("TRITON_PTXAS_PATH") or str(Path(triton.__file__).parent / "backends/nvidia/bin/ptxas")
        pv = subprocess.run([ptxas, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
        print(f"triton ptxas {ptxas}: {pv} (compute capability 10.3 needs CUDA >= 12.9 ptxas: set TRITON_PTXAS_PATH)")
    except (ImportError, OSError, IndexError) as e:
        tv = f"missing ({e})"
    ok = torch.cuda.is_available() and torch.cuda.device_count() > 0
    print(f"torch {torch.__version__} (CUDA {torch.version.cuda}, arch list {torch.cuda.get_arch_list()}), "
          f"cuDNN {torch.backends.cudnn.version()}, triton {tv}, transformers {transformers.__version__}")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i} {p.name}, capability {p.major}.{p.minor}, {p.total_memory / 1e9:.1f} GB, "
              f"{p.multi_processor_count} SMs")
    from kvt.models.placement import Gpus
    result(ok, "env", f"{torch.cuda.device_count()} CUDA devices; layout description {Gpus.detect()}")


def sdpa() -> None:
    from torch.nn.attention import SDPBackend

    from kvt.models.base import _check_sdpa, sdpa_backends
    dev = torch.device("cuda", 0)
    works = []
    for b in (SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION):
        try:
            why = _check_sdpa(b, dev)
        except Exception as e:  # noqa: BLE001
            why = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
        print(f"  {b.name}: {'works' if why is None else 'FALLS BACK (' + why + ')'}")
        works += [b.name] if why is None else []
    kept = [b.name for b in sdpa_backends(0)]
    result(bool(set(works) & {"FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION"}), "sdpa",
           f"fused backends that work: {works or 'none'}; kvt's order: {kept}")


def kernels() -> None:
    from kvt.gemm import _check_mm32
    from kvt.models.fuse import _check_compile
    from kvt.models.gqa import _check_varlen
    from kvt.models.paged import _check as check_paged
    dev = torch.device("cuda", 0)
    for item, check, fallback in (("flash varlen", _check_varlen, "one SDPA call per packed segment"),
                                  ("triton paged decode vs reference", check_paged,
                                   "gathered-keys reference decode, no CUDA graphs"),
                                  ("inductor fusion", _check_compile, "eager element-wise ops"),
                                  ("bf16 gemm fp32 out", _check_mm32, "fp32 GEMM")):
        t0 = time.perf_counter()
        try:
            why = check(dev)
        except Exception as e:  # noqa: BLE001
            why = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
        dt = time.perf_counter() - t0
        result(why is None, item, f"fast path ({dt:.1f} s)" if why is None else f"{why}; kvt falls back to {fallback}")


def _qwen(name: str):
    from kvt.config.load import load_models
    from kvt.config.schema import SpeedConfig
    from kvt.models import registry
    from kvt.models.base import Placement
    return registry.load(load_models()[name], Placement(("cuda:0",)), speed=SpeedConfig())


def graphs() -> None:
    from kvt.config.load import load_globals
    from kvt.config.schema import SpeedConfig
    from kvt.gen.base import GenRequest
    from kvt.gen.local import LocalGenerator
    a = _qwen("qwen3-0.6b")
    texts = ["The history of the printing press begins", "def fibonacci(n):\n    \"\"\"Return the n-th",
             "In 1905 Albert Einstein published four papers that", "Photosynthesis converts light energy into"]
    reqs = [GenRequest(row_id=f"r{i}", prompt_ids=tuple(a.tok(t, add_special_tokens=False)["input_ids"]),
                       messages=None, thinking=False, max_new=64, sampling=None, seed=i, stop_ids=frozenset())
            for i, t in enumerate(texts)]
    out = {}
    for graphed in (True, False):
        gen = LocalGenerator.from_adapter(a, speed=SpeedConfig(cuda_graphs=graphed), loop=load_globals().loop)
        got = {}
        gen.run(reqs, lambda r: got.__setitem__(r.row_id, r.ids), done=frozenset())
        out[graphed] = (got, int(gen.engine.stats.get("graphs", 0)))
        gen.close()
    (g, n_graphs), (e, _) = out[True], out[False]
    prefix = [next((i for i, (x, y) in enumerate(zip(g[k], e[k])) if x != y), min(len(g[k]), len(e[k]))) for k in g]
    same = sum(g[k] == e[k] for k in g)
    result(n_graphs > 0 and min(prefix) >= 32, "graphs",
           f"{n_graphs} graphs captured; {same}/{len(g)} rows identical to eager, common prefix >= {min(prefix)} "
           f"of 64 tokens")


def e2e(mode: str, out: Path, fast_dir: Path | None = None) -> None:
    """One run of the e2e item: fast paths ("fast") or every fast path forced to its fallback ("ref", whose stage 2
    starts from the fast run's stage-1 map in ``fast_dir``)."""
    from kvt.config.schema import FrozenMap
    from kvt.models import kernels as K
    if mode == "ref":
        K.decide = lambda name, device, check: False          # every fast path on its fallback
        K.failed = lambda name, device: True                  # no CUDA graphs
    import kvt.evals.run as R
    import kvt.methods.base as MB
    import kvt.stats.capture as SC
    from kvt.config.load import load_pair
    from kvt.maps.artifact import SlotMap
    from kvt.perf import Perf
    from kvt.store.rowlog import read_with_shards
    cap, bases = {}, []
    real_plugin, real_run, real_capture = MB.stage2_plugin, R.run_loaded, SC.capture_moments

    def capture_moments(*a, **k):
        m = real_capture(*a, **k)
        cap["moments"] = m
        return m

    def plugin(kind):
        cls = real_plugin(kind)

        class Captured(cls):
            def train(self, cfg, base, ctx):
                m, rec = super().train(cfg, base, ctx)
                cap["map"], cap["rec"] = m, rec
                return m, rec
        return Captured

    def run_loaded(*a, **k):
        b = real_run(*a, **k)
        bases.append(b)
        return b
    MB.stage2_plugin, R.run_loaded, SC.capture_moments = plugin, run_loaded, capture_moments
    pf = Perf(load_pair("qwen3-0.6b__qwen3-1.7b"), "kvlingo-smoke", 4, "kvlingo-smoke", log=lambda s: None)
    gen_id = "zebralogic@on"
    spec = pf.evals.evals[gen_id]
    pf.evals = dataclasses.replace(pf.evals, evals=FrozenMap({**pf.evals.evals, gen_id: dataclasses.replace(
        spec, budget_first=128, budget_retry=None)}))
    t0 = time.perf_counter()
    pf.stage1(4, context_len=2048)
    pf.base.save(out / "stage1.safetensors")
    from safetensors.torch import save_file
    save_file({f"{g}.{name}.{s}": t.detach().cpu().contiguous() for g, gm in cap["moments"].groups.items()
               for name, parts in (("G", {"": gm.G}), ("xs", {"": gm.xs}), ("C", gm.C), ("ys", gm.ys))
               for s, t in parts.items()}, str(out / "moments.safetensors"))
    if fast_dir is not None:                                  # stage 2 from the same stage-1 map as the fast run
        pf.base = SlotMap.load(fast_dir / "stage1.safetensors")
    pf.stage2(8, 4)
    cap["map"].save(out / "stage2.safetensors")
    pf.eval(4, gen_eval=gen_id)
    rows = [read_with_shards(b)[1] for b in bases]
    (out / "run.json").write_text(json.dumps({"rec": cap["rec"], "rows": rows, "s": time.perf_counter() - t0,
                                              "kernels": K.report()}, default=str))
    print(f"e2e {mode}: {time.perf_counter() - t0:.0f} s; kernels {K.report()}", flush=True)


def _rel(a: Path, b: Path) -> float:
    """The largest relative Frobenius error ||x - y|| / ||y|| over the tensors of two safetensors files."""
    from safetensors.torch import load_file
    x, y = load_file(str(a)), load_file(str(b))
    if set(x) != set(y):
        return float("inf")
    return max(float((x[k].double() - y[k].double()).norm()) / max(float(y[k].double().norm()), 1e-30) for k in x)


def compare(fast: Path, ref: Path) -> None:
    print(f"  stage-1 maps (not compared, ill-conditioned on 4 synthetic docs): relative error "
          f"{_rel(fast / 'stage1.safetensors', ref / 'stage1.safetensors'):.3g}")
    for item, name, tol in (("e2e stage1 moments", "moments", 2e-2), ("e2e stage2 map", "stage2", 5e-2)):
        err = _rel(fast / f"{name}.safetensors", ref / f"{name}.safetensors")
        result(err <= tol, f"{item} (fast vs fallback)", f"relative error {err:.3g} (<= {tol})")
    a, b = (json.loads((d / "run.json").read_text()) for d in (fast, ref))
    ca, cb = a["rec"]["curve"], b["rec"]["curve"]
    k0 = abs(ca[0][1] - cb[0][1]) / max(abs(cb[0][1]), 1e-9)
    kb = abs(a["rec"]["best_kl"] - b["rec"]["best_kl"]) / max(abs(b["rec"]["best_kl"]), 1e-9)
    result(k0 <= 0.02 and kb <= 0.1, "e2e stage2 held-out KL",
           f"step 0 {ca[0][1]:.4f} vs {cb[0][1]:.4f} (rel {k0:.2g} <= 0.02); best {a['rec']['best_kl']:.4f} vs "
           f"{b['rec']['best_kl']:.4f} (rel {kb:.2g} <= 0.1)")
    (choice_a, gen_a), (choice_b, gen_b) = a["rows"], b["rows"]
    worst, same = 0.0, 0
    for k, ra in choice_a.items():
        rb = choice_b[k]
        for f, va in ra.items():
            vb = rb.get(f)
            if isinstance(va, list) and va and all(isinstance(x, (int, float)) for x in va) and isinstance(vb, list):
                worst = max(worst, max(abs(x - y) for x, y in zip(va, vb)))
            elif isinstance(va, float) and isinstance(vb, float) and f not in ("seconds", "s", "time"):
                worst = max(worst, abs(va - vb))
        same += all(ra.get(f) == rb.get(f) for f in ("pred", "answer", "choice", "correct") if f in ra)
    result(len(choice_a) == len(choice_b) == 4 and worst <= 0.05 and same >= 3, "e2e choice eval",
           f"{len(choice_a)} items; numeric fields max diff {worst:.3g} (<= 0.05); predictions equal on {same}/4")
    text = lambda r: str(r.get("text") or r.get("reply") or "")  # noqa: E731
    agree = sum(text(gen_a[k])[:32] == text(gen_b.get(k, {}))[:32] and text(gen_a[k]) != "" for k in gen_a)
    result(len(gen_a) == len(gen_b) == 4 and agree >= 3, "e2e generate eval",
           f"{len(gen_a)} items; first 32 characters equal on {agree}/4 (sampled decoding: a later divergence is "
           f"float noise)")


if __name__ == "__main__":
    what = sys.argv[1]
    try:
        if what == "e2e":
            e2e(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) > 4 else None)
        elif what == "compare":
            compare(Path(sys.argv[2]), Path(sys.argv[3]))
        else:
            {"env": env, "sdpa": sdpa, "kernels": kernels, "graphs": graphs}[what]()
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        result(False, what, f"crashed: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")
PYEOF

run() {   # run <item> [args...]: its RESULT lines go to the summary
  echo "== $1 ($(date -u +%T))"
  "$PY" "$OUT/smoke.py" "$@" 2>&1 | tee -a "$OUT/log" | grep -v '^Warning: You are sending' || true
}
for item in env sdpa kernels graphs; do run "$item"; done
if [ "$SKIP_E2E" = 0 ]; then
  mkdir -p "$OUT/fast" "$OUT/ref"
  run e2e fast "$OUT/fast"
  [ -f "$OUT/fast/stage1.safetensors" ] && run e2e ref "$OUT/ref" "$OUT/fast"
  if [ -f "$OUT/fast/run.json" ] && [ -f "$OUT/ref/run.json" ]; then run compare "$OUT/fast" "$OUT/ref"
  else echo "RESULT FAIL e2e: a run did not finish (log $OUT/log)" | tee -a "$OUT/log"; fi
fi
echo "== summary (log $OUT/log)"
grep '^RESULT' "$OUT/log" | sed 's/^RESULT //'
exit "$(grep -c '^RESULT FAIL' "$OUT/log")"
