# STARTUP.md — Onboarding to the KV-Cache Transfer repo

A get-oriented-fast guide for a new engineer. Goal of this doc: explain what this
codebase *is*, give you the **simplest possible way to see a KV-cache transfer
run end to end**, and lay out how to run it on your own box (RunPod) vs. the
existing Lambda node.

> TL;DR for day 1: run the **no-GPU probe** first (works on your Mac right now),
> then run the **0.6B → 1.7B pilot** on a single GPU to get a real small→big
> transfer with a side-by-side benchmark. Use the **existing Lambda node** for
> day 1; set up RunPod later only if you want your own cheaper/controlled box.
> See [§5](#5-simplest-way-to-test-a-transfer-three-tiers) and [§6](#6-infra-lambda-vs-runpod).

---

## 1. What this project is actually trying to do

Normal LLM inference has two phases:

1. **Prefill** — the model reads the whole prompt in one forward pass and builds
   a **KV cache** (the per-layer Key/Value tensors for every prompt token).
   This is the expensive, compute-bound part, and it dominates
   **TTFT** (time-to-first-token) on long prompts.
2. **Decode** — the model generates tokens one at a time, each new token
   attending to the cached K/V of everything before it. Cheap per token.

**The core bet of this repo:** what if a *small, cheap* model does the expensive
prefill, and we **transfer its KV cache into a big model** so the big model skips
prefill and goes straight to high-quality decode? If a learned map can convert
small-model K/V into something the big model accepts, you get (big-model quality)
at (small-model prefill cost). That's the "small → big" transfer you were asked
to replicate.

The catch, and the reason this is a *research* repo and not a shipped feature:
**KV caches are model-specific.** Different weights, different RoPE, different
KV-head counts (GQA/MQA), different tokenizers — all mean you can't just paste one
model's cache into another. The whole repo is the systematic investigation of
*when, if ever,* a transfer is both **correct enough** and **faster/cheaper** than
just letting the big model prefill normally.

**Honest status (read this):** most pairs tested so far **fail** the acceptance
gates. Mapped caches usually lose quality vs. native, and cross-family transfer
has not shown a speedup (TTFT ratio ~0.92, i.e. no win). See the campaign docs in
[§3](#3-where-things-stand-the-honest-summary). Treat a transfer as research data,
never as "free speedup," until it passes the gates in
[`docs/kv-cache-transfer.md`](docs/kv-cache-transfer.md).

---

## 2. The four "arms" (the vocabulary everything uses)

Every benchmark here compares some subset of these four paths. This is the
mapping to your "small-prefill+small-decode VS small-prefill+big-decode" framing:

| Arm (code name) | Prefill | Decode | What it represents |
|---|---|---|---|
| **native small** | small | small | baseline: fast, lower quality (`small prefill + small decode`) |
| `oracle` | big | big | gold standard: `big prefill + big decode` (what we're trying to avoid paying for) |
| `reinjection` | big | big | control: save big's cache, reload it, decode — proves the plumbing is lossless |
| `direct` | small | big | `small prefill + big decode`, raw small K/V shoved in with **no mapping** (usually bad) |
| `mapped` | small | big | `small prefill + big decode`, small K/V **run through the learned map** (the actual method) |

So your requested comparison is literally **native-small vs. `mapped`** (and
`oracle` is the quality ceiling). The code name for the arm set is in
[`research/router/research/real_kv_transfer/evaluate.py`](research/router/research/real_kv_transfer/evaluate.py)
(`VariantName = "oracle" | "reinjection" | "direct" | "mapped"`).

### How the map works (one paragraph)

For each layer the harness (a) strips the source model's RoPE rotation off the
keys, (b) fits a small **affine / ridge-regression map** `K_target ≈ [K_source,1]·M`
and `V_target ≈ [V_source,1]·M` on *training* prompts, (c) re-applies the target
model's RoPE, (d) injects the mapped cache into the big model and decodes one
"boundary" token to resync. `k` = how many source layers feed each target layer
(1/2/4). The math is spelled out in
[`docs/kv-cache-transfer.md`](docs/kv-cache-transfer.md) and
[`docs/toy-kv-transfer-math.md`](docs/toy-kv-transfer-math.md).

---

## 3. Same-family vs. cross-family (and where things stand)

- **Same-family** (e.g. `Qwen3-0.6B → Qwen3-1.7B`, `Qwen3-8B → Qwen3-32B`):
  same tokenizer, same RoPE, same KV-head geometry. Only the weights differ, so
  a learned affine map has a fighting chance. This is the **easy case and the
  right place to start.** Configs: `configs/kv-transfer/qwen3-*.yaml`.
- **Cross-family** (e.g. `TinyLlama → Qwen3`, Llama ↔ Minitron): different
  tokenizers and geometry, so you also need **token alignment** (align by raw
  text offsets) and channel/layer remapping. Much harder. Code lives in the
  `cross_family_*.py` modules;
  runbook: [`docs/cross-family-prefill-usage.md`](docs/cross-family-prefill-usage.md).

The honest summary of results (from the campaign docs — skim these, don't trust
the marketing-flavored blog `.md`s at the root):

- **Same-family 0.6B→1.7B pilot:** locally the best mapper hit **67% next-token
  top-1 agreement**, below the **80%** gate — a quality *failure* at the current
  sample count. (`docs/kv-transfer-poc-runbook.md` §"Local preflight evidence".)
- **8B→32B on dual H100:** pipeline runs end-to-end, but mapped output diverged
  from native 32B; did not pass quality+latency jointly. (`PROGRESS.md`.)
- **32B→8B three-arm** (reverse direction — big prefill, small decode):
  **negative** — mapped lost ~10.5 pts on HellaSwag vs native 8B.
  (`docs/qwen3-32b-to-8b-three-arm-plan.md`.)
- **Cross-family TinyLlama→Qwen3:** functionally works on a tiny synthetic recall
  set (187/192 mapped answers) but **TTFT ratio 0.923 = no speedup.**
  (`docs/cross-family-prefill-campaign-20260925.md`.)

In other words: the *infrastructure* is solid and tested; a *winning* model pair
is still an open research question.

---

## 4. Repo map (where to look)

```
kv_cache/
├─ research/
│  ├─ router/research/
│  │  ├─ kv_transfer.py            # ← no-GPU deterministic NumPy probe (START HERE)
│  │  ├─ kv_transfer_economics.py  # cost model: is a transfer worth it?
│  │  └─ real_kv_transfer/         # the real-checkpoint engine (GPU)
│  │     ├─ cli.py                 # `python -m router.research.real_kv_transfer ... <stage>`
│  │     ├─ pipeline.py            # stages: doctor→stage0→smoke→controls→capture→fit→evaluate→latency→report
│  │     ├─ config.py              # loads the YAML configs
│  │     ├─ mapper.py              # fit/apply the K/V map (the actual "transfer")
│  │     ├─ evaluate.py            # the 4 arms (oracle/reinjection/direct/mapped) + metrics
│  │     ├─ latency.py, four_way_ttft.py  # CUDA-synchronized timing
│  │     ├─ cross_family_*.py      # cross-family (TinyLlama→Qwen3, etc.)
│  │     ├─ qwen3_three_arm_benchmark.py  # native-small vs mapped vs native-big, generates text
│  │     └─ mesh_*.py              # 4-model "mesh" experiments
│  └─ kv-transfer/                 # pinned CUDA env (uv/pyproject), bootstrap.sh, standalone benchmarks
├─ configs/kv-transfer/*.yaml      # one file per model pair / experiment
├─ research/tests/, tests/         # test suites (run these to sanity-check an env)
├─ docs/                           # the real, careful writeups (trust these)
├─ results/, graphs/, launch_1/    # raw outputs, figures
├─ demos/deepseek-compare/         # dependency-free web demo of a related idea
└─ *.md at root                    # campaign logs + blog/launch drafts (mixed signal; cross-check with docs/)
```

Key reading order: this file → [`docs/kv-cache-transfer.md`](docs/kv-cache-transfer.md)
→ [`docs/kv-transfer-poc-runbook.md`](docs/kv-transfer-poc-runbook.md) →
[`PROGRESS.md`](PROGRESS.md).

---

## 5. Simplest way to test a transfer (three tiers)

### Tier 0 — No GPU, ~10 seconds, works on your Mac right now ✅ (verified)

This is a controlled NumPy decoder that builds two related toy "checkpoints,"
transfers the cache, and prints direct-vs-mapped quality. It's the fastest way to
*see the mechanism and the numbers* without downloading a model.

```bash
cd /Users/xq/Desktop/ot/kv_cache
export PYTHONPATH="$PWD/research"
python3 -m router.research.kv_transfer          # human-readable
python3 -m router.research.kv_transfer --json   # machine-readable; exits nonzero if a control fails
```

Verified output on this machine (numpy 1.26.4):

```
same-model max logit error: 0.000e+00
direct cache NRMSE by layer: 0.0000, 0.1174, 0.1866, 0.2204
mapped cache NRMSE by layer: 0.0000, 0.0000, 0.0849, 0.1174
direct next-token agreement: 79.2%
mapped next-token agreement: 97.9%      ← the map recovers most of the loss
required controls: PASS
```

That last pair *is* the whole thesis in miniature: raw cache reuse (`direct`)
degrades as layers diverge; the learned map (`mapped`) claws most of it back — on
*toy* models. The economics calculator is the companion:

```bash
python3 -m router.research.kv_transfer_economics --tokens 100000 --json
```

### Tier 1 — Real small→big on one GPU (your day-1 deliverable)

Pair: **`Qwen3-0.6B` (small) → `Qwen3-1.7B` (big)** — config
[`configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml`](configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml).
Fits on a single 24 GB GPU (RTX 4090 / L4 / A10G) with the undersized flag; the
"official" latency gate wants an L40S (48 GB), but for *replicating a transfer and
printing a benchmark* the 24 GB path is fine.

```bash
cd kv_cache
# 1. Build the pinned environment (CPU torch on mac, CUDA 12.8 wheel on linux x86-64)
uv sync --project research/kv-transfer --locked
export PYTHONPATH="$PWD/research"

KV='uv run --project research/kv-transfer python -m router.research.real_kv_transfer'
CFG='configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml'
export RUN_DIR="artifacts/kv-transfer/day1-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN_DIR"

# 2. Sanity (no download): toy controls
$KV --config "$CFG" --run-dir "$RUN_DIR" stage0

# 3. Download pinned checkpoints + verify compatibility + tiny capture
$KV --config "$CFG" --run-dir "$RUN_DIR" --allow-24gb smoke

# 4. The actual transfer: capture K/V, fit the map, evaluate all 4 arms
$KV --config "$CFG" --run-dir "$RUN_DIR" --allow-24gb capture
$KV --config "$CFG" --run-dir "$RUN_DIR" --allow-24gb fit
$KV --config "$CFG" --run-dir "$RUN_DIR" --allow-24gb evaluate   # ← the benchmark
$KV --config "$CFG" --run-dir "$RUN_DIR" --allow-24gb latency    # ← timing
$KV --config "$CFG" --run-dir "$RUN_DIR" --allow-24gb report     # ← one-page verdict
```

`evaluate` is the benchmark you want: it runs **`oracle` (big prefill+big decode)
vs `direct` vs `mapped` (small prefill→big decode)** on held-out prompts and
writes per-arm perplexity, next-token top-1 agreement, KL divergence, and cosine
to `$RUN_DIR`. `latency` gives CUDA-synchronized TTFT at 128/512/2048/8192 tokens.
`report` checks every threshold in the YAML's `thresholds:` block and emits
`verdict.md`.

Shortcut: `$KV --config "$CFG" --run-dir "$RUN_DIR" --allow-24gb pilot` runs the
whole chain fail-fast.

> Direction note: this pair is **small→big** (what you were asked for). If you see
> `qwen3_three_arm_benchmark.py` / `qwen3-32b-to-8b-*`, that's the **reverse**
> (big 32B prefill → small 8B decode) — different experiment, don't confuse them.
> The `3-arm` script is, however, the one that actually **generates and prints
> text** per arm, if your goal is to eyeball outputs rather than metrics.

### Tier 2 — Cross-family

Only after Tier 1 makes sense. Follow
[`docs/cross-family-prefill-usage.md`](docs/cross-family-prefill-usage.md)
(TinyLlama-1.1B → Qwen3-4B). It adds a `capture` → `train` (adapter) → eval flow
and token alignment. Expect more setup and, per current results, no speedup yet.

---

## 6. Infra: Lambda vs. RunPod

### What's running today

The live experiments run on a **plain Ubuntu GPU host** (`PROGRESS.md` shows
`ubuntu@<ip>`, 2× H100 80GB). It's not using any Lambda-specific SDK — it's just
SSH + a cloned repo + the `uv`-pinned CUDA env. The demo servers
(`serve_live_text_comparison.py`, `demos/deepseek-compare/server.py`) bind to
`127.0.0.1` and are reached via SSH port-forward. **This matters:** because
nothing is provider-locked, "the pipeline" is literally *clone repo → build env →
run the CLI*. Any GPU box works.

### Day-1 recommendation: **use the existing Lambda node.**

Reasons: the env is already built, the pinned checkpoints are likely cached, and
the trained mapper artifacts referenced in `PROGRESS.md`
(`artifacts/qwen3-8b-to-32b-.../mapper-k1.safetensors`) live there. For "replicate
a transfer and print a benchmark today," you do not want to spend the day
provisioning. Ask the team for SSH access, then:

```bash
ssh <you>@<lambda-host>
cd kv_cache && git pull
export PYTHONPATH="$PWD/research"
# run the Tier-1 commands from §5
```

### Setting up your own RunPod pipeline (do this later, for cost/control)

There's no Lambda lock-in, so RunPod is a drop-in. Steps:

1. **Launch a pod** from a PyTorch/CUDA template. Requirements that matter:
   NVIDIA driver compatible with the **CUDA 12.8** PyTorch wheel this repo pins
   (see `research/kv-transfer/pyproject.toml` / `uv.lock`), Ubuntu 22.04/24.04
   x86-64. For the 0.6B→1.7B pilot a single **24 GB** GPU (RTX 4090/A5000) is
   enough; for 8B→32B or the L40S latency gate, go bigger (L40S 48 GB, or H100).
2. **Attach a persistent network volume** mounted somewhere like `/workspace`
   (and point HF cache at it: `export HF_HOME=/workspace/hf`). Checkpoints are
   many GB; you don't want to re-download every pod restart. The runbook assumes
   ~200 GB disk and expects a scratch mount (`/mnt/kv-transfer` by default,
   overridable in `research/kv-transfer/.env`).
3. **Clone + build:**
   ```bash
   git clone <repo-url> kv_cache && cd kv_cache
   cp research/kv-transfer/env.example research/kv-transfer/.env   # edit mount path if needed
   research/kv-transfer/bootstrap.sh     # checks GPU/VRAM/CUDA then builds the locked env
   # (bootstrap.sh is linux-GPU only; it hard-fails if the box is undersized)
   ```
   If `bootstrap.sh`'s hardware check is too strict for a smaller pod, you can
   instead `uv sync --project research/kv-transfer --locked` directly and pass
   `--allow-24gb` to the CLI.
4. **Run** the Tier-1 commands from §5.
5. **Demos/UI:** servers bind to localhost by design — reach them with
   `ssh -L 8000:127.0.0.1:8000 <pod>` (RunPod gives you SSH), not by changing the
   bind address.

**Lambda vs. RunPod, bluntly:** functionally identical for this repo (both are
"a GPU box with SSH"). RunPod tends to be cheaper and has easy spot/community
pods + persistent volumes; Lambda is what's already set up. **Day 1: Lambda.**
Once you want your own cost-controlled iteration loop, spin up a RunPod pod per
the steps above — budget ~30–45 min the first time (driver/env/checkpoint
download), near-instant after the volume is warm.

---

## 7. Your first-day checklist

1. `python3 -m router.research.kv_transfer` on your Mac — see the mechanism &
   the 79% → 98% direct-vs-mapped jump. *(No GPU; ~10s.)* ✅ verified working.
2. Get on the **Lambda node**, run the **Tier-1** `stage0 → smoke → capture →
   fit → evaluate → report` chain for `qwen3-0p6b-to-1p7b` (small→big).
3. Open `$RUN_DIR/` and read the per-arm metrics + `verdict.md`. That's your
   "`oracle` (big prefill+big decode) vs `mapped` (small prefill→big decode)"
   benchmark. Expect it to *not* pass the 80% gate at default sample counts —
   that's the known current state, not your mistake.
4. If you want to literally print generated text per arm, run
   `qwen3_three_arm_benchmark.py` (note: that one is the 32B→8B direction).
5. Skim `docs/kv-cache-transfer.md` and `PROGRESS.md` so you understand *why* the
   gates exist before touching the mapper.

## 8. Gotchas

- **Two meanings of "transfer direction."** `0.6B→1.7B` and `8B→32B` are
  **small→big** (skip big prefill). `32B→8B` three-arm is **big→small** (boost
  small decode). Check the config name.
- **Root-level `*.md` are drafts/marketing** (blog outlines, twitter threads,
  "campaign" logs). The careful, trustworthy writeups are in `docs/`. When they
  disagree, believe `docs/` + the JSON in `results/`.
- **Gates are not optional.** Passing reconstruction R² or "mapped beats direct"
  is *not* success; the bar is absolute quality (≥80% top-1, perplexity ≤1.25×
  native) **and** ≥2× latency win. Most pairs fail. Don't relax gates to
  manufacture a pass (the runbook calls this out explicitly).
- **Hosted APIs can't be used to validate tensor transfer** — OpenAI/Anthropic
  expose cached-token *accounting*, not raw `past_key_values`. You need
  open-weight checkpoints in a runtime that exposes the KV tensors.
- **Env is `uv`-pinned & locked.** Don't `pip install` into it ad hoc; a mismatched
  Transformers version was a real bug source (`PROGRESS.md`). Use
  `uv run --project research/kv-transfer`.
```
