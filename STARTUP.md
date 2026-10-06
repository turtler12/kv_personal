# STARTUP.md — Onboarding to the KV-Cache Transfer repo

A get-oriented-fast guide for a new engineer. Goal of this doc: explain what this
codebase *is*, give you the **simplest possible way to see a KV-cache transfer
run end to end**, and lay out where that runs (Lambda).

> **Which code do I use?** The current, clean toolkit is **`kvt/`** — one CLI
> (`python -m kvt <learn|evaluate-benchmark|…>`) that fits a mapper and scores the
> arms. The original staged research pipeline under
> `research/router/research/real_kv_transfer/` still exists and is where the math
> came from (kvt lifts it and must match its protocol), but for new work **use
> `kvt`.** Day-1 reading pair: this file + [`CLAUDE.md`](CLAUDE.md).

> TL;DR for day 1: run the **no-GPU probe** first (works anywhere with NumPy),
> then on the **Lambda node** fit the **0.6B → 1.7B** mapper with `kvt learn` and
> score it with `kvt evaluate-benchmark` — a real small→big transfer with a
> paired, CI'd benchmark in two commands. All GPU work runs on Lambda; follow
> [`docs/lambda-setup.md`](docs/lambda-setup.md) verbatim.
> See [§5](#5-simplest-way-to-test-a-transfer-three-tiers) and [§6](#6-infra-lambda).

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
`oracle` is the quality ceiling). Those legacy code names live in
[`research/router/research/real_kv_transfer/evaluate.py`](research/router/research/real_kv_transfer/evaluate.py)
(`VariantName = "oracle" | "reinjection" | "direct" | "mapped"`).

**In `kvt` the same arms are renamed by their (prefill→decode) pair** (A = prefill
model, B = decode model), which is the vocabulary CLAUDE.md and every current
report use:

| Legacy name | kvt arm | Meaning |
|---|---|---|
| native small | **A→A** | small prefill + small decode (baseline) |
| `oracle` | **B→B** | big prefill + big decode (ceiling) |
| `mapped` | **A→B (full)** | A prefills the whole user turn, cache mapped, B decodes |
| `mapped` (ctx only) | **A→B (ctx)** | A prefills only the document; B processes the question itself |
| `direct` | **A→B (direct)** | raw copy, **no learned map** (`--include-direct`; usually ~chance) |
| `reinjection` | — | plumbing control; not a default kvt arm |

For small→big the question is "does **A→B** beat **A→A**?"; for big→small (e.g.
4B→1.7B) it's "does **A→B** stay above **B→B** without losing A→A's quality?"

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
├─ kvt/                             # ← THE CURRENT TOOLKIT (use this for new work)
│  ├─ __main__.py, cli.py          # `python -m kvt <learn|select-k|evaluate-benchmark|evaluate-lm|timing|frontier|plot>`
│  ├─ learn.py, learn_stream.py    # fit the mapper grid (k=1,2,4) + canonical held-out selection
│  ├─ select_k.py, layer_selection.py  # the canonical k rule (held-out FineWeb boundary-NLL)
│  ├─ mapper.py                    # fit/apply the centered ridge map; bridge="mapped"/"direct"
│  ├─ arm.py, evaluate_benchmark.py # the A→A / A→B / B→B arms + paired, doc-clustered CIs
│  ├─ benchmarks/                  # drop-in benchmark files (hellaswag, piqa, arc, quality, needle, …)
│  ├─ registry.py, calibration.py, store.py, cache.py  # models, calib presets, mapper store, result cache
│  └─ plot.py, frontier.py         # heatmaps / accuracy-vs-latency (also tools/needle_plot.py)
├─ research/
│  ├─ router/research/             # ← LEGACY staged pipeline (origin of the math; kvt supersedes it)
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
cd kv_cache            # repo root — anywhere with NumPy (ORCD login, Mac, or the Lambda node)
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

### Tier 1 — Real small→big with `kvt` on Lambda (your day-1 deliverable)

Pair: **`Qwen3-0.6B` (small, A) → `Qwen3-1.7B` (big, B)**. This is the full
small→big transfer with a paired, document-clustered, CI'd benchmark — in two
`kvt` commands. **All GPU work is on Lambda; read
[`docs/lambda-setup.md`](docs/lambda-setup.md) first** (git push → `setup-node.sh`
pull on the node → run → plots auto-sync). Get onto the node and set the env:

```bash
ssh -A ubuntu@<lambda-ip>                 # IP from the Lambda dashboard; -A forwards your GitHub key
source /lambda/nfs/OT/kvenv.sh && cd ~/kv_cache
KV="uv run --project research/kv-transfer python -m kvt"
```

**0. CPU exactness test first** (torch-free, <1 s — the pre-GPU gate from CLAUDE.md rule 4):

```bash
uv run --project research/kv-transfer python -m pytest tests/kvt/test_core.py -q
```

**1. Two-example smoke** (cheapest possible end-to-end; uses the throwaway
`stream-smoke` calibration so it finishes in ~2 min incl. model download):

```bash
$KV learn --prefill 0.6B --decode 1.7B --calibration stream-smoke --stream
$KV evaluate-benchmark --prefill 0.6B --decode 1.7B --benchmarks piqa --examples 2 --gpus 1
```

**2. The real mapper + benchmark.** `learn` fits the canonical grid (k = 1, 2, 4
on 50 FineWeb train docs) and selects k by the held-out boundary-NLL rule;
`evaluate-benchmark` shards its questions over **every visible GPU by default** and
prints a paired table (A→A vs A→B vs B→B with 95 % bootstrap CIs over documents):

```bash
$KV learn --prefill 0.6B --decode 1.7B                   # fit + canonical k-selection (writes the mapper)
$KV evaluate-benchmark --prefill 0.6B --decode 1.7B \
    --benchmarks hellaswag piqa arc_challenge --examples 500          # ← the benchmark
$KV timing --prefill 0.6B --decode 1.7B --benchmarks piqa --examples 500   # ← TTFT, same rows
```

Results cache per question under `/lambda/nfs/OT/kvt/cache/...` keyed by the mapper
digest, so re-runs are instant and a re-selected k recomputes automatically. The
`evaluate-benchmark` table **is** your "native-small (A→A) vs mapped (A→B) vs
native-big / oracle (B→B)" comparison; `retention` = A→B / B→B. Add
`--include-direct` to also print the raw no-map control **A→B(direct)** (§2).
Analysis/plots: `kvt plot` / `kvt frontier` / `tools/needle_plot.py` — write them
under `/lambda/nfs/OT/kvt/plots` and they rsync to `./plots/` via `tools/lambda.sh`.

> Direction note: this pair is **small→big** (what you were asked for). The reverse
> (e.g. `4B→1.7B`, big prefill → small decode) is a *different* question — "does
> A→B stay above B→B?" — fit as its own mapper (`--prefill 4B --decode 1.7B`).

> Origin: the previous version of this guide drove the legacy staged pipeline
> (`python -m router.research.real_kv_transfer --config <yaml> <stage>` with
> `stage0 → smoke → capture → fit → evaluate → latency → report`). That still runs
> and is where the ridge math came from, but `kvt` is the maintained path and
> reproduces its 0.6B→1.7B numbers on the identical rows.

### Tier 2 — Cross-family

Only after Tier 1 makes sense, and note this still lives in the **legacy** pipeline,
not `kvt`. Follow [`docs/cross-family-prefill-usage.md`](docs/cross-family-prefill-usage.md)
(TinyLlama-1.1B → Qwen3-4B). It adds a `capture` → `train` (adapter) → eval flow
and token alignment. Expect more setup and, per current results, no speedup yet.

---

## 6. Infra: Lambda

**Lambda is the GPU platform; [`docs/lambda-setup.md`](docs/lambda-setup.md) is
authoritative — follow it verbatim.** Nothing is provider-locked (it's just SSH +
a cloned repo + the `uv`-pinned CUDA env on an Ubuntu H100 host), but the workflow,
paths, and multi-GPU behavior are all pinned there. The essentials:

- **Git is the only code channel; branch `lily`.** Edit locally → commit →
  `git push ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git lily` →
  `ssh -A ubuntu@<ip> 'bash /lambda/nfs/OT/setup-node.sh'` (pulls + syncs the venv).
  Never edit code on the node; never sync machine↔machine.
- **Storage split:** code + venv on the node's local disk (`~/kv_cache`,
  `~/kv-venv`, wiped on terminate); models, mappers, caches, runs on the persistent
  NFS `/lambda/nfs/OT` (`kvenv.sh` sets every `KVT_*` root). Artifacts never go in git.
- **The IP changes per instance** — take it from the Lambda dashboard. If you drive
  this from the ORCD login node (no ssh-agent there), wrap node pulls in a one-shot
  agent so the node can reach GitHub:
  `ssh-agent bash -c 'ssh-add ~/.ssh/id_ed25519_github; ssh -A ubuntu@<ip> "bash /lambda/nfs/OT/setup-node.sh"'`,
  and pass `KVT_NODE=ubuntu@<ip>` to `tools/lambda.sh` (its default IP is stale).
- **Every eval uses all visible GPUs** (`--gpus all`); plots written under
  `/lambda/nfs/OT/kvt/plots` rsync back to `./plots/` through `tools/lambda.sh`.

> **RunPod is legacy** ([`docs/runpod-setup.md`](docs/runpod-setup.md)). Older notes
> and reports say `/workspace/...`; on Lambda that maps to `/lambda/nfs/OT`. Never
> mix caches/mappers across GPU types (RunPod 4090 vs Lambda H100) in one comparison.

---

## 7. Your first-day checklist

1. `python3 -m router.research.kv_transfer` (anywhere with NumPy) — see the
   mechanism & the 79% → 98% direct-vs-mapped jump. *(No GPU; ~10s.)* ✅ verified.
2. Read [`docs/lambda-setup.md`](docs/lambda-setup.md), get on the **Lambda node**,
   and run the **Tier-1** `kvt learn` → `kvt evaluate-benchmark` flow for
   `0.6B → 1.7B` (small→big). Run the CPU test + 2-example smoke first.
3. Read the `evaluate-benchmark` table: **A→A (native small) vs A→B (mapped) vs
   B→B (native big / oracle)** with paired CIs and `retention` = A→B / B→B. Expect
   it to *not* clear the quality bar at modest sample counts — that's the known
   current state, not your mistake.
4. Want more arms? `--include-direct` adds the raw no-map control **A→B(direct)**;
   `--option-format chat` gives generative answers; `kvt plot`/`frontier` visualize.
5. Skim [`CLAUDE.md`](CLAUDE.md) (hard rules + how the pipeline works),
   `docs/kv-cache-transfer.md`, and `PROGRESS.md` so you understand *why* the gates
   exist before touching the mapper.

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
