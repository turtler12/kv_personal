# CLAUDE.md — guidance for agents in this repo

Cross-model **KV-cache transfer** research inside the Qwen3 family: model **A** prefills a prompt,
its KV cache is **mapped** into model **B**'s KV space by a learned linear map, and **B** answers
without prefilling. The clean toolkit is **`kvt/`**; the original staged research pipeline is
`research/router/research/real_kv_transfer/` (kvt lifts its math and must match its protocol).

**Edit in the main checkout — never a git worktree.** Agents (including background sessions)
work directly in the `lily` working copy; do not call `EnterWorktree` or isolate edits into a
worktree. This is pinned durably via `.claude/settings.local.json` (`worktree.bgIsolation: none`,
gitignored/per-machine); recreate that file if a fresh checkout re-enables worktree isolation.

## Hard rules (do not deviate without the user saying so)

1. **k selection = the CANONICAL rule only** (original `pipeline.py:657-818`, `kvt/select_k.py`):
   fit EVERY candidate k (default grid **1, 2, 4**; **no early stopping**), then on the **25
   held-out FineWeb selection docs** (disjoint from the 50 training docs; never eval benchmarks):
   map A's RoPE-free cache of tokens `[0, L-2)` into B (B's RoPE re-applied), let **B decode token
   L-2**, take the **NLL of token L-1**; lowest mean NLL wins, ties → higher last-position
   attention-output cosine vs B's native forward → lower mapping time → smaller k. A non-finite NLL
   marks a candidate invalid. The decision is written to
   `mappers/<A>-to-<B>/selection-<settings>.json`; `store.find()` returns ONLY that selected mapper.
   - **NEVER select k by reconstruction NRMSE/R²** (an earlier kvt port invented this and
     mislabeled it "original"; it was removed). NRMSE is recorded as a diagnostic only.
   - **NEVER select k on the evaluation benchmarks** (the NVIDIA paper does; we don't — it is
     selection-on-test).
2. **Timing always times exactly the prompts that are scored** (`kvt timing` takes the eval's
   `--benchmarks/--option-format/--examples`; same rows, same tokenization, same A/B hand-off).
   No synthetic-length or random-token timing. Speedup is always vs running the **bigger** model
   end to end ("always-big").
3. **Compare fairly:** all arms (A→A, A→B, B→B) score the identical token sequences of the
   identical questions; report **paired** differences with **95% bootstrap CIs that resample whole
   documents** (questions sharing a document are not independent). Don't over-read noise.
4. Validate every new code path before the GPU queue consumes it: a CPU exactness test against a
   reference, then a 2-example GPU smoke run. Pull on the pod by hand after every push (see below).

## How the pipeline works

**Models** (`kvt/registry.py`): `Qwen/Qwen3-{0.6B,1.7B,4B,8B,14B,32B}` at pinned revisions — the
**post-trained (chat) checkpoints**, not `-Base`. All share the tokenizer, 8 KV heads and head_dim
128 (only layer counts differ), which is what makes the transfer geometry valid. Models that don't
fit beside a partner can be partly CPU-offloaded with `KVT_MAX_GPU_GB="8B=12,14B=18"` (bit-exact,
slower). Short names are used everywhere (`--prefill 1.7B --decode 4B`).

**Mapper fit** (`kvt/learn.py`, `kvt/learn_stream.py`, `kvt/calibration.py`):
- Calibration text: FineWeb-Edu sample-10BT (pinned), default preset `fineweb-1k` = 50 train +
  25 held-out selection docs × 1024 tokens, capture stride 4 (identical to the original pipeline).
  Other presets: `fineweb-{2k,4k,8k}` (same FineWeb corpus at longer sequence lengths, via
  `fineweb_at(length)` — the knob for sweeping HeteroFold calibration length; never calibrate on a
  narrow domain), `fineweb-4x` (200 docs), `fineweb-16x` (800 docs), `fineweb-chat-16x`
  (chat-wrapped). Non-default presets get their own mapper
  records and their arms are labelled `A->B...@<preset>`. FineWeb rows [200k, 250k) are needle2's
  haystacks (`registry.NEEDLE_PROTECTED_ROWS`): primary scans stay in [0, 160k); the `-x` preset token
  (e.g. `fineweb-16k-s16-n400-x`, `fineweb-32k-s16-x`) appends long docs from rows [250k, 2.25M)
  (`kvt/fineweb_long.py`, built once with `python -m kvt.fineweb_long build`) AFTER the primary docs.
- Captured keys are Qwen3's cached keys `RoPE(k_norm(k))` with RoPE stripped (post-k_norm,
  position-free); values as-is.
- Per target layer: rank source layers by single-source ridge R² (head-averaged, (K+V)/2) and take
  the **top-k**; features = all source KV heads of those k layers concatenated (k·8·128); a
  **centered ridge** (λ = 0.01, fp32/fp64 solve, bias) maps them to the target layer's K and V.
- `kvt learn --prefill A --decode B` fits the grid and runs canonical selection.
  `kvt learn --stream --calibration <preset> --k-candidates ...` does ONE optimized sweep (capture
  once, per-layer k_max statistics, every k solved from the leading sub-block — top-k layer sets are
  score-ordered prefixes) and then canonical selection. `kvt select-k` re-selects among fitted maps.
- Each **direction is a separate mapper**: small→big (e.g. 1.7B→4B) and big→small (4B→1.7B) are
  fit and selected independently. The code is direction-agnostic.

**Transfer arms** (`kvt/arm.py`, `kvt/evaluate_benchmark.py`):
- **A→A** / **B→B**: native small / big model (cached per model, reused across pairs).
- **A→B (full)**: A prefills all but the last prompt token (chat format: the whole user turn),
  cache is mapped, B decodes the rest and answers.
- **A→B(ctx)** (context+question benchmarks): A prefills only the document/context, B processes
  the question (tail) itself on the mapped cache and answers.
- **small→big** (A small, B big) asks: does A→B beat A→A (the small model alone)?
  **big→small** (A big, B small) asks: does A→B keep most of A→A (the big model's native score)
  without falling below B→B (the small model alone)?
- Long documents are **amortized**: one context prefill per document serves all its questions,
  in every arm (verified numerically identical to per-question prefill).
- Optional, off by default: `--key-renorm` (re-apply B's k_norm to mapped keys), `--native-sink`,
  `--native-window`, `--k K` (force a specific fitted k — diagnostics only).

**Benchmarks** (`kvt/benchmarks/`, drop-in files): short — HellaSwag, PIQA, ARC-C/E (option-text
continuation, mean token NLL, argmin; reproduces the original pipeline's 0.6B→1.7B numbers on the
identical rows); long — QuALITY, ContractNLI, BAMBOO PaperQA/MeetingQA {4k,16k} (context/tail
split, whole-document sampling). Formats: `--option-format text|letters|chat` (`letters` = options
A–D in the prompt, score the single letter token — use for long context; `chat` = Qwen3 chat
template + generative answer parsing). Results cache per question under
`/workspace/kvt/cache/{native,transfer}/...`, keyed by everything incl. the **mapper digest** — a
re-selected k recomputes automatically; nothing stale mixes in. (`/workspace/kvt/...` = RunPod;
on Lambda the roots are under `/lambda/nfs/OT/kvt/`.)

**Analysis**: `kvt plot` (heatmaps), `kvt frontier` (accuracy vs latency), and
`/workspace/kvt/{analyze,grid_report,doclen}.py` (paired, document-clustered CIs). Reports go in
`reports/`, scratch notes in `scratchpads/`.

## GPU runs → read `docs/lambda-setup.md` FIRST (and follow it exactly)

All GPU work runs on **Lambda** (multi-GPU node, e.g. `ssh -A ubuntu@192.222.55.85`, 2× H100);
**[docs/lambda-setup.md](docs/lambda-setup.md)** is authoritative. RunPod is legacy
([docs/runpod-setup.md](docs/runpod-setup.md)) — its `/workspace` paths in older notes/reports map
to `/lambda/nfs/OT` on Lambda. Essentials:
- **Git is the single source of truth; branch `lily`.** Edit locally → commit → push →
  `bash /lambda/nfs/OT/setup-node.sh` on the node (pulls + syncs the venv). Never sync
  machine↔machine. Artifacts never go in git.
- **Push over port 443**: `git push ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git lily`.
  Connect with **`ssh -A`** so the node can pull.
- **Storage:** code + venv on local disk (`~/kv_cache`, `~/kv-venv`); models, mappers, caches,
  runs, queue on the persistent NFS `/lambda/nfs/OT` (`kvenv.sh` sets every `KVT_*` root).
- **Run:** `source /lambda/nfs/OT/kvenv.sh && cd ~/kv_cache` then
  `uv run --project research/kv-transfer python -m kvt <learn|select-k|evaluate-benchmark|evaluate-lm|timing|frontier|plot> …`.
- **All GPUs per eval:** `evaluate-benchmark` shards its questions (whole documents) over every
  visible GPU by default (`--gpus all`; `--gpus 1` = single process). Workers write private cache
  shards that the parent merges, then the normal report pass runs fully cached — results are
  per-question identical to one GPU. Don't run two queues/evals side by side to "use" GPUs.
- **GPU type changes numbers slightly** (bf16 kernels; the λ=0.01 ridge amplifies it): never mix
  caches/mappers from different GPU types (RunPod 4090 vs Lambda H100) in one comparison.
- **Overnight queue:** `/lambda/nfs/OT/kvt/queue.sh` runs `/lambda/nfs/OT/kvt/queue.txt` line by
  line (append anytime; success → `queue.done`, failure → `queue.failed`, both skipped on rerun;
  log `queue.log`). **`git pull` inside a queue line does NOT work** — pull by hand after every push.
- **Killing procs:** bracket trick (`pkill -f '[k]vt evaluate'`).
- Progress: poll cache counts (and `*.shard-*.json` during a multi-GPU eval), not nohup stdout.

## Other docs
- **[STARTUP.md](STARTUP.md)** — what the repo/kvt is, the arms, simplest ways to test.
- **[kvt/benchmarks/README.md](kvt/benchmarks/README.md)** — add a benchmark by dropping one file.
- `papers/` — NVIDIA (closed-form ridge, same family) and HeteroFold (cross-family, moment-matched
  + attention-calibrated maps) papers for context; our k rule follows the ORIGINAL pipeline, not
  either paper.
