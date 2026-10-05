# CLAUDE.md — guidance for agents in this repo

KV-cache-transfer research. The clean toolkit is **`kvt/`** (model registry, `learn`,
cache-aware `evaluate-benchmark`/`evaluate-lm`/`latency`, heatmap `plot`). The older staged
research pipeline lives in `research/router/research/real_kv_transfer/` (kvt lifts its math).

## GPU runs → read `docs/runpod-setup.md` FIRST (and follow it exactly)

All GPU work runs on **RunPod**. **[docs/runpod-setup.md](docs/runpod-setup.md)** is the
authoritative, step-by-step guide (connect, make-ready, run `kvt`, get results back,
gotchas). Do not improvise GPU runs — use it. The essentials it encodes:

- **Git is the single source of truth; branch `lily`.** Edit locally → commit → push →
  `git pull` on the pod. Never sync machine↔machine. Artifacts never go in git.
- **Push from the Mac over port 443** (`git push ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git lily`) — port 22 is often blocked here. Connect to the pod with **`ssh -A`** (agent forwarding) so the pod's `git pull` works.
- **Pod storage:** code + venv on **local disk** (`/opt/kv_cache`, `/opt/kv-venv`); models,
  mappers, eval cache, runs, plots on the **network volume** `/workspace` (it's `geesefs`:
  no chmod/hardlinks, can't host a `.git`).
- **Make a pod ready:** `ssh -A …` then `bash /workspace/setup-pod.sh`.
- **Run:** `source /workspace/kvenv.sh && cd /opt/kv_cache` then
  `uv run --project research/kv-transfer python -m kvt <learn|evaluate-benchmark|evaluate-lm|latency|plot> …`.
- **Long runs:** `nohup` + poll **cache counts** (nohup stdout is buffered).
- **Killing pod procs:** use the bracket trick (`pkill -f '[k]vt evaluate'`) — a plain
  `pkill -f "python -m kvt"` also matches your SSH command and kills the session.
- **Get results local:** `tools/kvt_plot.sh` (runs plot on the pod + scps heatmaps to
  `./plots/`); re-run `evaluate-benchmark` over SSH (cached→instant) for tables.

## Other docs
- **[STARTUP.md](STARTUP.md)** — what the repo/kvt is, the four arms, simplest ways to test.
- **[kvt/benchmarks/README.md](kvt/benchmarks/README.md)** — add a benchmark by dropping one
  file (`register(mc_benchmark(...))`), no other edits.

## Conventions
- `k` (mapper source-layer fan-in) is **pair-dependent** — never hardcode it; `learn` selects
  it on a held-out FineWeb split and caches every candidate.
- Benchmarks are scored by per-option continuation NLL (argmin); arms = A→A (native small) /
  A→B (transfer) / B→B (native big). Chance = mean(1/n_options), used only for retention.
