# GPU runs on Lambda — the exact workflow

**Lambda is the primary GPU platform** (RunPod is legacy: [runpod-setup.md](runpod-setup.md)).
Any agent: follow this verbatim. Same principles as RunPod — git is the only code channel,
artifacts live on persistent storage — with Lambda's paths, a non-root user and multi-GPU nodes.

## Mental model

**Git is the single source of truth; your Mac and the node are both just checkouts.** Never
sync machine↔machine. Big artifacts (weights, mappers, eval caches, runs) never go in git —
they live on the **Lambda persistent filesystem**.

| Layer | What | Persists? | Use for |
|---|---|---|---|
| `/home/ubuntu` (local NVMe, TBs) | `~/kv_cache` (git clone), `~/kv-venv` (uv venv), `~/.local/bin/uv` | ❌ wiped on instance **terminate** | code + venv |
| `/lambda/nfs/OT` (NFS persistent filesystem; `~/OT` links to it) | `kvenv.sh`, `setup-node.sh`, `hf/`, `uv-cache/`, `kvt/{mappers,cache,runs,plots}`, `kvt/queue.*` | ✅ survives instances (region-bound) | everything big + env/scripts |
| GitHub `TrustAI-Inc/kv_cache` (branch `lily`) | remote | ✅ | **code only** |

The NFS is a real POSIX filesystem (unlike RunPod's geesefs), but the venv stays on local disk
for speed and `UV_LINK_MODE=copy` avoids cross-filesystem hardlink warnings.

## 1. Connect

```bash
ssh-add --apple-use-keychain ~/.ssh/id_ed25519      # once on the Mac
ssh -A ubuntu@<IP>                                    # -A: the node's git uses your GitHub key
```
Current node: `ubuntu@192.222.55.85` (2× H100 80GB). The IP changes per instance — take it from
the Lambda dashboard. Your GitHub key must be authorized for TrustAI-Inc SSO.

## 2. One command to make a node ready

```bash
ssh -A ubuntu@<IP> 'bash /lambda/nfs/OT/setup-node.sh'
```
Installs `uv` if missing, trusts GitHub's host key, clones `lily` (sparse: kvt research configs
docs tests) to `~/kv_cache` or `git pull`s it, and `uv sync --locked`s `~/kv-venv` (~1 min, wheels
cached on the NFS). Run it on every fresh instance and after every push.

`/lambda/nfs/OT/setup-node.sh` (recreate it if the filesystem is new):
```bash
#!/usr/bin/env bash
set -euo pipefail
source /lambda/nfs/OT/kvenv.sh
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p ~/.ssh && ssh-keygen -F github.com >/dev/null || ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null
C=$HOME/kv_cache
if [ -d $C/.git ]; then
  git -C $C pull --ff-only || echo "WARN: resolve git state manually"
else
  git clone --filter=blob:none --no-checkout -b lily git@github.com:TrustAI-Inc/kv_cache.git $C
  git -C $C sparse-checkout init --cone
  git -C $C sparse-checkout set kvt research configs docs tests tools
  git -C $C checkout lily
fi
cd $C && uv sync --project research/kv-transfer --locked
echo "READY code=$C venv=$UV_PROJECT_ENVIRONMENT"
```

`/lambda/nfs/OT/kvenv.sh`:
```bash
export PATH=$HOME/.local/bin:$PATH
export HF_HOME=/lambda/nfs/OT/hf
export UV_PROJECT_ENVIRONMENT=$HOME/kv-venv
export UV_CACHE_DIR=/lambda/nfs/OT/uv-cache
export UV_LINK_MODE=copy
export KVT_MAPPER_ROOT=/lambda/nfs/OT/kvt/mappers
export KVT_CACHE_ROOT=/lambda/nfs/OT/kvt/cache
export KVT_RUN_ROOT=/lambda/nfs/OT/kvt/runs
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$HOME/kv_cache/research
```

## 3. Run kvt

```bash
source /lambda/nfs/OT/kvenv.sh && cd ~/kv_cache
KV="uv run --project research/kv-transfer python -m kvt"
$KV learn --prefill 0.6B --decode 1.7B
$KV evaluate-benchmark --prefill 0.6B --decode 1.7B --benchmarks hellaswag piqa arc_challenge --examples 500
```
Commands, arms and hard rules are exactly as in [CLAUDE.md](../CLAUDE.md). `kvt plot`/`frontier`
default `--out-dir` is RunPod's `/workspace/kvt/plots` — pass `--out-dir /lambda/nfs/OT/kvt/plots`.

### All GPUs, every eval (`--gpus`)
`evaluate-benchmark` uses **every visible GPU by default** (`--gpus all`), even for one benchmark:
1. the parent fits any missing mapper first (canonical sweep + selection), so workers never race;
2. one worker per GPU (`cuda:0..N-1`) takes a disjoint shard of the questions — **whole
   documents** for long-context sets (the amortized context prefill is unchanged), balanced by
   question count;
3. each worker writes only its own `<bench>.shard-<run>-<i>.json` cache files — no shared file is
   ever written concurrently, so nothing is clobbered; worker logs go to
   `$KVT_RUN_ROOT/<ts>-evaluate-benchmark-shards-<run>/shard-<i>.log`;
4. the parent merges the shards into the normal cache, then runs the usual single-process eval,
   which is fully cached (loads no models) and prints/writes the normal table, CIs, run dir and
   `--with-timing` results (timing runs once, on `--device`, after scoring — never concurrently).

Per-question results are identical to a single-GPU run on the same GPU type. Limit with
`--gpus 1` (old behaviour on `--device`) or `--gpus 2`; `CUDA_VISIBLE_DEVICES` is respected. A
failed worker's remaining rows are computed by the parent pass. Other commands (`learn`,
`select-k`, `timing`) are single-GPU: run independent ones side by side with
`--device cuda:<i>` — they write different files (mapper pairs / benchmarks). Two *unrelated*
evals touching the same cache file (e.g. the same native model + benchmark) are also safe-ish:
every main-cache flush re-reads and merges before its atomic write, and anything lost is just
recomputed next run.

### Long runs + progress
```bash
nohup bash -c 'source /lambda/nfs/OT/kvenv.sh; cd ~/kv_cache; PYTHONUNBUFFERED=1 uv run --project research/kv-transfer python -m kvt ...' \
  > /lambda/nfs/OT/kvt/run.log 2>&1 &
```
Progress = cache counts (shard files while a multi-GPU eval runs):
```bash
python3 -c "import json,glob;[print(f,len(json.load(open(f)))) for f in glob.glob('/lambda/nfs/OT/kvt/cache/**/*.json',recursive=True)]"
```

### Overnight queue
`/lambda/nfs/OT/kvt/queue.sh` runs `queue.txt` top to bottom, one line at a time (each line gets
all GPUs via `--gpus all`), re-reading the file after every line — append lines any time. Lines
may use `$KV`; `#` lines and blanks are ignored. Success → `queue.done`, failure → `queue.failed`;
a line whose exact text is in either file is skipped. Log: `queue.log`.
```bash
ssh -A ubuntu@<IP> 'nohup bash /lambda/nfs/OT/kvt/queue.sh > /lambda/nfs/OT/kvt/queue.runner.out 2>&1 &'
```
**`git pull` inside a queue line does not work** (the forwarded agent dies with your SSH session):
run `setup-node.sh` by hand after every push.

## 4. Results back to the Mac
**Plots sync automatically** through `tools/lambda.sh`: it runs a command on the node (kvt env,
`~/kv_cache`) and then always rsyncs `/lambda/nfs/OT/kvt/plots/` into `./plots/` (gitignored). So
write every plot under `/lambda/nfs/OT/kvt/plots/`:
```bash
tools/lambda.sh python -m kvt plot --out-dir /lambda/nfs/OT/kvt/plots --benchmarks piqa --models 0.6B 1.7B 4B
tools/lambda.sh python tools/needle_plot.py --prefill 1.7B --decode 4B --out /lambda/nfs/OT/kvt/plots/needle_1.7B-to-4B.png
tools/lambda.sh          # no command: just pull the plots
```
Tables: re-run the eval through `tools/lambda.sh` (fully cached → instant) or
`scp ubuntu@<IP>:/lambda/nfs/OT/kvt/runs/<ts>-*/result.json .`.

## 5. Code sync
Edit on the Mac on `lily` → commit → `git push ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git lily`
→ `ssh -A ubuntu@<IP> 'bash /lambda/nfs/OT/setup-node.sh'`. Never edit code on the node.

## 6. Gotchas
- **GPU type changes the numbers slightly.** bf16 kernels differ across GPU models (RTX 4090 vs
  H100): native accuracies move by a few questions out of 500, and the ridge fit (ill-conditioned
  at λ=0.01) amplifies capture-level differences into ~1–2% weight differences. Verified
  2026-10-06: Lambda H100 re-fit of 0.6B→1.7B selects the same canonical k=1 (same source layers
  on all 448 heads) and reproduces every conclusion of `reports/1006.md` within CI. **Never mix
  caches/mappers from different GPU types in one comparison** — cache keys do not include the
  GPU, so keep each platform's artifacts on its own storage (they are: `/workspace` vs NFS).
- **`pkill` self-match**: use the bracket trick, `pkill -f '[k]vt evaluate'` (also kills workers).
- `kvt timing` numbers are per GPU type; don't compare H100 timings with RunPod 4090 ones.

## 7. Cost & lifecycle
The instance bills while running (all GPUs, used or not — hence `--gpus all`). **Terminate**
wipes `/home/ubuntu` (rebuild with `setup-node.sh`); the persistent filesystem survives and bills
for storage. It is region-bound: launch new instances in the same region and attach it.
