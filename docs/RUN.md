# Running the pipelines

Four pipelines are ready to launch. Each one passes `kvt run <p> --plan` (0 plan errors, checked on the H200 dev pod
on 2026-10-21) and is guarded by `tests/pipelines_ready/test_plans.py`. None has been launched.

| pipeline | what it trains and evaluates | steps | pod |
|---|---|---|---|
| `configs/pipelines/ladder-qwen1.7b.toml` | generic KVLingo `sup1k` maps from Qwen3-1.7B into 4B / 8B / 14B / 32B; each on the 20-eval `ladder` suite (every item); ladder plot + 4 pair plots | 1466 | 8x H200 |
| `configs/pipelines/mistral.toml` | Ministral-3B → Mistral-Medium-128B `sup1k_nu16` (the 1018 winner recipe: ν 16, docs at 31500 tokens, `<s>` first); `mistral13` suite (DevEval 500, QMSum 274, others first 200); pair plot | 131 | 4x H200 |
| `configs/pipelines/glm.toml` | GLM-4.7-Flash → GLM-5.3 `sup1k` (docs at 31488 tokens, index intercept `auto`); `think_only` suite (10 reasoning-on evals, first 200 each); pair plot | 90 | 8x H200 |
| `configs/pipelines/qwen8b-task.toml` (optional) | Qwen3 1.7B → 8B: 10 KVLingo task maps (MATH-500 / BCB as the plotted trace-tokens-1024 refits) + 16 A+LoRA controls (rank 3 and 32), each on its own bench; pair plot | 842 | 8x H200 |

The recipes are the pair configs' (`configs/pairs/*.toml`): they reproduce the live legacy run configs in
`scratchpads/cleanup/legacy_rc/` (`1017_receiver_sup1k`, `1018_mistral_sup1k_nu16_bos_L31500`, `1018_glm5_sup1k`,
`1013_task_*`; `tests/config/test_presets.py` checks the field values). A pipeline only picks which maps, controls and
evals run, on how many GPUs, and whether paid calls are allowed.

## Running several pipelines at once

`kvt run P` claims `<durable>/WRITERS/<P>.json` (pod, heartbeat and the plan's logical output keys) and releases it
when the runner exits. A second pod running the same pipeline is refused (`--takeover` only for a pod that is gone),
and so is any pipeline whose plan writes an output another running pipeline's claim lists. ladder-qwen1.7b, mistral
and glm write disjoint outputs (checked by `tests/pipelines_ready/test_plans.py`), so **launch them at the same time on
three pods sharing `/workspace/kvt`**, one runner per pod (GPU ids are per pod). qwen8b-task shares the 8B sup1k map
and the Qwen natives with the ladder: start it after the ladder's runner has exited (it is refused while the ladder
runs). A runner killed with SIGKILL leaves its claim unreleased; `kvt run <its pipeline> --takeover` on a new pod (or
`--takeover` on the blocked pipeline) clears that.

`kvt restore --pipeline P` (step 4 of `pod_setup.sh`, and the start of every `kvt run`) restores the whole `data/`
tree first (the pinned pools, prompt contexts and eval caches the step bodies read), serially, then what the DAG names.

Prerequisite, once per durable tree: the legacy migration (`kvt migrate apply`, then `kvt push`). Check with
`ls /workspace/kvt/migration/` and `python -m kvt migrate verify`. Without it nothing breaks, but the natives, the
answer sets, the GLM ν-free moments and the data pins are not there to reuse, so they are regenerated (or, for data,
missing).

## Commands

On a fresh pod (as root, with `~/.openrouter_key` in place and agent forwarding for the GitHub key:
`ssh-add ~/.ssh/id_ed25519_github; ssh -A -p <PORT> -i ~/.ssh/id_ed25519 root@<IP>`):
```
git clone -b lily ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git /root/kvc   # or let pod_setup.sh clone
bash /root/kvc/scripts/pod_setup.sh configs/pipelines/ladder-qwen1.7b.toml          # ladder
bash /root/kvc/scripts/pod_setup.sh configs/pipelines/mistral.toml                  # Mistral
bash /root/kvc/scripts/pod_setup.sh configs/pipelines/glm.toml                      # GLM
bash /root/kvc/scripts/pod_setup.sh configs/pipelines/qwen8b-task.toml              # task maps + controls (after the ladder)
```
`pod_setup.sh` builds the venv, downloads the pinned weights, restores what the DAG needs, builds the scorer envs,
prints the plan and starts the runner detached (`--no-run` stops before that). Log: `$KVT_HOT/_hot/runner.log`.

Watching and stopping (on the pod, after `source /root/kvc/scripts/env.sh`):
```
python -m kvt run configs/pipelines/<p>.toml --plan      # the DAG, nothing runs
python -m kvt status configs/pipelines/<p>.toml          # every step's state, running steps, GPUs (--json for tools)
python -m kvt stop '*' --pause                           # stop the runner and every step, keep resume state
python -m kvt stop 'fit-*' --finalize                    # keep the best stage-2 checkpoint and finish now
python -m kvt run configs/pipelines/<p>.toml             # resume (each step resumes from its last checkpoint)
python -m kvt plot configs/pipelines/<p>.toml <plot> --phase screen   # redraw one plot by hand
```
From your own machine: `bash scripts/watch.sh configs/pipelines/<p>.toml 300` (pod address in
`~/.config/kvt/pod_addr`) prints one line per alert (pod unreachable, runner dead, stale heartbeat, idle held GPUs,
failed steps, disk / shm / RAM, the `/workspace` probe).

Each pipeline screens first (the first 100 items of every eval, scored and plotted), then goes on to the full evals by
itself. After the first `kvt run` the plan is frozen in `runs/<p>/plan.json`; a config edit that changes a step then
needs `kvt run <p> --replan`.

## Pods

| pipeline | GPUs | local disk (hot) | /dev/shm | host RAM | why |
|---|---|---|---|---|---|
| ladder-qwen1.7b | 8x H200 (runs on 1x: every step is 1 GPU, ~5x longer) | >= 500 GB | >= 150 GB | >= 1 TB | weights in shm: 1.7B + 4B + 8B + 14B + 32B ≈ 125 GB; 4 stage-1 moment files (tens of GB each) |
| mistral | **4x H200 minimum 3** (or 2x B200 / B300 after a pair `[layout]` change) | >= 400 GB | >= 150 GB | >= 1 TB | the 128B is dequantized to bf16 (≈250 GB): it does NOT fit 1x H200; it is pipelined over 3 H200 with the 3B + map on the first; FP8 checkpoint ≈130 GB in shm |
| glm | **8x H200** (or ≥ 5x B200 / 4x B300 after a pair `[layout]` change) | **>= 1.5 TB** | small | **>= 1.5 TB** | GLM-5.3 is 753B FP8 (≈760 GB on disk, `hf_cache = "disk"`): it does NOT fit 1x H200; it runs on GPUs 1-7, GLM-4.7-Flash + map on GPU 0; `[speed] teacher_memo_gb = 420` in host RAM |
| qwen8b-task | 8x H200 (1x works, ~6x longer) | >= 300 GB | >= 50 GB | >= 512 GB | 1.7B + 8B (+4B for its native bar) |

`gpus` in the pipeline file is what the scheduler uses; on a pod with a different count, edit it before the first
run (shard counts follow it). For Mistral `gpus = 8` gives two 3-GPU eval slots and cuts the eval phase about in half.

## Estimated wall-clock

From the measured rates of the clean code (docs/SPEEDUPS.md round 1, Qwen 1.7B→8B on 1x H200: stage-1 capture +
moments 2.82 s/32k doc, stage-2 5.02 s/step + 12.3 s per 100-doc held-out check every 5 steps ≈ 7.5 s/step, answers
669 tok/s at 8 rows, generation 420 tok/s at 8 items) and of the old code (docs/perf_baseline_old.md; the legacy 1017 /
1018 runs: s/step 4B 10.7, 14B 14.4, 32B 27.8 vs 8B 11.4; Mistral 55.8 s/step on 3x H200, early stop at 140; GLM
stage 1 55.8 s/doc, stage 2 ≈130 s/step, early stop at 290). Receiver sizes scale the 8B numbers by the legacy ratios.
Only the Qwen 1.7B→8B rates were measured with the new code; Mistral and GLM are old-code numbers with a guessed
1.2-1.5x, so treat them as ±50 %.

**ladder-qwen1.7b (8x H200)**

| stage | per receiver (4B / 8B / 14B / 32B) | notes |
|---|---|---|
| setup (venv, weights, restore) | 30-45 min | 125 GB of weights |
| answers | hits / **0.5-1 h** / hits / hits | migrated cap-1024 sets; the 8B pair asks for cap 4096 (ifc_READY #7) |
| stats (200 + 32 docs) | 10 / 15 / 20 / 40 min | capture + moments, then the stride-1 held-out NRMSE |
| fit (stage 2 to early stop) | 10 / 20 / 30 / 50 min | at the legacy stop steps 80 / ~150 / 195 / 165; the 640-step cap would be 4x |
| map evals (20 evals, 7236 items) | ≈1.5 / 2 / 2.5 / 4 GPU-h | sharded over free GPUs |
| natives + qonly | 0 if migrated, else ≈20 GPU-h | 1.7B + 4 receivers + 4 qonly arms |
| **total** | **≈4-5 h** (natives migrated), ≈6-8 h otherwise | ≈35-60 GPU-h |

**mistral (4x H200)**

| stage | estimate | notes |
|---|---|---|
| setup | 30-45 min | ≈140 GB of weights |
| answers | hit if migrated, else 3-5 h | 1380 rows of the 128B |
| stats | ≈1.2 h | ≈16 s per 31.5k doc (128B prefill), 232 docs + NRMSE |
| fit | ≈1.5-2 h | ≈40 s/step to the legacy stop at ~140 (cap 640: ≈7 h) |
| map evals (13 evals, 2755 items, one 3-GPU slot) | ≈6-9 h | 5 generation evals ≈1-1.5 h each (eager multi-GPU decode), 8 choice evals ≈10 min each |
| 128B natives still missing (ZebraLogic-cot was unfinished) | ≈2-4 h | 3B natives run on the 4th GPU in parallel |
| **total** | **≈11-15 h** (≈8-10 h with `gpus = 8`) | ≈45-60 GPU-h |

**glm (8x H200)**

| stage | estimate | notes |
|---|---|---|
| setup | 1-1.5 h | ≈820 GB of weights to local disk |
| answers, GLM-5.3 natives | hits | the migrated legacy multi-provider set; GLM-5.3 natives are read-only legacy rows |
| GLM-4.7-Flash natives | runs during the fit | OpenRouter, 0 GPUs; hits if migrated |
| stats | hit if the migrated ν-free moments match, else ≈3.1 h | 55.8 s/doc × 200 |
| fit | ≈1 h select + **8-11 h** stage 2 | ≈100-130 s/step to the legacy stop at 290 (cap 640: ≈20 h) |
| map evals (10 thinking evals, 1781 items, whole pod each) | **≈8-15 h** | not measured with the new code; budgets 4096 → 8192 / 16384 |
| **total** | **≈18-28 h** | ≈150-220 GPU-h |

**qwen8b-task (8x H200)**: traces of the 8B on each bench (≈58 shards; hits if migrated, else ≈4-6 GPU-h), 10 task
fits and 16 LoRA controls (≈20-40 min each, 1 GPU), 26 own-bench evals (≈5-8 GPU-h); the generic sup1k map, its 20
evals and every native are the ladder's (hits after the ladder). **≈3-5 h** after the ladder, ≈25-40 GPU-h.

## What is paid (OpenRouter)

`allow_paid = true` in every pipeline because the QMSum score is a judge call; nothing else is paid except in GLM.
Prices are list prices at the time of writing (check before launching).

| pipeline | paid steps | rough volume | rough cost |
|---|---|---|---|
| ladder-qwen1.7b | QMSum judge (Gemini 2.5 Flash) on 13 arms × 274 rows | ≈3,600 judged rows ≈ 11M in / 5M out tokens | ≈$15-20 (less for already-scored migrated rows) |
| mistral | QMSum judge, 3 arms × 274 | ≈800 rows | ≈$4 |
| glm | GLM-5.3 answer set (Z.AI fp8) only if the migrated set misses rows; GLM-4.7-Flash natives (Venice fp8, 10 evals × ≤200 items) only for rows not migrated; QMSum judge on `qmsum_think` (2 arms × 200) | worst case: 1380 answers (≈6M in / 2M out) + 1781 native rows (≈15M in / 5M out) | ≈$2 (all migrated) to ≈$30 (all regenerated) |
| qwen8b-task | QMSum judge for the task map + 2 LoRA controls | ≈820 rows | ≈$4 |

`kvt run P --plan` ends with the step count per kind and the paid OpenRouter steps with their rows. The parity report
(`parity_n = 20` per GLM endpoint) is paid and is never planned; run it by hand (`kvt.gen.parity`) only when asked
for (SPEC section 7: it only reports).

## Legacy results

- `kvt migrate apply` re-keys the old natives, answer sets, traces, results and scores into the durable tree, so a new
  run reuses them as cache hits (keys never contain the code version). Old maps become read-only maps under
  `maps/legacy/<pair>/<id>/` with a `LEGACY.md` listing how their recipe differs.
- New fits get new keys (`maps/<pair>/<run key>/`): the morning pipelines **train new maps** and evaluate them; they
  never overwrite or delete a legacy map or row. The natives in the new plots are the migrated legacy rows wherever
  those exist (only missing items are generated).
- In plots, migrated rows are marked in the footer ("commit legacy", "GPU legacy", "<arm>: read from migrated files",
  plus a warning when an arm mixes legacy and new rows) and a legacy map's caption says "(legacy rc-…)". A bar whose rows
  are all migrated is labelled " (LEGACY)", one that mixes them " (part LEGACY)", and the plot JSON gives each bar
  `"legacy": "all" | "part" | "none"`.
- The legacy plots of record stay drawable: a pair's `legacy_*` maps (e.g. Mistral `legacy_sup1k`,
  `legacy_sup1k_nu16`) are evaluable map entries that are never refitted.
