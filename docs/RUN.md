# Running the pipelines

Four pipelines are ready to launch. Each one passes `kvt run <p> --plan` (0 plan errors, checked on the H200 dev pod
on 2026-10-21) and is guarded by `tests/pipelines_ready/test_plans.py`. None has been launched.

| pipeline | what it trains and evaluates | steps | pod |
|---|---|---|---|
| `configs/pipelines/archive/ladder-qwen1.7b.toml` | generic KVLingo `sup1k` maps (ν 8, answers cap 1024 for all four) from Qwen3-1.7B into 4B / 8B / 14B / 32B, four identical jobs; as committed (`evals = ["screen6"]`, `think = ["off"]`, `pass = "full"`): the 6 `screen6` evals, first 100 items then every item; then `core13` (see "Choosing evals and passes"); ladder plot + 4 pair plots | 364 (screen6 full) / 713 (core13 full) | 4x H200 (or 8x H200 / B200 with `gpus = 8`) |
| `configs/pipelines/archive/mistral.toml` | Ministral-3B → Mistral-Medium-128B `sup1k_nu16` (ν 16, stage-1 docs at 32768 tokens of the 128B-cut pool, `<s>` first: the model's `seq_prefix`); `mistral13` suite (DevEval 500, QMSum 274, others first 200: the job's `n` / `n_all`); pair plot | 131 | 4x H200 |
| `configs/pipelines/archive/glm.toml` | GLM-4.7-Flash → GLM-5.3 `sup1k` (stage-1 docs at 32768 tokens of the GLM-cut pool, index intercept `auto`); `think_only` suite (10 reasoning-on evals, first 200 each); pair plot | 130 | 8x H200 |
| `configs/pipelines/archive/qwen8b-task.toml` (optional) | Qwen3 1.7B → 8B: 10 KVLingo task maps (MATH-500 / BCB as the plotted trace-tokens-1024 refits) + 16 A+LoRA controls (rank 3 and 32), each on its own bench (core13 + the 5 long-QA thinking-on evals `<dataset>@on`); the Qwen3-4B native; pair plot | 723 | 8x H200 |

A pair config (`configs/pairs/*.toml`) holds only what depends on its two models: source, receiver, GPU layout,
backends, its own data pins (`[data]`: pool and self-study prompt set, counted with its tokenizer; required) and the
model-specific map rules (`map_override`: GLM's index intercept). The map / control recipes are named once in `configs/recipes.toml` (`sup1k`, `sup1k_nu16`, `task_{task}`,
`lora_r3_task_{task}`, ...); they reproduce the live legacy run configs in `scratchpads/cleanup/legacy_rc/`
(`1017_receiver_sup1k`, `1013_task_*`; `tests/config/test_presets.py` checks the field values). A pipeline job picks
which recipes run (`maps` / `controls`), on which datasets in which thinking modes (`evals` + `think`, with item caps
`n` / `n_all`; "Choosing evals and passes" below), with which arms (`arms`, plus `natives` for an extra native model),
on how many GPUs, and whether paid calls are allowed. The never-thinking Mistral runs `think = ["off"]` (ZebraLogic =
its visible-CoT `zebralogic@off`), the always-thinking GLM-5.3 `think = ["on"]`; `--plan` refuses a mode a model
cannot serve.

## Running several pipelines at once

`kvt run P` claims `<durable>/WRITERS/<P>.json` (pod, heartbeat and the plan's logical output keys) and releases it
when the runner exits. A second pod running the same pipeline is refused (`--takeover` only for a pod that is gone),
and so is any pipeline whose plan writes an output another running pipeline's claim lists. ladder-qwen1.7b, mistral
and glm write disjoint outputs (checked by `tests/pipelines_ready/test_plans.py`), so **launch them at the same time on
three pods sharing `/workspace/kvt`**, one runner per pod (GPU ids are per pod). qwen8b-task shares the 8B sup1k map
and the Qwen natives with the ladder: start it after the ladder's runner has exited (it is refused while the ladder
runs). A runner killed with SIGKILL leaves its claim unreleased; `kvt run <its pipeline> --takeover` on a new pod (or
`--takeover` on the blocked pipeline) clears that.

`kvt restore --pipeline P` (step 4 of `pod_setup.sh`, and the start of every `kvt run`) restores the data pins the
plan names (pair pools / prompt sets, eval and scorer pins; all of `data/` only when a step body cannot name its files
without one), then what the DAG names: training outputs first, then eval / score rels, big files (maps) last, then the
resume state of unfinished steps. Hot files newer than their last push are kept. `kvt gc [--dry-run]` frees hot caches
no pending step needs.

Prerequisite, once per durable tree: the **data pins** under `<durable>/data/` (every step body reads them from hot;
`kvt restore` copies the pins the plan names). Without them `kvt restore --pipeline` / `kvt run` stop at
the first body that reads a pin. `ls /workspace/kvt/data` must list:

| pin | what | made by |
|---|---|---|
| `generic-selfstudy-v1` | stage-2 prompt contexts (1380 rows) | the legacy migration (`kvt migrate`, since removed; git history), from the legacy built rows |
| `generic-mix-v1` | stage-1 pool, Qwen3 tokenizer (240 docs; `-mistral-128b` / `-glm5.3` for the other pairs) | `python -m kvt.data.pool pin-units <export> --rule generic-mix-v1` then `python -m kvt.data.pool build generic-mix-v1 --rule generic-mix-v1 --cache-dir $HF_HUB_CACHE` (POOL agent) |
| `eval-raw` | raw benches (BAMBOO, LongBench v2, ZebraLogic / MATH-500 / BCB parquet, QMSum release, DevEval eval file + repos + constraints + punkt, BCB eval file, taskdata) | copy of `/workspace/lambda_OT/hf/kvt-raw` without `fineweb-long`, `domain`, `logiqa2` and the 4 unused `reason/` sources |
| `eval-hf-datasets` | datasets cache: HellaSwag, PIQA, ARC, QuALITY, ContractNLI / LongHealth parquet | copy of `/workspace/lambda_OT/hf/datasets` (no `*.lock`) |
| `qmsum-keyfacts` | `keyfacts_gemini-2.5-flash.json` (QMSum judge input) | copy of `/workspace/lambda_OT/kvt/reason/qmsum/` |
| `bcb-env` | `bcb_venv_freeze.txt`, `KEYS.json` (BCB scorer env + plotted lock) | copy of `/workspace/lambda_OT/kvt/bcb_env` |

The four plain copies have no `kvt` writer yet: on 2026-10-21 they were made on the dev pod by
`/root/ladder_ready/stage_pins.sh` (one serial rsync from `/workspace/lambda_OT` into a staging hot root, a
`MANIFEST.json` per pin with every file's size + sha256 and a provenance block, then the legacy migration and one
`kvt push`; see `scratchpads/cleanup/ladder_ready.md`). They are on `/workspace/kvt/data/` now; a NEW durable tree
copies them from there. Legacy answers / natives / results were NOT migrated for the ladder (fresh answer sets at cap
1024, fresh local-HF natives).

## Commands

On a fresh pod (as root, with `~/.openrouter_key` in place and agent forwarding for the GitHub key:
`ssh-add ~/.ssh/id_ed25519_github; ssh -A -p <PORT> -i ~/.ssh/id_ed25519 root@<IP>`):
```
git clone -b lily ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git /root/kvc   # or let pod_setup.sh clone
bash /root/kvc/scripts/pod_setup.sh configs/pipelines/archive/ladder-qwen1.7b.toml          # ladder
bash /root/kvc/scripts/pod_setup.sh configs/pipelines/archive/mistral.toml                  # Mistral
bash /root/kvc/scripts/pod_setup.sh configs/pipelines/archive/glm.toml                      # GLM
bash /root/kvc/scripts/pod_setup.sh configs/pipelines/archive/qwen8b-task.toml              # task maps + controls (after the ladder)
```
From the lead VM the same in one command: `bash scripts/pod.sh <pod> setup configs/pipelines/<p>.toml` (clone or
update + pod_setup.sh, foreground, agent forwarding).
`pod_setup.sh` builds the venv, downloads the pinned weights, restores what the DAG needs, builds the scorer envs,
prints the plan and starts the runner detached (`--no-run` stops before that). Log: `$KVT_HOT/_hot/runner.log`.
Each stage prints its seconds and the last line sums them. A scorer env is built once and stored as
`<durable>/envs/scorer-<env>-<lock>.tar.zst` (later pods extract it, lock verified); the eval token tables
(`<hot>/tokcache/*.json`) are durable and restored before the plan, so a new pod does not re-tokenize long evals.

Watching and stopping (on the pod, after `source /root/kvc/scripts/env.sh`):
```
python -m kvt run configs/pipelines/<p>.toml --plan      # the DAG, nothing runs
python -m kvt status configs/pipelines/<p>.toml          # runs/<p>/status.json: progress/ETA, failures, eval x arm, alerts
python -m kvt stop '*' --pause                           # stop the runner and every step, keep resume state
python -m kvt stop 'fit-*' --finalize                    # keep the best stage-2 checkpoint and finish now
python -m kvt run configs/pipelines/<p>.toml             # resume (each step resumes from its last checkpoint)
python -m kvt plot configs/pipelines/<p>.toml <plot> --phase screen   # draw one plot by hand (read-only)
```
From the lead VM (pods in `~/.config/kvt/pods`, runs in `~/.config/kvt/runs`, formats in the scripts' headers):
`python3 scripts/board.py [--watch 60] [--brief]` shows every run (the `kvt status` view of each); `--alerts --watch 300` prints only new alerts
(for a Monitor tool); `--html FILE` writes an auto-refreshing page. `bash scripts/pod.sh <pod> setup|deploy|up|stop|status|logs|plots`
drives one pod (`plots <p>` copies the exported or drawn PNGs to `~/kv_cache/final_plots/`). (`scripts/watch.sh` still works on the same status.json.)

### Plots

One plot kind. A `[[plots]]` entry names its pairs (each drawn on its own jobs' evals and arms) and which arm classes
to draw (`natives`, `generic` maps, `task` maps, `controls`, `qonly`; default `["natives", "generic"]`):
```
[[plots]]
name = "qwen-ladder"                     # runs/<p>/plots/qwen-ladder-<screen|full>.png + .json
pairs = ["qwen3-1.7b__qwen3-4b", "qwen3-1.7b__qwen3-8b", "qwen3-1.7b__qwen3-14b", "qwen3-1.7b__qwen3-32b"]
arms = ["natives", "generic"]            # optional; add "task", "controls", "qonly" to draw those
```
One pair = a pair plot; one source into several receivers = the receiver ladder; any other grouping (Mistral + GLM
side by side, the 4B-source pairs, ...) is another entry. Per eval: one hue per receiver (light = map, task maps `//`,
controls `xx`; solid = native), source natives white; sections = the dataset's input length (short / long context),
background = output length (green short, red long), a "reasoning on / off" label over each eval; evals with no rows
in the plotted pass are left out and named in the footer.

### Re-rendering plots with the current code (no evals re-run)

A plot step only reads results, scores and records; it never runs an eval. To redraw a pipeline's plots after a code
change, pull the code on a pod (`git -C /root/kvc pull`), then:
```
source /root/kvc/scripts/env.sh && cd /root/kvc
python -m kvt restore --pipeline configs/pipelines/<p>.toml    # only on a pod that did not run <p>: durable -> hot
python -m kvt plot configs/pipelines/<p>.toml [<plot>] --phase screen   # or --phase full; default every [[plots]]
python -m kvt plot configs/pipelines/<p>.toml [<plot>] --redraw         # re-render the PNG from its CSV (~1 s)
python -m kvt plot configs/pipelines/<p>.toml [<plot>] --export         # + copy PNG and CSV to <durable>/final_plots/
python -m kvt compare configs/pipelines/<p>.toml --evals 'ruler*' --base 'receiver native'   # means, paired diffs
```
`kvt plot` is read-only: no writer claim, no push; it draws over whatever results exist on hot (missing arms n/a) and
writes `runs/<p>/plots/<plot>-<phase>.png` + `.json` (every number, provenance) + `.csv` (the tidy table the PNG is
drawn from). A by-hand draw is not stamped as the plot step's output, so the runner still redraws it over finished
steps. `kvt compare` prints, per eval, n, mean [95% CI] per arm and the paired difference vs `--base` on the common
items (`*`: the CI excludes 0), from the same numbers as the plot. `kvt restore` copies everything the DAG names that
hot lacks (maps included, so it is slow the first time; it skips what is up to date).

### Choosing evals and passes (the way to iterate)

An eval is a DATASET (`configs/evals/*.toml`: bench, items, prompt, scorer, its `input` / `output` length tags) under
a THINKING mode (`off` / `on`, each dataset lists the modes it has); its id is `<dataset>@<mode>`, e.g. `quality@off`,
`quality@on`, `zebralogic@off` (Mistral's visible chain of thought). Three lines of the pipeline file decide what runs;
edit them and `kvt run <p> --replan`:
- `evals = [...]`: datasets, pinned evals (`"zebralogic@on"`) and suite names (`configs/evals/suites.toml`), expanded
  in order;
- `think = ["off"]` | `["on"]` | `["off", "on"]`: the thinking modes every unpinned dataset runs in (those it has; a
  dataset with none of them is an error). `--plan` refuses a mode the model cannot serve (Mistral never thinks,
  GLM-5.3 always does). Every job uses the pipeline's `evals` / `think` unless it sets its own;
- `pass = "screen" | "full"` (default `configs/globals.toml [runner] pass = "screen"`): `"screen"` = each eval's first
  `screen_n` items (default 100), scored and plotted (`runs/<p>/plots/*-screen.png`), then the runner exits;
  `"full"` = the screens AND every item (`*-full.png`).

A node's key depends only on its (eval, arm, n), never on the pass or the other evals, so nothing done is ever redone.
The qonly ("without context") arm runs only on long-input datasets (`input = "long"`: the long QA sets, DevEval, QMSum).

| step | edit | what `--replan` adds (Qwen ladder) |
|---|---|---|
| 1 | `evals = ["screen6"]`, `think = ["off"]`, `pass = "screen"` | the 6 evals' screens: 121 steps (answers, stats, fits, screens, scores, plots); nothing paid |
| 2 | `pass = "full"` | only the full nodes of those 6 evals: +243 steps (364 in all) |
| 3 | `evals = ["core13"]`, `pass = "screen"` | only the screens of the 7 new evals: +102 steps (223 planned; the 6 old screens are hits); 13 paid QMSum judge steps |
| 4 | `pass = "full"` | only the full nodes of the 7 new evals: +490 steps (713 planned); 26 paid judge steps in all |
| (5) | `think = ["off", "on"]`, `pass = "screen"`, then `"full"` | the thinking-on evals of the same datasets (HellaSwag / PIQA / ARC have none): +218 screen steps, then +905 full (1346 planned) |

A plot is redrawn whenever its set of input steps changes (new evals or arms), even if its old PNG exists. After the
first `kvt run` the plan is frozen in `runs/<p>/plan.json`; any such edit needs `--replan`.

### The Qwen ladder

Fresh pod (4x H200, or 8x H200 / B200 with `gpus = 8`; `/dev/shm` >= 150 GB, see Pods). From your own machine:
```
ssh-add ~/.ssh/id_ed25519_github                                    # GitHub key for the clone (agent forwarding)
scp -P <PORT> -i ~/.ssh/id_ed25519 ~/.openrouter_key root@<IP>:/root/.openrouter_key   # only QMSum (core13) pays
ssh -A -p <PORT> -i ~/.ssh/id_ed25519 root@<IP>
```
On the pod:
```
df -h /dev/shm                                         # >= 150 GB (5 Qwen checkpoints ≈ 125 GB live there)
hf auth login                                          # optional: Qwen3 is public, a token only lifts the rate limit
git clone -b lily ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git /root/kvc
bash /root/kvc/scripts/pod_setup.sh configs/pipelines/archive/ladder-qwen1.7b.toml
```
The committed file is step 2 (`evals = ["screen6"]`, `think = ["off"]`, `pass = "full"`): 4 answer sets (cap 1024,
fresh), 4 stats + fits, then arc@off / quality@off / longbench2@off / deveval@off / math500@off / zebralogic@on for
every arm (1.7B, 4 receivers, 4 maps; the 4 qonly arms on the long-input quality / longbench2 / deveval), first on
their first 100 items, then on every item, scored and plotted; 364 steps, nothing paid.

Next steps (3 and 4 of the table): edit `evals` / `pass` in `configs/pipelines/archive/ladder-qwen1.7b.toml` (commit it and
`git -C /root/kvc pull`, or edit on the pod), then
```
source /root/kvc/scripts/env.sh && cd /root/kvc
python -m kvt run configs/pipelines/archive/ladder-qwen1.7b.toml --plan                    # step counts + paid steps
setsid nohup python -m kvt run configs/pipelines/archive/ladder-qwen1.7b.toml --replan > $KVT_HOT/_hot/runner.log 2>&1 < /dev/null &
```
`~/.openrouter_key` must be in place before the qmsum score steps run. A new pod is fine too: `pod_setup.sh` restores
everything the earlier steps pushed; add `--takeover` only if the earlier pod died without releasing its claim.

## Choosing the layer band: the stage-1 nu sweep

On the pod (after `source /root/kvc/scripts/env.sh`; the data pins restored, e.g. by `kvt restore --pipeline P`):
```
python -m kvt fit --pair qwen3-1.7b__qwen3-8b --map sup1k --stage1-only --nu 2,4,8,16,28
```
- `--pair` names a pair and `--map` a `reldepth_ridge` recipe of `configs/recipes.toml`, resolved for that pair (any
  pair: Qwen, Mistral, GLM). Every stage-1 field but `nu` is the recipe's (lam, center, intercept, docs, stride); the
  command prints all of them first. `--nu` is any list of integers, each in [1, source layers] (no default).
- It needs no pipeline and no stage 2. The ν-free moments are computed once: the durable
  `stats/<pair>/<stats_key>/` artifact is used when it is on hot or durable (restored first), else captured and saved
  there (a later `kvt run` reuses it). Every ν is solved from those moments.
- One held-out pass over the select docs scores every ν with a single source prefill and a single receiver prefill
  per doc. The metrics are the canonical stage-1 held-out loss (the mean boundary NLL of the k rule,
  `kvt.methods.select_k`: map the source cache of [0, L-2), the receiver decodes token L-2, NLL of token L-1) and the
  pooled held-out NRMSE. With intercept `auto` (GLM index), each ν gets the same intercept choice as its own fit.
- Output, in `$KVT_HOT/stats/<pair>/<stats_key>/nu-sweep-<key>/`:
  - `table.json`: per ν the held-out NLL, NRMSE (pooled and per slot), solve seconds, intercept choice, map digest
    and stage-1 key, plus every fixed field;
  - `table.md`: the same table, also printed;
  - `knee.png`: NLL and NRMSE against ν.
  `kvt push` mirrors them to durable.
- Each ν's base map is also stored as the stage-1 resume unit of that recipe. After you set the chosen ν in the recipe
  (`stage1.nu` in its `override` in `configs/recipes.toml`, or a new recipe), its fit logs "stage 1 restored" and goes
  straight to stage 2.
- The command resumes per select doc after a crash (same ν list).
- Timing without data pins: `python -m kvt perf --pair P --map M --stage nu --nu 2,4,8,16 --n 8` (synthetic docs).

## Pods

| pipeline | GPUs | local disk (hot) | /dev/shm | host RAM | why |
|---|---|---|---|---|---|
| ladder-qwen1.7b | 8x H200 or 8x B200 (4x works, see the estimates; every step is 1 GPU) | >= 500 GB | **>= 150 GB** | >= 1 TB | weights in shm: 1.7B + 4B + 8B + 14B + 32B ≈ 125 GB (the 117 GB shm of the 1x H200 dev pod is too small for the 32B); 4 stage-1 moment files (tens of GB each) |
| mistral | **4x H200 minimum 3**, or 2x B300 (3x B200 at 180 GB; the layout follows the GPU memory) | >= 400 GB | >= 150 GB | >= 1 TB | the 128B is dequantized to bf16 (≈250 GB): it does NOT fit 1x H200; it is pipelined over 3 H200 / 2 B300 with the 3B + map on the first; FP8 checkpoint ≈130 GB in shm |
| glm | **8x H200**, or 7x B200 (180 GB) / 4x B300 (the layout follows the GPU memory) | **>= 1.5 TB** | small | **>= 1.5 TB** | GLM-5.3 is 753B FP8 (≈760 GB on disk, `hf_cache = "disk"`): it does NOT fit 1x H200; it is pipelined over the GPUs with GLM-4.7-Flash + map on the first; the teacher memo is sized from free memory |
| qwen8b-task | 8x H200 (1x works, ~6x longer) | >= 300 GB | >= 50 GB | >= 512 GB | 1.7B + 8B (+4B for its native bar) |

`gpus = "auto"` in the pipeline files: the scheduler uses every visible GPU (shard counts follow), and each step's GPU
count and placement derive from the GPUs' memory (`kvt.models.placement.pair_layout`: weights + the stage's KV working
set within 75% of each GPU; `kvt run --plan` lists every layout). Plan for another pod with
`kvt run <pipeline> --plan --gpus 2x288` (count x GB). For Mistral on 8x H200 that gives two 3-GPU eval slots and cuts
the eval phase about in half.

## Estimated wall-clock

From the measured rates of the clean code (docs/SPEEDUPS.md round 1, Qwen 1.7B→8B on 1x H200: stage-1 capture +
moments 2.82 s/32k doc, stage-2 5.02 s/step + 12.3 s per 100-doc held-out check every 5 steps ≈ 7.5 s/step, answers
669 tok/s at 8 rows, generation 420 tok/s at 8 items) and of the old code (docs/perf_baseline_old.md; the legacy 1017 /
1018 runs: s/step 4B 10.7, 14B 14.4, 32B 27.8 vs 8B 11.4; Mistral 55.8 s/step on 3x H200, early stop at 140; GLM
stage 1 55.8 s/doc, stage 2 ≈130 s/step, early stop at 290). Receiver sizes scale the 8B numbers by the legacy ratios.
Only the Qwen 1.7B→8B rates were measured with the new code; Mistral and GLM are old-code numbers with a guessed
1.2-1.5x, so treat them as ±50 %.

**ladder-qwen1.7b (8x H200)**: nothing migrated (fresh cap-1024 answer sets, fresh local-HF natives). The 4 answer
sets and 4 stats run side by side (8 GPUs), so step 1 is bound by the 32B chain answers -> fit -> map evals.

| stage | per receiver (4B / 8B / 14B / 32B) | notes |
|---|---|---|
| setup (venv, weights, restore) | 30-45 min | 125 GB of weights (14B / 32B from the Hub), ≈2 GB of data pins |
| answers (1380 rows, cap 1024) | 15-25 min / 0.5-1 h / 1-1.5 h / 1.5-2.5 h | 8B rate 669 tok/s at 8 rows, bigger receivers by the legacy size ratios |
| stats (200 + 32 docs) | 10 / 15 / 20 / 40 min | capture + moments, then the stride-1 held-out NRMSE; parallel with answers |
| fit (stage 2 to early stop) | 10 / 20 / 30 / 50 min | at the legacy stop steps 80 / ~150 / 195 / 165; the 640-step cap would be 4x |
| step 1: screen6 x 100 items, 13 arms | ≈6-10 GPU-h in all | natives start at once (no fit needed); zebralogic (thinking) and the 32B dominate |
| **step 1 total** | **≈3.5-5 h** wall, ≈20-30 GPU-h | 121 steps, nothing paid |
| steps 2-4: core13 every item (≈5,000 items per arm) | natives + qonly ≈12-16 GPU-h, maps ≈1 / 1.5 / 2 / 3 GPU-h | screened rows reused (the full pass extends them) |
| **steps 2-4 (after step 1)** | **≈3-5 h** wall, ≈20-25 GPU-h | QMSum judge paid (below) |

On **4x H200** the 4 answer sets still run side by side, but stats and the native screens queue behind them: step 1
≈5-7 h, steps 2-4 ≈6-9 h (≈11-16 h in all vs ≈7-10 h on 8x). On 1x H200 every step still fits (≈4-5x the 8x
wall-clock), but its /dev/shm must hold the 32B. 8x B200: same plan, expect ≈1.2-1.5x faster (not measured).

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
| answers, GLM-5.3 natives | run during the stats / fit | OpenRouter (Z.AI fp8), 0 GPUs: 1380 answer rows + the GLM-5.3 natives (10 evals x <= 200 items) |
| GLM-4.7-Flash natives | runs during the fit | OpenRouter (Venice fp8), 0 GPUs |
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
| ladder-qwen1.7b | once core13 is selected (steps 3-4): QMSum judge (Gemini 2.5 Flash) on 13 arms × 274 rows (qonly included: QMSum is long-input) (screen6 has no QMSum) | 3,562 judged rows ≈ 11M in / 5M out tokens | ≈$15-20 |
| mistral | QMSum judge, 3 arms × 274 | ≈800 rows | ≈$4 |
| glm | GLM-5.3 answer set (Z.AI fp8), GLM-5.3 natives (Z.AI fp8) and GLM-4.7-Flash natives (Venice fp8), 10 evals × ≤200 items each; QMSum judge on `qmsum@on` (3 arms × 200) | 1380 answers (≈6M in / 2M out) + 2 × 1781 native rows (≈30M in / 10M out) | ≈$30 for the answers + Flash natives, plus the GLM-5.3 natives (not priced here: check the Z.AI list price) |
| qwen8b-task | QMSum judge for the task map + 2 LoRA controls | ≈820 rows | ≈$4 |

`kvt run P --plan` ends with the step count per kind and the paid OpenRouter steps with their rows. The parity report
(`parity_n = 20` per GLM endpoint) is paid and is never planned; run it by hand (`kvt.gen.parity`) only when asked
for (SPEC section 7: it only reports).

## Legacy results

- The configs carry no legacy entries (user, 2026-10-21: the code starts afresh): no pair has legacy maps or legacy
  multi-provider backend sets, and every planned native / answer set is generated on the pair's backend. Old results
  stay untouched on `/workspace/lambda_OT`; reusable data is converted once by a standalone script outside kvt.
- New fits get new keys (`maps/<pair>/<run key>/`); nothing ever overwrites or deletes an old map or row.
- In plots, rows converted from the old tree are marked in the footer ("commit legacy", "GPU legacy", "<arm>: read
  from migrated files", plus a warning when an arm mixes legacy and new rows). A bar whose rows are all converted is
  labelled " (LEGACY)", one that mixes them " (part LEGACY)", and the plot JSON gives each bar
  `"legacy": "all" | "part" | "none"`.
