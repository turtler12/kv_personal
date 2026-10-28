# CLAUDE.md

KV-cache transfer: a SOURCE model prefills, a learned map turns its KV cache into the RECEIVER's, the receiver answers
without prefilling. Code `kvt/`, experiments `configs/`, CPU tests `tests/`. Onboarding `STARTUP.md`; driving runs
`docs/RUN.md`; recipe + decision log `docs/CANONICAL_RECIPE.md`; data pins `docs/DATA.md`.

## Rules
1. Every run-defining value is a config field; keys hash exactly what defines an artifact, so nothing done is redone.
   Never change a key or on-disk format silently: such a commit says `RE-KEY:` and why.
2. One knob per contrast; list what is held fixed. Same epochs when adding docs.
3. No default tokenizer / chat format: counts and renderings use the pair's own; chats always in the model's template.
4. Fair comparisons: identical items for all arms, paired 95% cluster-bootstrap CIs; n.s. = tie. Select
   hyperparameters (nu, checkpoints) on held-out generic val loss, never on evals.
5. Evals at n=100 (`pass = "screen"`, the default) until the user asks for 500 (`pass = "full"`).
6. Report, don't decide: results next to their baselines; the user makes go/no-go calls.
7. Never delete results, maps or data pins. Stats, resume state and caches are recomputable (`kvt gc`).
8. Check that limits are real (a scan window is not a dataset limit).
9. Docs and docstrings: short, current state only. Docstrings 1-2 lines, module docs <= 5 lines; no dates, decision
   ids or history in code/configs (history lives in `reports/` and the decision log).

## Driving a run (lead VM -> pod)
```
scripts/pod.sh h200 setup configs/pipelines/X.toml   # new pod: code + venv + weights + `kvt up` (resumes anything done)
scripts/pod.sh h200 deploy                            # existing pod: checkout -> origin/lily
scripts/pod.sh h200 up configs/pipelines/X.toml [Y.toml ...]   # one runner, one DAG for all of them
python3 scripts/board.py --watch 60                   # every registered run: progress, ETA, failures, GPUs, alerts
scripts/pod.sh h200 wait configs/pipelines/X.toml     # blocks until done; non-zero on a failure / dead runner / stall
scripts/pod.sh h200 stop configs/pipelines/X.toml     # pause; partial rows are pushed; `up` resumes on any pod
scripts/pod.sh h200 plots configs/pipelines/X.toml    # plots -> ~/kv_cache/final_plots/
scripts/vllm_serve.sh start <server>                  # on the pod, once per session, for backend "vllm:<server>"
```
* A pipeline TOML is the experiment (`configs/pipelines/example.toml`): jobs (pair, maps, evals) + optional plots;
  everything else has defaults. To change evals / pass / maps: edit, commit, push, `deploy`, `up` again. No flags.
* On the pod: `kvt status P` (<1 s table), `kvt compare P` (paired diffs vs a base arm), `kvt plot P --redraw`,
  `kvt run P --plan [--gpus 2x150]` (layouts, steps), `kvt gc --dry-run`.
* nu sweep: `kvt fit --pair P --map R --nu 2,4,8` (the user picks nu).
* GPUs: layouts are automatic per step (TP only when a step needs it or a lone fit can use idle GPUs); an OOM halves
  that step's memory and retries at once, then widens. Never pin `tensor_parallel` in configs.
* Registry files on the lead VM: `~/.config/kvt/pods` (`<name> <ssh args> [reserved=<owner>] [banned]`; paste a new
  pod's ssh line here) and `~/.config/kvt/runs` (`<pod> <pipeline> <hot root> <checkout>  # <owner>: <note>`), read by
  `board.py` / `pod.sh`. `pod.sh setup|deploy|up` refuse under a live runner on that checkout or another owner's fresh
  `_hot/LEASE` (`deploy`: on that checkout only; docs/RUN.md); `--force` only with that owner's OK.

## Storage
* `/workspace/kvt` (geesefs) is the one durable root: data pins, maps, results + scores, answers (`policy/`), runs,
  plots, env tarballs, stage-1 bases (`resume/<owner>/<job>/stage1_{map.safetensors,record.json}`), resume A/B slots.
  A fit whose stage-1 base restores skips its stats step. Steps write to local hot disk `/root/kvt`; the runner
  pushes as outputs land (partial rows every few minutes and on stop) and restores only what the plan needs, 4 streams
  with hang retries.
* Local only: weights (`/dev/shm/hf-hub`), venv, stats moments (+ their resume slots), teacher memos, compile caches.
* geesefs wedges under concurrent writers: one pusher only, no `/workspace -> /workspace` bulk copies.

## Many sessions / agents
* One runner per pod. Before using a pod, read the board; add your run to `~/.config/kvt/runs` with your session
  name; remove it when done. To share a pod, run all pipelines in one runner (`up a.toml b.toml`). Never stop or
  kill another session's runner or steps; `kvt stop <pipeline>` stops the whole runner; a step glob stops single
  steps.
* Code lives on `lily` only; never push `main`. Small fixes: commit straight to lily (`git pull --rebase` first; test
  with `scripts/podtest.sh <id> python -m pytest <paths> -n 16`). Bigger changes: a short-lived worktree outside the
  repo (`git worktree add ~/kvwp/<name> -b <name> lily`), rebase on lily, merge the same day, delete the branch.
  Pods get code only via `pod.sh deploy` (no tar/rsync of code).
* Coordinate by commits: a one-line SendMessage with the sha. Never SendMessage an agent inside a Workflow (it spawns
  a duplicate); on this 4-vCPU VM a Workflow runs only 2 agents at a time, so fan out with background Agents.
* Over ssh, `pgrep -f`/`pkill -f` match your own command line: use `kvt stop` and pids from `kvt status --json`.
* Time-box agent briefs; deliver the requested map -> evals -> plot before proposing contrasts.

## Lessons (rules that came from incidents)
* Data builds stream in seeded order with early exit; never scan or tokenize everything (`docs/DATA.md`).
* GPU fits are not bitwise reproducible: compare statistically, never by digest.
* A /workspace read can hang forever on one FUSE request: every durable read has a timeout + retry.
* A hung step: `kill -USR1 <rank pid>` prints its Python stacks into the step log (ptrace is blocked on pods).
* Qwen3.5 / 3.8 stage 2 needs fla 0.5.2 + tilelang 0.1.12 (`scripts/venv/install_deltanet.sh`, run by pod_setup): without
  them DeltaNet runs the torch fallback, ~3x slower per step and OOM at TP2.
* `kvt/scoring/workers/*` are byte-pinned into harness locks: never edit them.
* Thinking-off generate budgets >= 2048; raising a budget reuses rows that stopped (D50).
