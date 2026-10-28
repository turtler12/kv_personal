# Running experiments

An experiment is one pipeline TOML (`configs/pipelines/<p>.toml`). The runner builds its DAG (answers / traces,
stats -> fit, natives, controls, evals, scores, plots), runs every step that is not done, and pushes results to
durable storage. Every step is keyed by its inputs, so re-running only adds what changed.

## The pipeline file

Minimal (`configs/pipelines/example.toml`):
```toml
evals = ["screen9"]
think = ["off"]

[[jobs]]
pair = "qwen3-1.7b__qwen3-8b"
maps = ["sup1k_tok"]
```

| field | default | meaning |
|---|---|---|
| `evals` | - (pipeline or job) | datasets, pinned ids `"<dataset>@<mode>"`, suites (`configs/evals/suites.toml`; canonical `screen9chat`: every eval chat-formatted, D49) |
| `think` | - (pipeline or job) | thinking modes for unpinned datasets: `["off"]`, `["on"]`, `["off", "on"]` |
| `pass` | `"screen"` (globals `[runner]`) | `"screen"` = first `screen_n` answered items; `"full"` = screens + `full_n` (500) |
| `screen_n` | 100 (globals `[runner]`) | screen size |
| `allow_paid` | false | needed for any OpenRouter step (answers / natives on an `openrouter:` backend, QMSum judge) |
| `gpus` | `"auto"` | every visible GPU |
| `retries`, `retry_backoff_s` | 3, `[60, 300, 900]` (globals) | step retries |
| `[speed]` | all `"auto"` | speed-only knobs (`kvt.config.schema.SpeedConfig`), never keyed; `allow_slow` = slow paths a step may take (strict otherwise, `docs/FASTPATHS.md`) |
| `[[jobs]] pair` | required | `configs/pairs/<src>__<rcv>.toml` |
| `maps`, `controls` | none | recipe names from `configs/recipes.toml` |
| `evals`, `think` | the pipeline's | per-job override |
| `arms` | both natives, every map / control, `qonly:receiver` | `native:source\|receiver\|<model>`, `qonly:<model>`, `map:<name\|glob>`, `control:<name\|glob>` |
| `natives` | the pair's | backend per native model, extra or overriding the pair's `backends.natives` (`"hf"`, `"openrouter:<endpoint>"`, `"vllm:<server>"`, `"auto"`, `"fastest"`) |
| `mapped`, `source_backend` | the pair's | mapped arms' decode / source prefill backend (`"hf"`, `"vllm:<server>"`, `"fastest"`) |
| `n`, `n_all` | `full_n` | answered items per eval id / dataset, or for all evals |
| `[[plots]] name, pairs` | one plot per pair | pairs drawn side by side (one source into several receivers = a ladder) |
| `arms` (plot) | `["natives", "generic", "qonly"]` when defaulted | also `task`, `controls` |
| `max_prefill`, `common` | none, false | only items with context <= L tokens; every bar on the items every arm has |

Inspect: `python -m kvt show pipelines <p>` (resolved config + plan), `python -m kvt list pipelines|pairs|evals|steps`.

## Driving a run (lead VM)

Registry: `~/.config/kvt/pods` (`<name> <ssh args...> [reserved=<owner>] [banned[=why]]` per line) and
`~/.config/kvt/runs` (`<pod> <pipeline.toml> <hot root> [checkout dir]  # <owner>: <note>`), read by `scripts/board.py`
and `scripts/pod.sh`.

Pod lease: `kvt up` / `kvt run` keep `<hot>/_hot/LEASE` (owner = `$KVT_OWNER`, which `pod.sh up` sets from the runs
line's owner; pipelines, checkout, pid, heartbeat, ETA) and remove it on exit. `pod.sh setup|deploy|up` refuse (exit
3) when a live kvt process runs from the target checkout or another owner's lease is live or < 5 min old (for `deploy`
and `setup --no-run`: a lease on that checkout only; another checkout stays free); a banned pod
refuses all but `status|logs|plots|wait`, a reserved one `setup|deploy|up|stop` by another owner. `--force` overrides.
```
scripts/pod.sh <pod> setup configs/pipelines/X.toml   # new pod: code + venv + weights + kvt up (scripts/pod_setup.sh)
scripts/pod.sh <pod> deploy [branch]                  # existing pod: fetch + fast-forward the checkout (default lily)
scripts/pod.sh <pod> up configs/pipelines/X.toml [Y.toml ...]   # start the runner detached (one runner, one DAG)
python3 scripts/board.py --watch 60                   # every run: progress, ETA, failures, GPUs, alerts
python3 scripts/board.py --alerts --watch 300         # only new alerts (for a Monitor tool); --html FILE: a page
scripts/pod.sh <pod> status configs/pipelines/X.toml  # kvt status on the pod
scripts/pod.sh <pod> logs X [step glob] [-n 200]      # runner log, or the newest log of a matching step
scripts/pod.sh <pod> wait X [--until done|GLOB] [--stall MIN] [--timeout S]   # blocks; exit 0 done, 1 a failed step,
                                                      # 3 runner dead/exited, 4 stalled, 124 timeout (+ the log tail)
scripts/pod.sh <pod> stop configs/pipelines/X.toml    # pause the runner; partial rows are pushed
scripts/pod.sh <pod> plots configs/pipelines/X.toml   # plots -> ~/kv_cache/final_plots/
```
To change evals, `n`, `pass` or maps: edit the TOML, commit, push, `pod.sh <pod> deploy`, `pod.sh <pod> up` again.
There are no flags: the runner always runs the current plan, adds only the new nodes and reuses everything done.
`up` after `stop` resumes on any pod (each step from its last checkpoint; durable state is restored first).

## On the pod (`cd /root/kvc && source scripts/env.sh`)
```
python -m kvt up P [P2 ...]             # runner detached, log $KVT_HOT/_hot/runner-<p>.log; returns once planned + claimed
python -m kvt run P [--only fit] [--match '<src>__<rcv>/*']   # foreground (part of) the DAG
python -m kvt run P --plan [--gpus 2x150]   # DAG, layouts, paid steps, what changed; runs nothing
python -m kvt status P [--json]         # reads runs/<p>/status.json (<1 s): steps, progress, ETA, eval x arm, alerts
python -m kvt stop P                    # pause the runner (default --pause); '*' = any runner; a step glob = those steps
python -m kvt stop 'fit-*' --finalize   # keep the best stage-2 checkpoint and finish now
python -m kvt compare P --phase screen [--evals 'ruler*'] [--arms ...] [--base 'receiver native']
python -m kvt plot P [plot] --phase screen [--redraw] [--export [DIR]]
python -m kvt score P --lenient         # format-lenient MATH-500 side scores of existing results (CPU); then kvt plot P
python -m kvt gc [--dry-run] [--compile-caches]   # free hot caches no pending step of any pipeline needs
```
* Several pipelines in one `up` / `run` share one runner and one DAG; a step they share runs once.
* `compare` and `plot` default to `--phase full`; pass `--phase screen` for screen results. Both are read-only (no
  claim, no push) over whatever results exist on hot; missing arms show n/a. `--redraw` re-renders the PNG from its
  CSV (~1 s); `--export` copies PNG + CSV to `<durable>/final_plots/`. Plot files: `runs/<p>/plots/<plot>-<phase>.png`
  + `.json` (every number) + `.csv`.
* `compare` prints per eval n, mean [95% CI] per arm and the paired difference vs `--base` (`*`: the CI excludes 0).
* MATH-500 bars get a light grey segment up to the format-lenient score (`<result>.scores/math500_lenient@v1.jsonl`:
  an unboxed final answer is verified too) when it is > 0.01 above the strict mean; strict scores are unchanged.
  The math500 score step writes it going forward; `kvt score P --lenient` back-fills existing results.

## Screen vs full
`pass = "screen"` (default) runs each eval's first 100 answered items per pair, scores and plots them, then the
runner exits. Stay at screen until the user asks for 500: then `pass = "full"` adds only the full nodes (a screen is a
prefix of the full set; keys depend on (eval, arm, n), never on the pass or the eval list).

## Choosing nu (stage-1 sweep)
```
python -m kvt fit --pair qwen3-1.7b__qwen3-8b --map sup1k_tok --nu 2,4,8,16
```
One moments pass (the durable stats artifact when it exists), every nu solved and scored on the select docs by the
held-out boundary NLL + NRMSE; output `$KVT_HOT/stats/<pair>/<stats_key>/nu-sweep-<key>/` (`table.md`, `table.json`,
`knee.png`). Resumable; each nu's solve is reused by a later fit of that nu. The user picks nu; set it in the recipe.
Timing without data: `python -m kvt perf --pair P --map M --stage nu --nu 2,4,8 --n 8`.

## Pods and GPUs
* `gpus = "auto"`: every visible GPU. Each step's GPU count, layout and TP degree are chosen from GPU memory
  (`docs/TP.md`); `--plan` lists them. Plan for another pod: `kvt run P --plan --gpus 2x150` (count x GB).
* A GPU holding > 2 GB that no step of this runner holds counts as busy. One runner per pod: share a pod by running
  all its pipelines in one `up`.
* `/dev/shm` must hold the weights of models with `hf_cache = "shm"` (all models of the job's pairs); large models
  (`hf_cache = "disk"`) go to `$KVT_HOT/_hot/weights`.

## Decoding on a vLLM server
A generation backend like `hf` / `openrouter`: `vllm:<server>` (a `configs/vllm.toml` entry). Rows keep the hf key
(the engine is `served` provenance), so a step resumes across backends.
* Once per receiver (real weights, before the server): `python -m kvt.gen.vllm heads --model <receiver>` stores its
  native head rows; mapped arms pack their prefixes without the receiver's weights.
* Once per pod session: `scripts/vllm_serve.sh start <server>` (vLLM venv `scripts/venv/install_vllm.sh`; ~5 min to
  /health; `status` / `stop`). The runner counts the server's GPU memory as its own.
* In the pipeline: `mapped = "vllm:<server>"` on a job (or `backends.mapped` / `backends.natives` on the pair). A
  mapped step loads only the source + map, builds each document's prefix into `/dev/shm`, and the server's
  `KvtInjectConnector` loads it; the receiver architecture needs a `kvt_vllm.arch` plugin (`mla_dsa` GLM-5.3,
  `gqa` Qwen3 / Hy3, `gemma4` Gemma-4-31B, `dsv4` DeepSeek-V4-Pro). Natives need no plugin (`backends.natives`); a
  step on a server takes no GPU of its own beyond the source + map, which sit beside it without tensor parallelism.
* A new model of a known cache family: its `configs/vllm.toml` entry (+ its HF `model_type` in the plugin's
  `model_types`), `heads`, then the gates (`kvt_vllm/gates/README.md`); a new family: one plugin module.
  Speed-only engine flags (MoE / attention backend, expert parallel) go in the entry's `engine_args`.
* `"fastest"` (pair `backends.mapped` / `source` / `natives`, job `mapped` / `source_backend` / `natives`) resolves at
  load, from configs alone, to the one `configs/vllm.toml` server of that model that fits the role (mapped: a
  `kvt_vllm.arch` plugin for the receiver's adapter kind; source: a capturing plugin on a TP 1 server; natives: any
  server), else `hf`; two fitting servers are an error (name one). Key-neutral (vLLM rows share the hf key); the
  server must be up when the step runs. Unlike `"auto"` (OpenRouter pin, else hf) it never picks OpenRouter. `kvt run
  P --plan` lists every generate-eval backend and `SLOWER:` hf ones `"fastest"` would move (also `kvt status` alerts).
  A source map that reads a slot the plugin does not capture still fails at its step (`check_map`).
* The cache is checked: a mapped step fails (`InjectionMissing`) when the server's `external_prefix_cache_hits_total`
  (`curl -s :<port>/metrics`) rose by less than `injection_min_ratio` (0.95) of its mapped prefix tokens, once after
  `inflight` replies and at the end. The plot flags a map near the receiver native on >= 3 evals (or above it).
* Exported prefixes (the source does not fit beside the server, e.g. V4-Flash beside `deepseek-v4-pro-b300`): the
  plan adds an `export` step before each such eval step (`--plan`: `export ... [<server> DOWN]`, `eval ...
  [<server> up]`, and a warning). The export loads the source + map alone (tensor parallel allowed) and a weightless
  receiver and writes every unfinished item's mapped-prefix file (the receiver plugin's `save`) to the server's
  `export_dir` (pod-local, default `$KVT_HOT/_hot/vllm_export/<server>/<result key>/`; refused up front when the
  plugin's `file_bytes` do not fit the disk; resumes per document). The eval step then loads no source and sends each
  request with its file; rows go to the same result file and keys; a file is deleted once its document's rows landed
  (a screen decode keeps the files the full pass's items still need). The runner never starts or stops a server: it
  holds exports while the server is up and decodes while it is down (`ALERT vLLM server X must be DOWN / UP ...`,
  shown only once no step needing the current state runs; until then `... keep it DOWN / UP until they finish`), and
  an export refuses a live server. Sequence on the pod: `kvt up` with the server stopped (exports run),
  `scripts/vllm_serve.sh start <server>` when the board shows the UP alert (the same runner then decodes). Exports of
  the screen and full passes run in the same server stop.
* Source prefill on vLLM too: `source_backend = "vllm:<server>"` on a job (or `backends.source` on the pair), a
  TP 1 server of the SOURCE (`glm4.7-flash-h200`). The mapped step then loads no source weights (map + embedding
  table only); per document it asks the server once (`max_tokens = 1`, `kvt_capture`), the connector writes the
  source's KV rows to the server's run dir after the prefill, and kvt maps them exactly as an HF capture
  (`kvt.gen.vllm_source.VllmSource`; DeepSeek-V4 captures only the rows its cache keeps, the sliding / state tails
  and block rows, which is all a mapped prefix reads). The step must run on the server's host. Same keys; rows record
  `served.source_engine`. Gate first: `kvt_vllm/gates/README.md` "Source prefill on vLLM".
* Exported prefixes (source and receiver servers each get the whole pod): `prefixes = "exported"` on a job (or
  `backends.prefixes` on the pair) of a vLLM-decoded mapped arm; also automatic when its HF source does not fit
  beside the server. The plan adds an `export` step per eval phase (`--plan`: `export ... [<server> DOWN]`, then
  `eval ... [<server> up]`; same step keys, result keys and plan diff). The export loads the source alone (HF, tensor
  parallel allowed, or its `source_backend` server, e.g. `glm4.7-flash-b300`; `deepseek-v4-flash-b300` for the
  DeepSeek-V4 pair, on GPU 0 of `deepseek-v4-pro-b300`) and writes each document's
  mapped-prefix file to a local store: the server's `export_dir`, else the larger free of `/dev/shm/kvt_export` and
  `$KVT_HOT/_hot/vllm_export` (never `/workspace`), read at run time. One batch fills the store (capped by
  `export_gb`); its log line gives the planned batches. The eval step loads no source, sends each request with its
  file and deletes it once its rows landed; leftovers go when the step ends, fails or stops (and at the next runner
  start), with the GB freed in the step log. Rows left for a later batch: the runner requeues export then decode.
  The runner switches the servers itself (`scripts/vllm_serve.sh stop|start`, stops before starts, never while a
  running step needs the current state); `server_switched` events record each switch's seconds; a server that does
  not come up fails the steps that need it. Smoke: `scripts/exportdec_smoke.sh`.
* Training rows from vLLM (map recipe `train_rows = "vllm"`, two-phase pairs with `stage1.states = "masked"`): the
  plan adds `capture` steps, CPU clients of the pair's servers (`backends.mapped` for the receiver, `backends.source`
  for the source): `targets` + `teacher` with the receiver's server up, then `sources` + `prefixes` with the source's,
  each with its estimated pod-local disk (`--plan`: `capture <role> ... [<server> up] disk ~N GB`). They fill the
  two-phase scratch stores and the teacher memo (`_hot/teacher/<receiver>/vllm-<server hash>/`); the stats step then
  sums the stored rows with no model loaded and the fit trains on the HF receiver, both `[<server> DOWN]`.
* Only stage 2's teacher from vLLM (`stage2.teacher = "vllm"`, any pair): one `capture teacher` step (the receiver's
  `backends.mapped` server up) after the stats step and before the fit (`[<server> DOWN]`); stats, stage 1 and the
  source prefixes stay HF, so the stats key is the HF recipe's. The fit reads the memo strictly (a miss raises).

## Storage

| where | what | durable? |
|---|---|---|
| `/workspace/kvt` (geesefs, `KVT_DURABLE`) | `data/` pins, `policy/` answer sets, `maps/`, `controls/`, `results/` + scores, `runs/<p>/` (plan, status, events, plots), `stats/*/*/record.json`, resume A/B slots, stage-1 bases (`resume/<owner>/<job>/stage1_{map.safetensors,record.json}`), `final_plots/`, `WRITERS/` claims | yes: the one durable root |
| `/root/kvt` (`KVT_HOT`) | every step writes here; the runner pushes durable paths as outputs land (partial rows every `push_every_s`, and on stop) | mirror |
| `/root/kvt/_hot` | venv, scorer envs, compile caches, teacher memos, tokcache, ledgers, runner logs | hot only |
| `/dev/shm/hf-hub`, `_hot/weights` | model weights | hot only (re-fetched) |
| `stats/<pair>/<key>/moments*`, moments resume slots | stage-1 fp64 sums | hot only (`push_stats = false`; recomputed) |

Restore (start of every run, or `kvt restore --pipeline P`) copies only what the plan needs: data pins, the run dir,
training outputs, results, big files last, then resume state; 4 parallel streams, hung reads retried. A hot file newer
than its last push is kept. A not-done fit whose stage-1 base is on hot after restore does not need its stats: the
stats step is skipped (a shared stats step only when every fit on it restores). A fit that then cannot load that base
and finds no moments drops the base record and fails; the runner re-plans the skipped stats and requeues the fit. Only one process pushes; never bulk-copy within `/workspace`.

## Troubleshooting
* **Step failed**: `kvt status P` shows the error line and log path; `pod.sh <pod> logs X <step glob>`. Python
  errors (ValueError, KeyError, ...) fail at once and block descendants (plots still draw); fix, deploy, `up`.
* **Plan error**: `kvt run P --plan` names it (data counted with another tokenizer, a paid step without
  `allow_paid`, a thinking mode the model cannot serve, a layout that does not fit the pod).
* **Claim held**: a pipeline is claimed by one pod (`WRITERS/<p>.json`); a stale claim is taken over automatically,
  `--takeover` takes a fresh one (only when that pod is gone).
* **Runner gone / status stale**: the board flags a status older than 2 min; `up` again resumes.
* **Disk full**: `kvt gc --dry-run`, then `kvt gc`; obsolete stats moments may be deleted.
