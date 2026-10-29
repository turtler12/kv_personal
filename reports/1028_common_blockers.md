# 1028: common blockers across kvt sessions, and how to prevent them in code

**Sources:** four transcript reviews.
- **R1:** GLM/vLLM lead session, L1-12500.
- **R2:** the same lead session, L12500 to end, 10-26 to 10-28.
- **R3:** Hy session (Hy-1.8B → Hy3, B300).
- **R4:** reason4 eval-prep session.

**Code pointers:** from a read-only grep of `~/kvwp/vllmsrc` at `d31b4de9` (branch `r4nodoc`).

**Hour figures:** taken from the reviews, which estimated them. They are not measured. Ranking = total hours lost × number of sessions it hit.

**Where the code already has a fix:** the item says so ("in code now"). The prevention then covers only the gap that is left.

---

## Ranked common blockers

### 1. Slow kernel or engine paths ran silently for hours (R1, R2, R3), about 25-30 h
**Evidence:**
- **R1, Qwen3.5 DeltaNet:** without FLA+TileLang it ran the torch reference at 60-85 s/step, against 17.7 s/step with the fast kernels, and OOMed at step ~30. User: "why tf is 2B at TP2 so slow… did u code edits break stuff".
- **R1, Qwen3.8-27B decode:** it ran at width 1 ("the receiver decodes one row at a time"), 0.4 rows/min. User: "hurry up fix the decode sizing thing".
- **R2, GLM-5.3 map evals:** eager decode, explicit-mask prefill at about 5% of peak, dense MLA with an fp32 latent window, longest bucket first. Speed was 0.05 rows/min, with an ETA over 30 h, and "GPUs sit at about 250 W". User: "bro ETA on GLM why so slow".
- **R1/R2/R3, B300 sm_103:** `torch._grouped_mm` falls back to a per-expert loop, and cuDNN SDPA falls back. User: "why tf GLM 4.7 Flash run on slow fallback path".

**Root cause:**
- Fallbacks are logged at WARNING and the run carries on.
  - `kvt/models/kernels.py:decide()` logs `FALLBACK (...)`.
  - `kvt/models/gated_delta.py:_decide()` logs `torch reference`.
- No step reports its throughput while it runs. `kvt/engine/padded.py:475` writes the engine summary (rows, steps, mean occupancy) only when the engine finishes.
- Nothing compares measured throughput with what the hardware should deliver.

**Prevention:**
- **Strict fast-path mode by default.**
  - `kernels.decide()`/`record()` and `gated_delta._decide()` raise `SlowPathError` on any hot-path FALLBACK unless the step config has `allow_slow = ["<path>"]` or `KVT_ALLOW_FALLBACK=1` is set.
  - Every step writes `kernels.verdicts()` into its record and step log header (the "fast-path report"). `kvt status` shows a `SLOW` badge for any step with a fallback.
  - Effort: about 0.5 day. Value: very high. This would have stopped R1's FLA hours and the B300 MoE fallback within minutes.
- **Engine heartbeat line.** Every 60 s, `padded.py` and `gen/vllm.py` log rows done, rows/min, decode tok/s, mean decode width and slots. `status.py` gets an alert for `decode width 1 while N rows queued` and for `rows/min below the floor` (a per-model floor in `configs/models/*`, or 0.3× the last good run).
  - Effort: about 0.5 day. Value: high. R2's diagnosers said "The log has no engine stats".
- **Planner rule: new pair + long-context eval → n=5 timing probe first** (`kvt/pipeline/dag.py`), with the measured rows/min printed into the plan ETA. Effort: about 0.5 day. Value: medium.

### 2. Silent correctness bugs that produced believable numbers (R1, R2, R3), about 20 h plus wrong headline and plot numbers
**Evidence:**
- **R1: the stage-2 examples cache dropped `head`.**
  - The Qwen3.5 4B→27B, 2B→27B and Qwen3 maps trained without the chat head.
  - Ranks with mixed heads deadlocked in NCCL. This was first misread as an FLA hang ("It isn't FLA… my earlier explanation was wrong").
  - Cost: 6-8 GPU-h.
- **R2/R3: vLLM mapped arm decoded with no mapped cache.**
  - "Items 101–200 went through the vLLM server with no mapped cache … MRCR 0.89 against 0.40". The connector loaded 0 tokens across 17.8M prompt tokens.
  - 389 bad rows, about 5 h of reruns, and in R3 about 7.5 h of the Hy pod waiting.
- **R3: ARC options were mapped.** `arc_chat` used `split = "question"`, so the answer options went through the map. Mapped ARC read .425 against .585 for the 1.8B. With the options kept native it read .900. Cost: about 9 h of wrong conclusions.
- **R3: reasoning stored twice.** The loop count was inflated because each row stores the reasoning twice in its text field.

**Root cause:**
- A serialization format or protocol choice can drop or mis-route data without failing any check.
- Nothing compares results against the obvious sanity anchors:
  - map score ≈ receiver native means injection is missing;
  - all ranks should hold the same examples.

**In code now:**
- `kvt/fit.py` has `EXAMPLES_FORMAT = "kvt-examples-v2"` in the checkpoint key. Rank 0 builds the stage-2 data and `agree()` broadcasts it (`fit.py:461`).
- `kvt/gen/vllm.py:337` refuses a mapped request that has no prefix.
- `vllm.py:320` raises `prefix not injected whole`.
- `configs/evals/short.toml:62` still has `arc_chat` `split = "question"`. Its comment describes this as intended, which R3's finding contradicts.

**Prevention:**
- **Step-level injection postcondition** in the mapped vLLM step (`kvt/gen/vllm.py`, at the end of `run`):
  - Read `vllm:external_prefix_cache_hits_total`. The regex already exists in `kvt_vllm/gates/gqa_server.py:22`.
  - Compare it with the sum of prefix lengths. Fail the step if the ratio is below 0.95 (97% was observed when working).
  - Effort: about 2 h. Value: very high. It complements the per-request check.
- **"Map ≈ receiver native" alarm** in `kvt/analysis/plot.py`/`status.py`:
  - Flag any mapped cell within the receiver-native CI on 3 or more evals at once, or above the receiver native.
  - Flag any mapped cell below the source native (memory rule "beat the source").
  - Effort: about 3 h. Value: high.
- **Eval-registry test** (`tests/config/`):
  - Every multiple-choice or choice eval keeps its options and instruction outside the mapped span.
  - Exceptions need `mapped_options = true`, with the decision logged in `docs/CANONICAL_RECIPE.md` (CLAUDE.md rule 9 keeps decision ids out of configs).
  - Effort: about 1 h. Value: high.
- **Cache round-trip test:** every `Example` field survives write → read (`tests/stage2/`). Also a generic `tp.lockstep_check(tag, obj)` in `kvt/dist/group.py` that all-gathers a hash and raises `LockstepError`. Use it before the first collective in fit, export and decode.
  - Effort: about 3 h. Value: high, because it catches the rank-divergence class (see #5).
- **`row.answer_text()` accessor** in `kvt/evals/` for analysis code. Effort: about 1 h. Value: low to medium.

### 3. Shared pods with no lease: collisions and serial handoffs (R2, R3, R4), about 10 h
**Evidence:**
- **R3:** the Hy session waited 13:12→21:00 for the b300 while GLM debugged, and re-downloaded the Hy weights at each handover.
- **R4:** the reason4 session started a run on h200x2. GLM then "deployed my branch vllmsrc into /root/kvc on h200x2, under your runner … Your runner pid 6577 is no longer running". The user: "DO NOT USE THE 2xH200 anymore".
- **R2:** the pod passed GLM → Hy → GLM → Hy → reason4. GLM-5.3 weights were deleted for disk space and re-downloaded in about 20 min.

**Root cause:**
- `~/.config/kvt/runs` is advisory only.
- `pod.sh deploy` (`scripts/pod.sh`, the `deploy)` case) runs `git checkout; git merge --ff-only` with no check for a live runner on that checkout.
- Nothing records who owns a pod, until when, or whether it is banned.

**Prevention:**
- **Pod lease.**
  - `kvt up`/`kvt run` write `$KVT_HOT/_hot/LEASE` (session, pipeline, checkout, pid, heartbeat, ETA).
  - `pod.sh deploy|setup|up` read it over ssh and refuse when a live pid holds the target checkout or another session's lease is fresh. `--force` overrides.
  - `~/.config/kvt/pods` gets a `reserved=<session>` or `banned` field, which `pod.sh` and `board.py` honour.
  - Effort: about 0.5 day. Value: very high.
- **Disk-budget preflight:** when weights for another session's pipeline must be deleted to make room, `pod_setup.sh` prints that fact. Effort: about 1 h. Value: low to medium.

### 4. The slower backend was chosen while a faster one existed (R2, R3, R4), about 12 h
**Evidence:**
- **R2:** GLM-4.7-Flash natives ran on local HF at 0.1-0.24 rows/min, while OpenRouter Novita did 6.6/min. User: "why didnt use openrouter is it deprecated".
- **R3:** Hy3 mapped decode ran overnight on HF TP4 at 8-10 RULER items/min, against 41/min with the vLLM gqa plugin that was built later. User: "why GLM using HF, shld use vLLM no?"
- **R2:** six file-based `vllm_rounds` export→decode→ingest rounds took about 15 min each, the last for a single row. User: "why tf like one row take so long".
- **R4:** it is unknown whether reason4's 16k thinking-on mapped decodes route to vLLM.

**Root cause:**
- Backend choice is per arm in the configs.
- No validator compares that choice with what is available: endpoints in `configs/openrouter.toml`, servers in `configs/vllm.toml`.

**Prevention:**
- **Validator rule** in `kvt/config/validate.py` (`check_job`/`check_pipeline`):
  - A native arm on `hf` whose model has a pinned endpoint in `configs/openrouter.toml` is an error unless `hf_reason = "..."` is given.
  - A receiver of 100B or more (or MoE) decoding on `hf` while `configs/vllm.toml` has a server for it is also an error.
  - Effort: about 3 h. Value: high.
- **Retire `scripts/vllm_rounds.sh` and `vllm_rounds_all.sh`:** delete them, or have them exit 2 when a `vllm:<server>` for the model exists. Effort: about 15 min. Value: medium.
- **Onboarding checklist in the planner:** a new pair without a vLLM receiver plugin prints `receiver has no vLLM path: long evals on HF engine (slow)` as a plan WARNING that shows in `kvt status`. Effort: about 1 h. Value: medium.

### 5. GPU placement, TP co-location and multi-rank lockstep hangs (R1, R2, R3), about 8 h
**Evidence:**
- **R2/R3: source at TP4 beside the vLLM server.** The source ran on the server's own GPUs, its idle NCCL ranks spinning: "took up to 85% of each GPU's compute". Decode was about 8× slower (470 → 3,063 tok/s once fixed). About 1.5 h of server A/B tests went to the wrong layer. The build agent had already flagged that "the planner still sizes each vLLM mapped step as 4 GPUs".
- **R2: TP disk race.** Ranks 1-3 decided what to build by reading files rank 0 was writing, then diverged and hung NCCL. The CPU fake returned 50 on every rank, so the test missed it.
- **R1:**
  - Fixed TP4 layouts left GPUs idle for about 45 min. User: "this is a pipeline issue… Can u fix that in code!"
  - 9 evals piled onto one GPU on a pod that lacked the deployed spread fix.
  - E2B TP2 OOMed because the fp32 stage-1 map stayed on the GPU.
- **R2:** orphan TP ranks held GPUs 3 times after a pause, and an NCCL watchdog aborted while non-main ranks sat in `agree` during a long rank-0 decode.
- **R3:** the nu sweep OOMed because `kvt stop` takes about 1 min to free the GPUs.

**In code now:**
- `kvt/pipeline/dag.py:served_layout()` plans the source "beside" the server.
- The planner refuses TP beside a server (c8319962, 75bae7cc).
- Moldable fits exist.
- The runner kills process groups (`runner.py:885-894`).
- Idle-GPU alerts exist (`status.py:466,476`).

**Prevention:**
- **Generated plan tests:** for every `configs/pipelines/*.toml` with a `vllm:` arm, `tests/pipelines_ready/test_plans.py` asserts that the mapped step is TP1 and source-only. Effort: about 1 h. Value: high, because this fix had to be made twice.
- **Kill-then-verify:** after `killpg`, the runner waits until the step's GPUs read 0 MiB in `nvidia-smi` (up to 60 s, then alerts) before replanning. `kvt stop --wait` does the same. Effort: about 2 h. Value: medium.
- **`tp.lockstep_check` before collectives** (see #2). A rule that ranks other than rank 0 never read files rank 0 writes during a step; they `agree_obj` rank 0's listing. Enforce it with a guard test in `tests/guards/` that greps `Path(...).exists()` inside TP-active code paths in `kvt/dist`, `kvt/gen` and `kvt/fit.py`. Effort: about 3 h. Value: medium to high.
- **Long rank-0 waits always go through the heartbeat loop:** one `tp.wait_main(fn)` helper in `kvt/dist/group.py`, so no raw `agree` sits across a long decode. Effort: about 2 h. Value: medium.
- **Auto-remold when idle:** when the "GPUs idle while N ready steps wait" alert fires for over 2 min, the scheduler (`kvt/pipeline/scheduler.py`) re-molds the waiting fit instead of only alerting. Effort: about 0.5 day. Value: medium.

### 6. Results capped quietly: truncated item sets, tight budgets, retries not finished (R1, R3, R4), about 6 h plus wrong plots
**Evidence:**
- **R1: truncated item sets.**
  - `item lengths unknown here (ConnectionError): sized for 32768 tokens` led to Gemma LongBench v2 shipping at n=35 and n=91 in `final_plots`. User: "why some gemma ones longbench is like n<100".
  - Budgets were 256+512, 128 and 50 tokens, and 49-61% of LongBench v2 chat replies ran out of budget. User: "why tf is budget 256… shld alwy be 1024 or 2048".
- **R3: budget caps.**
  - ZebraLogic natives were capped at 8k: Hy3 .90→.99 at 16k.
  - In stage-2 answers, "66% of chat rows end inside reasoning at the 1,024 cap".
  - Steps reported done while their retry pass was missing.
- **R4:** ZebraLogic's budget lives in a different file from the other reason4 evals, so the user's "16384 flat" change would have missed it.

**In code now:**
- The notrunc fix (31265871): the `dag.py:484` warning now says "resizes to its items or fails, never skips".
- `steps.py:569-580` checks `out_of_budget` for the retry.

**Prevention:**
- **Budget floor in `kvt/config/validate.py`:** thinking-off generate `budget_first >= 2048`, and thinking-on `>= 16384` unless the eval sets `budget_reason`. Effort: about 1 h. Value: high.
- **Out-of-budget share as a first-class metric.**
  - The scorers already classify `out_of_budget` (`kvt/scoring/common.py:32`). Aggregate the share per arm into the score record and `status.json`.
  - Alert when it is above 5%. Fail the plot step when it is above 20% unless `allow_cut = true`.
  - Apply the same check to the stage-2 answer cap: the fit record stores the truncation share, and the fit refuses when it is above 10%.
  - Effort: about 0.5 day. Value: high.
- **Suite-level budget override:** a `[suites.<name>] budget_first=..., budget_retry=...` table in `configs/evals/suites.toml`. The plan prints the effective budget per eval. Effort: about 2 h. Value: medium.
- **`kvt plot --export final_plots` refuses `partial` or `pending` cells** without `--allow-partial` (`kvt/cli.py:443`, `kvt/analysis/plot.py:502`). Effort: about 1 h. Value: high.

### 7. Pod setup and environment drift on every new pod (R1, R2, R3, R4), about 6 h
**Evidence:**
- **GitHub access (R1, R2, R3):** host key missing, for both `github.com` and `ssh.github.com:443`. Agent forwarding was lost when work was backgrounded, and checkouts stayed on old lily.
- **Venv (R1, R3):**
  - FLA/TileLang were hand-installed and never locked.
  - The env artifact was stale for `uv.lock`, and `uv sync` hung on PyPI for about 14 min.
  - A Hatch direct-reference error broke the venv build.
- **Secrets (R1, R4):** no OpenRouter or HF secrets on the B300 or h200x2; they were copied by hand.
- **Weights (R2, R3):**
  - HF reported a download done at 114 of about 200 GB.
  - The GLM-4.7-Flash snapshot had no tokenizer files.
  - An experiment started on a 6.3 of 46 MB partial copy.
- **Test setup (R1, R2, R3):** no `pytest-xdist`, no `/root/kvc_test` seed, and `podtest` picked a dead pod from the first line of the pods file.
- **vLLM environment (R2):** vLLM refused `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and a stale `served.json` defeated the stale-pid check.

**In code now:**
- `scripts/venv/install_deltanet.sh` is called from `pod_setup.sh:113`.
- `kvt_vllm/serve.py:73` scrubs both alloc variables.
- `scripts/vllm_serve.sh:22` removes `served.json`.

**Gaps:**
- `pod_setup.sh:76-79` only WARNs on missing secrets.
- The DeltaNet install is piped through `tail -n 1` with no gate.
- There is no `ssh-keyscan` anywhere in `scripts/`.

**Prevention:**
- **`pod.sh <pod> doctor`, also run as the first stage of `pod_setup.sh`.** It fails in under 60 s on any of these:
  - GitHub known_hosts (keyscan both hosts) plus a `git ls-remote` test;
  - agent forwarding present;
  - the secrets the pipeline needs: OpenRouter if any `@openrouter` arm, HF if any gated pin. `pod.sh setup` pushes them from the VM's `~/.config/kvt/secrets` when they are missing;
  - the venv key matches the `uv.lock` hash, with no PyPI fallback unless `--allow-pypi`;
  - the Qwen3.5 probe prints `fast kernel` when the pipeline has a Qwen3.5 model (`scripts/q35_graph_check.py` already prints it);
  - xdist installed and the podtest seed present;
  - weights and tokenizer complete for every model in the pipeline (size against the Hub manifest).

  Effort: about 1 day. Value: very high, since it hit every session.
- **Env artifact refresh:** a CI or pre-push check that `scripts/venv/build_env_artifact.sh` ran for the current `uv.lock` hash. Effort: about 2 h. Value: medium.
- **Uploads write `.partial` and then rename** (`kvt/store/sync*`). Readers ignore `.partial`. Effort: about 2 h. Value: medium.
- **`podtest.sh` takes the pod by name, never the first line of the pods file.** Effort: about 15 min. Value: low to medium.

### 8. Watching runs: false alarms, silent monitors, dead runners unseen (R1, R2, R3, R4), about 4 h plus constant user attention
**Evidence:**
- **R1:**
  - "bro th etimeouts r so long", then "MAKE SURE UR STUFF DONT TIME OUT BRUH".
  - 13 blocked sleeps.
  - A missing `bc` killed a restart chain.
  - Elapsed time was misjudged because of the pod clock.
- **R2:** 17 false alarms. Their sources:
  - logs appended across attempts;
  - `failed` matched in the legend or in another pipeline's section;
  - ssh `exit 124` from detached launches;
  - a stale board after a runner restart.
- **R3:** the `! failed` legend false-matched twice, and a monitor stayed silent for 30 min because its filter matched nothing.
- **R4:** status.json was never written, so the monitor emitted nothing. The runner died at about 22:15 and nobody noticed until the user asked "Hows progress".

**In code now:** `kvt status --json` (`kvt/pipeline/status.py:658`). The legend `* running  ! failed  ~ not done` is still printed to stdout (`status.py:650-651`).

**Prevention:**
- **`kvt wait <pipeline> --until done|failed|step=<id>|idle [--stall 10m]`.**
  - It reads `status.json` plus runner pid liveness plus log mtime.
  - When a step fails or stalls, it prints the failing step's log tail and exits non-zero. It reports `RUNNER DEAD (pid N gone, log stale Xm)`.
  - Wrap it as `pod.sh <pod> wait ...`. Coreutils only on the remote side.
  - Effort: about 0.5 day. Value: very high, because every session hand-rolled grep monitors.
- **Structured events:** the runner and steps append `runs/<p>/events.jsonl` (`{ts, step, attempt, event: started|failed|oom|done}`). Use one log file per attempt (`<step>.a<k>.log`). Effort: about 0.5 day. Value: high.
- **Move the legend to stderr, or behind `--legend`.** `board.py --json --pipeline X`. Effort: about 30 min. Value: medium.
- **`pod.sh launch`:** `setsid nohup … </dev/null >log 2>&1 &`, which returns exit 0 immediately. Effort: about 30 min. Value: medium.

### 9. Restart and restore latency (R1, R4, R2), about 3-4 h
**Evidence:**
- **R1:**
  - 31 `kvt up` calls, each with more than 2 min of planning plus restore.
  - Restores took 15-20 min with GPUs idle; the serial copy ran at 14 MB/s.
  - Stage 1 recomputed on the B300.
- **R4:** the h200x2 runner restored about 150 GB of maps and weights before any step started, including 7 OpenRouter steps that need no weights. 16 min, zero rows.

**In code now:** 4-stream restore with a watchdog, and durable stage-1 bases (5146a3d9).

**Prevention:**
- **Lazy per-step restore** in `kvt/pipeline/runner.py:restore_pipeline()`:
  - Restore data pins and `runs/<p>/` first, then start steps that need no weights (OpenRouter, qonly, scoring) at once.
  - Each GPU step restores its own weights and maps before it launches.
  - Effort: about 1 day. Value: medium to high.
- **Plan in seconds:** cache `plan.json` keyed by config sha and pod shape, and re-plan only the changed steps. Profile `kvt run --plan` first. Effort: about 0.5-1 day. Value: medium, given how many restarts there are.
- **Prefer a warm pod:** `board.py` shows which pods already hold the pipeline's weights hot. Effort: about 2 h. Value: low to medium.

### 10. Paid providers: rate limits, refusals, length gates by character estimate (R1, R2, R3), about 3 h
**Evidence:**
- **R1:** OpenRouter/Crusoe 429s failed a step, and Z.AI was paced at 18 requests/min.
- **R2:** Novita returned a thinking-on reply with no reasoning field, which failed the whole batched step twice.
- **R3, GMICloud:**
  - Prompts over about 200k fail even though 262k is advertised.
  - The character-based gate let items over 200k through and wrongly dropped some MRCR items.
  - Items refused on every try failed steps 3 times in 20 min.
  - 4 refused answer rows blocked the stage-2 fit.

**In code now:** `df52866f` quarantines the missing-reasoning row with a 5% cap. D64 adds a real-token gate. Still present:
- `kvt/evals/lengths.py:261-263`: `ceil(chars / ep.chars_per_token)`;
- `configs/openrouter.toml:45,60`: `chars_per_token = 3.8`;
- `kvt/evals/benches/reason.py:2,39`: estimated buckets.

**Prevention:**
- **Real token counts for every context gate:** remove `chars_per_token` from `OpenRouterEndpoint` (`kvt/config/schema.py:287-293`) and from `lengths.py`. Bucket by the token tables. Effort: about 3 h. Value: medium.
- **Generic quarantine:** after N=3 deterministic provider failures across attempts, an item goes into `runs/<p>/refused.json`, applies to all arms of the pair, and shows as an open decision. The step fails only when the refused share is above 5%.
  - Implement it once in `kvt/gen/openrouter.py`/`kvt/gen/base.py`, not per provider.
  - The stage-2 fit accepts a missing-answer share up to the same cap and logs it.
  - Effort: about 0.5 day. Value: medium to high.

### 11. The plan cannot see the data: lengths, pins, gated sets, bucket fill (R1, R4), about 2-3 h plus one eval lost
**Evidence:**
- **R1:** lengths were unreachable, so sizing fell back to 32k (see #6).
- **R4:**
  - The plan printed `item lengths unknown here (FileNotFoundError)` and `tokenizer sharing unchecked (OSError)`, so bucket fill was checked with an ad hoc script.
  - The DocMath HF gate returned 403. It was found at 21:07, kept out of the questions put to the user at 21:28, and asked about only at 22:18. At run time it surfaced as `FileNotFoundError`.

**Prevention:**
- **`kvt run --plan --sizes`:** fetch only the pinned tokenizers and pins, then print a per-pair, per-bucket kept/skipped table. A bucket short of n is a plan ERROR.
- **Missing pins are plan errors:** a pin missing on durable is a plan ERROR that blocks the affected steps (`kvt/pipeline/dag.py`, where `UNKNOWN_LENGTHS` is raised at `dag.py:82/484`), not a runtime `FileNotFoundError`. The pin loaders are `kvt/evals/benches/sources.py:31` and `longctx.py:40`.
- **`kvt pins check`:** a HEAD request with the pod token against every pinned HF URL. Any 403 goes into the first question to the user.
- **Effort and value:** about 0.5 day; medium.

### 12. Test loop friction: lily is red, no xdist, no venv on the VM (R1, R3, R4), about 2 h
**Evidence:**
- **R3:**
  - `$KVT_HOT is not set` caused false failures.
  - `--lf` did nothing.
  - xdist was missing twice.
  - "The full suite exits non-zero on lily too."
- **R4:**
  - 13 failures were already failing on lily, among them `test_no_hidden_constants`, the think-marker and chat-token guards, and a Gemma `weight_gb` mismatch. A second `podtest.sh lilybase` run was needed to show this.
  - The VM had no pytest, so every test went through the b300 at about 1 min per round trip.

**Prevention:**
- **Make lily green:** fix the 13 tests or mark them xfail with a reason. Effort: about 0.5 day. Value: high.
- **`scripts/cputest.sh`:** sets temp `KVT_HOT`/`KVT_DURABLE` and the HF cache, and runs `-n auto`.
- **`podtest.sh --vs-base`:** prints only the tests that newly fail.
- **`podtest.sh --golden`:** copies the golden keys back to the VM.
- **Small CPU venv on the VM** (pytest, numpy, pyarrow) for `tests/config`, `tests/evals` and `tests/analysis`, plus `kvt config check`.
- **Effort and value for the tooling bullets:** about 0.5 day; medium.

### 13. Cross-session merge and ownership churn (R2, R3, R4), about 2-3 h
**Evidence:**
- **Decision-id collisions:** D54, D66-D68 and D81, plus 14 merge conflicts.
- **R4:** an unrequested `git merge --ff-only reason4 && git push origin lily`, after which the session deleted the branch.
- **R3:** an uncommitted merge was left behind at the end of the session.
- **Other:** workflow agents cannot be messaged (stop and relaunch only), and a rejected side probe drew "why so much random shit just use high/default/recommended effort??".

**Prevention:**
- **`pre-push` hook** in `~/kv_cache` that blocks `refs/heads/lily` unless `KVT_LILY_PUSH_OK=1` is set. Effort: about 30 min. Value: high, as a guard against an irreversible shared action.
- **Decision ids allocated at merge time** by a script (`scripts/next_decision.sh` reads `docs/CANONICAL_RECIPE.md` on origin/lily), or namespaced by branch (`D-hy3-12`). Effort: about 1 h. Value: medium.
- **Merge pair and model configs to lily as soon as they pass the gate,** config only (R4: the Hy config existed only on `hy3`). This is a process rule. Value: medium.

---

## (a) Slow paths and silent fallbacks that should become fast by default, or LOUD

| # | Path | Where in code | Today | Should be |
|---|---|---|---|---|
| 1 | Kernel fast-path verdicts (grouped_mm, SDPA/cuDNN, Triton, paged kernels) | `kvt/models/kernels.py:decide()` (L110-125), `record()` (L128-135); `kvt/models/paged.py:65` | `log.warning(... FALLBACK ...)` and continue | Raise unless `allow_slow`/`KVT_ALLOW_FALLBACK`; verdicts go into the step record and `kvt status` badge |
| 2 | DeltaNet backward torch reference | `kvt/models/gated_delta.py:_decide()` (L159-172) | WARNING `torch reference` | Raise on train/decode hot paths; `pod_setup.sh` gates on the `fast kernel` probe (`scripts/q35_graph_check.py:52`) |
| 3 | DeltaNet install | `scripts/pod_setup.sh:113` (`install_deltanet.sh ... \| tail -n 1`) | Output piped away, exit code lost | `set -o pipefail`; fail setup when a Qwen3.5 model is in the pipeline and the probe fails |
| 4 | Unknown item lengths: sized for the stage window | `kvt/pipeline/dag.py:82,484` (`UNKNOWN_LENGTHS`) | Plan WARNING; re-plan after restore | Plan ERROR in `--plan --sizes` mode; bucket-fill table |
| 5 | `tokenizer sharing unchecked (OSError)` | `kvt/pipeline/dag.py` (plan issues) | WARNING | ERROR when the pinned tokenizer is fetchable |
| 6 | Stats sized for the capture only | `kvt/pipeline/dag.py:691` | WARNING | Keep as a warning, but list it in the status "plan issues" panel |
| 7 | Engine bucket order | `kvt/engine/padded.py:85-119` (`plan_buckets`, "longest first"), `_open` (L502-) now shortest bucket | Fixed path shortest-first; docstring/other callers still longest-first | Shortest-first everywhere; drop the longest-first ordering, or test it |
| 8 | Engine stats only at the end | `kvt/engine/padded.py:475` | One summary line when finished | Line every 60 s (rows/min, tok/s, mean width); `status.py` alert on width 1 or below the floor |
| 9 | Mapped vLLM step injection | `kvt/gen/vllm.py:320,337`; counter regex in `kvt_vllm/gates/gqa_server.py:22` | Per-request checks (good) | Also a step-level `external_prefix_cache_hits_total` ratio ≥0.95 postcondition |
| 10 | Character-based length gates | `kvt/evals/lengths.py:261-263`; `kvt/config/schema.py:287-293`; `configs/openrouter.toml:45,60`; `kvt/evals/benches/reason.py:2,39` | Estimate | Real token tables everywhere; remove `chars_per_token` |
| 11 | Native arm on `hf` while an OpenRouter endpoint or vLLM server exists | `kvt/config/validate.py:check_job` (L133) / `check_pipeline` (L247) | Silent | Validation error unless `hf_reason` is given |
| 12 | File-based vLLM rounds | `scripts/vllm_rounds.sh`, `scripts/vllm_rounds_all.sh` | Still runnable | Delete, or exit 2 when a `vllm:<server>` exists |
| 13 | Missing secrets | `scripts/pod_setup.sh:76-79` | `WARNING: no ~/.openrouter_key` | Fail when the pipeline needs them; `pod.sh setup` pushes them from the VM |
| 14 | `uv sync` from PyPI when the env artifact is stale | `scripts/venv/restore_env.sh:61` ("uv sync applies the delta from slow PyPI"), `pod_setup.sh:92-109` | WARNING, then a slow sync (about 14 min) | Fail fast unless `--allow-pypi`; refresh the artifact on every `uv.lock` change |
| 15 | Ridge solve fallbacks (fp64, LU) | `kvt/methods/ridge.py:48-73`, counted in `fit.py:710` | Counted in the record | Fine as is; show a non-zero count in `kvt status` |
| 16 | Out-of-budget replies | `kvt/scoring/common.py:32`, `kvt/pipeline/steps.py:569-580` | Per-row outcome only | Per-arm share in the score record; alert above 5%, plot refusal above 20% |
| 17 | Partial cells exported to `final_plots` | `kvt/cli.py:443` (`--export`), `kvt/analysis/plot.py:502,821-840` | Hatched "partial k/N" | `--export` refuses partial or pending cells without `--allow-partial` |
| 18 | Blocking restore before any step | `kvt/pipeline/runner.py:restore_pipeline()` (L1038-) | Everything restored before the first launch | Restore lazily per step; steps that need no weights start at once |
| 19 | `pod.sh deploy` under a live runner | `scripts/pod.sh` `deploy)` case | Resets the checkout silently | Refuses when a live pid or lease holds the checkout |
| 20 | Kill without verifying | `kvt/pipeline/runner.py:885-894` (`killpg`), L1347 | Signal, then move on | Wait for 0 MiB on the step's GPUs; alert if orphans remain |
| 21 | Status legend on stdout | `kvt/pipeline/status.py:650-651` | Matches `failed` greps | Move to stderr, or behind `--legend` |

## (b) Top 5 fixes to implement first

1. **Strict fast-path mode plus an engine heartbeat line.**
   - `kernels.py`/`gated_delta.py` raise on fallback unless allowed.
   - Every step writes its fast-path verdicts into the record.
   - The engine logs rows/min and decode width every 60 s, and `status.py` alerts on width 1 or below the floor.
   - Covers blocker #1, the largest at about 25-30 h. Effort: about 1 day.
2. **Correctness anchors for mapped arms.**
   - Step-level injection-ratio postcondition in `kvt/gen/vllm.py`.
   - "Map ≈ receiver native" and "map < source native" flags in `plot.py`/`status.py`.
   - Eval-registry test that keeps options outside the mapped span (and review `arc_chat` `split = "question"`).
   - `tp.lockstep_check` plus the `Example` round-trip test.
   - Covers #2 and part of #5. Effort: about 1 day.
3. **Pod lease plus a deploy guard plus a lily pre-push hook.**
   - `LEASE` written by `kvt up`.
   - `pod.sh deploy|setup|up` refuse on a live foreign runner.
   - A `reserved`/`banned` field in `~/.config/kvt/pods`.
   - A `pre-push` hook on `refs/heads/lily`.
   - Covers #3 and #13. Effort: about 0.5 day.
4. **`pod.sh doctor`, run as the first stage of `pod_setup.sh`:** known_hosts, agent forwarding, secrets pushed from the VM, venv key against the `uv.lock` hash with no PyPI fallback, the `fast kernel` probe, weights and tokenizer complete, xdist and the podtest seed. Covers #7. Effort: about 1 day.
5. **`kvt wait` plus structured `events.jsonl`, one log per attempt, legend moved to stderr:** reports a dead runner and stalls, and prints the log tail on failure. Covers #8 and the dead runner in R4. Effort: about 1 day.

**Next tier**, cheap and high value:
- validator rules for budget floors and hf-vs-OpenRouter/vLLM backend choice (#4, #6), about 0.5 day;
- `final_plots` refuses partial cells (#6), about 1 h;
- generated TP1 plan tests for `vllm:` pipelines (#5), about 1 h;
- make lily's suite green (#12), about 0.5 day.

## Added 09:15 (phase 3)
* **Misleading progress tok/s.** `Progress.add` (kvt/evals/run.py) counts tokens only when a row finishes, so a
  concurrent-decode step reads "110 tok/s" while it decodes ~38 rows at ~950 tok/s. That nearly triggered a
  pointless restart. Fix: report decoded tokens/s from the engine, plus the slot count, at warning level in the step log.
* **Mapped Qwen3.8 gsminf rows mostly burn the 16k budget.** Of the first 60 rows: 29 hit 16384 with thinking never
  closed and no loop detected, often copying the problem text; 20 were cut as loops; 11 closed thinking. This is a quality signal
  (map output), not speed. Compare with GLM map gsminf .093.
* **Mapped-prefix build is CPU-bound (top post-reason4 speed item).** `kvt/evals/run.py` loads the receiver as
  `layout_only(model, "cpu")`, so every mapped range is joined and saved on the host with 8 OMP threads
  (`cpu_threads = 8 * gpus`, `kvt/pipeline/dag.py` `_gpus_res`). Gemma mapped arm, 10:10-10:19: 6.5 docs/min is the
  ceiling, one thread at 100% plus 7 at ~70%, the source GPU busy ~25%, server 8102 with spare KV and 0 waiting. Fix: put
  the receiver rows on the source GPU when its free memory covers the prefix (host only when it shares a GPU with
  the server, the Hy3 128k OOM case), and size OMP threads to the host. Needs a GPU A/B (rows identical up to float
  noise) and a review. Expected gain 1.3-2x on mapped evals.
* **Two shm caps, one estimate.** `shm_gb` caps *estimated* prefix bytes (`length * bytes_per_token`); at 64 it held
  the producer idle. At 160 it is no longer binding (106 GB used). Size it for the server's KV and the
  inflight rows, and log at warning level when the producer waits for room.
* **Hy3 mapped prefix build is map-apply bound.** Hy map longreason at 11:30: the producer thread is in
  `kvt/maps/artifact.py` `apply` via `bridge.map_chunked` (USR1 stacks), one core at 100%, server 8101 at 2-4 running
  and 15% KV, files consumed faster than built (~28 GB per prefix). The shm_gb 96->200 raise was right but not
  sufficient. The source + map run on GPU 0 (15 GB), which the TP4 Hy3 server also decodes on at 100%, so the build
  is time-sliced with the decode. Fix candidates: a TP2/TP3 server leaving one GPU to the producer, larger map
  chunks / batched apply across layers, and overlapping the build of doc i+1 with the save of doc i. Measure
  per-chunk apply time first.
  Measured 11:37-11:39 (file mtimes): 108k-token prefix ~71 s, 25k ~8 s, 5k ~4.5 s, so build time is quadratic in
  length. That is the source prefill attention (27 x 4096-token forwards over a growing cache), time-sliced with the TP4
  decode on GPU 0. The map, D2H copy, join and save total <= ~10 s. `build_chunk` cannot help: `BUILD_RANGE = 4096` is a code
  constant in kvt/evals/arms.py. Real fix: a server layout that leaves the producer its own GPU.
* **A mapped step gives up on a server that is still starting.** dsv4-smoke 15:10: the eval step's `_connect`
  (kvt/gen/vllm.py; `attempts` = 4 with backoff up to 30 s, ~1 min total) failed with "connection refused" while
  deepseek-v4-pro-b300 was still loading (~5+ min for 806 GB at TP4). Fix: while `served.json` / the server pid shows
  the server starting, wait up to a load timeout, logging every minute, and fail only if the process dies.
* **Stage-1 held-out pass is launch-bound beside a big resident map** (H200, Qwen3.5-4B -> Qwen3.8-27B, 1029). It runs
  >3 min/doc with one CPU thread at 100% and the GPU at 0-10%. Stacks sit in `gqa._causal_attention` SDPA calls inside
  `nrmse.heldout_pass` -> `Lookup.pieces`. `capture_chunk([src, tgt], ..., held=...)` sizes ONE chunk for both models
  from the memory left after the 27B receiver + a 39.5 GiB resident map, so a 32k doc becomes many tiny forwards.
  Fix: log the chunk; capture source and receiver in separate passes, each with its own chunk; or score held-out on a
  bf16 map. Workaround for experiments: KVT_HELDOUT_DOCS caps the pass.
