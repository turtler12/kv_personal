1. **The GLM routing claim in §2.2 is wrong.** The design says `rope_k <- (rope_k, latent)` and `latent <- (rope_k, latent)`. The code says otherwise (`kvt/glm5_map.py:203-213` `x_index`, `:258` `solve_base`): the key (rope_k) map reads only the band's key features, and the value (latent) map reads only the band's latent features. Only `index` reads both, and it reads them slot-major: all band keys, then all band latents. That is not interleaved per layer.
   - Fix: freeze `routing(mla_dsa) = {rope_k:(rope_k,), latent:(latent,), index:(rope_k, latent)}` in phase 1. Index `SlotLayerMap.inputs` must keep the order `((s1,rope_k)…(sν,rope_k),(s1,latent)…(sν,latent))`.
   - The feature group stays the joint `{rope_k, latent}` because index co-reads them.
   - Add a CPU test: a migrated `Glm5Map` and `SlotMap.apply` agree on random inputs.

2. **`attn_calib` cannot run on `train/loop.py`.** HeteroFold trains layer by layer, in memory-sized layer groups (`attn_calib.py:592` `_layer_groups`). It snapshots (B, G) every `es_eval_every` per-layer steps. Afterwards it scores the whole map at s = 0, every, 2·every… and picks the best (`_early_stop_select`, `:426-466`). The generic step loop does none of this.
   - Fix: keep a dedicated per-layer-group loop and post-hoc snapshot selection in `methods/attn_calib.py`. Share only `PatienceTracker`, the held-out e2e KL evaluator and `Checkpoint`.
   - Its resume unit is (layer group, per-layer step) plus the snapshot set.

3. **The `kvlingo-task` preset is wrong, and "n from task_splits size" is invalid.** Across the ten `sweeps/1013_task_*_kvlingo.json`:
   - stage-1 `n_train` differs from stage-2 `n_train`: quality 209 vs 1280, contractnli 478 vs 1280, math500 7398 vs 1280, deveval 209 vs 454;
   - `n_select`, `n_heldout`, `continuation` and `trace_tokens` vary per bench (512 qmsum, 4096 bcb and math500);
   - `base.scan_limit` is 0, but the preset inherits 160000 from `kvlingo`.

   Fix: generate one explicit preset (or override block) per task from each JSON, with no derivation, as rule 1 requires. Add a phase-1 round-trip test per bench.

4. **Trace generation is not "eval(native:receiver, task split, full)", and trace artifacts are missing.** Traces are native rows on `<bench>_task_{train,val}` (`task_stage2.py:73-98`):
   - `max_new = trace_tokens + TRACE_MAX_NEW_MARGIN`, or `nothink_budget` for thinking-off benches;
   - no out-of-budget retry, seed 0;
   - thinking per bench (`<b>_task_*` is registered twice: on at `reason_benches:693-705`, off at `:807`);
   - looped rows are dropped, and a missing trace is an error.

   The `ResultRow` schema lacks `looped`, `think_closed`, `context_tokens` and `sampler`. Migration omits traces entirely: the 1013 8B traces, `policy_answers/<M>/task-zebralogic/`, and the sft_small gold and 8b_filt targets behind the FT bars.
   - Fix: add a `traces` protocol to `EvalSpec` (budget rule, no retry, thinking flag), add those fields to `ResultRow`, and add trace and target migration rows plus a verifier that the old `load_trace_items` and the new `data/examples` give equal ids.

5. **Recolor on MLA contradicts your decision.** You said "HeteroFold/Recolor need an adapter capability (attention output)… MLA fails fast". The design lets `recolor` run on MLA by default (Q5).
   - Fix: set `Recolor.requires = ATTENTION_OUTPUT` (or a declared `RECOLOR` capability) so that MLA fails at `--plan`. Keep Q5 as a question about relaxing it, not as the default.

6. **"seq_prefix on EVERY sequence" will double the start tokens.**
   - The MISTRAL3 chat head already starts with `<s>` (`chat.py:126`).
   - The GLM5 head already starts with `[gMASK]<sop>` (`chat.py:198`).
   - Mistral's tokenizer (`mistral3.py:427-452`) prepends `<s>` through a `TemplateProcessing` post-processor whenever `add_special_tokens=True`.

   Fix: define `seq_prefix` as applying only to raw (non-chat) sequences, meaning stage-1 docs and choice-mode raw prompts. Chat formats own their start tokens. Use `add_special_tokens=False` everywhere, with one "exactly one start sequence" guard shared by stage 1, stage 2 and eval.

7. **"bf16 apply reproduces today's bits" is false.** Today's eval applies per-head stacked weights with `einsum("bhsf,hfd->bhsd")` (`mapper.py:1273-1306`). One concatenated `[d_in, heads·hd]` GEMM accumulates differently in bf16, so the planned "bf16 apply identical bits" check will fail.
   - Fix: either have `SlotMap.apply` reshape W to `[G or heads, d_in, hd]` and use the same einsum, or drop the bitwise claim and verify to float tolerance. The bitwise plot gate is unaffected, because it uses migrated rows.

8. **The answer-set seed rule does not match the legacy rows.** Legacy streams are `item_seed(0, str(i))`, where `i` is the position in the `[train(1280)…, heldout(100)…]` list (`distill.py:2003-2031`, `item_keys`). That is not the corpus row id, and held-out rows 0–99 had keys 1280–1379.
   - Fix: define the header seed key as the legacy fit index, with the mapping written explicitly. Otherwise "extend" on a migrated set mixes two seed rules.

9. **Several "frozen" interfaces exist only as names.** These are named but not specified:
   - `DecodeState`, `PrefixProvider`, `ForwardOut`, `AttnProbe`, `CaptureSet`, `TeacherMemo`, `Stage2Data`, `StudentOut`/`TeacherOut`, `ResultRow` fields;
   - the control-checkpoint format;
   - the stats safetensors schema, the answer-set header and row schema, and the score-file schema.

   Without them, the B/F work (static MLA decode state vs `engine/padded`), the H/F work (mapped-prefix provider) and K (every on-disk format) collide.
   - Fix: phase 1 delivers concrete dataclasses and on-disk schemas for all of these, plus contract tests.

10. **Ownership conflicts and hidden dependencies in phase 2:**
    - `configs/evals.toml` is a phase-1 (read-only) file, yet agent H edits its entries. Give the file to H, or split it into `configs/evals/*.toml`.
    - E (controls, attn_calib) depends on D's `train/loop.py` and held-out evaluator. Schedule E after D, or move the loop into phase 1.
    - G (`TraceData` examples) depends on H's task-split loaders.
    - K depends on the C, F and I formats (see item 9).
    - `tests/golden/` is shared by A, C, G, I and K. Use `tests/golden/<agent>/`.
    - Dependency additions (httpx, math_verify, rouge-score, ruff) would touch the phase-1 `pyproject.toml` and `uv.lock`. Freeze them in phase 1.

11. **`~/kvt_ref` cannot be imported next to the new code.** Both packages are named `kvt`.
    - Golden captures and verifiers must run the old code in a separate process (`PYTHONPATH=~/kvt_ref`, cwd outside the repo), dump fixtures, and compare in-process.
    - The old Qwen/Mistral code needs the tf 4.57 venv, which phase 3 deletes on HPC and which does not exist on the pod.
    - Fix: build a throwaway tf 4.57 venv on the pod in phase 4 from the start, not only as a fallback. State the subprocess pattern in the ground rules.

12. **Some phase-2 CPU tests cannot run on HPC.**
    - B's "fp8_grad wrapper = autograd on small fp8 linears" needs the Triton CUDA fine-grained FP8 kernel, which has no CPU path. Move it to a pod smoke; CPU contract tests use a bf16 tiny GlmMoeDsa.
    - H's and G's "equal old loaders/builders" tests need datasets and pools. HPC has only QuALITY, contract-nli, ptb-longhealth, the Qwen 0.6B/1.7B/8B and ERNIE-0.3B checkpoints, and the kvt-raw cache. Ship small pod-generated fixture slices instead.

13. **The Qwen3-1.7B tokenizer is a hidden data dependency for every pair.** It is used by `reason_benches._ctx_tokens_ok` (`:426-436`, 24k filters at `:493` and `:553`), `benchmarks/longbench2.py:79` (kept), `taskdata.py:465`, and the selfstudy `prefix_tokens` row selection. Mistral and GLM item sets are therefore defined by Qwen token counts.
    - Fix: add a declared `filter_tokenizer = qwen3-1.7b` pin to `evals.toml` and the data manifest, and have `pod_setup` always fetch it.

14. **Short-QA mapped arms use the `full` split.** Rows without context only have the "full" arm (`evaluate_benchmark.py:701-710`), and the CLI default is `both`. The readers list `full` as dead.
    - Fix: keep `split ∈ {ctx, full}`, set it explicitly per eval in `evals.toml` (hellaswag, piqa, arc = full), and include it in the result key.

15. **Durable leases on geesefs with a single push stream are unsafe.**
    - Heartbeats (60 s, stale after 10 min) are written only by the push thread. During a 16–50 GB moments push they starve, so a second pod could falsely take over.
    - geesefs gives no O_EXCL or fcntl guarantees.
    - Growing JSONLs can change during the copy, so the sidecar sha can mismatch.

    Fix: enforce one active pod per durable tree. Check `WRITER` at start, with a manual `--takeover`, and drop the shared-step durable leases (this answers Q9). Push from a local snapshot: copy, hash, then upload.

16. **Per-layer losses are not capability-gated.** `LossConfig.attn_map`, `attn_out` and `hidden` rely on `PerLayerCapture` hooks, and `attn_map` forces eager attention probabilities (`distill.py:554-575`). On MLA+DSA (GLM-5.3) this is undefined and would run out of memory.
    - Fix: add a capability (e.g. `ATTENTION_PROBS`), or have `check_capabilities` reject the attn_* losses on `MlaDsaAdapter`.

17. **The local 8B map file is not loadable.** I read the header of `weights/G2n8sup1k.safetensors`: `__metadata__` is empty, so there is no `artifact_json`. `load_mapper_artifact` would raise "missing artifact_json metadata", and the band and source-layer information is missing.
    - Fix: migrate from the `/workspace/.../v2_sup1k` copy plus its `.json` record, and check its digest against the `mapper_digest` in the 8B rows. Q1/Q4 should not treat the local file as authoritative.

18. **GLM moments migration is not a "tensor rename".**
    - The legacy layout is one joint G, interleaved per source layer as [key|value], with C columns ordered per target layer [key, value, index?] and `yy` stored as a diagonal only.
    - Features are rounded to bf16 before the fp64 accumulation.

    Fix: a converter that permutes and splits into the `FeatureGroup`/`GroupMoments` layout. Capture must apply the same bf16 rounding so migrated moments can be extended, and the CPU test should run on a synthetic Glm5 `Moments`.

19. **Streaming capture memory is unvalidated.** Old Qwen/Mistral accumulated moments from captures with no model resident. The new design holds both models plus fp64 moments at once:
    - 1.7B→32B: about 43 GB of moments, 64 GB of receiver and the 32k prefill on one H200;
    - Mistral GPU0: about 50 GB of moments, about 57 GB of receiver share and 7.7 GB of source.

    Fix: add a `moments_device` speed knob (another GPU or host, auto-sized), and check peak stage-1 memory on 32B and Mistral in the S4 smoke.

20. **Missing artifacts and environment variables.**
    - The table has no control checkpoints (FT/LoRA weights: path, digest, durable). Add `controls/<pair>/<key>/`.
    - The durable data list omits the eval dataset caches, the DevEval repos and nltk punkt, and the BCB env refs used by the harnesses.
    - `kvt weights` is used by `pod_setup` but missing from the CLI list.
    - `HF_HUB_CACHE` cannot be both `/dev/shm` and `/root/hf-hub` in one process. Give each model its own cache dir in `ModelSpec`.
    - `env.sh` is missing the OpenRouter key path, `HF_TOKEN`, a pinned `PYTORCH_CUDA_ALLOC_CONF` (the `sync_all` workaround exists because of expandable segments), and Triton/inductor caches on local disk.

21. **Scorer and judge identity.**
    - BCB's legacy scorer key includes an env hash (`bcb-score-v1+env-31ee2bc7f098`, `plot_1013_p1.py:127`), and the design drops env from the version. Fix: record the harness lock hash per score row and refuse mixed hashes within a plotted set.
    - The QMSum judge never pinned a provider; it only recorded one per row (`qmsum_score.py:168-175`). Migrated judge scores are probably mixed-provider, and the new `ServedDrift` would reject them. Decide the judge pin and how legacy judge scores are treated.
    - Keep the BCB `/nonexistent_path` hack in the harness step.

22. **OpenRouter rate limits are per endpoint and cross-process.** Scheduler concurrency tokens do not enforce requests per minute across step subprocesses (ten native evals plus the judge).
    - Fix: a hot-disk fcntl spacing limiter shared by every step (as in `or_native.rate_wait`), with `rpm` per endpoint in `openrouter.toml`.

23. **The OpenRouter prompt-id assertion will trip.** Local prompts are encoded piecewise: `encode(head+ctx) + encode(question+tail)` (`reason.py:200-219`), and ERNIE uses a whole-turn special case. A provider tokenizes the whole turn, so ids can differ at the boundary.
    - Fix: for natives, compare and record the `prompt_tokens` count instead of hard-asserting ids. Keep the strict re-encode assertion only for answer sets built from whole-turn text.

24. **ERNIE is underspecified.** No pair TOML is shown, and these details are unstated:
    - MoE eager decode, 2→4 KV heads, no thinking toggle (which suite?), a head containing `<|begin_of_sentence|>`, and the whole-turn tokenization quirk;
    - "6 plots of record" while 7 are listed, and ERNIE has no plot script, only report numbers.

    Fix: enumerate the plots of record by file and command, and write the ERNIE suite.

25. **Mistral details are missing.**
    - Needs a per-pair eval n override (math500/bcb = 200) and an explicit suite without the long `_think` evals.
    - `ministral-3B` must use the receiver's template, chat `mistral3` (`chat.py:120-124`: every arm uses the 128B template). Otherwise "chat follows the decoding model" silently changes the 3B natives.
    - Weight key prefixes differ: `language_model.model.*` vs `model.language_model.*`.
    - The per-tensor FP8 scale means the streaming dequant loader stays.
    - The Mistral rcs can be rebuilt on HPC now: 1017 rc with `base.context_len = 31500` asserts `f6d4a0544319`, then ν16 + `bos` asserts `fdbb2bdf6ef3` (`tools/mistral1018_pod/mk_runconfigs.sh`). No need to wait for phase 4.

26. **"RoPE convention is read from the HF config" is false.** The convention is keyed by `model_type` (`arch._ROPE_BY_MODEL_TYPE`: ernie4_5 is interleaved), and GLM works only because the half-split strip inverts the de-interleaved write (`glm5_map.py:5-9`).
    - Fix: put an explicit per-slot RoPE convention in `ModelSpec` or the adapter (index slot separate), and have the contract tests use tiny ERNIE and GLM fixtures.

27. **Counts are wrong, and one pair question is open.** "configs/models (8 models)" should be 12 (Qwen 0.6/1.7/4/8/14/32, ministral-3B, mistral-128B, ERNIE 0.3/21B, GLM-4.7-Flash, GLM-5.3); S5 uses 0.6B. The Qwen ladder alone needs 4 pair TOMLs, so "the 4 pair TOMLs" undercounts. **Question for you:** are the 4B-source ladder pairs (4B→8B/14B/32B were fitted) first-class?

28. **The test plan conflicts with "be FAST, do not over-test" and your memory note "GPU smoke over CPU exactness".**
    - Drop the tf 4.57 ministral3 golden capture; the old `test_mistral3` already matched tf 5.6.2, and S2 covers it.
    - Replace fp64 1e-10 map checks with float tolerance.
    - S4: one kill on GLM, with Qwen stage-2 resume only.
    - Fold the S5 method smokes into one 2-doc run.

29. **Decisions taken as defaults that should be flagged:**
    - Phase 0 proceeds with the Q1 "move" default; it should block on your answer.
    - `screen_n = 100` for GLM, where the old run used 200.
    - `heldout_source` is dropped, but it is an on-policy knob, which you said to keep.
    - The harness `.sh` files go beyond "3 tiny shell scripts".
    - "natives scheduled first" in the DAG text contradicts the critical-path ordering and your stated DAG order.
    - The stage-1 corpus of the generic `ridge`/`heterofold`/`rwridge` presets is unspecified; the old runs used FineWeb, which is being dropped.

30. **Q2's "scp a tarball" option breaks the repo rule.** CLAUDE.md says "never sync code machine↔machine". Push the `backup/pre-cleanup-20261019` tag and `lily` (never main) instead.

31. **One variable at a time.** New HEAD fits (tf5, padded batching, streaming capture, new apply path) compared with migrated legacy arms differ in several knobs at once.
    - Fix: the plot footer lists code commit, tf and torch per arm and warns on mixed sources. Any new-vs-legacy contrast either re-runs the baseline under HEAD or declares the extra changes.

32. **The bitwise gate adds heavy `/workspace` I/O.** The old collector globbing the legacy roots on geesefs competes with migration and the weight downloads.
    - Fix: run the collector over the hot copies that migration already pulled. Chance lines and captions are outside the gate, so check them by eye.

33. **Small items.**
    - "`sup1k_nu16` re-solves in minutes" ignores GLM's stride-1 NRMSE re-prefill of 32 docs × 2 intercept variants, which is about an hour.
    - `TraceData` must carry per-bench `trace_tokens` (see item 3).
    - The MLP adapter's activation must be recorded in the `SlotMap` format.