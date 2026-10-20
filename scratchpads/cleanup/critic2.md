C2 review of wave 1. The suite passes and nothing below fails a test, but item 1 changes the numbers of every GQA fit (Qwen, Mistral) relative to the old code.

**Suite:** one run of `pytest tests -q -x` finished with 900 passed, 21 skipped, 6 xfailed and rc=0 (log: /tmp/c2_suite.log). `ruff check kvt tests` is clean. All 6 xfails are strict ones in `tests/rope_audit/test_rope_audit.py`; they mark the codec limits from DECISIONS #24 R1/R2, which are not implemented yet.

Findings, most severe first:

1. **Numerics: GQA strips RoPE in bf16, the old code stripped in fp32 and rounded once.** At `kvt/models/gqa.py:468` the strip runs on bf16 keys with bf16 angles. The old capture and stage-2 paths did `strip_keys(key.float(), pos).to(bf16)` (`calibration.py:422`, `distill.py:1079/1100`; `rt_dtype` is bf16 at `decode.py:25`).
   - It reaches every Qwen and Mistral key feature: stage-1 moments, stage-2 source slots (`train/batching.py source_slots`), select_k and NRMSE. The rope audit measured 34% (Qwen) and 45% (Mistral) of elements differing on a 16k cache. ERNIE's interleaved path already runs in fp32.
   - Migrated moments would be extended with differently stripped features under an unchanged `MOMENTS_SCHEME`.
   - The goldens miss it because D's and C's goldens run in fp32.
   - Fix (DECISIONS #24 B1): `ks = self.codec.strip(ks.float(), pos).to(k.dtype)`, then regenerate the bit-exact rope goldens. Owner: A.

2. **DECISIONS #24 is otherwise unimplemented too, in the frozen files and the adapters.**
   - B2: `to_slots(..., positions=None)` is missing from `kvt/models/base.py:282` and from both adapters. Today's callers are safe only because `batching.source_slots` prefills right-padded and engines and evals prefill batch-1. Nothing enforces it.
   - R1: no rope-type allowlist in `kvt/models/rope.py:48-61`.
   - R2: `inv_freq` is not taken from the model's own rotary class.
   - R3: no `_rope_selfcheck` in either adapter.
   - R4/R5: no mrope / nested-params refusals; `rope_interleave` is not in GLM's RopeSpec.
   - The lead owns rope.py and base.py; A and B own the adapter parts. Must land before phase 3.

3. **DECISIONS #15 contradicts the old code (I confirm D's finding).**
   - Old `task_stage2` (`TraceKL`, docstring lines 1-40) puts loss only on the rows that predict the first `trace_tokens` trace tokens. The question rows run natively with no loss.
   - That set includes the LAST header token's row (it predicts trace[0]). So `loss_rows` must be `[q_len-1, q_len-1+T)`, not `[q_len, ...)`.
   - Fix: drop `supervise_question` as the "legacy" setting for traces, and have G build `loss_rows` with this off-by-one pinned by a test.
   - Until the `Example.loss_rows` field exists, `batching.py:50-58` works around it with `getattr`. This needs a user decision.

4. **Choice evals: the "batched options" speedup is a slowdown and an OOM risk.** At `kvt/evals/choice.py:52,59` every option re-inserts the whole prefix and re-runs `extend(tail)` in its own slot.
   - Long-QA letters have 4 single-token options, so this costs 4× the tail compute and 4× the full-prompt KV.
   - Estimated KV: about 34 GB for a 32k context on Qwen3-32B, about 47 GB for Mistral-128B, plus the prefix.
   - The old code took one boundary forward and read all letters from it.
   - Fix: when every option is one token, use `width=1`, insert and extend once, and score from the boundary logits. Otherwise compute the boundary once, then branch slots for the multi-token options. Owner: H.

5. **ERNIE-21B decode would CUDA-graph an MoE model.**
   - At `kvt/models/gqa.py:716`, `graphable` relies on tf5's `_can_compile_fullgraph`, which is True for `ernie4_5_moe`.
   - ERNIE-21B has `gpus = 1`, so `RingEngine` would compile it. The old code decoded MoE eagerly, and the ring docstring says "MoE expert loops do not".
   - Fix: add a `graphs: bool` field to `GqaFamily`, False for `ernie4_5_moe` until the pod smoke passes. Owner: A.
   - Separately, F's `_GraphedModel` swaps `state.model` without marking the KV buffers static, so capture may quietly fall back to plain compiled code (F's ifc #2). This needs a hook on `GqaDecodeState`.

6. **Speedups PLAN promised that are missing:**
   - **Item sharding across free GPUs:** `evals/run.py` and `generate.shard_items` support shards, but `kvt/pipeline/dag.py` never creates shard steps. The shard index needs to go into the step extent. Owners: J and phase 3.
   - **GLM 2 docs per forward:** `"auto"` resolves to 1 at `kvt/stats/capture.py:74`. Fix: auto should be 2 when docs have equal length and memory allows.
   - **Async next prefill:** not done; F's reason (attention-impl switch on a shared config) is sound. Flag to the user.
   - **Choice batched options:** see item 4.

7. **Duplicated logic across modules:**
   - **Free-memory probes, four times, in two styles:**
     - `stats/moments.py:271-299` (`/proc/meminfo` plus `mem_get_info`);
     - `train/teacher.py:116-135`;
     - `engine/padded.py kv_budget_bytes` (psutil);
     - `batching.resolve_speed`, which uses teacher's.
     - Fix: one `free_bytes(device)` helper in `kvt/models/placement.py`.
   - **Building a mapped cache** (`to_slots` → `SlotMap.apply` → `from_slots`) is re-done in `evals/arms.py MappedPrefix.build`, `methods/select_k.py:139-152` and `train/batching.student`, and will be again in the phase-3 rollout. Fix: one helper in `kvt/maps`.
   - **Think-marker string handling, four times, with inconsistent rules:**
     - `evals/generate.py:90` uses the FIRST `find`;
     - `evals/benches/extract.py:16` uses the last (`rfind`);
     - `scoring/common.py Reply.answer`;
     - `gen/openrouter.py:251 join_turn`.
     - DECISIONS #17 requires `ChatFormat.split_turn`, `strip_think` and `join_turn` on token ids. These must move into `chat.py` once the lead adds them.
   - **Thinking resolution in two places:** `gen/answers.py:57 thinking_of` and `evals/protocol.py:55 resolve_thinking`. DECISIONS #23 asks for ONE `resolve_thinking(requested, model, backend)`. Backend modes are checked nowhere, because the endpoint fields don't exist yet.
   - **`stop_loops` worked around twice:** F reads it with `getattr` (`engine/padded.py`), H subclasses as `EvalGenRequest` (`evals/generate.py:43`). Add `GenRequest.stop_loops` and delete both.
   - **Prompt assembly conflict:** `gen/answers.py:77 user_content` hard-codes "context\n\ninstruction". DECISIONS #16 gives this to `data/prompts.py` plus the prompt-set TOML (G). It will conflict, and it is a hidden constant.
   - **Same hash helper twice:** `_order(key, salt)` appears in `evals/benches/generation.py:50` and `reasoning.py:33`.
   - **Repeated prefill and mapping work:**
     - topk_ridge and rwridge pre-fill the held-out docs twice, once for NRMSE (diagnostic, `topk_ridge.py:45`, `rwridge.py:190`) and once in select_k.
     - select_k builds the mapped cache twice per (k, doc) (`select_k.py:139,150`); the old code did one decode with capture.

8. **Interface drift to settle before phase 3:**
   - `ModelAdapter.dtype` is not in the ABC. D reads `tgt.dtype` directly; H uses `getattr` (`evals/arms.py adapter_dtype`).
   - `Example.loss_rows` and `Example.source_prefix` (D's ifc).
   - `ChatFormat.split_turn`, `join_turn` and `strip_think`, plus the DECISIONS #23 endpoint fields `thinking_modes`, `reasoning_returned` and `effort`: none exist yet.
   - The `DecodeState` docstring wrongly says the MLA buffers live in `engine/padded.py` (B's ifc).
   - Agents changed their own stub signatures:
     - C: `MomentAccumulator.add`, `save_moments`, `ridge_from_moments(width=)`;
     - F: engine constructors, `parity_report`;
     - H: `resolve_arms`, `run_eval`;
     - I: `Scorer.score` needs `reply=`.
   - J's `step_key` hashes config fields, not the real output keys (deviates from SCHEMAS §2).
   - `harness_lock` is 12 hex characters, SCHEMAS says sha16.
   - select_k and NRMSE share one `ctx.ckpt` under names, but SCHEMAS lists separate `job_key` kinds `select_k` and `nrmse`. Pick one.

9. **Phase-3 wiring that will break if missed:**
   - `Stage2Context.teacher` must be built with `kvt.train.teacher.memo_for`.
   - Step bodies must write the resolved "auto" knobs to the ledger (from `Stage2Speed.record()`, the engine bucket plan, `moments_device`), or J's OOM halving does nothing.
   - New data pins must be declared and restored: `eval-raw`, `eval-hf-datasets`, the BCB parquet, `bcb-env`, `qmsum-keyfacts`.
   - Migrated DevEval score files need a computed lock (K).
   - Minor resume gap: student rollouts are saved only after the whole set is sampled (`kl_distill.py:76`), so a crash mid-rollout redoes all of them. Save them in chunks.

10. **Hidden constants still in code (DECISIONS #33, wave-1 files):**
    - `evals/benches/generation.py`: `QMSUM_MAX_TOKENS = 28000`, `QMSUM_EVAL`, and `LENGTH_RULE_HEAD = "<|im_start|>user\n"`, a Qwen chat literal outside `models/`.
    - `reasoning.py`: `ZEBRA_SIZES`, `MATH500_N`.
    - `options.py:191`: the `qwen3-kv-transfer-` namespace.
    - `gen/answers.py`: `REASK_EXTRA`, `REASK_ROUNDS`.
    - `reldepth_ridge.py:21`: `SOLVE_DTYPE`.
    - `kl_distill.py:122`: the held-out selection path chosen by `isinstance(TraceData)`.
    - `pipeline/dag.py:447` checks `trace_tokens + 64 <= budget_first`. The old rule was equality, and a larger budget changes which rows count as looped or dropped. Make it an equality check.
    - No AST or allowlist test exists yet.

11. **Model-name branches and env vars: clean.** No model-type or slot-name branches outside `kvt/models/`, and nothing new reads a `KVT_*` variable. The only env read is `OPENROUTER_API_KEY` (`gen/openrouter.py:68`), a credential. The model-family literal is the `LENGTH_RULE_HEAD` noted in item 10.

12. **Kept benches and suites: checked, no errors.**
    - full18, ladder, think_only, mistral13 (with `n_all = 200`, DevEval 500, QMSum 274) and ernie3 match the old scripts.
    - Budgets for math500/bcb (4096→16384) and zebralogic_cot (4096→8192) match `full_evals.sh`.
    - The traces budgets (1088 / 1024 / 512 / 4096) match each preset's `trace_tokens`.

13. **Decisions to flag to the user:**
    - **Smoke pipeline runs full phases.** J: `JobConfig.stop_after_screen` is missing from the schema, so `smoke.toml` runs full phases (500 QuALITY items per arm on the pod).
    - **Full-phase item set changed.** I: it is now "the first n items"; the old plots used the intersection of the natives' rows. This may break the bitwise plot gate.
    - **Absorbed decode on Flash.** B: GLM-4.7-Flash now decodes absorbed; the old code absorbed only on GLM-5.3. Float noise in new native rows.
    - **No early stop for looping answer rows.** F: answer sets and rollouts keep loops to the full budget, as before; evals stop loops early only through H's subclass.
    - **`fixed_best` uses `min_delta`.** D: the old fixed_best used a strict `<`. All presets set 0, so nothing differs today.
    - **No legacy fallback for thinking mismatches.** H: they are refused, and ERNIE runs no longer fall back to the plain turn.
    - **Mixed harness locks abort the plot.** I: the whole plot fails, not one group.