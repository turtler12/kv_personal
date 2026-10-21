**Ministral-3-3B → Mistral-Medium-3.5-128B (1018): read-only report for the planner**

I read all of `kvt/mistral3.py`, every file in `tools/mistral1018_pod/` (22 files), `tools/mistral_smoke.py`, `tools/plot_1018_mistral.py`, `tools/compare_maps_1018.py`, `scratchpads/1018_nonqwen_state.md` and `reports/1018_nonqwen_generic.md` (§2–2.4). I also read the Mistral hooks in registry, chat, calibration, runconfig, decode, distill, reason, evaluate_benchmark and arch, and compared the kit against `tools/receiver1017_pod/` and the GLM snapshot (`snapshot/glm5-1018-20261019:pod_snapshots/glm1018/root/`).

## 1. Model facts

| | ministral-3B (source) | mistral-128B (receiver) |
|---|---|---|
| Checkpoint | `mistralai/Ministral-3-3B-Instruct-2512-BF16` @ b6d637be (`kvt/registry.py:70-73`) | `mistralai/Mistral-Medium-3.5-128B` @ 22b2b868 (`registry.py:74-77`) |
| Architecture | `Mistral3ForConditionalGeneration` (Pixtral vision + text); `text_config.model_type = "ministral3"` | same |
| Layers × KV heads × head_dim | 26 × 8 × 128 | 88 × 8 × 128 |
| RoPE | theta 1e6, half-split; YaRN factor 16, original max 16,384, attention_scaling 1.000 | theta 1e6, half-split; YaRN factor 64, original max 4,096, attention_scaling 1.416 (the key strip divides by s²) |
| Query scaling | Llama-4 query scaling after RoPE, β = 0.1, so queries change but cached K/V do not | β = 0, so the code takes the plain `MistralAttention.forward` (`mistral3.py:113-116`) |
| Weights | bf16, tied embeddings | FP8 e4m3 with a per-tensor `weight_scale_inv`, dequantized to bf16 at load (about 250 GB); `activation_scale` dropped |
| Attention / vision | Full attention per the report. `sliding_window` is passed through from the config if present (`mistral3.py:52`). The vision tower and projector are skipped at load (`_SKIP`, `mistral3.py:47`) | same |
| Tokenizer | Both models use the 128B's `tokenizer.json` (131,072 ids) as a `PreTrainedTokenizerFast`, with `<s>` prepended by a `TemplateProcessing` post-processor (`mistral3.py:427-452`). The 3B's own file only renames ids 34-37 | same |
| Memory tables | `MODEL_BYTES` 7.7e9, `KV_BYTES_PER_TOKEN` 106,496 (`kvt/reason.py:556-557`) | 250e9, 360,448 |

- **Map size.** ν 8 has source features of 8 layers × 8 heads × 128 = 8,192, mapped to 1,024 per target layer: 1.48B parameters (88 × 2 matrices). ν 16 is 2.95B. The map is fp32 at training time.
- **Stage-1 context is 31,500, not 32,768.** With the Mistral tokenizer only 215 of the 240 generic-mix docs reach 32,768 tokens. Shortening the context keeps the same doc set and order. This is a declared shape change (report §2).

## 2. Model-specific code (file:line)

**`kvt/mistral3.py`, 452 lines, one module doing six jobs:**
- **Config translation:** `text_config_dict`, `mistral_config` (:60-89). Maps `ministral3` to a 4.57 `MistralConfig`, with `llama_4_scaling_beta`, `llama_4_original_max` and `kvt_family` added as attributes.
- **Attention class:** `_attention_class` / `Ministral3Attention` (:100-150) and `ministral3_classes` (:156-172). It re-classes each layer's `self_attn`; no new parameters.
- **Model build:** `build_model` on the meta device (:175-194).
- **Placement (actually universal):**
  - `receiver_devices` (:198-212) reads `KVT_RECEIVER_GPUS`; otherwise a `cuda` device means every visible GPU.
  - `receiver_device_map` (:215-237) splits layers by count. GPU0 takes `KVT_RECEIVER_GPU0_SHARE` (default 0.6) of a full share. Embeddings and rotary go on the first device, norm and lm_head on the last.
  - `module_device` (:240).
- **Weight streaming:** `remap_key` (:252), `dequantize_fp8` (:262), `load_weights` (:299-360). Tensors are streamed one at a time through `safe_open` and dequantized on the destination device.
- **Finishing:** `_finish` (:363) builds the rotary on dev0, ties lm_head, then runs accelerate `dispatch_model`.
- **Download:** `snapshot_path` (:385) excludes `consolidated*`.
- **Entry point:** `load_ministral3` (:395-423).
  - **Hard-coded:** `multi = spec.model_id.startswith("mistralai/Mistral-Medium")` (:411). Only the 128B is spread over GPUs; the 3B stays on `device`.
  - It forces `cfg._attn_implementation = "sdpa"` (:416).
- **Tokenizer:** `load_tokenizer` (:427).
- **Tests:** `tests/kvt/test_mistral3.py` compares against transformers 5.6.2 run in a separate interpreter (`KVT_TF5_PYTHON`, default `/home/xiaoqingsun004/kv-venv5/bin/python`).
- **Simplification available:** the module exists only because the repo pins `transformers==4.57.3` (`research/kv-transfer/pyproject.toml:17`). Transformers 5.x ships `ministral3` natively (the docstring says so, :8). GLM-5 already needs 5.x (a separate venv), so moving to one 5.x venv would remove most of this file. Only FP8→bf16 dequant and the vision-skip loading might remain, if 5.x cannot do those itself.

**Registry, `kvt/registry.py`:**
- :66-77 pins and expected shapes.
- :94 `CUSTOM_LOADERS = {"ministral-3B": "mistral3", "mistral-128B": "mistral3", "glm4.7-flash": "glm5", "glm5.3": "glm5"}`.
- :197-200 `load_tokenizer` special-cases mistral3 only. `local_files_only` is read from `HF_HUB_OFFLINE`, which is inconsistent with `load_model`, where it is an argument.
- :230-235 `load_model` dispatches by string through an if-chain. This is the natural point for a `ModelAdapter` registry.

**Chat, `kvt/chat.py`:**
- :120-136 `MISTRAL3` format: the receiver's template, empty system prompt, `{"reasoning_effort": "none"}`, `requires_bos=True`. The head carries `<s>` as text, so encoding uses `add_special_tokens=False`.
- :227 `_MODEL_TYPES` maps `"mistral"` to mistral3. **This is a bug for future pairs:** any plain Mistral/Llama-style model whose config says `mistral` would get the Mistral-3 template. It exists because `mistral_config` produces a `MistralConfig`.
- :230-231 model-id prefixes.
- :262-298 `check_bos`.
- :341-342 `for_tokenizer` detects the family by `[INST]` + `[SYSTEM_PROMPT]`.

**BOS handling: three separate mechanisms for one property ("this family uses `<s>` at position 0 as its attention sink"):**
1. **Eval prompts.** `ChatFormat.requires_bos` plus `check_bos` is a guard, not an auto-fix. Raw letters/text rows must be run with `evaluate-benchmark --bos` (`kvt/cli.py:122-125`, :168 for timing). That flag writes separate cache names `<bench>[_abcd]_bos` (`evaluate_benchmark.py:75-110`, :200-210) and `tools/native_eval.py --bos`.
2. **Stage-1 docs.** `BaseFit.bos` (`kvt/runconfig.py:62-64`, hashed only when True, :317-323) maps to `CalibrationSpec.bos` (`kvt/calibration.py:62-64`, :91-92). `_prepend_bos` (:227-252) builds `[bos] + content[:L-1]`, keeps eligibility unchanged, refuses chat_wrap or a GLM start-token family, and logs "BOS guard OK".
3. **Stage-2 prompts.** `kvt/reasoning_corpus.py:167` asserts exactly one `<s>`, which comes from the chat head.

This matters for results:
- ν 8 without BOS had base held-out KL 5.55.
- ν 16 + BOS had base KL **0.257**.
- Letters QuALITY without BOS sat at chance (.254); with BOS it reached .670.

Left in its non-default state, BOS is a correctness hazard: the guard catches the eval path, but nothing forces `base.bos=True` for a BOS family. ERNIE's stage-1 docs also had no BOS ("noted, not rerun", report §2.3).

**Multi-GPU receiver hooks (generic code, Mistral motivated them):**
- `kvt/decode.py:192-243`: `decoder_layers`, `_hook_device`, `layer_device(s)` read accelerate hook execution devices; `is_multi_device`.
- `kvt/distill.py:874-879`: `DocObjective.cache_devs` places each mapped layer on its target layer's device. :1035-1037 moves the mapped K/V there.
- `kvt/arm.py:138`: `bridge_cache` does the same per-layer placement.
- `kvt/reason.py:393-420`: the ring decode allocates layer i's StaticCache on its device and decodes eagerly, with no CUDA graph across devices.
- `kvt/reason.py:558-577`: `MODEL_GPUS = {"mistral-128B": 3, "glm5.3": 7}` with a `KVT_MODEL_GPUS` override. `model_gpus()` feeds `auto_batch` (:585-600) and **is recorded in the result key** (`settings["gpus"]`, :822-824), as is `batch` (:890). :938-943 refuses a run whose actual placement differs from `model_gpus`.
- `kvt/evaluate_benchmark.py:168-173`, :567-570: `_Clock(all_devices=n_gpus>1)` syncs every visible GPU, and the latency key gets `gpus` (:557).

**Other Mistral-driven special cases:**
- `kvt/reason_benches.py:146-169`: the `zebralogic_cot` bench was created for the 1018 Mistral protocol (the 3B has no thinking toggle).
- `kvt/arch.py:43-46`: documentation-only entries (`mistral` and `ministral3` are both half-split, which is the default).
- `kvt/modeling.py:316-322`: `infer_model_shape` falls back to `text_config`.
- `kvt/distill.py:1781`, :1831: `KVT_DISTILL_STOP_FILE` wall-clock stop, added 1018 for the Mistral fit.
- `kvt/distill.py:2106`: `KVT_POLICY_SLOTS`. The default rule (65,536 // longest prompt) gave 6 slots, so 24 was set for Mistral.
- `tools/setup_pod.sh:60`: `ignore_patterns=["consolidated*"]`.
- `tools/gen_policy_answers.py:155`: peak memory is summed over device_map GPUs.

**Placement code is triplicated:**
- `mistral3.receiver_device_map` splits by layer count.
- `kvt/glm.py:65 balanced_device_map` and `kvt/glm5.py:305-331 balanced_device_map` split by bytes; the two are near-duplicates.
- `kvt/glm.py:146` and `kvt/glm5.py:409` both import `receiver_devices` from `kvt.mistral3`, so a universal helper lives in a model-specific module.
- `kvt/glm.py` looks **dead**: no registry entry for glm4-9B or glm4.7-355B, and grep finds no importer.

**Placement settings that must agree:** `KVT_RECEIVER_GPUS` (which devices), `KVT_MODEL_GPUS` (count, used in keys and auto-batch) and `KVT_RECEIVER_GPU0_SHARE` (split) are set by hand on every job line (`full_evals.sh:4`). On B200 the default 0.6 share gave a 33/55 split, and auto-batch assumed an even split and OOMed. Hence the forced `--batch 8` and share 1.0 for evals, while the fit used 0.6 (state file :166-169).

## 3. How the receiver was split over GPUs

- **3×H200, original pod.** The job ran with `CUDA_VISIBLE_DEVICES=1,2,3` and `KVT_RECEIVER_GPUS=0,1,2`. The 3B source and the map are on `cuda:0`, which is also receiver GPU0. Layers split 20/34/34 (61/88/91 GiB). Stage 2 ran at 55 s/step, peak 72 GiB on the training GPU.
- **2×B200.** The fit used a 33/55 split (share 0.6), peak 134 GiB on the training GPU, 52 s/step. Evals used 44/44 (`KVT_RECEIVER_GPU0_SHARE=1.0`, `KVT_MODEL_GPUS=mistral-128B=2`). `evaluate-benchmark` ran with `--gpus 1` and `kvt.reason` with `--batch 8`. Eager decode across devices took about 70 ms/step at 8 slots.
- **No tensor parallelism.** Layers are pipelined with accelerate hooks, so one GPU is active at a time. bf16 at 250 GB does not fit a second receiver instance.

## 4. Pipeline that actually ran end to end

Commands are reconstructed from `.rs1018/pod_scripts`, `.rs1018/p2`, the state file and the kit.

1. **Policy answers (receiver's own turns).**
   - Command: `CUDA_VISIBLE_DEVICES=1,2,3 KVT_RECEIVER_GPUS=0,1,2 KVT_POLICY_SLOTS=24 HF_DATASETS_OFFLINE=1 python tools/gen_policy_answers.py gen --rc sweeps/1017_receiver_sup1k.json --model mistral-128B --prefill ministral-3B --device cuda:0`.
   - The answers were generated with the **1017 sweep rc (L32768)** while the fit used an L31500 rc. This works because the policy key depends only on stage-2 fields, but it is implicit.
   - Then `tools/policy_answers_manifest.py`, synced to `/workspace/lambda_OT/kvt/policy_answers/mistral-128B/cap1024`.
   - Both thinking groups are served as the plain turn with non-thinking sampling.
2. **Capture warm.** `python -m kvt.capstore warm --model ministral-3B --run-config .../mistral_sup1k_L31500.json --device cuda:0`, then the 128B (`mwarm_tgt`). Captures go to local `KVT_CAPTURE_STORE=/root/kvt-cap`, 184 GB for the pair, not synced. Note from `.rs1018/p2/setup_new`: "capstore warm is a silent no-op without its store dir".
3. **Stage 1.** `kvt learn` with the base-only rc `mistral_base_nu8_L31500` (rc-5e8e943f7ce6): held-out NRMSE .414. The base is saved in `_base_cache`.
4. **Stage 2.**
   - `kvt learn --prefill ministral-3B --decode mistral-128B --run-config mistral_sup1k_L31500.json --fit-device cuda:0`.
   - ν 8 (rc-f6d4a0544319) was stopped by the wall clock at step 215, best held-out KL .1706 @ 199.
   - ν 16 no-BOS (rc-534afba18e33) was stopped by the user and lost when the pod died.
   - **ν 16 + BOS (rc-fdbb2bdf6ef3) is the winner:** early stop at 140, best KL .1230 @ 120. Map `mapper-k16-l0.01-s16-std0-696d874cea7b-ridge_distill`.
   - The ν 16 run configs come from `mk_runconfigs.sh`, which copies the ν 8 JSON with `dataclasses.replace` and asserts the hashes.
   - **None of the `mistral_*.json` run configs are in git.** They exist only on `/workspace/lambda_OT/kvt/nonqwen1018/runconfigs` and the pod.
5. **Evals.** `full_evals.sh <rc json> <rc-hash>` appends 7 job lines covering 13 evals to `/root/m18/q/big.txt`:
   - `evaluate-benchmark --bos --examples 200 --run-config` for long QA (`--transfer-split ctx --option-format letters`) and short QA (`--option-format text`);
   - `kvt.reason --arms A B --cfg <hash> --batch 8` for deveval, qmsum, math500, bcb and zebralogic_cot, each with its own `--retry-oob-from` / `--max-new`.
   - **Inconsistency:** the state file (:150-151) says the restored `big.txt` has "map-only kvt.reason lines: no `--arms`", but `full_evals.sh` passes `--arms A B`. Natives skip finished rows, so the effect is the same, but the two sources disagree.
6. **Scoring.** `score_gen.sh <bench> <files>` dispatches to `kvt.gen_deveval`, `gen_bcb`, `gen_math500`, or `tools/qmsum_score.py judge` (OpenRouter key at `/root/.openrouter_key`). `autoscore.sh` triggers it from the worker log.
7. **Plot and table.** `tools/plot_1018_mistral.py` is a wrapper that builds an argv for `tools/plot_1013_p1.py --receiver-pair` and `tools/receiver_sweep_table.py --wide`. `core3_cmd.sh` runs it with `--only quality_d50q10 zebralogic_cot deveval` and **result numbers hard-coded in its header lines**; it also references an unset `$EXTRA`.
8. **Map comparison.** `tools/compare_maps_1018.py` applies the pre-registered ν8-vs-ν16+BOS rule on QuALITY-off-bos and DevEval. It is a one-off; a generic "compare two cfgs" mode in `receiver_sweep_table` would replace it.
9. **Smoke and diagnostics.**
   - `tools/mistral_smoke.py`, 9 steps: load, NLL, cache placement, RoPE round trip, identity bridge, ring decode vs HF, multi-GPU backward, chat ids vs `apply_chat_template`, mini stage 1+2.
   - It is structurally the same as `tools/arch_smoke.py` (ERNIE) and `tools/glm5_smoke.py`; these could become one parameterised smoke.
   - `tools/map_diag.py` and `tools/heldout_kl.py` are Mistral-era diagnostics. `--native-sink` / `--native-window` in evaluate-benchmark are diagnostic-only flags.

**Results so far, all B200** (state :129-138):

| Eval | 3B | map (ν16+BOS) | 128B |
|---|---|---|---|
| DevEval | .294 | .426 (gap recovered .67) | .490 |
| QuALITY-off | .715 | .705 (tie with 3B) | .880 |

- **Natives done:** QMSum, MATH-500 and BCB for both models.
- **ZebraLogic-cot was incomplete when the pod stopped:** the 128B was partway through its out-of-budget retry and the 3B arm had not started.
- **Map arms of the remaining evals:** not run per the state file.

## 5. Pod kit (`tools/mistral1018_pod/`) design and quality

**Design:**
- Copy the kit to `/root/rs/`. Local roots are under `/root/m18`.
- `setup_new.sh` runs three things in parallel: `rebuild_venv.sh` (uv sync with a local cache), `dl_mistral.sh` (pins hard-coded, its own `/root/hfdl` venv, 2 streams into `/dev/shm/hf-hub`) and `restore.sh` (the single `/workspace` reader). Then it installs rouge-score, fetches the Qwen3-1.7B tokenizer (needed because the selfstudy rows store Qwen3 prefixes that get re-wrapped; this is not stated in the kit), runs `mk_runconfigs.sh` and `mkdir /nonexistent_path` (a BCB task 536 hack, repeated in `score_gen.sh`), builds the DevEval and BCB/MATH scorer venvs with `bcb_pin_fix.sh`, and starts `sync_loop.sh 600`.
- `sync_loop.sh` is one flock'd writer. Every 600 s it rsyncs `runconfigs cache reason mappers runs plots logs q` (including `_resume` and `_base_cache`) to `/workspace/lambda_OT/kvt/mistral1018`, after a `timeout 20 stat` probe. It never deletes. `sync_once.sh` copies the loop body verbatim.
- `restore.sh` reads the legacy `nonqwen1018` store, then policy answers and `bcb_env`, then the `mistral1018` mirror last.
- `worker.sh <Q> <DEVS>` pops `name<TAB>cmd` lines from `/root/m18/q/<Q>.txt` under flock. Log lines are `start <name>` / `end <name> rc=`. A `STOP_<Q>` file stops it.
- `autoscore.sh` greps `worker_big.log` for `end (nat|full)_<bench>`, scores every jsonl of the bench, and appends to a done file. It **scores and marks done even when rc≠0**, and is hard-coded to the pair and to the `big` queue.
- `watch_local.sh` and `pod.sh` run on the local machine. `pod.sh` reads `pod_addr` from its own directory, which is absent in the repo copy, so it has to be copied to `.rs1018/`. The watcher alerts on unreachable pod, idle GPUs, a stalled log, RAM, disk and shm.
- Helpers: `killjob.sh` and `procio.sh` (`/proc` scans).

**Quality problems:**
- Everything is hard-coded: pair, paths, `mistral1018` and the GPU env triple.
- **`rs_env.sh` sources `/workspace/kvenv-gpu.sh`**, which is written by `tools/setup_pod.sh`. That script is never run by `setup_new.sh`, so the kit silently depends on a file left on the volume by an earlier pod.
- Pins are duplicated from the registry in `dl_mistral.sh`.
- `mk_runconfigs.sh` asserts specific hashes, so it is a one-off.
- `full_evals.sh` and `core3_cmd.sh` hold experiment-specific state.
- `.rs1018/p2/` (untracked) holds extra scripts that were never committed: `qadd.sh`, `gen_verify.sh`, `deveval_compare.py`, `cmp_*.py`, `diag_kl_r2.sh`, `qmsum_check.py`.

**Duplication with the other kits (same roles, three implementations):**

| Role | Mistral (`tools/mistral1018_pod/`) | Qwen 1017 (`tools/receiver1017_pod/`) | GLM (snapshot) |
|---|---|---|---|
| env | `rs_env.sh` | `rs_env.sh` | `kvenv-glm.sh` |
| restore | `restore.sh` | `copy_inputs.sh` / `copy_rest.sh` | `restore.sh` |
| sync | `sync_loop` / `sync_once`: includes `_resume`, no delete | `sync_ws.sh`: one-shot, **excludes `_resume/`** | `sync_ws.sh`: loop, **`--delete-after`**, includes resume |
| queue worker | `worker.sh` (named queue + device list) | `worker.sh` (per GPU, `/root/rs/q/gpu<G>.txt`) | chain scripts (`overnight`, `eval_chain*`, `*_after_*`) |
| autoscore | log-triggered | polls for files quiet ≥ 3 min | `score_after_evals.sh` |
| other | `score_gen.sh`, `scorer_env.sh`, `build_deveval.sh`, `rebuild_venv.sh`, `bcb_keycheck.py`, `dl_mistral.sh` | `keycheck.py`, `rebuild_venv.sh` (**hard-coded PIDs**), `dl_weights.sh`, `pod_setup.sh` | `scorer_env.sh`, `build_deveval.sh`, `venv*.sh`, `dl_glm5.sh`, `or_*.sh` (OpenRouter natives) |

- `tools/qmulti.py` (`id<TAB>timeout<TAB>cmd`, `ARTIFACTS_READY` gate) is a fourth queue, documented in CLAUDE.md but unused by any of these kits.
- The three sync policies disagree on resumability and deletion; this needs one policy.

## 6. Universal vs Mistral-specific, as input to unification

**Universal (move to shared modules):**
- Device list and layer-to-device map: one `placement` module, byte- or count-balanced, with a GPU0 share.
- Per-layer cache placement (decode/distill/arm/reason already generic).
- FP8 block/per-tensor dequant: `mistral3.dequantize_fp8`; GLM has its own FP8 handling.
- Streaming safetensors loader with key remap and skip lists.
- Snapshot download excluding duplicate weights.
- Memory tables (`MODEL_BYTES` / `KV_BYTES_PER_TOKEN` can be derived from config plus dtype, not hand-written).
- `model_gpus`.
- Queue worker, sync, restore, scorer env, autoscore, watcher.
- Smoke steps.
- The plot wrapper, as data: pair, cfg, names, bench substitutions, dropped benches, n.

**Model-specific (belongs in a per-family adapter or config):**
- Ministral3 attention (query scaling), config translation, key prefixes (`language_model.model.*` vs `model.language_model.*`), tokenizer source (the receiver's file for both models), chat format, `requires_bos`, BOS policy for stage-1 docs, the "multi-GPU only for the receiver" rule (currently a model-id prefix), YaRN attention_scaling (already handled generically by `QwenRotaryAdapter`).

## OPEN QUESTIONS / AMBIGUITIES FOR THE USER

1. **One venv on transformers 5.x?** GLM-5 already requires 5.x. Moving everything to 5.x would let Mistral use the native `ministral3` class and delete most of `kvt/mistral3.py`. Qwen numerics would then need a float-tolerance re-check, not bitwise equality. Or keep two venvs?
2. **FP8 receivers:** dequantize to bf16 (Mistral, 250 GB) or keep FP8 with `fp8_grad` (GLM)? Should one policy apply to every pair?
3. **BOS as a family property instead of flags?** The options are:
   - always prepend BOS for `requires_bos` families, both on stage-1 docs (`base.bos`) and on raw-text eval rows (`--bos`);
   - or keep the explicit run/eval flags so runs stay one-knob explicit, per CLAUDE.md rule 1.
   
   Either way, the `_bos` cache-name suffix and `rc` hashes change if the field disappears. Also: rerun ERNIE stage 1 with BOS, or drop ERNIE?
4. **Is ERNIE (ernie-0.3B → 21B) a supported pair?** You listed 3 pairs, but ERNIE code lives in the registry, chat, arch, reason tables and `tools/arch_smoke.py`.
5. **Should `gpus` and `batch` stay in the kvt.reason result key?** They are in it now (`reason.py:822-824`, :890), so a rerun on different hardware or with a different batch starts a new file instead of resuming. That conflicts with "everything resumable" and "first 100, then finish".
6. **Mistral run configs are not in git.** `mistral_sup1k_L31500`, the base-only one and the ν16 variants exist only on `/workspace`. Commit them under `sweeps/` as the canonical pair configs, including the L31500 shape change? The policy answers were generated with the L32768 1017 rc; should configs make that coupling explicit?
7. **Default receiver placement.** `MODEL_GPUS["mistral-128B"] = 3` (H200), but the latest runs used 2×B200 with share 1.0 for evals and 0.6 for the fit. Should placement live per pod/hardware profile in config instead of a static table?
8. **Which `kvt/mistral3.py` path is canonical?** The `chat._MODEL_TYPES["mistral"] → mistral3` mapping will mis-format any future plain Mistral model. Is a future plain Mistral model in scope?
9. **Pre-registered winner rule.** It is currently hard-coded in `compare_maps_1018.py`. Should it become a generic reusable comparison, or be dropped along with the one-off?
10. **Pod kit scope.** One generic kit (env, restore, sync, worker, autoscore, watcher) parameterised by pair, or one per pair? And which sync semantics:
    - include `_resume` and never delete (Mistral);
    - exclude `_resume` (1017);
    - `--delete-after` (GLM)?
11. **Dead or diagnostic code to remove?**
    - `kvt/glm.py` appears unused;
    - `--native-sink` / `--native-window` (evaluate-benchmark);
    - `tools/map_diag.py` and `tools/heldout_kl.py`;
    - `KVT_DISTILL_STOP_FILE`;
    - `KVT_POLICY_SLOTS`, which could be auto-sized;
    - the untracked `.rs1018/` scripts.
12. **OpenRouter natives for Mistral-Medium-3.5.** OpenRouter's serving precision, chat template and `reasoning_effort` handling are unknown. Locally the 128B runs FP8→bf16 with an empty system prompt and `reasoning_effort: none`. Is "same checkpoint" satisfied by the model id alone, or must the template and precision match too?
13. **Unfinished items.** Should the cleaned pipeline finish the Mistral evals (ZebraLogic-cot 3B arm and the map arms of the 13 evals) as its first end-to-end test, or are they out of scope?