I've wired up phase 3 and it runs end to end. The CPU gate passes on both tiny pairs, including killing a fit and resuming it to the same final table. `kvt perf` ran on the H200 for both pairs. Three stages are much slower than the old code, so those are the first targets for the speedup rounds.

**Files changed**
- `kvt/fit.py` (12 → 420 lines): stage 1 → stage 2 → saves the map and its record, through the method registries. Resumes at each level: moments every N docs, the finished stage-1 map is kept, and stage 2 resumes at every held-out check. All keys are worked out on CPU before any model loads.
- `kvt/pipeline/steps.py` (163 → 751): bodies for answers, stats, fit, control, native/traces/eval (shards included), score, plot and scorer_env. Every `done()` checks durable outputs; the "auto" speed knobs a fit resolves are recorded in the ledger.
- `kvt/smoke.py` (11 → 111): single-model check (cache round trip; next-token KL and 32-token greedy agreement) and pair check over a map. Runs on CPU with tiny models.
- `kvt/perf.py` (new, 330): `kvt perf --pair P --stage stage1|stage2|answers|eval|all [--n N] [--map M | --preset X] [--steps K] [--out F]`. Uses synthetic tokens at the recipe's shapes, so it needs no data pins.
- `kvt/cli.py` (232 → 295): adds `answers|fit|eval|score <pipeline> [--match GLOB]` (runs every step of that kind by hand), `smoke --model | --pair --map`, and `perf`. `migrate` already calls `kvt.migrate.cli.main`.
- `scripts/pod_setup.sh`: no change needed. `restore_env.sh` is already wired in exactly as `ifc_venv-pod_setup.md` asks; I checked.
- Tests (new, 371 lines): `tests/e2e/{conftest,e2e_util,test_e2e_pipeline,test_smoke}.py`.
- Filed `scratchpads/cleanup/ifc_INTEGRATE.md`.
- `kvt/bench.py` is still the stub.
- **Net:** +1489 lines in `kvt/`, +371 in tests.

**Tests**
- `tests/e2e`: 4 passed on the lead CPU (the gate takes 32 s), covering:
  - a tiny GQA pair (Qwen3-like, 3 → 4 layers) and a tiny MLA pair (GLM-4.7-Flash-like → GLM-5.3-like, with the index slot);
  - local answers for GQA and answers from a mocked OpenRouter for MLA;
  - stats, fit (2 docs, 3 stage-2 steps), natives, screen, score, plot, then full (2 shards), score, plot; every bar ends "ok";
  - a crash injected after the second stage-2 save, then a rerun: same run keys, same map digests, same final tables.
- `tests/pipeline` and `test_imports` pass; ruff is clean on `kvt` and `tests/e2e`.
- The full suite on the pod did not finish:
  - with `tests/guards` it stops at collection on `tests/guards/test_guard_registries.py` (the `heterofold-task` template), which is not my file;
  - without guards, a serial run went past the 25-minute timeout, so I have no full-suite result.

**Perf on the H200** (full JSON in `/root/kvt-test/INTEGRATE/perf_*.json` on the pod)

The 0.6B → 1.7B run used the kvlingo preset (that pair has no full-size map). It ran while the test suite was also using the pod, so treat it as approximate: capture+moments 6.54 s/doc, solve+select 14.6 s, 4.82 s/step, held-out 0.164 s/example, answers 60.6 tok/s, choice 13.6 items/s, generate decode 455 tok/s.

1.7B → 8B, map sup1k, n=8, idle pod:

| stage | new | old baseline (`docs/perf_baseline_old.md`) |
|---|---|---|
| Stage 1 capture + moments (32k docs, stride 16) | 8.58 s/doc | ≈3.1 s/doc (0.78 + 1.99 + 0.35) — **2.7× slower** |
| Stage 1 solve + select (2 selection docs) | 14.7 s | ≈13.4 s |
| Stage 2 train step (eff_batch 8) | 7.57 s | 5.70 s |
| Held-out check | 0.232 s/example (23.2 s at 100) | 26.0 s at 100 |
| Answers (cap 4096, 8 rows) | 215 tok/s | 520 tok/s |
| Choice eval | 8.9 items/s (0.11 s/item) | 0.091 s/item |
| Generate decode (zebralogic, 8 items, budget 4096) | 105 tok/s | 1463 tok/s (32 items) — **14× slower**; may be partly the 8 vs 32 items, needs checking |
| Peak memory (stage 1 / stage 2) | 66.9 / 49.5 GiB | — |

**Judgment calls**
1. **Answer-set lookup.** A selfstudy recipe reuses any stored set with the same receiver, prompt content, cap and backend (or the pair's legacy answers set), whatever its seed-index rule; otherwise it plans a new set. That is what makes migrated sets cache hits.
2. **Controls.** Only A+LoRA controls run. SFT controls raise NotImplementedError because nothing in `kvt/data` builds their target examples yet, so the method-smoke pair's `sft_smoke` can't run.
3. **Student rollouts** (`cont.source = "student"`) are not wired in `fit.py`. No preset uses them.
4. **No real SIGKILL in the gate.** The kill is simulated in-process: an exception right after a real checkpoint save. A real `kvt step` subprocess can't run on a test tree, because `load_context` always reloads the repo configs (fix filed as ifc #2).
5. **The gate scores with the real `letter` scorer** rather than a fake one; it is offline and pure.
6. **Two local workarounds** for bugs in files I don't own (both filed):
   - `analysis/results.item_list` crashes because it doesn't pass `rules=`, so the plot step builds its item lists itself;
   - `fit.prompt_set` repeats six lines of `load_prompt_set`.
7. **Local checkpoint directories.** `fetch_weights` now treats a local directory `hf_id` as its own snapshot (the tiny fixtures need this).
8. **Pod weights.** The code reads `hf_cache = "shm"` weights from `/dev/shm/hf-hub`, but the pod keeps them in `/root/hf-hub`. I symlinked Qwen3-0.6B and Qwen3-1.7B into `/dev/shm/hf-hub`; Qwen3-8B was already there.
9. **The 8B pair still forces `answers_cap = 4096`**, so the answers perf ran at cap 4096. The migrate request (ifc #3) says this should be 1024.
10. **The parity step still has no body.** It is optional and paid.