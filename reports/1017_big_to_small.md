# 1017: big → small KV-cache transfer pilot (8B prefills → map → 1.7B decodes)

*2026-10-17. Status: running (sections marked TBD are filled as results land).*

## 0. Pre-registration (written 2026-10-17 ~20:30 UTC, before any big→small or SELF eval result existed)

- **Arms.**
  - **big→small** (`rc-5c68571f87df`): Qwen3-8B prefills; the map turns its K/V cache into a Qwen3-1.7B cache; the 1.7B decodes.
  - **SELF control** (`file:SELF1017`): the 1.7B prefills its OWN cache. The same rank-16 correction is applied on the same 8-layer
    feature band, from an identity base (= the native cache at init). It uses the same stage-2 data, KL-to-8B teacher, steps,
    early stopping and seed.
  - Floor: 1.7B native. Ceiling: 8B native. Both use the plot's rows.
- **Evals** (the plot's items, prompts, budgets, scorers): ZebraLogic 200 (thinking on, 4,096 + 8,192 retry), QuALITY off
  (500), QuALITY-think (500, 4,096 + 8,192), DevEval 500 (pass@1, 1,024 + 4,096 retry, scorer `deveval-score-v2-clean`).
- **Statistics:** paired, clustered 95% bootstrap CIs, with the plot's clusters / resamples (`tools/plot_1013_p1.py --rev-*`).
- **Decision rule (coordinator, user-approved):** "8B information helps" iff big→small − SELF > 0 with the CI excluding 0 on
  ≥ 2 of the 4 evals, and none significantly negative.
- **Secondary readouts:**
  - big→small vs 1.7B native and vs 8B native;
  - gap closed = Σ(map − 1.7B) / Σ(8B − 1.7B);
  - small or n.s. differences are ties.

### 0.1 Round 2 pre-registration (written 2026-10-17 ~22:45 UTC, before any FUSION / FUSION-CW readout)

The binding question (coordinator, user away): can 8B → 1.7B transfer with a trained LINEAR map beat 1.7B native on the
evals, changing only the training objective / technique? The data mix, context sizes and doc counts stay identical.
The critic's diagnosis is in `scratchpads/1017_bigsmall_critic.md`.

- **Arms** (each one knob; same data / stage-2 recipe / early stopping / seed):
  - **FUSION** (`file:FUSE1017`, `tools/fusion_1017.py`, `kvt/fusion.py`):
    - the 1.7B prefills its own cache and the 8B prefills too;
    - per target layer t the linear map reads [1.7B own K/V of layer t ; 8B ν-8 band at t·35/27];
    - W0 is the identity on the own block (step 0 = native 1.7B);
    - the rank-16 correction reads only the 8B band (`DistillConfig.adapter_skip`), so its capacity equals SELF's.
  - **FUSION-CW** (`file:FUSECW1017`): FUSION with one change, the context-weighted KL (`DistillConfig.cw_eps = .1`).
    - Per token, w_t = .1 + .9 · d_t / mean_doc(d), with d_t = KL(8B with the prompt ‖ 8B on [chat header] +
      continuation).
    - The doc loss is Σ w KL / Σ w.
    - Early stopping uses the same weighted held-out KL.
  - The rank-256 pilot is **dropped** (critic §2.3). FUSION + r256 runs only if a FUSION arm beats SELF on CW-KL by > 2 SE.
- **Selection / headline:** fixed by held-out (CW-)KL on the 100 held-out rows (select-on-val). QuALITY-off 500 is a
  compute gate only:
  - every arm is reported on it;
  - only arms ≥ native on it, plus the pilot / SELF pair, get DevEval → QuALITY-think → ZebraLogic.
- **FUSION-CW predictions:**
  - held-out CW-KL ≤ 0.9 × SELF's;
  - QuALITY-off ≥ native + .03 (CI excluding 0) and ≥ FUSION + .02.
- **FUSION-CW refuted if** it ties FUSION on QuALITY-off (CI spans 0 or |Δ| < .02) AND its CW-KL is not below SELF's by
  > 2 SE. Then the linear channel into a frozen 1.7B is exhausted: we stop linear variants and say so.
- **If FUSION-CW wins:** run DevEval → QuALITY-think → ZebraLogic, and fit SELF-CW before claiming that 8B information
  helps.
- **Predicted:** FUSION ties SELF on standard KL (critic §1.2). That tie is weak evidence, which is why CW-KL is read out.
- **Two bars are reported for every arm:**
  - "beats 1.7B native" (the user's bar); a SELF-style win over native is steering and is labelled so;
  - "beats SELF" (the pre-registered test that 8B information transfers).

## 1. Method: what changed vs G2n8-sup1k

Parent: **G2n8-sup1k** (`rc-8660e1807241`, the canonical generic 1.7B→8B map, `reports/1016_canonical_generic_map.md`).

**Changed (two things, by the user's spec):**
1. **Direction:**
   - The pair is now 8B → 1.7B (store dir `8B-to-1.7B`). The direction is the `kvt learn --prefill/--decode` pair, not a
     run-config field.
   - Stage 1 is the same relative-depth ridge (ν 8, uncentered, λ .01). Source = 8B K/V (36 layers), target = 1.7B K/V
     (28 layers). Target layer t reads the 8 of the 8B's layers nearest c(t) = t·35/27, ties to the lower index.
   - **Declared couplings the direction forces:**
     - layer counts and band centres;
     - the map's output space is the 1.7B's K/V (28 layers × 8 KV heads × 128);
     - the docs are tokenized by the 8B tokenizer (identical to the 1.7B's: same prompts and same store keys, verified).
2. **Stage-2 loss: `learned.teacher = "8B"`** (new field, `kvt/distill.py` `DistillConfig.teacher`; hashed only when set).
   - **Teacher** = Qwen3-8B with its own native cache over the full sequence (prompt + continuation): its next-token
     distributions on the continuation tokens.
   - **Student** = Qwen3-1.7B decoding the continuation on the MAPPED cache of the prompt (8B prefill → map).
   - **Loss** = forward KL(teacher ‖ student) over the continuation tokens: per-doc mean, then mean over docs, as before.
   - The supervised continuations are sampled by the teacher (8B), never by the 1.7B.
   - Qwen3 shares one tokenizer and vocab (151,936). The code checks that the logits align at load.

**Held fixed (printed by `tools/bigsmall_1017.py`; every other field equals the parent):**
- **Base:** corpus `domain:generic-mix`, 200 train + 32 selection docs × 32,768 tokens, stride 16, scan 160,000, draw 0, no
  chat wrap / dedupe; method `ridge_distill`, ν 8, uncentered, λ .01, seed 0.
- **Stage-2 data:** `reasoning:generic-selfstudy` (v1, sha256 41ee9cde…), 1,280 train + 100 held-out prompts, layout
  `prompt`, continuation `natural` capped at 1,024 (incl. the chat tail), context 9,216 (prompt cap 8,192), doc overlap
  `allow`.
- **Stage-2 optimization:** rank 16 (init std .02, B = 0), lr 3e-4 constant after 5% warmup, weight decay 0, grad clip 1.0,
  eff batch 8, loss = KL only (weight 1), early stop (patience 4, every 5 steps, cap 640).
- Run hash `rc-5c68571f87df`; store tag `kv-n1280-L9k-st640-28b9477b`.

**Code changes (all on `lily`):**
- `kvt/distill.py`, `kvt/runconfig.py`: the teacher option.
- `tests/kvt/test_distill_teacher.py`, CPU:
  - the default path is unchanged: the sup1k record rebuilds to `rc-8660e1807241`, and loss + gradients equal the
    pre-change reference;
  - the teacher path equals KL to the other model, per doc, memoised and batched;
  - the SELF identity base reproduces the native logits.
- Tools:
  - `tools/regen_policy_store.py`: re-sample a lost policy store through the fit's own code path;
  - `tools/bigsmall_1017.py`: the config and its held-fixed list;
  - `tools/bigsmall_diag.py`: reference KLs;
  - `tools/self_control_1017.py`: the SELF control;
  - `tools/policy_answers_manifest.py`: the shared 8B answer cache;
  - `tools/plot_1013_p1.py --rev-* / --rev2-*`: red / light-red hatched bars.
- `tests/kvt/test_full_adapter.py::test_other_adapters_bitwise_unchanged` fails on this machine identically before and after
  the change (digest `ceb167eb…` both times). It is a pre-existing environment pin, not this change.

## 2. Data provenance

- **Stage-1 pool:** `/workspace/lambda_OT/hf/kvt-raw/domain/generic-mix-v1.jsonl` (sha256 b446e0d3…, 240 docs). It was copied
  once to local disk. The parent's calib key `f3e50568ec81` rebuilds from it, so the documents are identical to G2n8 / sup1k.
- **Stage-2 prompts:** `/workspace/lambda_OT/kvt/reasoning_corpus/generic-selfstudy-v1.jsonl` (sha256 41ee9cde…), copied once.
- **8B turns:** G2n8's cached 8B turns (the `8B-c4091` / `c4087` store files that sup1k truncated) were **not on
  /workspace** (lost with the old pod's local disk). They were **regenerated at cap 1,024**:
  - `tools/regen_policy_store.py`, through the fit's own path (`kvt.distill.mixed_thinking_turns` →
    `policy_continuations`), with the same rows, order, per-row streams `item_seed(0, str(i))`, sampling (thinking on:
    T .6 / top-p .95 / top-k 20; off: T .7 / .8 / 20), stop ids and store keys.
  - The store files `8B-c1019-stop-n552-abecfac0…` and `8B-c1015-stop-n828-3be78d75…` are the exact keys sup1k read.
  - sup1k used cap-4,096 turns truncated to 1,024. Token t of a row is drawn with the stream's uniform t whatever the budget,
    so the two are **distributionally equivalent, not bitwise**: GPU sampling is not bitwise reproducible.
  - Stats:
    - thinking on: 552 rows, 540 capped (sup1k: 539);
    - thinking off: 828 rows, 571 stopped / 257 capped, median 769 tokens, 5 loops (kept).
- **Shared cache:** the cap-1,024 turns are cached at `/workspace/lambda_OT/kvt/policy_answers/8B/cap1024/` (policy-store JSONs +
  `manifest.json`). A natural-length cap-16,384 generation follows as a separate job (`.../cap16384/`).

## 3. Smoke and the stage-1 base check

- **2-example GPU smoke** (tiny base: 4 docs × 4,096; 2 + 2 prompts; 4 steps): the whole path runs (fit, ZebraLogic,
  QuALITY ctx, DevEval).
- Its base held-out KL was 18.4. The diagnosis (`tools/bigsmall_diag.py`, 2 held-out docs):

  | KL | value |
  |---|---|
  | 8B native ‖ 1.7B native | .84 (logits and positions align) |
  | 8B ‖ 8B | 0 |
  | 8B ‖ 1.7B on the mapped base | 18.4 |
  | 1.7B native ‖ 1.7B on the mapped base (the map alone) | 18.4 |

  - The stub base has 1,024 rows for 8,192 features. The uncentered ridge interpolates (one head's |W| = 57k).
  - The same stub in the normal direction (1.7B→8B, teacher = decode) gives 17.5 (|W| 635k).
  - So the stub breaks both directions equally. The teacher path is clean.
- **Real base (200 × 32k, 409,600 rows):** TBD.

## 4. Fit curve (held-out KL by step)

TBD

## 5. Evals

TBD

## 6. Honest read

TBD
