# 1013 sweep — addendum: matched LoRA comparison arm for the task-specific maps (thinking on, 1.7B→8B)

For the agent running `instructions/1013_sweep.md`. This adds **one comparison arm per P1 task benchmark** (pair
1.7B→8B only). Nothing in the existing plan changes. Read this whole file before queueing anything.

## Scope and priority

- **Pair: 1.7B→8B (P1) only.** No LoRA arm for 8B→32B (the 1014 suite is paused by the owner).
- **Owner decisions:**
  - ranks 3 then 32;
  - LoRA on all linear layers;
  - n=100 screen only (full sets only on explicit request);
  - GPU smoke instead of a CPU exactness test.
- **Priority:** run these right after the remaining P1 1.7B→8B jobs (Phase-3 full sets), or on any GPU that's free
  before then. Six GPUs.
- **Benchmarks:** the six P1 task keys `zebralogic`, `quality`, `contractnli`, `longhealth`, `bamboo`, `longbench2`.
  Each one's eval benchmark is `kvt.taskdata.EVAL_BENCH[<key>]` (`kvt/taskdata.py:60`; that dict now also holds 1014
  suite keys, so use only these six).

## Why (context, not a test)

At the n=100 screen (`reports/1013_sweep.md`, update 2, thinking on), the **KVLingo task map** beat the 1.7B alone:
- ZebraLogic .83 vs .63;
- BAMBOO .88 vs .80;
- LongBench2 .33 vs .21.

HeteroFold-task tied the 1.7B on BAMBOO and LongBench2. The Phase-3 full-set numbers supersede these screen values
once they exist.

The task maps were trained on the 8B's traces for the task, so a natural **point of comparison** is the 1.7B tuned on
the same traces. The LoRA arm is a reference point, not a test that transfer must pass. Before this sweep's recipe
existed, the 10-10 runs had this comparison on a few tasks (older recipe, different eval sets):
- ZebraLogic: map-only .750 vs A + LoRA r3 .690 / r32 .715;
- LongHealth-think and LongProc: the LoRA was higher;
- QuALITY-think: map .750 vs LoRA r32 .729 (a tie).

**Don't put 10-10 numbers into the 1013 tables** (sweep §8). This sweep reports its own LoRA arm under its own recipe.

## The arm: `A + LoRA (task)` — the 1.7B with a LoRA trained on the same traces, generating ALONE

**Matched to the KVLingo task map field by field.** The only difference is where the trainable parameters live (a
LoRA on A's weights instead of a map adapter), and therefore who reads the document: A, natively.

**Read every number below from the KVLingo task config `sweeps/1013_task_<key>_kvlingo.json`; don't retype them.**

| field | KVLingo task map (existing) | LoRA arm (new) |
|---|---|---|
| training / val items | `kvt.task_stage2.load_trace_items(key, "train"/"val", tok, "8B", 1024, expect=learned.n_train / learned.n_heldout)` (expect: zebralogic 465/52, quality 1280/99, contractnli 1280/85, longhealth 160/40, bamboo 67/7, longbench2 15/4). Looped traces are dropped, so the items actually used can be fewer (record `info["used"]`) | the **identical** call and lists |
| item order | the order `task_items` gives (seeded), cycled as `di = (step·8 + j) % n`, no reshuffle | identical |
| trace tokens | first 1,024 of B's trace | identical |
| loss | per item: mean of the full-vocab forward KL(B native ‖ student) over `TraceItem.rows` (the rows that predict the kept trace tokens; 0/1 row weights); each item's loss ÷ batch 8 (= mean of per-item means) | identical; student = **A + LoRA reading the whole item** (document + question + trace) |
| teacher | B over the whole item (native), computed on the fly, in-process memo only | identical. Nothing is cached between runs; memoise **only the trace rows** in host RAM under `KVT_TEACHER_MEMO_GB` |
| budget | 160 steps × batch 8 = 1,280 item-views | `--steps 160 --eff-batch 8` |
| optimiser | AdamW lr 3e-4, wd 0, clip 1.0, constant lr after warmup `max(1, int(0.05 × 160))` = 8 steps | identical (`DistillConfig(lr_schedule="constant", warmup_frac=0.05, …)`; reason_sft's current default is cosine) |
| early-stop metric | mean over **all** val items of the per-item trace KL (52 / 99 / 85 / 40 / 7 / 4 items), through the evaluation path (A prefill → `bridge_cache` → B) | the same items and rows; student = **A + unmerged LoRA on the whole item, `eval()`, no_grad** |
| early-stop rule | checked every 5 steps (= 40 training item-views) and at the cap; patience 4, min-delta 0; step 0 (the stage-1 map) is a candidate; keep the best | `kvt.early_stop.PatienceTracker`, the same rule; step 0 = A itself |
| seed | 0 | 0 |
| trainable params | rank-16 map adapter: 36 target layers × {K, V} × 16 × (2,048 + 1,024) = **3,538,944**; init std 0.02, B = 0, scale 1 | **rank 3** LoRA on all of q, k, v, o, gate, up, down × 28 layers of A = **3,268,608** (parameter-matched); init std 0.02, B = 0, alpha = rank (scale 1) |
| second, generous size | — | **rank 32** = 34,865,152 (9.85× the map). Lower priority: run after all rank-3 arms |

**Evaluation**, exactly as the map arms:
- `kvt.reason --bench <EVAL_BENCH[key]> --prefill 1.7B --decode 8B --arms A@lora:<name> --examples 100 --batch auto
  --seed 0 --max-new 4096`;
- then `… --retry-oob-from 4096 --max-new 8192`.

`A@lora:` already exists (`kvt/reason.py`): it merges `<name>.lora.safetensors` into A, A generates alone, and
`--batch auto` resolves to A's native batch.

## Code (extend `kvt/reason_sft.py`, don't fork it)

1. **`--task <key> --task-config sweeps/1013_task_<key>_kvlingo.json`:** take items, counts and every hyperparameter
   from that config.
   - Build train and val with `load_trace_items` (above), not `build_docs` / `--docs-jsonl`.
   - Make `--n-train`, `--n-heldout` and `--trace-tokens` optional under `--task`.
2. **Loss and val metric over the trace rows only.** Today `reason_sft` scores every continuation row, including the
   question (`logits_to_keep=cont`).
   - Use `logits_to_keep = t_len + 1` and drop the last row: that equals the continuation's `[item.rows]`.
   - Average per item, then over the batch, as `kvt/reason_distill.py` does.
3. **Schedule and stopping:**
   - `DistillConfig(steps=160, lr=3e-4, eff_batch=8, lr_schedule="constant", warmup_frac=0.05)`;
   - `PatienceTracker(patience=4, min_delta=0.0)`, checking at step 0, every 5 steps and at the cap;
   - stop when exhausted; keep the best LoRA state.
4. **Record in `<name>.lora.json`:**
   - `args`, keeping `rank` and `alpha` (`merge_lora` needs both);
   - `es_best_step` / `es_stop_step` in the PatienceTracker convention (0 = A);
   - `curve_json()`, `n_params`, train/val items used, passes per item (= 1,280 / items used);
   - `kvt.taskdata.task_digest(key)`, the trace-file paths, and the **sha256 of the saved `.lora.safetensors`**.
5. **Names are unique per fit:** `lora_r3_task_<key>` / `lora_r32_task_<key>`. Refuse to overwrite an existing
   `<name>.lora.safetensors`. A@lora results are keyed by arm name, not by LoRA digest, so a refit under the same name
   would silently reuse old generations.
6. **Memory:** A (1.7B) + B (8B) on one GPU, items up to ~33k tokens.
   - Keep gradient checkpointing on A (already on).
   - Never keep full-continuation teacher logits (the current unbounded memo would need ~170 GB on ZebraLogic).
7. **Report tooling:** register the `A@lora:<name>` arms in `tools/sweep1013_report.py` / `tools/reason_ci.py`
   (`analysis/cfgs.json`) so they appear in the tables, the outcome counts and the ContractNLI confusion matrix.
8. **Validation:** a 2-item GPU smoke is required.
   - With B = 0, the step-0 val KL equals KL(B native ‖ A native) on the same rows, computed independently;
   - one training step changes the KL;
   - the merged-LoRA A generates.
   - **Owner decision: this path doesn't need CLAUDE.md rule 7's CPU exactness test.** The GPU smoke is enough
     (owner's standing preference for kv_cache code changes).

## Jobs (queue lines; plain lines on free GPUs)

**Per key, in this order:**
1. rank 3 for `zebralogic`, `bamboo`, `longbench2` (where KVLingo-task beat A);
2. rank 3 for `quality`, `contractnli`, `longhealth`;
3. rank 32 in the same order.

```
lora_r3_task_<key>__fit__1.7B-8B             <timeout>  python -m kvt.reason_sft --task <key> --task-config ... --rank 3 --out lora_r3_task_<key>   after=trace__<key>__train__P1,trace__<key>__val__P1 mem=80
lora_r3_task_<key>__on_<EV>__1.7B-8B         <timeout>  python -m kvt.reason --bench <EV> ... --arms A@lora:lora_r3_task_<key> --examples 100 ... --max-new 4096
lora_r3_task_<key>__onretry_<EV>__1.7B-8B    <timeout>  ... --retry-oob-from 4096 --max-new 8192   after=lora_r3_task_<key>__on_<EV>__1.7B-8B
```
(`<EV>` = `EVAL_BENCH[<key>]`; the eval waits for its fit via the `__fit__` id convention.)

**If early stopping selects step 0:** report "selected step 0 = A" and skip that arm's eval.

**Full sets: don't queue them.** Run the LoRA arms at the n=100 screen only. A full-set extension (ZebraLogic 200,
QuALITY 500, ContractNLI 500, LongHealth 200) is **low priority** and happens **only when the owner explicitly asks
for it**. Don't queue it automatically, even after the map arms' Phase-3 lines finish. Until then, report the LoRA
comparisons at screen level, on the same first-100 questions as the maps' screen rows.

**Health (§7):** apply it to the LoRA arms too. If looped + unparseable is > 30% after the retry, stop that arm and
don't extend it.

## Report (`reports/1013_sweep.md`)

- **Rows:** add `A + LoRA r3 (task)` and `A + LoRA r32 (task)` to every **P1 thinking-on** table, with outcome counts
  (correct / wrong / unparseable / looped / out_of_budget, first pass → after retry) and a training card per LoRA arm.
- **Paired contrasts** (whole-document bootstrap, as elsewhere):
  - `LoRA r3 − A`
  - `LoRA r32 − A`
  - `KVLingo task − LoRA r3`
  - `HeteroFold task − LoRA r3`
  - `KVLingo task − LoRA r32`

**How to read it (important):**
- **Whether transfer helps is judged against the small model alone (A), as in the rest of the report:** task map − A,
  with its CI. The LoRA arm doesn't change that verdict.
- **Don't conclude or imply that transfer "doesn't help" or is "unnecessary"** because the LoRA arm also beats A, or
  ties or beats the map.
  - Both can help at once. Task-tuning the small model and transferring to the big model are different things, with
    different costs and uses.
  - "Task map > A and LoRA > A" is a perfectly good outcome; report it as such.
- **Report map − LoRA (rank 3 and rank 32) as a descriptive comparison:** a number with its CI, ties as ties. No
  verdict about transfer.

**Tiny-data flags:** flag `longhealth`, `bamboo` and `longbench2` for the LoRA arms too.
- Their val sets are 2–4 documents, so early stopping there is weak for both arms.
- LongBench2 has 13 training items after looped traces are dropped, i.e. ≈98 passes at the cap.

**Not needed:** a generic (FineWeb) LoRA arm. On FineWeb a data-matched LoRA barely moves the 1.7B, and the generic
maps are compared against A directly.
