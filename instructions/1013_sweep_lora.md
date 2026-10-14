# 1013 sweep — addendum: matched LoRA comparison arm for the task-specific maps (thinking on)

For the agent running `instructions/1013_sweep.md`. This adds **one comparison arm per task benchmark** to P1
(1.7B→8B). Nothing in the existing plan changes. Read this whole file before queueing anything.

## Why

`reports/1013_sweep.md` (update 2) shows task-specific maps beating the 1.7B with thinking on:
- ZebraLogic KVLingo-task .83 vs A .63, at B level;
- BAMBOO .88 vs .80;
- LongBench2 .33 vs .21.

The task maps were trained on the 8B's traces for that task. A natural point of COMPARISON is the 1.7B tuned on the
same traces. The LoRA arm is a reference point, not a test that transfer must pass. The 10-10 runs had this comparison
only on ZebraLogic and a few long-context tasks, before the sweep's recipe existed (`reports/1010_big_picture.md`
§9c–d):
- ZebraLogic: map-only .750 vs LoRA r3 .690.
- LongHealth and LongProc: the LoRA was higher.

The sweep should report the same comparison under **its** recipe, so the numbers sit side by side fairly.

## The arm: `A + LoRA (task)` — the 1.7B, LoRA-tuned on the same traces, generating ALONE

**Matched to the KVLingo task map field by field.** The only difference is where the trainable parameters live (a
LoRA on A's weights instead of a map adapter) and therefore who reads the document (A natively).

| field | KVLingo task map (existing) | LoRA comparison arm (new) |
|---|---|---|
| training items | `kvt.task_stage2.load_trace_items(bench, "train", …)` | the **identical** list, same seeded order |
| val items (early stopping) | `load_trace_items(bench, "val", …)` | identical |
| trace tokens | first 1,024 of B's trace (`trace_tokens=1024`) | identical |
| loss | full-vocab forward KL(B native ‖ student), averaged over `TraceItem.rows` (the rows predicting the kept trace tokens) | identical rows; student = **A + LoRA reading the whole item** (document + question + trace) |
| teacher | B over the whole item (native) | identical (reuse the teacher logits if they are cached) |
| budget | cap 1,280 item-views = 160 steps × batch 8; items cycled in seeded order | identical |
| optimiser | AdamW lr 3e-4, wd 0, clip 1.0, **constant lr after 5% warmup** | identical |
| early stopping | val trace KL every 5 steps (40 items), patience 4, min-delta 0, keep best; step 0 is a candidate | identical metric and rule (step 0 = A itself) |
| seed | 0 | 0 |
| trainable params | rank-16 map adapter ≈ **3.54M** | **rank 3** LoRA on every linear layer of A (q, k, v, o, gate, up, down; 28 layers) = **3.27M**: parameter-matched; init A ~ N(0, 0.02), B = 0, alpha = rank |
| second, generous size | — | **rank 32** = 34.9M (10× the map). Lower priority; run after all rank-3 arms |

**Evaluation:**
- `kvt.reason --bench <EVAL_BENCH[bench]> --prefill 1.7B --decode 8B --arms A@lora:<name> --examples 100 --batch auto
  --seed 0 --max-new 4096`;
- then the out-of-budget retry, `--retry-oob-from 4096 --max-new 8192`;
- exactly as the map arms. `A@lora:` already exists in `kvt/reason.py`: it merges the LoRA into A, and A generates
  alone.

## Code (small; extend `kvt/reason_sft.py`, don't fork it)

1. `--task <bench>`: build train and val from `kvt.task_stage2.load_trace_items` (decode model 8B, `trace_tokens=1024`,
   the same `expect` counts as the map's config), not from `build_docs` / `--docs-jsonl`.
   - Loss and val metric over `TraceItem.rows` only, as `kvt/reason_distill.py`'s task docs do (0/1 row weights).
   - Today `reason_sft` scores every continuation row, which includes the question. That must change for the task
     arm.
2. `--lr-schedule constant --warmup-frac 0.05`; `--stopping early_stop --es-patience 4 --eval-every 5 --cap-views 1280`.
   Use `kvt.early_stop.PatienceTracker`; don't re-implement it.
3. Record in `<name>.lora.json`:
   - the curve, selected/stop step, `n_params`, train/val item counts, passes per item;
   - `kvt.taskdata.task_digest(bench)` and the trace-file path;
   - the same tiny-data flags as the map training cards.
4. Memory: A (1.7B) + B (8B) on one GPU, items up to ~33k tokens.
   - Keep gradient checkpointing on A (already on).
   - Compute teacher and student logits only for the trace rows (`logits_to_keep`), never the full sequence.
5. Validation (GPU smoke, 2 items; a CPU exactness test isn't required):
   - with B = 0 the step-0 val KL equals KL(B native ‖ A native) on the same rows, computed independently;
   - one training step changes the KL;
   - the merged-LoRA A generates.

## Jobs (P1, 1.7B→8B, the six task benchmarks)

- **Order:**
  1. rank 3 for ZebraLogic, BAMBOO and LongBench2 first (where the task maps beat A);
  2. then rank 3 for QuALITY, ContractNLI and LongHealth;
  3. then rank 32 in the same order.
- **Per benchmark:**
  - `lora_r3_task_<bench>__fit__1.7B-8B` (after `trace__<bench>__train__P1`, `trace__<bench>__val__P1`);
  - `…__on_<EVAL_BENCH>__1.7B-8B` (n=100);
  - `…__onretry_…`.
- These are plain queue lines on free GPUs. Don't delay P2.
- **Cost:** a fit costs about what the KVLingo task fit costs (4 min to 1.3 h per benchmark on an H200). An eval costs
  about what an A native thinking-on eval costs.
- **Phase-3 extension:** extend the LoRA arms to the full eval sets together with the map arms (same flags), so every
  contrast stays paired.

## Report (`reports/1013_sweep.md`)

**Rows, in every thinking-on table:**
- add `A + LoRA r3 (task)` and `A + LoRA r32 (task)`;
- outcomes per arm, as for the other arms;
- training cards for each LoRA arm.

**Paired contrasts (whole-document bootstrap, as elsewhere):**
- `KVLingo task − LoRA r3`
- `HeteroFold task − LoRA r3`
- `KVLingo task − LoRA r32`
- `LoRA r3 − A`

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

**Flag LongHealth, BAMBOO and LongBench2 as tiny-data** for the LoRA arms too. Their val sets are 2–4 documents, so
early stopping there is weak for both arms.

**Not needed:** a generic (FineWeb) LoRA arm. On FineWeb, a data-matched LoRA barely moves the 1.7B (10-10 §9a),
and the generic maps are compared against A directly.
