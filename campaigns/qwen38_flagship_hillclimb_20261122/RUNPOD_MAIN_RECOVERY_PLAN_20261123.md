# RunPod main-work recovery onto auxiliary H200s

Prepared 2026-11-23. This is a launch plan only. It does not start, stop, pause, or mutate a workload.

## Immutable ownership and cell inventory

The provider owner remains **RunPod** for every cell below, regardless of which RunPod H200 executes the recovery. Never merge these files into a Lambda result root or label an auxiliary executor as a new provider.

Main RunPod owns exactly 19 result cells:

1. `map:task_bcb_t1024_qwen38_frozen` on all 13 parity evals:
   `parity_mbpp257`, `parity_humaneval164`, `parity_bcb100`, `parity_math500`, `parity_arc_chat`, `parity_contractnli300`, `parity_longhealth200`, `parity_bamboo84`, `parity_ruler200`, `parity_mrcr200`, `parity_locomo200`, `parity_quality200`, `parity_longbench2_200`.
2. `map:sup1k_s2_tok` and `map:task_deveval_qwen38_frozen` on each of `parity_mrcr200` and `parity_longbench2_200`, four cells total.
3. `native:receiver` on `parity_mrcr200` and `parity_longbench2_200`, two cells total.

The recovery configs partition these 19 cells without overlap:

| H200 after quiescence | Config | Cells |
|---|---|---|
| auxiliary A | `configs/pipelines/qwen3.5-4b-q38-runpod-recovery-h200-a-20261123.toml` | BCB map on math500, bamboo84, locomo200, MRCR; generic and DevEval mapped arms on MRCR |
| auxiliary B | `configs/pipelines/qwen3.5-4b-q38-runpod-recovery-h200-b-20261123.toml` | BCB map on MBPP, BCB, ARC, LongHealth, LongBench2; generic and DevEval mapped arms on LongBench2 |
| auxiliary C | `configs/pipelines/qwen3.5-4b-q38-runpod-recovery-h200-c-20261123.toml` | BCB map on HumanEval, ContractNLI, RULER, QuALITY; both receiver-native long cells |

## Mandatory launch gates

All gates are fail-closed. If any check is uncertain, do not launch that recovery lane.

1. **Assigned auxiliary shard is quiescent.** Its runner has no running/claimed step and its heartbeat/status has stopped advancing for at least `stale_after_s` (300 seconds). Quiescence of A authorizes only recovery A, and likewise for B/C.
2. **Main writer is quiescent for the cells being transferred.** No main RunPod process may still own or append any result path assigned to that recovery config. A stale heartbeat alone is insufficient if a live process or `WRITERS` claim remains.
3. **Snapshot after quiescence.** Take one immutable point-in-time copy of the main RunPod durable root after gate 2. Record source root, snapshot ID, UTC time, git commit, and the SHA-256 of every copied RowLog.
4. **Isolated recovery roots.** Restore the same main snapshot into three new roots, for example `runpod-recovery-a`, `runpod-recovery-b`, and `runpod-recovery-c`. Do not point two runners at one writable root. Do not restore Lambda results into these roots.
5. **Plan only before execution.** In each isolated root, run `python -m kvt run <config> --plan`. Require the plan to contain only the cells in the table above, `allow_paid=false`, local `hf` backends, and one GPU with TP1.
6. **Memory preflight for long cells.** The long MRCR/LongBench2 configs are TP1 on H200. Require the plan/runtime estimator to fit the available H200 memory. If it does not, leave those cells on the main TP2 owner or schedule them later on two quiescent H200s with a separate TP2 config. Never silently shorten prompts or lower `n`.
7. **Resume evidence.** Before launch, enumerate each requested cell's existing result key and row IDs in the snapshot. The recovery plan must use the same result key. A changed key means no deduplication and is a hard stop.

## Why completed work is not duplicated

`kvt.evals.run` computes work as wanted item IDs minus IDs already present in the base RowLog and all of its shard RowLogs. Starting from the post-quiescence main snapshot therefore schedules only missing IDs. This is safe only when the result key is identical and no other writer continues after the snapshot.

Do not create hand-written reduced-`n` configs. Do not delete partial RowLogs. Do not concatenate JSONL files. Preserve the header and trailing newline. A completed cell should produce zero generation work under `--plan`/status and remain untouched.

## Reconciliation after recovery

1. Let each recovery root finish independently. Keep all three roots immutable afterward.
2. For every cell, compare the union of `rid` values against the frozen wanted set. Require exactly the wanted cardinality, no duplicate `rid`, one consistent `result_key`, `eval_id`, arm identity, model pins, code commit, and scorer identity.
3. Retain a provenance manifest that identifies the provider as `runpod`, the executor as `runpod-aux-h200-{a,b,c}`, and the parent main snapshot ID. Executor is operational metadata, not provider ownership.
4. Curate from disjoint RunPod roots only. `kvt.analysis.curate` must see exactly one complete candidate per requested cell. Ambiguity, mixed base-plus-shards, missing shards, torn files, or duplicate complete candidates is a hard failure.
5. Publish/copy to the final RunPod-owned curated root atomically. Only after curation succeeds should downstream analysis read the recovered cells.

## Forbidden actions

- Do not stop or pause any current runner as part of this plan.
- Do not launch recovery before both the auxiliary-specific and main-cell writer gates pass.
- Do not let main and recovery append the same cell concurrently.
- Do not reuse Lambda's root, copy Lambda rows into a RunPod root, or change provider attribution.
- Do not rerun completed IDs, change item pins, alter prompt rendering, reduce sample counts, or replace long cells with truncated variants.
