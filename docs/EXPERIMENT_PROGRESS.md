# Experiment progress — start here

Updated 2026-10-14 after the seven-host cleanup and during DeepSeek host preservation. This is the entry point for the next research iteration. Read the relevant study note and its primary evidence before choosing a new run.

## Research history

- [Qwen → Ministral, paper replications, dense transfer and domain ablations](experiment-memory/ministral-and-replication.md)
- [Cross-family scaling, long-context transfer and the four-model study](experiment-memory/cross-family-and-model-mesh.md)
- [Earlier Qwen/MoE, Ultravox audio, Llama/Minitron and DeepSeek studies](experiment-memory/qwen-audio-and-early-studies.md)

These notes distinguish measured findings, intermediate diagnostics, failed or invalid comparisons, and proposed next experiments. A completed process is not evidence that a scientific hypothesis passed. Compare quality and latency only within a matching dataset, split, sample count, context length, precision and timing protocol.

## DeepSeek preservation in progress

The eight-H100 host has an explicitly approved private backup and conditional verified-file cleanup in progress. The research campaign and GPU servers have stopped; all eight GPUs were observed idle. App-service shutdown is still pending a separate approval. See the [preservation status and remaining gates](../results/deepseek-preservation-20261014/README.md). The [new dense-latent findings](../results/deepseek-preservation-20261014/research-summary.md) preserve both completed 4B↔8B directions and the timestamped partial 4B→14B evaluation. Bulk checkpoints and captures are being copied outside Git; initial copy completion alone is not verification.

## What survived

The [local inventory summary](../results/research-memory-20261014/inventory-summary.json) and [per-file inventory](../results/research-memory-20261014/local-files.csv) record **53,887 local result files**, totaling **256,759,560,994 logical bytes** at the initial snapshot. File presence is verified by filesystem inspection; checkpoint contents, completeness and loadability were not tested.

Important surviving material includes:

- Four-model communication: approximately 145.2 GiB, including 2,386 tensor/checkpoint files, plus reports and per-example evaluations.
- Early cross-family work: approximately 60.4 GiB, including captured tensors and mapper artifacts.
- Paper replication: local HeteroFold folded checkpoint and KVLingo seed 42/43/44 checkpoints exist, along with reports. Do not infer that all training captures survived.
- Minitron/Llama: local trained artifacts and intermediate validations exist.
- Qwen/Ministral: extensive development reports, audits and diagnostic tensors exist. A diagnostic tensor is not necessarily a resumable trained mapper.
- Ultravox and Qwen sibling studies: some local residual/mapper files exist; use the inventory to identify exact paths.

**Git contains a different subset from the local filesystem.** At the initial inventory, 26,698 existing files were Git-tracked; most bulk tensor/checkpoint bytes were ignored local files. The inventory is not a backup and does not upload those bytes. [Archive provenance and preservation limits](../results/research-memory-20261014/README.md) explain the evidence snapshots and their hashes.

## Cleanup boundary and restart conditions

The [cleanup receipt](../results/research-memory-20261014/evidence/results/gpu-cleanup-20261014/REPORT.md) records removal of host-local experiment data on `experiments`, `general_instinct_wan_ltx_lingbot`, `audio_qwen`, `lily`, `scaling up`, `exp_2`, and the unnamed four-H100 host. Old launch records and remote checkpoint paths for those machines are historical references. Do not assume they remain runnable or that a historical PID is active.

External shared volumes were preserved and detached; their automatic remount entries were disabled. Their contents have not been fully copied into this research-memory archive. The eight-H100 `deepseek_host` was left untouched. Its last inspected dense-latent campaign was evaluating Qwen3 4B→14B, with further pairs queued; that is a timestamped observation, not a current liveness guarantee.

The Qwen→Ministral automation is paused, and the associated task acknowledged it will not launch more work until requested. This documentation does not authorize restarting experiments or reattaching storage. Retained local findings can guide a new user-authorized iteration; rebuilding a deleted environment or checkpoint requires explicit identification of the surviving source or retraining inputs.

## Before the next iteration

1. Read the study note, then the linked raw report. Confirm whether a finding came from development, held-out evaluation, a diagnostic, or an invalidated run.
2. Check the existing controls and failure diagnoses before repeating an approach. Keep negative results and record why a comparison was invalid rather than silently replacing it.
3. Locate the exact dataset/configuration/code version and any local checkpoint in the inventory. Verify checkpoint integrity and compatibility before relying on it; a path mentioned in an old JSON file does not prove the file exists.
4. Write the new hypothesis, model direction, evaluation split, success criterion and baseline before launching. Confirm available resources afresh after the user authorizes a run.
5. Save intermediate scalar metrics, per-example evaluation results, configuration, seeds, code revision, errors, and final findings into the campaign's `results/` directory. Link the new run from the relevant study note.
6. Keep large weights/captures in a separately verified artifact backup; record location, size and content hash. Before future cleanup, confirm which artifacts are backed up, reproducible, or explicitly disposable.

## Run record template

```text
Run ID / date:
Hypothesis and model direction:
Method, code revision, configuration, seed:
Dataset version / split / n / context length:
Baselines and controls:
Intermediate milestones and failures:
Final metrics, units, denominator and uncertainty:
Validity limits / invalidated comparisons:
Conclusion and next unresolved question:
Evidence paths and hashes:
Checkpoint location, integrity check and backup status:
```
