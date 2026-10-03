# Phi→Granite memory-lifetime probe v1

Status: **PROSPECTIVE / NOT EXECUTED**. This probe cannot certify quality or promote an endpoint.

## Question

The failed retry completed 15 optimizer updates and then crossed the unchanged 43 GiB process ceiling. Post-update process memory increased in plateaus as new prefix geometries appeared. Allocator fragmentation is a hypothesis; the failed run did not record live allocated/reserved CUDA bytes per update, so it is not established by that evidence.

## Frozen inputs

The probe reuses the accepted retry-v2 code and protocol, its physical step-0 checkpoint (`f27f7e3304eddab2ea98340f057785e08596c472c77ff305b4f188349a4786c7`, 616454265 bytes), all source-capture bindings, Granite/Phi identities, seed 2026100103, and the original first 16 ordered TRAIN cases. It reads no DEV case. The first 15 original update rows are immutable numerical replay evidence.

## Intervention

Load step 0 into a fresh process and create a fresh identical AdamW optimizer. Execute the unchanged `train_core.train_step` once for each of the first 16 TRAIN cases. After the returned row is reduced to CPU/JSON data and source, alignment, render, and step references are deleted, run exactly:

1. `gc.collect()`
2. `torch.cuda.synchronize()`
3. `torch.cuda.empty_cache()`
4. `torch.cuda.synchronize()`

No data, ordering, model, adapter, dtype, objective, optimizer, clipping, seed, or resource limit changes.

## Evidence and stopping rules

For each update, record live and peak CUDA allocated/reserved bytes before the update, immediately before the lifecycle barrier, and after it. Sample the process allocation independently through `nvidia-smi` throughout the update and barrier. Fail immediately after the current operation if any observation exceeds the unchanged 43 GiB hard ceiling or the prospective 42.5 GiB abort margin, if sampling fails, or if a frozen input changes.

The first 15 rows must replay CE, KL, normalized cache MSE, total loss, and pre-clip gradient norm within absolute tolerance `1e-5`. Step 16 has no prior outcome comparator and is recorded without an adaptive numerical gate. Success requires all 16 updates, exact lineage and input bindings, all 15 replay checks, frozen Granite parameters, and strict-zero final CUDA cleanup. All trained weights are discarded.

A successful run would show only that this explicit lifetime barrier permits the fixed 16-update diagnostic under the fixed cap. It would not prove allocator fragmentation, guarantee the remaining 112 updates fit, authorize a full rerun, or provide quality evidence.
