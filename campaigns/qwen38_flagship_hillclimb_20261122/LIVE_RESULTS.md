# Qwen3.5-4B to Qwen3.8-27B flagship hill-climb

Campaign date: 2026-11-22

## Frozen development baseline

Pipeline: `configs/pipelines/qwen3.5-4b-q38-hill-smoke-20261122.toml`

All arms used the same 20 items per benchmark, local Hugging Face backends, thinking off, and the frozen execution scorers.

| Benchmark | Source native | `sup1k_s2_tok` | Receiver native | Mapped vs source | Mapped vs receiver |
|---|---:|---:|---:|---:|---:|
| BigCodeBench | 0.350 | 0.450 | 0.550 | +0.100 | -0.100 |
| DevEval | 0.350 | 0.400 | 0.500 | +0.050 | -0.100 |

Paired receiver-native comparisons reported by `kvt compare --phase screen`:

- BigCodeBench mapped difference: `-0.100 [-0.300, +0.095]`, n=20.
- DevEval mapped difference: `-0.100 [-0.143, +0.000]`, n=20.

The smoke completed 20/20 steps on the 3xH100 pod.

## Scoring parity repair

The first BigCodeBench scorer build resolved newer transitive packages and produced environment lock `759ff963cd45`, which did not match the frozen plotted lock. Commit `f09e4ab` makes the builder reapply the complete `bcb_venv_freeze.txt` package set without dependency resolution. The live environment was repinned and verified:

```text
BCB_LOCK have=31ee2bc7f098 want=31ee2bc7f098
```

The repaired environment then scored all three cached BigCodeBench arms successfully.

## Data and alias pins

- Frozen item lock: 14 evals, 3,105 rows, SHA256 `6f58684fef039019a3d0d0cc086c36b23d439d4f21b101e14e54dad8ecc3b986`.
- DevEval Qwen3.8 task pin: 520 docs, train 454, val 66, SHA256 `f0c98c8b0f538a85c51f4f0dff470f663867a93136d28f17f43d76363795ce9b`.
- BigCodeBench Qwen3.8 task pin: 626 docs, train 564, val 62, SHA256 `f85ac299394a782c33f62b41f7d30acd2ca5580b2ec4d01d19a76314a7f632eb`.
- Trace aliases retain their Qwen3.8 datasets while validating under the base `deveval` and `bcb` benchmark identities.

## First hill-climb: task-specific maps

Pipeline: `configs/pipelines/qwen3.5-4b-q38-taskmaps-dev20-20261122.toml`

Candidate arms:

- `task_deveval_qwen38`
- `task_bcb_t1024_qwen38`
- canonical `sup1k_s2_tok`

The plan has no paid calls. It generates receiver task traces, builds task-specific stats, fits the two specialized maps, and scores all three maps on both frozen n=20 development benchmarks. Promotion requires at least +3 percentage points on the map's own benchmark, positive paired direction, no more than -2 points on the other hard coding benchmark, and later regression guards.

### BigCodeBench task map

`task_bcb_t1024_qwen38` completed on 2026-11-22 and passed the development-screen gate:

| Arm | BigCodeBench n=20 |
|---|---:|
| canonical `sup1k_s2_tok` | 0.450 |
| `task_bcb_t1024_qwen38` | 0.500 |
| paired delta | +0.050 |

The candidate and canonical score files contain the same 20 item IDs. The paired direction is 2 wins, 1 loss, and 17 ties. A seeded paired bootstrap gives a 95% interval of `[-0.100, +0.200]`, so this is a screen promotion rather than final confirmation.

The checksum-verified durable map is `c255549056e57918` with a 30,750,624,168-byte `map.safetensors`. After verification, the exact hot map, completed stage-1 resume scratch, and 277 GB tmpfs stats were removed. The DevEval-only candidate is now running with the same sequential storage-safe procedure.

### DevEval long-document capture repairs

The frozen DevEval task pin includes 209 stage-1 training documents totaling 471,331 Qwen3.8 tokens, with individual documents up to 21,356 tokens in the selected training set. Two independent transient-memory limits were exposed before the candidate could finish:

1. The original moment-product block tried to allocate a 9.00 GiB temporary. Commit `832d3d7` added the speed-only, key-neutral `moments_chunk_rows` control and pins this pipeline to 256 rows.
2. With moment products bounded, tensor-parallel full-document slot gathering later exhausted the remaining device memory while allocating a 90 MiB all-gather temporary. Commit `2f850db` adds the speed-only, key-neutral `slot_gather_chunk_rows` control. TP gathers now fill one preallocated exact output in 256-row pieces, preserving rank order and values while bounding collective temporaries. This removed the concatenation temporary, but the 90 MiB full gathered output itself still did not fit on a later 21k-token document with only 22 MiB free.
3. Commit `4e92b6e` switches this development pipeline to the speed-only `tensor_parallel = "off"` layout. The real 3x85 GB planner places the source on GPU 0 and layer-splits the receiver across GPUs 0 and 1, removing TP slot gathering entirely while preserving the map and stats keys.

The focused exactness and plumbing tests pass. The first bounded-gather run reproduced the remaining full-output limit at 80/209 documents, its automatic retry was stopped after 10 documents, and the key-unchanged layer-split DAG was then launched with all six receiver trace shards reused.

## Cross-task confirmation

Pipeline: `configs/pipelines/qwen3.5-4b-q38-taskmaps-confirm100-20261122.toml`

This is a frozen-prefix n=100 confirmation of the canonical `sup1k_s2_tok`, `task_deveval_qwen38`, and `task_bcb_t1024_qwen38` maps on both `deveval@off` and `bcb@off`. The task recipes use explicit evaluation scopes rather than `own_task`; that scope is metadata outside `MethodConfig`, so the canonical stats and fit identities are unchanged. All generation backends are local Hugging Face and `allow_paid = false`.

CPU-only planning and focused validation, safe on a workstation and not the live pod:

```bash
CUDA_VISIBLE_DEVICES='' uv run python -m pytest tests/config/test_validate.py -q
CUDA_VISIBLE_DEVICES='' uv run python -m kvt run configs/pipelines/qwen3.5-4b-q38-taskmaps-confirm100-20261122.toml --plan --gpus 4x80 --no-restore
```

After the three canonical map artifacts have been restored on the intended GPU worker, launch the resumable confirmation. The planner must report the existing fit steps as done; do not launch if it proposes a new fit:

```bash
uv run python -m kvt run configs/pipelines/qwen3.5-4b-q38-taskmaps-confirm100-20261122.toml --plan --gpus 4x80
uv run python -m kvt up configs/pipelines/qwen3.5-4b-q38-taskmaps-confirm100-20261122.toml
```

Compare every map against the canonical generic map on both frozen evaluations:

```bash
uv run python -m kvt compare configs/pipelines/qwen3.5-4b-q38-taskmaps-confirm100-20261122.toml --phase screen --evals 'deveval@off' 'bcb@off' --arms 'map:*' --base 'map:sup1k_s2_tok'
```

## Prepared follow-ups

- `1044af5`: mixed generic plus DevEval/BCB stage-2 data candidate with strict train/validation isolation.
- `74dbd7e`: one-knob retrieval repair candidate and frozen dev39 RULER/MRCR/LoCoMo pipeline.
- `832d3d7`: speed-only moment-product row chunking for long stage-1 documents.
- `2f850db`: exact bounded tensor-parallel slot gathering for long stage-1 documents.
- `4e92b6e`: key-neutral layer-split fallback for long DevEval capture and training.
- `d06d3cd`: streamed Qwen prefix position-tensor reuse optimization, not deployed during the active run.
- Retained checkpoint selection was ruled out because durable storage and all 16 exact-pair R2 map objects contain no checkpoint-like artifacts.

## Relevant commits

- `1335925` frozen scoring parity manifest and pipelines
- `7561b9e` Qwen3.8 task pin provenance
- `0690703` frozen parity item lock
- `a886704` task trace alias benchmark identity
- `1044af5` mixed coding stage-2 candidate
- `f09e4ab` frozen BigCodeBench transitive versions
- `d06d3cd` streamed Qwen position reuse
- `832d3d7` bounded moment-product rows
- `2f850db` bounded tensor-parallel slot gathers
- `4e92b6e` layer-split long-document fallback
- `74dbd7e` retrieval repair contrast
