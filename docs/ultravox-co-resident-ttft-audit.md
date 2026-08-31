# Co-resident NF4 Ultravox 70B→8B TTFT audit

## Scope and invariants

This audit covers the warm, co-resident path in
`ultravox_70b_to_8b_benchmark.py`. It does not use campaign outputs or
prospective/final data.

The current path is:

1. The pinned 70B Ultravox wrapper runs an NF4, double-quantized, BF16-compute
   audio prefill on `cuda:0`.
2. Only mapper-selected K/V layers move to `cuda:1`. Unselected layer slots are
   `None` sentinels and are never read by the mapper.
3. The prepacked mapper strips source RoPE from keys, applies the original
   centered BF16 transforms, then applies target RoPE. The centered form must
   remain intact because the fused affine form can suffer BF16 cancellation.
4. The 32 mapped layer pairs are wrapped as a `DynamicCache`.
5. The frozen BF16 8B model consumes exactly the held-out boundary token, then
   decodes. Cache and position ownership are unchanged.
6. Every timed phase synchronizes its participating devices. There are no
   custom streams or events in this path.

Correctness gates that must remain true are pinned model/mapper revisions,
80→32 layer geometry, 8 KV heads of width 128, tokenizer and boundary identity,
selected-only transfer, finite mapped tensors, and mapped-cache digests.

## Bottleneck audit and decision

| Candidate | Assessment | Decision |
|---|---|---|
| Selected-layer P2P batching | The historical path issues two `.to()` calls per selected layer. Packing K/V into one tensor can reduce Python/CUDA launch and P2P setup overhead without changing any arithmetic. | **Implemented as opt-in.** |
| RoPE stripping reuse | Safe only when source layers repeat across target maps. Benefit depends on the selected map and may be negligible for near-disjoint K=2 selections. | Not changed. |
| Packed centered-map fusion | Could remove concatenations or fuse target layers, but changes reduction shape/order and therefore BF16 results. | Rejected without a dedicated numerical proof. |
| Direct cache materialization | The compatibility adapter already prefers `DynamicCache.from_legacy_cache`. Bypassing it would couple the runtime to one Transformers internal representation for small host-side savings. | Rejected. |
| CUDA stream/event pipeline | Mapping depends on transferred tensors, and source-cache production is not exposed per layer. Custom cross-device ordering adds race and lifetime hazards. | Rejected. |
| Mapping across target layers as a batch | Promising launch reduction, but source selections differ and a fused einsum can change accumulation order. | Rejected for this correctness-first change. |

The one optimization is `--selected-transfer-mode batched`. The historical
`per-tensor` path remains the default. Batched mode stacks selected K/V tensors
in original cache order and performs one device/dtype transfer. It fails closed
for non-Torch or non-stackable tensors. Returned tensors are read-only views of
the transferred batch. Mapping, RoPE, centered arithmetic, cache construction,
and decode are untouched.

## Expected benefit and risks

The expected benefit is limited to the `selected_cache_transfer` phase. It can
matter for short and medium prefixes where dozens of transfer submissions are
launch-bound. It does not reduce transferred bytes, 70B prefill, mapping, cache
materialization, or boundary-decode time. No speedup should be claimed before
the H100 gates below pass. Long prefixes may see no gain or regress because
packing performs an additional source-GPU memory write.

Risks:

- Peak `cuda:0` memory increases by one packed selected-cache payload while the
  source cache remains live.
- Selected tensors share one target allocation rather than owning independent
  storage. This is safe only while downstream mapping remains read-only.
- `torch.stack` adds source memory-bandwidth cost and requires identical K/V
  shapes, devices, and dtypes.
- Allocator state and NVLink topology can dominate small timing differences.

These risks are why the option is off by default and must not be promoted on a
microbenchmark result alone.

## Exact H100 validation plan

Do not use indices 384–454 or any prospective/final data while tuning.

### 1. Environment and topology gate

On the intended two-H100 host, record `nvidia-smi -L`, `nvidia-smi topo -m`,
PyTorch, CUDA, driver, Transformers (`4.48.2`), and bitsandbytes versions. Require
`cuda:0`→`cuda:1` peer access and no competing compute processes. Keep clocks,
power limits, MIG state, and process placement identical for both arms.

### 2. Synthetic P2P microbenchmark

Run without model or dataset access:

```bash
cd research/kv-transfer
PYTHONPATH=.. python ultravox_audio/benchmark_ultravox_selected_transfer.py \
  --sequence-lengths 256 1024 4096 \
  --source-layers 80 --selected-layers 64 \
  --warmups 5 --repetitions 30 \
  --output /path/to/scratch/selected-transfer.json
```

The script alternates arm order and synchronizes both devices around each
sample. Gate: every shape reports `bitwise_equal: true`. Inspect median, p10,
and p90. A timing win is informative, not sufficient.

Repeat with the exact selected-layer count from the frozen mapper. If practical,
also repeat at the observed non-final prefix lengths, supplying lengths only and
never opening final examples.

### 3. Real co-resident paired integration

Choose one already-authorized selection-validation example from indices
320–383. Run the package benchmark in separate fresh processes with identical
arguments, first `--selected-transfer-mode per-tensor`, then `batched`, using at
least 3 warmups and 20 repetitions. Alternate which arm runs first across at
least four process pairs. Do not modify a campaign driver.

For each process pair, use the same explicit inputs and change only transfer
mode and output path:

```bash
cd research/kv-transfer
PYTHONPATH=.. python -m \
  router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark \
  --dataset-parquet "$SELECTION_VALIDATION_PARQUET" --dataset-index 320 \
  --mapper "$FROZEN_MAPPER" --warmups 3 --repetitions 20 --local-files-only \
  --selected-transfer-mode per-tensor \
  --output "$SCRATCH/pair-01-per-tensor.json"

PYTHONPATH=.. python -m \
  router.research.real_kv_transfer.ultravox_70b_to_8b_benchmark \
  --dataset-parquet "$SELECTION_VALIDATION_PARQUET" --dataset-index 320 \
  --mapper "$FROZEN_MAPPER" --warmups 3 --repetitions 20 --local-files-only \
  --selected-transfer-mode batched \
  --output "$SCRATCH/pair-01-batched.json"
```

Use pairs 02–04 with alternating invocation order. Resolve and record the three
environment paths before starting. Do not point them into the final split.

Required equality gates for every recorded trial:

- same pinned model revisions and mapper SHA-256;
- same prompt-token digest, boundary token, and prefix length;
- same selected-source-cache SHA-256;
- same mapped-target-cache SHA-256, which is the primary bitwise gate;
- all mapped tensors finite;
- identical 128 generated token IDs and decoded text.

If mapped-cache SHA-256 differs, stop. Only if a documented backend makes
bitwise stability impossible may a predeclared tolerance gate be used:
`torch.testing.assert_close` on every mapped K/V tensor with `rtol=0.02` and
`atol=0.01`, plus identical greedy tokens. Do not accept tolerance after seeing
a failure, and do not describe such a result as bitwise equivalent.

### 4. Performance and memory promotion gates

Compare paired medians and bootstrap a 95% confidence interval for the batched
minus historical `selected_cache_transfer` time and total TTFT. Promote only if:

- the upper confidence bound for transfer-time difference is below zero;
- total TTFT does not regress at the measured prefix lengths;
- `cuda:0` peak allocation fits with at least the existing operational safety
  margin and there is no OOM across repetitions;
- mapping, materialization, boundary decode, and decode TPS do not regress
  beyond ordinary run-to-run noise.

Keep the historical default even after a passing experiment until the same
gates pass on short, median, and long non-final prefixes. Any correctness-gate
failure rejects the optimization regardless of speed.
