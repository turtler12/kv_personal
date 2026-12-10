# Exact true-Mini projection gate

The compact V-only reference uses **actual Mini features** at every original token. It concatenates eight ranks of global-5 keys, then eight ranks of global-5 values, then the paired normalized input embeddings: 6,656 BF16 columns in total. A frozen 6,656×64 projection runs on CPU in blocks of 512 rows. Each compact position receives the mean projected feature of its assigned group and its own projected feature. Small reads the deterministic last eight tokens of each 64-token document block, then the fixed native suffix. The correction changes its eight global value banks in place.

## Why keep CPU projection for this gate?

The first live GPU-projection experiment matched 2,240 of 2,304 target tensors per prompt. The 64 differing tensors were the global value banks. That is not exact equivalence to the reference that supplies the quality results.

Independent CPU replay also showed that higher precision does not necessarily reproduce the BF16 reference: FP32→BF16 changed 46 and 43 projected values on the two frozen prompts; FP64→BF16 changed 44 and 40. These are numerical diagnostics, not answer-quality measurements.

The new implementation changes data movement only. It alternates two bounded pinned host buffers, copies the next 512 rows while computing the current CPU BF16 GEMM, preserves column order and the short final block, and joins every CUDA copy before releasing source storage. It retains the original CPU pooling and receiver correction.

## Required validation and timing

The separate eight-minute server-side lease first compares **all 2,304 target tensors on each of two frozen development prompts**. All eight receiver ranks must match exactly. Timings run only after that gate succeeds. This is a cache-state equivalence check; it does not itself measure new answer quality.

The mandatory timing cases are three original prompts each at 65,536 and 131,072 tokens, then one at 262,144. They use the same original input hashes as the native controls. Full request time includes deterministic grid preparation, the actual Mini pass, projection, pooling, publication, and the first Small token. Initialization and audit calls remain separately marked.

If time remains, the same services test fixed native tails covering half and one-quarter of the 64K document, and one-quarter of the 128K document. These are separate policies; no quality result is inherited from the fixed-1,024-token policy.

## Frozen execution

- Host: DeepSeek, `209.20.157.40`; no GPU call before the coordinator's explicit lease.
- Root: `/home/ubuntu/inkling-grid-true-20261210`.
- Ticket SHA-256: `e0d188b697d0071bbc933333a1ef509c3b2bd017fae2f01958f0e68ec051ca32`.
- True V-only checkpoint index: `72412f99919bd610d1e2ad0d932de7076c72f04d131a27617b92747e1fe7f4a5`.
- Mini: TP8, 8,192-token chunks, six logical visits; Small: TP8, 2,048-token chunks. Prefix caching disabled.
- Controller: `scripts/inkling_grid_true_window.py`; client: `scripts/inkling_grid_inplace_timing.py --source mini6 --projection cpu-streamed --arms cpu`.
- Raw outputs: `results/<case>/summary.json`; gate outputs also retain projected and pooled features with hashes.
- Cloud archive: `r2:onetriangle-research/inkling-2/mini-to-small/inkling-grid-true-20261210`.

The independent guard stops only this window's labeled containers, records actual remaining GPU PIDs, and releases the host no later than the granted deadline or 17:44 UTC. The long-context distilled/native window is a separate frozen ticket and is unaffected.

**Status at staging:** CPU unit checks pass; staging has passed R2 read-back verification. Actual live state parity and timing are pending the GPU lease. The 12-thread CPU projection microbenchmark (~0.105 seconds for 64K rows) excludes device copies and all model work and must not be reported as transfer latency.
