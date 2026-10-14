# HeteroFold improvement round — 11 October 2026

The completed v002 round improves observed mean answer token F1 and measured handoff latency over our original Qwen3-4B → Ministral-3-14B HeteroFold implementation. The primary SDPA quality gain is supported by its paired interval; the same-backend FA2 gain remains uncertain. Neither establishes native-model quality parity or superiority over the published paper. These are newly held-out training questions, not the previous LongBench test set.

## Confirmed quality

On 128 locked questions (64 Qasper articles and 64 HotpotQA examples), equal-task macro F1 increased from **53.5865 to 58.6341**, a **5.0476-point gain**. The paired stratified bootstrap 95% interval is **[1.3657, 9.1263]** points. Native receiver F1 was **63.1642**. The remaining native gap is **4.5302 points**; its uncertainty does not establish noninferiority.

- Qasper: original transfer **32.8129**, selected **41.1893**, native **46.6173**.
- HotpotQA: original transfer **74.3601**, selected **76.0789**, native **79.7112**. The Hotpot-specific gain interval includes zero.

The selected method reprocesses the final **256 context tokens** in the receiver, then answers the question while attending to the translated earlier cache. Think of it as translating the old notes and letting the receiving model reread the most recent passage. This is a hybrid method: the replayed tail is conditioned on an approximate earlier cache and is not a fully native tail. Its extra receiver compute is included in timing.

Selection used 64 different development questions. Six fixed candidates were compared: unchanged transfer, native first 32/128 tokens, replay last 64/256 tokens, and first 32 plus last 64. Replay-256 had the highest development macro F1 (51.8805 versus 47.3503 unchanged). The selection file was frozen before confirmation. Original model, checkpoint, prompts, sampling, and task caps were preserved.

Primary quality used SDPA and one fixed per-case sampling seed derived from seed 17. A predeclared repeat on the timed FlashAttention-2 backend also completed using unchanged code already deployed on the H100 host. Repeating these questions does not increase the independent sample size.

## Confirmation on the timed attention backend

On the **same 128 cases**, FlashAttention-2 macro F1 is **53.5499 → 57.0218**, with native **63.1259**. The observed gain is **3.4719 points**, but its paired stratified 95% interval **[-0.4883, 7.6552]** crosses zero. Thus this backend does **not yet establish a reliable macro-quality win**. Qasper is **33.2606 → 39.5272** (native 48.1032), while HotpotQA is **73.8393 → 74.5164** (native 78.1487). The Qasper gain interval is positive; the Hotpot gain is uncertain.

Backend changes alter generated answers even with the same case-derived sampling seeds. The selected candidate and data were never reselected after viewing these outcomes. The primary and backend confirmation results are both retained; the graph shows both. A larger independent confirmation set or additional predeclared seeds is needed before making a strong accuracy claim for FA2. The observed remaining gap to native on FA2 is **6.1042 points**.

## Completed latency measurements (v002)

Median of three repetitions, batch 2, two H100 80GB GPUs over NVLink, FlashAttention-2. All methods use the same text fixtures, checkpoint, immediate warmups and rotated order. Values measure handoff through first logits, not full-answer generation or serving throughput.

| Receiver context | Original transfer | Optimized without repair | Selected replay-256 | Reduction vs original |
|---|---:|---:|---:|---:|
| 4,096 tokens | 125.414 ms | 104.984 ms | 117.642 ms | 6.20% |
| 16,384 tokens | 325.372 ms | 248.507 ms | 284.011 ms | 12.71% |
| 32,768 tokens | 599.634 ms | 446.164 ms | 505.426 ms | 15.71% |

At 32K, selected raw runs span **503.827–505.698 ms**; original runs span **599.379–604.023 ms**. Three repetitions give a controlled comparison, not deployment variability estimates.

Existing-cache transfer assumes that the producer has already computed its source cache and retained source token IDs/offsets as metadata. It includes receiver tokenization/alignment, source-to-receiver payload copy, cache mapping/construction, receiver prefix, replay, and question processing. Source tokenization/prefill is excluded only in this existing-cache case.

Charging source creation too gives selected totals of **336.723 / 1,436.740 / 3,660.413 ms** at 4K/16K/32K. Native receiver totals in v002 are **435.524 / 2,063.616 / 5,132.448 ms**. The native control avoids source tokenization but still computes receiver offsets. Accordingly, native speedups are provisional pending the prepared ID-only native timing correction. Do not use the large existing-cache ratio as a fresh-request speedup.

Selected peak receiver allocated memory was **29.00 / 36.84 / 47.32 GiB**. Gather reuse retains up to 18 gathered tensors, trading some temporary memory for speed. Runtime changes reuse source-layer gathers and rotary factors while preserving BF16 arithmetic order. Original and optimized zero-repair caches and full suffix logits matched exactly at all three lengths; the repaired cache intentionally differs and is evaluated through quality.

The 32K stage breakdown explains how quality repair still wins on speed: tokenization/alignment falls from 234.840 to 124.423 ms and mapping/cache construction from 280.574 to 235.651 ms. Receiver suffix work rises from 58.619 to 119.749 ms because it now replays the tail. Copy time is essentially unchanged at 25.6 ms. The resulting net saving is 94.209 ms. Retaining producer offsets is part of this improvement, not a faster GPU mapping kernel alone.

Quality and timing use different inputs. The quality results therefore do not prove accuracy at every plotted long-context length. This round improves our prior transfer implementation, not KV-Lingo or every paper benchmark.

## Evidence and reproducibility

- Frozen protocol: `PROTOCOL.md`.
- Frozen data: `data-v002/dev.jsonl` and `data-v002/confirmation.jsonl`; `independent-verification.json` records exclusions and disjoint identities/groups.
- Development: `development-v002/{predictions.jsonl,report.json,selection.json}`.
- Primary confirmation: `confirmation-v002/{predictions.jsonl,report.json,metadata.json}`.
- FA2 confirmation: `confirmation-fa2-existing-v002/{predictions.jsonl,report.json,metadata.json}`; successful exit receipt `job-confirmation-fa2-existing-v002/exit.json`.
- Timing and exact controls: `latency-v002/{fixture.jsonl,timing.json}`.
- Successful GPU exit: `round1-v002/exit.json` (exit code 0).
- Pinned source hashes and command specification: `source-v002-manifest.json`, `spec-v002.json`.
- Exact executed source snapshot: `source-v002.tgz`, verified against the manifest.
- Independently recomputed metrics: `metrics.json`; graph: `round1-results.png` and `.svg`.

Checkpoint SHA-256: `7312f6b3ae69139260d345536e36d423439c088d76c3bcf868d0ed0a5d126c0c`.

Development cases SHA-256: `434fb75310b4906652a7ff9f8e538ed3747b94ec6c65f2000ab55c19c8a296a5`.

Confirmation cases SHA-256: `a1a046c6a388c1185b1ac2196291053de5314a7196b6e562aa863940a3559ef4`.

Run from the repository root:

```sh
research/kv-transfer/.venv/bin/python -m pytest -q tests/test_paper_optimized_runtime.py tests/test_paper_transfer_iteration.py tests/test_paper_benchmark_latency.py
MPLCONFIGDIR=/tmp/kv-cache-matplotlib research/kv-transfer/.venv/bin/python research/paper_replication/report_iteration.py --root results/transfer-iteration-20261011 --cases results/transfer-iteration-20261011/data-v002/confirmation.jsonl --backend-confirmation results/transfer-iteration-20261011/confirmation-fa2-existing-v002
```

Validation: **81 local tests passed**, Ruff and compilation passed. A separate reviewer independently rescored all 128 answers, verified hashes and split disjointness, and reproduced the reported medians from raw runs.

The report program independently rescored the FA2 answers against the same frozen references and verified matching data, selection and checkpoint identities. Both GPU jobs exited successfully. After the final run, both H100s showed 0 MiB allocated and 0% utilization; both shared GPU locks were available. No background experiment remains running for this round.

## Pending final optimization

The local v004 candidate additionally accelerates lossless Tekken byte-to-character offset conversion and removes receiver offsets from native timing. Synthetic and exhaustive Unicode tests pass; these changes have **not** been measured on the H100s and must not be credited with v002 gains. The automatic approval reviewer rejected uploading the eight source files plus specification to `ubuntu@68.209.73.165:/home/ubuntu/kv-transfer-iteration-20261011/`, requiring explicit authorization for this code transfer. User approval is pending. No blocked code was uploaded or run.
