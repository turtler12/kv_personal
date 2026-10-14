# Values hurt more overall in the current ladder pilot

The completed oracle-substitution experiment covers all ten trained adjacent
directions from 0.6B through 32B, on the same 128 held-out questions per direction.
Values produce the lower accuracy in seven directions; keys in three. The mean
accuracy difference is **6.875 percentage points against values**, with a paired,
task-stratified 95% bootstrap interval of **3.984 to 9.766 points**. This is a
result for the frozen pilot adapters, not a universal property of Qwen caches.

Average accuracy across the ten directions:

- Native K and native V: **72.109%**.
- Translated K and translated V: **43.672%**.
- Translated K with native V: **56.016%**.
- Native K with translated V: **49.141%**.

Starting from the actual translated cache, substituting native values improves
accuracy by **12.344 points** on average; substituting native keys improves it by
**5.469 points**. This makes the value mapping the more promising aggregate
target for improvement, while preserving per-direction diagnostics.

The strongest value-side deficits are **32B→14B** (26.563-point difference between
the two mixed conditions), **14B→8B** (22.656 points), and **8B→14B** (18.750 points).
For 32B→14B, replacing values raises accuracy from 21.094% to 57.031%; replacing
keys raises it to 30.469%.

The clear key-side exception is **0.6B→1.7B**: key-only translation scores 41.406%
and value-only translation 61.719%, a 20.313-point difference against keys
(95% interval 10.156–30.469 points). The differences for 4B→1.7B, 4B→8B, 8B→4B,
and 14B→32B have intervals spanning zero; do not treat their numerical ordering
as a resolved bottleneck. In particular, the well-performing **8B→4B** pilot
does not show a clear preference between repairing K or V.

K/V effects are not additive. For 14B→32B, either native-component substitution
substantially repairs the joint translated cache. For 1.7B→0.6B, both-translated
accuracy exceeds both mixed conditions and the native baseline. Improving an
adapter is not guaranteed to behave like substituting an oracle component.

## Evidence and limits

All 1,280 direction–question records contain all four conditions: 5,120 scored
condition records. Reused native scores correspond to identical receiver and
question inputs. Native and fully translated predictions and candidate log
scores replay the original pilot **exactly**: zero mismatches and maximum
absolute log-score deviation zero. SHA-256 checks pass for every scored cache
file, adapter export, and collected result file. The GPU job exited with code 0.

The fixed sample has 32 questions each from ARC Challenge, MMLU Redux, MedQA,
and OpenBookQA. The adapters received 256 Phase I and 32 Phase II updates.
Intervals resample question IDs together across directions and preserve task
counts; they do not measure variability across training seeds. Per-direction
intervals are not corrected for multiple comparisons.

This diagnostic excludes zero-shot Base/Instruct substitutions and the separate
full-budget replication checkpoints. Native components require receiver prefill
and serve only as diagnostic oracles. The full-budget campaign resumed afterward,
and a fresh evaluation write was verified.

Validation: **59 local tests passed**, including cache/scoring regressions,
component selection, the full four-condition CPU integration test, artifact
integrity, and paired-bootstrap clustering. Seven diagnostic tests also passed
in the remote runtime. Ruff and compilation checks passed; the figure was
visually checked.

## Artifacts

- [Plot](report/kv-ablation.png) and [vector plot](report/kv-ablation.svg).
- [Per-direction accuracy, recovery, KL, NLL, and intervals](report/directions.csv).
- [Per-task accuracy](report/per-task.csv) and [summary](report/summary.json).
- [Protocol](PROTOCOL.md), [run manifest](run-v003/manifest.json), and
  [result checksums](run-v003/complete.json).
- Raw four-condition observations are retained in `run-v003/*.jsonl`.
- [GPU completion](evidence/lease-v003/exit.json) and
  [verified original-campaign resume](evidence/resume-verification.json).
