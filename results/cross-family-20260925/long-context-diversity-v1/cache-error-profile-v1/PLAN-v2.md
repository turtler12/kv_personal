# CPU cache profile: bounded token batches

Retain every scientific choice in the original PLAN.md: same24TRAIN cases, step256
translator, BF16 source/target captures, CPUFP32 predictions, FP64 metrics, row masks,
all5,184records, equal-case and element-weighted summaries, and all interpretation limits.
The original run, code, protocol and failed artifacts remain unchanged.

CPUv1 completed19cases/4,104records, then failed its next pre-case resource check at
peakRSS3,686,531,072bytes, above the unchanged3GiB limit. No full summary or successful
final checks were produced. These partial rows are a compatibility reference only.

For CPUv2, allocate one FP32[36,T,2048] prediction tensor and fill it using calls to the
same frozen mapper on consecutive64-token source slices. The mapper operates separately
at each token position, so this preserves its real-valued function while bounding
intermediate activation memory. CPU floating-point results can depend on batch shape.
No parameter, layer, position, normalization, dtype, metric or case is omitted or changed.

Before accepting this run, compare all4,104 previous rows with their matching new rows.
Require exact identities/counts and compare all seven sufficient statistics using
abs(new-old)<=1e-6+1e-5*abs(old). Additionally apply the same tolerance after dividing each
statistic by its element count. This applies equally to squared, absolute, signed and
centered-target-energy sums. Both raw-sum and per-element comparisons must pass. Record
every failure and the maximum raw and per-element deviation per metric;
do not filter previous rows or relax thresholds after observing CPUv2. This numerical
compatibility check is not an answer-quality gate or a successful lifecycle claim for v1.

Bind the original failed run's rows, failure, independent partial-evidence review and
separate process-release receipt. CPUv2 still requires3GiB peakRSS,33,527,681,029bytes
free disk, memory-free>=70%,64MiB output cap, exclusive output and1,200second timeout.
The GPU mechanism experiment remains unchanged and blocked below39,617,495,045bytes.
