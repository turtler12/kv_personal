# Rotary precision microprobe v001 result

The tested rotary-precision explanation is closed: every recorded comparison
was bitwise equal. This does not repair the unresolved full-model native cache
reconstruction mismatch or establish transfer quality.

## Execution and evidence

Lily GPU1 attempt `rotary-precision-v001-lily-gpu-20261014T193246783296Z`
completed exit0 in12.19099s, supervisor92191/worker92192. Exact GPU UUIDs were
idle and all four existing locks held. No LM weights, tokenizer, mapper,
training, answer generation or FINAL data was loaded. Parent comparisons were
CPU-only. Child peak CUDA allocation126,352,384bytes; process-group peakRSS
1,265,803,264bytes. Complete retained artifacts405,730,243bytes (<512MiB).

Pinned Transformers5.0 Ministral YaRN constructor and target text config were
used at the original failed case's actual32557-prefix/57-suffix positions and
nine subsequent decode positions. Separate processes used high and highest
float32 matmul precision; each ran two repeats for constructor FP32 frequency
buffers and explicitly rounded BF16 sensitivity buffers. The latter is not a
claim about the loaded LM's original buffer dtype. Recorded TF32 readback was
true/false as intended; both overriding environment variables were absent.

The worker recorded208 exact comparisons:96 actual-versus-explicit frequency
BMM results,48 repeats,48 cross-policy records and16 full-versus-split records.
Every tested frequency, BF16 cosine and sine comparison was identical.
Independent CPU audit verified96 saved-artifact hashes and recomputed all96
frequency products from recorded inverse frequencies and positions. It checked
816 tensor equalities, actual positions, buffer dtypes,16 full/split records,
48 repeat records and48 cross-policy records. All passed.

Independent evidence: `rotary-precision-microprobe-v001/independent-audit-v001/`;
audit code SHA74b1186da044bc453ab93e9524d3155799e522a65a90ea59b247b71b5c91c221;
audit output SHA535b532bf49c3198a225088e9ebe46ac4d1bc05740b3985466c5fc091141f27b.
The96 raw PT artifacts remain at the exact Lily attempt path. Local transport
contains source JSON receipts and hashes, not duplicate raw tensor copies.

## Scope and next action

This excludes the tested rotary-policy effect at these positions and these two
buffer conditions. It does not exclude BF16 GEMM, attention or other full-model
shape-dependent differences. No native or transfer gate passed. A full-model
high-versus-highest rerun is not justified by these equal rotary results alone.
Continue the separately preregistered48-case support-oracle evaluation and
investigate the remaining full-model reconstruction difference separately.

The first v001 admission failed before GPU work because it rejected a normal
HF snapshot config symlink. v002 narrowly accepts the pinned hash-verified
config blob; scientific design and worker are unchanged. Both attempts and
immutable deployments are preserved. No success gate was weakened.
