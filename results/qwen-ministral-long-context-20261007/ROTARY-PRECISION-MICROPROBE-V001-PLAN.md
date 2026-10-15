# Rotary precision microprobe v001: fixed preregistration

This is a no-model-weights numerical prerequisite, selected after the unchanged
native reconstruction gate failed reproducibly on DEV32K prose41. It does not
score answers, repair gates, train a mapper, evaluate FINAL, or claim transfer.

Use the pinned Ministral3 rotary implementation and target config. Instantiate
only its rotary module; retain constructor-created inverse frequencies exactly.
Use BF16 activation dtype, batch1, head_dim128. Two frequency-buffer conditions
are fixed in advance: constructor dtype and explicitly BF16-rounded frequency
buffers. The latter is a sensitivity check for a possible loader cast, not a
claim about actual loaded-LM buffer dtype; that dtype was not retained earlier.
Do not load model weights to settle this within this probe.

The single case is dev-b32768-prose-00041-AF40440C28. Completed collision CPU
binding yields prefix32557, suffix57, eight gold answer tokens; only sequence
lengths, never answer IDs/text, enter this no-language-model test. Inspect full
positions0..32613, prefix0..32556, suffix32557..32613, and nine independent decode
calls at32614..32622 (eight answer tokens plus EOS reservation). Two complete
repeats per policy, policies high then highest, each in a fresh child process.
Set only torch.set_float32_matmul_precision(policy); never combine with the new
fp32_precision API or backend/dtype/masking changes. Record readback and relevant
runtime flags. Children use physical Lily CUDA1, visible devices0,1.

Capture actual internal FP32 rotary frequency matmul outputs, actual position
vectors and returned BF16 cosine/sine. Independently compute explicit bmm and
save equality/difference/hash receipts; avoid a second redundant full frequency
copy. Preserve inv_freq/original_inv_freq and shapes/strides/dtypes. Compare on
CPU: full prefix slices vs prefix-call output, full suffix slices vs suffix-call
output, high vs highest, and both repeats. Decode comparisons use identical
absolute positions. Comparisons are exact bitwise equality with maxabs and finite
checks, without tolerance widening. All non-equality and failed calls remain.

If all corresponding frequencies/cos/sin are equal, close the tested rotary
precision effect for these two buffer conditions and positions. This does not
exclude other shape-dependent arithmetic, other FP32 operations or a different
loaded-LM buffer state. If any differ, report numerical sensitivity only; a fresh
preregistered full-model panel would still be needed to link it to greedy output.
No automatic full-model follow-up or adaptive flags are included.

Admission: inspect current workers and acquire campaign-supervisor.lock,
source64-resource.lock, /tmp/onetriangle-gpu-0.lock and gpu-1.lock; require both
exact Lily UUIDs idle. Preserve other tasks, fail rather than queue/preempt.
Bound the whole parent/children job to120s,4GiBgroupRSS,1GiBpeak CUDA allocated
per child,512MiB artifacts. No network or model-weight files in worker. Parent
performs CPU comparisons after children and must not initialize CUDA.

Estimated primary payload400,816,128bytes plus4,175,168position bytes and64MiB
reserve totals472,100,160bytes, below536,870,912. The actual saver must enforce
the cap and preserve partial failures. CUDA context/workspace usage is measured
separately from tensor payload; artifact bound is not a GPU-memory claim.

Primary references: PyTorch2.9 precision API documents high as permitting reduced
internal FP32 matmul precision and highest as using FP32; it does not change BF16
GEMMs to FP32. Runtime remains torch2.9.1. K=1 does not establish TF32 exclusion
or actual dispatch. References are retained in design.json. Original success
gates and earlier failed attempts remain unchanged.
