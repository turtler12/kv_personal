# Novel routing cohort: source capture only

Capture all64 prospectively prepared semantic cases, original and
counterfactual variants, for128 Qwen3 source prefills. The cohort has32
optimization cases and32 one-use internal-validation cases. The separate
recipient training/measurement study remains unlaunched and requires its
own final reviewed contract. Source capture computes no recipient answers,
NLL, accuracy, margin or quality decision; no case is selected or discarded
using model output. All128 captures are retained.

Use the independently reviewed current prepared/corpus/audit artifacts and
bind their complete serialized sizes and SHA256 hashes in the capture
protocol. Preserve the rejected earlier data drafts. The generated cohort
has17,570,267,136 raw source bytes, maximum1293source prefix tokens and
381,321,216bytes for oneFP32 content tensor. Actual serialization and
sidecars are measured, and the whole persistent corpus is separately
admitted on disk. The runtime helper's per-case4GiB spool bound and2GiB
resident-copy bound remain unchanged. Each case's two source artifacts and
sidecars must fit that spool bound.

Read-only source execution: bound Qwen3-4B-Instruct-2507 revision
cdbee75f17c01a7cc42f958dc650907174af0554, CUDAFP16 eager attention,
TF32 disabled, no source parameter gradients. Only source prefix IDs are
forwarded once per capture. The established helper verifies the complete
input hash and exact no-cache source-forward trace. Target tokenization
uses the pinned Phi tokenizer onCPU; no Phi model is loaded. Every variant
must reproduce the prepared source and target token/semantic geometry.

Artifacts keep the existing counterfactual-content-artifact/v2 structure,
including tensor/file hashes, model and token provenance, raw/serialized
bytes, semantic metadata, and observed source-forward trace. The new
manifest binds all128 artifacts in frozen order with explicit split and
category. Do not use an old58-capture or29-pair schema for this cohort.
Verify completed artifact hashes and serialized sizes before manifest
publication. Existing outputs cause an error; no overwrite, cleanup of
research artifacts or implicit retry is allowed.

OnGH200 under /home/ubuntu/model-mesh-20260926/learned-source-layer-routing-v1/,
reuse the established persistent lock without unlink or replacement.
Inspect local and both remote GPU process inventories before launch;
preserve unrelated service25085 and all other workloads. Admission requires
64GiB free, the existing52GiB allocator/60GiB own-process ceilings, and disk
space for the entire raw corpus plus512MiB metadata/serialization/journals,
two392MiB future endpoints, one392MiB atomic endpoint allowance, a separate
4GiB per-case spool allowance, and30GiB free reserve:55,847,485,440bytes.
These are conservative allowances, not measurements of additional copies. No
pending H100 tensor upload is attempted or rerouted.

The dedicated source process has an1800second failure ceiling and a detached
monitor that can stop only its own child process group. Retain RUN/DONE or
FAILED, exit, resource and cleanup evidence. Strict final allocated and
reserved CUDA bytes must be0. Preserve primary and cleanup errors. Before
any recipient job, independently verify completion, all128 artifact hashes,
source-process and monitor exit, and unchanged free persistent lock. A
successful source capture is not authorization for recipient execution or
any quality/route qualification claim.
