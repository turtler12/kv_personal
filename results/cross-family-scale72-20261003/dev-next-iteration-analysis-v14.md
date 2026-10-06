# Fixed early-layer paired-cache diagnostic

Frozen before any GPU diagnostic outputs are observed. The hardest-record-color
candidate completed independent validation with 75 of 79 development gates passing.
The canonical audit SHA256 is
47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da.
Its sparse outputs match record-order-v2 on all 768 repeated observations, and
its swapped-source outputs match on all 256 cases. Dense alone corrects one 4K
answer, introducing a dense/sparse parity failure. This does not justify another
margin-weight sweep. No final data has been used.

Run one diagnostic on the original host 209.20.157.40, source
early-layer-paired-src-v1 and output early-layer-paired-v1. Freeze the hardest
step-96 checkpoint with SHA256
e765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425.
Use immutable src-v10 production code, BF16 models and folded BF16 mapper,
sparse character-overlap alignment, and eight-layer cache chunks. Keep Llama
and mapper on GPU0 and Qwen's 80 layers on GPUs1/2/3 in groups of 27/27/26.
No training, optimizer, checkpoint selection, new data or final evaluation.

The fixed intervention replaces both K and V in target layers 0 through 19
with their native values; layers 20 through 79 retain mapped values. Twenty
layers is a single prospectively chosen quarter-depth probe, not a layer search.
Produce the full native cache using the existing unmodified runtime, then
assemble the intervention from already rotated native and mapped cache tensors.
Do not implement partial prefill, hooks, layer skipping or latency optimization
in this diagnostic. It requires a full native prefill and cannot establish a
serving-speed advantage. A partial-prefill implementation is considered only
if this diagnostic supplies useful evidence, in a separately recorded plan.

Use all 256 frozen paired development cases, 64 at each of 1K, 2K, 4K and 8K.
For each case evaluate both original and swapped context, with five arms each:

- Native cache at all 80 layers.
- Mapped cache at all 80 layers.
- Native paired K/V in the first 20 layers, mapped cache in the remaining 60.
- The same native first 20 layers, with the remaining 60 mapped from literal
  zero source features. Preserve the native context path in this control.
- Native first 20 layers with literal zero target K/V in the remaining 60.

Additionally evaluate one arm per case that keeps native original-context K/V
in the first 20 layers and uses mapped swapped-source context in the remaining
60. Score this arm against both original and swapped expected answers. This
is a source-only swap; it is distinct from changing both context paths. Require
equal target geometry before mixing; refuse a mismatch instead of padding or
realigning it opportunistically. Total: 2,816 diagnostic requests.

Each arm receives an independent clone of its prefix cache and the same frozen
question suffix. Check all layer/head/token shapes, devices, dtype and finite
values. Native and mapped outputs must match saved answer IDs and termination
flags of their corresponding completed native/sparse/wrong_native/wrong_source
reference rows. On drift, preserve partial evidence and fail. Record actual
terminal EOS IDs in the new rows. Earlier rows omit those IDs, so old/new parity
is restricted to saved answer IDs and termination flags. Record first-logit
finiteness, correct answer likelihood, exact outputs, placement and source hashes.

Report rescue of mapped failures and regressions on mapped successes, by length
and context, together with all controls. Native early layers introduce a second
context-information path. Success under literal source-zero, native-early-only
or resistance to the source-only swap is evidence of that dependence; never
alter or hide the native path to manufacture a passing control. Do not promote
this diagnostic to an accepted pure-transfer candidate. Existing 79 development
gates and the fresh-final firewall remain unchanged. Any later hybrid serving
claim needs an explicit method definition, honest controls and paired total
latency including its native partial prefill, fresh source prefill and cold metadata.

Admit once, only after completed independent development validation and reviewed
source/hash checks, under the nonblocking h100-campaign.lock. Recheck empty
GPUs0-3 and at least 74,000 MiB free on each. Pass the lock to the child for its
entire lifetime. Preserve unrelated GPU4-7 jobs, all prior attempts and the entire
host192.222.52.111. No services stopped, data deleted, or private checkpoints,
frozen datasets or tensor arrays transferred. Retrieve only generated result
rows and hash/count/provenance metadata. Independently validate complete pairing,
reference parity, decoding and controls before drawing a conclusion. These are
adaptive synthetic recall diagnostics on trained lengths, not language benchmarks.
