# Fresh heldout evaluation of the diversity-trained translator

Freeze seed 20261007 before generation. This evaluation concerns the auxiliary
TinyLlama-to-Qwen translator only. It cannot qualify a four-model mesh route.
The diversity development experiment passed all unchanged advancement gates,
with step 256 selected before controls. Evaluation recovery completed with
14,336 scored rows (nine original groups and five recovery groups) plus eight
separate parity probes. Independent completion receipt SHA-256
4f5a29623c0d9351308e33994acae03fa770bc71d8a42a4e22b4e4b411682bdf
and the separate operational release receipt establish eligibility for this
new test. Original training failure and prior heldout failure remain intact.

## Fixed candidate and fresh test data

Evaluate only step 256, checkpoint SHA-256
fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae,
331,969,187 bytes. Frozen selection SHA-256
550ce3135e8ba7802c32f1de5a75ba3684d89af81e4144f865bb0e6fcb200158.
No training, reselection, parameter updates, capture decoding, checkpoint
copies or outcome-based filtering. Generate 192 fresh factual bases at
90, 256, 512 and 1,024 target prefix tokens (tolerance eight), one question
per base per length, totaling 768 cases. Length variants share facts and
questions; do not treat them as independent factual samples. Balance query
position, answer color and filler placement using the prior generator.
Exclude all discoverable and protocol-bound prior identities, original and
swapped facts and prefixes, including both prior curriculum heldout sets
and diversity training/development. Check token boundaries, actual tokenizer
ID hashes, source length at most 2,048, and identical swap cache geometry.

## Measurement and unchanged empirical gates

Use the prior frozen score_heldout.py byte-for-byte, SHA-256
3b78bc020ddfc108c93e127e2efb1f58440ec3aff7ecbad52b0191ad432b25b2.
Evaluate eight complete arms: native, split_native, mapped, wrong_source,
wrong_native, targetzero, no_context and sourcezero. Total 6,144 unique
measurements. All arms use archived mps-heldout-v3 code and original alignment;
source BF16/SDPA, target FP16/eager, mapper FP32 rank 64, maximum eight new
tokens. Models and mapper stay frozen. Mapped recipient inputs contain only
the suffix, with source-derived KV; retain actual source and recipient input
ID/cache/decode hooks, physical pre-mapper source zeros and pre-cache target
zeros. No native prefix fallback may be credited as transferred quality.

Require these gates separately in every bucket (denominator 192):

- Native exact answer plus EOS at least 183; mapped at least 173;
  native minus mapped at most nine.
- Split-native generated tokens and termination match native in all 192.
- Wrong-native follows swapped facts in at least 183.
- Wrong-source follows swapped facts in at least 154, original facts at most 67.
- No-context, target-zero and source-zero original exact answer plus EOS at most 67.

Replay the frozen scorer independently after all arms. Preserve every failed
result and report each bucket. Passing is empirical evidence for this narrow
synthetic recall task, not broad general quality, statistical equivalence,
serving latency, or any requested four-model route. Do not tune this candidate
on heldout outcomes or substitute development scores for heldout success.

## Resource, provenance and lifecycle requirements

Use the permanent MPS lock device 16777232, inode 175999365; never unlink it.
Reject a duplicate job or existing output. Preserve unrelated services and
all artifacts. MPS fraction .75, initial free-memory requirement 70 percent.
Prospective evaluation budget: 30 GiB retained reserve + 256 MiB new output
+ 1 GiB concurrency headroom = 33,554,432,000 bytes. Credit only committed
bytes inside this run against the 256 MiB allowance; check after model load,
before each arm and at completion. No training tensors, spool or checkpoint
write are part of this experiment. Fail rather than delete evidence or
weaken the reserve. Child timeout 21,600 seconds, supervisor 21,900 seconds;
isolate the owned process group and retain durable failure and exit records.

Protocol binds code, tests, data, exclusions, unchanged scorer, candidate,
frozen selection, development score, independent completion review and all
successful recovery lifecycle/release records. Validate eligibility semantics,
not only hashes. Hash full model inventories before loading; recheck all
direct/preparation/implementation/config/tokenizer bindings at completion,
plus loaded parameter versions, frozen state and absence of gradients.
Record actual protocol file digest separately from canonical object digest.
Independent CPU/data/protocol review and fresh capacity check precede launch;
independent complete result/lifecycle review precedes any scientific claim.
