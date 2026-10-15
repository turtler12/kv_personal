# NQ prompt-only development variant v002

This variant is chosen from the failed v001 development evidence, before any v002
model output. It is not a new benchmark, a final evaluation, or a change to any
scientific gate. Original strict v001 scores remain zero at both budgets. The
separate fence-removal diagnostic remains posthoc and cannot replace those scores.

Change only the prompt to the literal bytes in nq-native-prompt-v002/prompt.txt.
It explicitly asks for bare JSON and the shortest complete answer spans. Keep the
strict JSON parser, exact quote/occurrence projection, original annotations,
official span-set scoring, failed/null denominators and confidence policy intact.
No fence stripping, fuzzy matching, answer normalization or gold-guided repair is
permitted in v002 scoring. No decoding constraints or numerical backend changes.

Use all 48 existing DEV cases from original manifest
1e576e92113b371ef817b0408d968ceb84f463e1e4a412a5153261ff7148e112.
First validate that original bundle under its original immutable contract. Preserve
every case ID, question, document prefix byte, original annotation, projection
sidecar and component reservation. Do not reselect or drop cases by v001 outcome.
Only derived query hashes and query/total token-length metadata may change, in a
new immutable variant receipt linked to the original cases. No original file may
be overwritten. Recompute lengths using both pinned real tokenizers before GPU
work. All 48 cases must fit source<=40960 and target90–100% of the original budget,
including the unchanged256-token decode reserve; otherwise fail this preparation,
preserve evidence and do not silently shorten documents or alter the cohort.

Run full native, split-native and no-context arms with the same frozen Ministral
BF16 weights, SDPA implementation, greedy decoding and target CUDA1 placement.
Only the Qwen tokenizer/config is needed. Retain actual IDs, EOS, raw first-logit
vectors, input/position traces, frozen-LM evidence, timings and peak memory. Every
arm projects against the same retained original document, as in v001.

The fixed native-minus-no-context headroom gate remains>=15percentage points at
each budget, with paired10000-draw bootstrap95% intervals reported. Native/split
requires identical greedy IDs, bothEOS, raw cosine>=0.999 and maxabsolute<=0.5.
Do not center or calibrate logits for gates. This development variant can establish
benchmark suitability only; it cannot establish mapped transfer or final success.
Compare to the full original v001 panel, including failures, and report remaining
format/semantic/numerical failures separately. Do not select a new prompt using
individual final cases; FINAL model outcomes remain unread.

Preparation and tests are CPU-only. GPU admission must wait for the active v008
training and its paired evaluation to finish; never interrupt or queue behind it.
Use the four existing Lily locks and exact idleGPU0/1 checks. Reuse the reviewed
external supervisor with2700second wall/64GiB groupRSS caps, fresh attempt paths,
and immutable hashes. Root reviews the prepared variant before deployment; no new
user approval is required for this already-authorized development experiment.
