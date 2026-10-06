# V7 precision diagnostic: numerical precision does not rescue quality

The frozen V7 step384 mapper was evaluated in five execution modes on all 64
development questions at 1K and 8K, with original and swapped-fact contexts:
1,280 requests. Independent raw-row validation and original-host CPU token
decoding/retokenization both passed. Every output terminated normally.

- At 8K, **all five paths produced identical answers**: 60/64 original-context
  answers correct, and 57/64 swapped-context answers correct (14/16 changed,
  43/48 unchanged). FP32, TF32 and BF16 retain the same errors.
- At 1K, FP32, both TF32 paths and sparse BF16 each scored 60/64. Dense BF16
  alone changed one answer from incorrect orange to correct yellow, scoring
  61/64. All swapped-context variants scored 60/64.
- Dense/sparse TF32 outputs agree exactly. BF16 retains the one 1K disagreement
  from the full V7 development run. BF16 diagnostic outputs reproduce the
  original campaign's outputs.
- The first-prefix numerical comparison measured approximately 0.34% relative
  mapper-output RMSE for folded BF16 versus reference FP32. Folded FP32's
  relative RMSE was about 0.00013%. These numerical differences do not explain
  or repair the shared substantive answer errors.

The planned next factor is residual rank 64→128, retaining V7's learning rate
and all other protocol fields. Capacity is an unproven hypothesis; this result
does not establish that rank is the bottleneck. Use a new mapper fit and full
development quality/control/paired-time evaluation before any final test.

This is synthetic eight-record recall, with eight shared factual sets per
length; 8K extrapolates beyond 1K training. Instrumented diagnostic timings are
not fair serving benchmarks. No final data was evaluated and no general-language
capability is established. The terminal EOS ID is omitted by the producer; its
stop flag and cache/forward geometry are checked, and token decoding confirms
that recorded output IDs match answer strings.

Evidence:

- `remote-evidence/precision-diagnostic-v2/result.json`: `f98197791a5212092e6248447fae34b2b557fff6e0dbb48e03125440c09ef60b`
- `remote-evidence/precision-diagnostic-v2/rows.jsonl`: `e62ab7d2856a16fb7c9bb3743b076ac9a31dc9f22dfb97805e20a434e8ba47df`
- Independent matrix/provenance audit: `043ee147b28961badc23077f273c26d157fe03bac9e0bf486c31bef9c14024fc`
- Independent tokenizer audit: `ded665ff91615a9bac9025c20e189e05e22aa01204757799a7266f4e553e6a3e`
