# Natural Questions native development prerequisite

Recorded before any Natural Questions model output. This stage evaluates the
frozen strict-support DEV48 export with manifest SHA
`1e576e92113b371ef817b0408d968ceb84f463e1e4a412a5153261ff7148e112`.
There are24 distinct document components per16,384/32,768 target-token budget;
19 components overlap across budgets. All219 reserved DEV components remain
disjoint from the64 reserved FINAL components. No FINAL model cases are admitted.

The answer-independent prefix cutoff, source cap40,960, target90–100% total-token
band,256-token generation reservation, fixed prompt, all original annotations,
quote/occurrence projection, failed/null denominators and constant-confidence
official span-set scoring remain as frozen in the audited export and scorer.
Projection uses the same retained original document for every arm, including
no-context; its cost is recorded separately. This is document-assisted answer
projection, with no gold-guided repair or model context fallback.

Run all48 cases with three receiver arms: full native context, split-native
cache, and no-context. Ministral14B BF16 remains frozen on physical Lily GPU1.
Only the Qwen tokenizer/config are used in this stage. Greedy decoding, actual
generated IDs/EOS, observed forward lengths/cache positions, freeze evidence,
per-arm timing and memory are retained. Exceptions and token-limit exits remain
failed/null predictions in the complete denominator. Missing partial token IDs
after an immutable decoder exception are disclosed rather than reconstructed.

The existing headroom gate is native minus no-context accuracy >=15percentage
points independently at each budget. Report the paired10,000-draw bootstrap95%
interval without inventing an additional interval gate. The existing native
reconstruction requirements retain identical greedy IDs, both runs terminating
at EOS, first-logit cosine >=0.999 and maximum absolute error <=0.5. Position,
input/hash, frozen-weight and scoring integrity checks must also pass. Neither
individual examples nor failed arms are removed after outcomes.

This stage establishes development benchmark suitability and native execution
integrity only. It provides no mapped-transfer accuracy, source baseline,
wrong-source result, source-zero result, cold-source-inclusive transfer latency
or FINAL success claim. Those required campaign measurements follow only after
their own preregistered checkpoint/inference selection and unchanged PLAN gates.

Use the exact reviewed harness/contracts/scorer and verified model/runtime assets.
Before GPU work inspect existing jobs and acquire all four Lily campaign and
per-GPU locks; an occupied host is a rejection, not a queue or preemption. The
separate native operator must externally bound wall time and process-group RSS,
preserve every attempt, and validate real-tokenizer CPU preflight before admission.
All original campaign success requirements remain unchanged.
