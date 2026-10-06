# Development next iteration: one additional residual-only training pass

Run exactly one fresh 1,024-update residual-only candidate, `src-v10/campaign-v11`,
with campaign-v10 as its scientific parent. The only scientific change is the
training budget, from one shuffled pass over 512 rows to two. Keep rank64,
LR7.5e-6, the frozen ridge affine path, data, loss, precision, placement, and
every quality, control, and latency threshold unchanged. Fit fresh captures,
FP64 ridge and AdamW; the existing checkpoint does not contain optimizer state.

V10 completed all 3,840 paired development rows and was independently rejected
at eight of 79 gates. Sparse accuracy was 61/64, 61/64, 58/64, and 58/64 at
1K/2K/4K/8K. Changed-counterfactual recall was 14/16, 15/16, 14/16, and 14/16;
one 8K question differed between dense and sparse in all three timing repeats.
At 8K sparse first-logit latency was 517.82ms versus native2179.65ms, with
76.23% median paired savings. Final evaluation has not run.

Short selection accuracy kept rising across steps0/128/256/384/512:
419/440/468/472/478 out of512. Mean training answer loss fell in each128-update
block: .19649/.10667/.07104/.04191. This supports a bounded convergence test.
It does not establish that additional training will repair extrapolation:
short-development NLL worsened from .22925 at384 to .24899 at512, the1K
selection count stayed119, and4K/8K quality regressed relative to V7.

Preserve the first512-case order and prove that every mapper tensor at steps0
and512 is bit-identical to V10. The second pass deterministically reshuffles
the same rows. Each training row is visited twice; each update still includes
eight original and eight counterfactual questions. Keep checkpoint cadence128,
yielding nine candidates through1024. The selection rule remains highest short
development exact accuracy, then lower first-token NLL, then earliest step.
The larger candidate set is a consequence of the larger budget and must be
disclosed; it is not additional independent evaluation evidence.

The original-host CPU proof must bind all nine checkpoint hashes, all frozen
affine/static tensors, residual updates, finite state, the parent checkpoint
digests, and exact first-pass case order. No tensors or frozen data leave209.
Use the shared campaign lock and preserve all prior failed attempts. Test the
selected checkpoint with the same frozen1K–8K development cases and controls;
no final may run unless every existing development gate passes.

Do not extend this axis beyond1,024 updates. If the selected checkpoint remains
at or before512, or the later selected checkpoint still fails any gate, reject
this candidate and investigate a different factor using development evidence.
Keep final facts unused until acceptance; later final retries require fresh facts.

This measures synthetic eight-record recall, not general-language capability.
Training stays at128–1024tokens;2K–8K remain extrapolation. Native uses three
receiverH100s and transfer adds a fourth for source/mapper. Timings include cold
metadata and fresh source prefill and end at the first logit, not answer end.

Bound independent V10 development audit SHA256:
`25c55a7d76d1f96684fb019798fe6964a61db1e2df8edc68641da0f3a0cda51d`.
Original-host completed CPU audit receipt SHA256:
`d3a84ecebcd01ea3626794e25bb4a23d4db16258acb5aa8c5f35ca1ce2266b9d`.
Independent read-only review approved this bounded one-factor test and its
stopping rule; it identified the extrapolation and overfitting risks above.
