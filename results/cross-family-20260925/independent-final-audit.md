# Independent final verification

Verdict: **PASS within the frozen synthetic-recall scope.**

The independent verifier recomputed all 1,344 held-out rows (192 cases × seven
arms), verified every frozen hash and exclusion, and compared the fresh receiver's
logits directly with the producer artifact.

- All twelve acceptance gates pass.
- Native and split-native: 192/192; mapped: 187/192; native deficit: 2.6042 points.
- Swapped source: 191/192 counterfactual answers, 0/192 original answers.
- No context: 18/192; zero cache: 0/192.
- Every mapped target forward starts with exactly the 15- or 16-token question;
  all later forwards have length one. No target prefix prefill occurs.
- Best checkpoint equals development step 512 exactly. All checkpoint, case,
  source, acceptance, and six exclusion hashes match the pre-evaluation freeze.
  Training covered 1,024 documents × eight questions; final cases share no
  original or counterfactual documents with training, development, or failed tests.
- Fresh receiver PID 58900 differs from producer PID 55614. It loads only Qwen3,
  imports a 92-token cache, receives a 15-token question, and returns `blue` with
  EOS. Its target forward lengths are `[15, 1]`.
- Producer and independent receiver logits have shape `[1,1,151936]` and are
  bit-identical; maximum absolute difference is zero.

No blocker remains for this pilot. Limits: eight-record synthetic color recall,
one machine with file transport, and no observed acceleration. This is the third
fresh evaluation after development iterations informed by aggregate prior failed
test results; both failed final runs remain preserved.
