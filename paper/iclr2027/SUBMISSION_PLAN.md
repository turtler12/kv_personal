# ICLR 2027 submission plan

## Hard deadlines

- Sep 18, 2026 11:59 PM AoE: genuine abstract and immutable author set.
- Sep 25, 2026 11:59 PM AoE: full paper and supplement.

## Sep 16–18: registration package

1. Authors approve title, abstract, and scope.
2. Confirm every author has an OpenReview profile.
3. Submit genuine abstract from `ABSTRACT.md`; do not use placeholders.
4. Freeze claim ledger and assign section owners.

## Sep 18–21: evidence freeze

Run only experiments that can change a paper decision:

### E1: conventional-control replication

- Hypothesis: the positive control is stable across prompt sets and repetitions.
- Arms: native target versus standard vLLM 8B→32B-AWQ speculation.
- Gate: exact output on every deterministic prompt; prompt-bootstrap speedup CI lower bound >1.0.
- Failure action: report as unstable control and remove headline speedup.

### E2: mapped-transfer native-verifier confirmation

- Hypothesis: high mapped-verifier acceptance survives native-target verification.
- Arms: ordinary draft, mapped-cache proposal, native target.
- Gate: native acceptance improvement with no exact-output regression and total-latency CI lower bound >1.0.
- Failure action: retain as negative evidence; never headline approximate acceptance.

### E3: scope replication

- Hypothesis: trajectory failure is not unique to one model pair or dataset slice.
- Arms: one same-geometry pair and one cross-scale pair; fresh disjoint prompts.
- Gate for generalization: same qualitative ordering on top-1, KL32, rollout prefix, and latency.
- Failure action: narrow title and all claims to the confirmed pair.

### E4: reviewer-facing quality check

- Hypothesis: coarse task retention corresponds to acceptable open-ended responses.
- Arms: blinded native target versus mapped continuation, randomized order.
- Gate: preregistered non-inferiority margin and confidence interval.
- Failure action: remove response-quality implication and retain task-retention wording only.

## Sep 21–23: manuscript convergence

- Fill Methods and Results from the claim ledger.
- Generate one system diagram and four core figures: fidelity mismatch, causal localization, quality/latency frontier, positive runtime control.
- Add related work with direct comparisons.
- Run an internal hostile review focused on novelty, baseline fairness, small prompt counts, and negative-result framing.

## Sep 23–25: acceptance-path validation

- Compile with the official ICLR style and enforce the 9-page main-text limit.
- Verify anonymity in PDF metadata, acknowledgments, URLs, repositories, supplements, and artifact paths.
- Check every numeric claim against a machine-readable artifact.
- Re-run all table/figure generators from a clean environment.
- Ensure AI-use statement is present and ethics/reproducibility statements are accurate.
- Upload early, download the OpenReview-rendered PDF, and inspect every page.

## Stop rules

Do not launch broad mapper sweeps. Do not spend GPU time optimizing verification alone unless profiling predicts a material total-latency effect. Prefer replication, native-verifier evaluation, and confidence intervals over another architectural variant.
