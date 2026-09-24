# Source checker ablation

Status: **complete_calibration_sample** over 60 questions and 120 balanced candidates.

- Candidate-conditioned verdict: 52 false accepts, 1 false rejects.
- Independent choice agreement: 0 false accepts, 0 false rejects; source reference accuracy 100.0%.
- Wrong source references with potential correlated agreement: 0.

Noncomparative telemetry only: there is no warmup and method order is fixed. Full-routing pilots own latency comparisons.

One-sided extreme binomial bounds assume independent question trials. Two questions share each document, so document-level dependence is not modeled; no production qualification is implied.

Checker-only source-native ablation; NOT whole-routing speed evidence or free-generation QA evidence.
