# Acceptance recheck: Minitron 4B → Llama 3.1 8B KV transfer

## Verdict

The real H100 campaign demonstrates that the selected learned residual is **better than direct transfer on the scoped oracle-forced metric**, but the broader research goal is only **partially satisfied**.

- **Measured improvement: PASS.** On 64 untouched WikiText-103 prompts, learned KL32 was 0.181377 versus 0.200508 direct, a 9.541% reduction. Learned top-1 agreement was 0.825195 versus 0.818359 direct. The paired learned-minus-direct KL32 delta was -0.019131 with SE 0.003779 and 95% interval [-0.026538, -0.011724], with 54 wins, 9 losses, and 1 tie.
- **Exact four-way comparison: PASS.** Direct, learned residual, ridge-only, and native Llama prefill all have quality and synchronized TTFT outputs.
- **Same-architecture but non-sibling hypothesis: FAILS THE PREMISE.** The requested model IDs were tested, but NVIDIA Minitron 4B Width is pruned/distilled from the Llama 3.1 8B lineage. This pair cannot establish transfer between unrelated same-architecture checkpoints.
- **Global optimality: NOT ESTABLISHED.** `s03` is the best configuration among the screened arms and confirmation cells. Ridge regularization was fixed at λ=1.0, the 20 arms were not a full factorial, and no identity-anchored or head-preserving mapper was screened.
- **End-user quality: PARTIAL.** Quality is oracle-forced 32-token KL and top-1 agreement, not free-generation quality, task accuracy, or perplexity.
- **Full cost: PARTIAL.** The reported 8,338 H100 GPU-seconds covers successful tuning and selection. It excludes retained ridge fitting, startup-only failures, held-out final measurement, and TTFT measurement.

## Requirement-to-evidence traceability

| Requirement | Concrete acceptance check | Observed result | Status |
|---|---|---|---|
| Minitron 4B → Llama 8B | Pinned config plus real final CUDA log and artifact metadata | `nvidia/Llama-3.1-Minitron-4B-Width-Base` → `NousResearch/Meta-Llama-3.1-8B`; final summary reports source and target device `cuda` | PASS |
| Compare direct, learned, ridge, native | Real `final_summary.json`; real `four-way-ttft.json`; public report CLI output | Four quality rows and 24 TTFT rows, covering 4 methods × 6 prefix lengths | PASS |
| Show learned method is actually better | Real 64-sample paired held-out final | KL32 0.181377 learned vs 0.200508 direct; 9.541% lower; paired 95% interval excludes zero | PASS for scoped metric |
| Quality | Final WikiText sample manifest and per-sample output | 64 unique held-out prompts; zero hash overlap with 120 prior phase prompt hashes; KL32/top-1 measured | PARTIAL: no free generation/task metrics |
| Tune mapping hyperparameters | Screen, validation, confirmation selection artifacts | 20 screen arms; checkpoint/alpha validation; top two configurations; 3 confirmation seeds; selected `s03`, step 120, α=0.75 | PARTIAL: best screened, not global optimum |
| Learning rate/rank/base/MSE sweep | `screen-selection.json`, `sweep_arms.csv`, generated sweep figures | LR {1e-4, 3e-4, 1e-3}, ranks including {4,8,16,32}, direct/ridge bases, MSE warm-up {0,20}; 20 unique arms | PASS as designed, not full factorial |
| TTFT | Real synchronized H100 TTFT artifact | H100 80GB, 20 warm-ups, 50 repetitions, lengths 128/256/1024/2048/4096/8192; all output tensors finite | PASS |
| Long-context value | Real 8K TTFT cell | Learned online p50 38.245 ms vs native 302.686 ms, 7.91× faster; cold-context learned 241.562 ms vs native 302.686 ms, 1.25× faster | PASS at 8K |
| Short-context behavior | Real 128/256 TTFT cells | Native is faster than learned at short contexts | PASS, with crossover caveat |
| Cost | 62 real `worker-result.json` files | 62 successful, 0 failed scientific workers; 8,338 successful tuning GPU-seconds | PARTIAL: exclusions above |
| Use four H100s | Screen arm host/GPU metadata | Exactly five screen arms on each of host 53 GPU0/GPU1 and host 52 GPU0/GPU1 | PASS |
| Saved raw data and graphs | Local archive, manifest, PNG/SVG/CSV outputs | 4.6 GiB archive; report, quality, TTFT, cost, and sweep figures; machine-readable CSV/JSON | PASS |
| Reproducible public report path | Ran `generate_minitron_llama_report.py ROOT --output-dir OUT` against merged real campaign JSON | Exit 0; regenerated quality, TTFT, and cost exactly match shipped report | PASS |
| Fail closed on missing report inputs | Ran same public CLI on an empty campaign root | Exit 2 with `required artifact is missing`; no fabricated report | PASS |
| Non-sibling model pair | Checked model provenance against the requested pair | Minitron is a width-pruned/distilled Llama 3.1 derivative | FAIL |

## Integration and edge-path observations

1. The real final entry point produced `final/COMPLETE`, a packaged selected checkpoint, a frozen selection, two protocol amendments, a 64-sample manifest, per-sample metrics, and the final summary on CUDA.
2. The real TTFT entry point loaded both checkpoints on an NVIDIA H100 80GB, exercised all four methods at six lengths, recorded online and cold-context timings plus VRAM, and ended with `status: complete`.
3. Both final and TTFT logs were non-empty and contained no traceback, CUDA OOM, runtime error, or terminal error. The final log emitted a tokenizer warning for the unchunked corpus length, but the workflow chunked inputs and completed with finite outputs.
4. All 62 scientific worker results had exit status 0 across both hosts. Screen scheduling used all four requested host/GPU lanes.
5. Final prompt hashes are unique and have zero overlap with prompt hashes used in screen, validation, and confirmation across both host snapshots.
6. Increasing ridge feature mixing was a failure mode: k=2 degraded and k=4 collapsed. The tested mapper uses standardized centered ridge with fixed λ=1.0 and projects flattened source heads to each target head.
7. The public report interface was replayed from real campaign JSON, not mocks or synthetic fixtures. Its quality, timing, and cost outputs exactly matched the published report. Its missing-input path rejected incomplete data with exit status 2.
8. The current recheck did not rerun the frozen GPU final because doing so would mutate an immutable completed campaign. The acceptance evidence is the already completed real CUDA workflow, not a CPU substitute.

## Direct-versus-ridge interpretation boundary

The empirical claim is acceptance-verified: direct beats the tested ridge mapper on the real held-out workflow, and the learned residual improves direct. The likely explanation is that both models share exact KV geometry and lineage, while ridge unnecessarily mixes all source heads and applies shrinkage. This mechanism remains a hypothesis until λ sweeps, identity-anchored maps, head-preserving maps, and layerwise causal interventions are run.
