"""Write a compact research record from independently validated GPU results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
report = json.loads((ROOT / 'independent-final-validation.json').read_text())
assert report['validation_passed'] is True
metrics = report['metrics']
longest = metrics['per_bucket']['8192']
long_arms = longest['arms']
failed = [(b, name) for b, row in metrics['per_bucket'].items() for name, passed in row['quality_gates'].items() if not passed]
lines = ['# Sparse alignment: Llama 3.1 8B → Qwen3 32B', '',
         f"At 8K tokens, sparse transfer took **{long_arms['sparse']['median_total_first_logit_ms']:.0f} ms versus {long_arms['native']['median_total_first_logit_ms']:,.0f} ms natively**, with **{longest['paired']['sparse_vs_native']['median_percent_saved']:.1f}% lower paired first-logit latency**. It answered **{long_arms['sparse']['correct']}/64** synthetic recall questions correctly; native Qwen answered **{long_arms['native']['correct']}/64**.", '',
         '**The run is valid, but the frozen quality acceptance criterion failed.** Transfer lost 7.8 percentage points at 2K and 6.25 points at 4K, exceeding the allowed five-point gap in those buckets. All control gates passed. Dense and sparse generated identical token sequences and EOS behavior across all 768 paired trials, so sparse alignment introduced no observed answer degradation relative to dense alignment.', '',
         'Completed on the original two-H100 host. Native Qwen and transfer both use the same receiver placement across two GPUs: embeddings and first six layers on GPU0, the remaining 58 layers and output on GPU1. Source and mapper also use GPU0. All models remain resident. Batch size is one.', '',
         'This fixed comparison changes only dense versus sparse character-overlap alignment. Both use the same step-512 checkpoint, BF16 folded mapper, eight-layer mapper/cache construction groups, overlapping metadata preparation and BF16 SDPA receiver. Sparse retains all tokens and computes the nonzero overlap weights. No retraining or final-driven selection occurred.', '',
         '## Measured results', '',
         'All times below are median milliseconds to the first logits, including fresh Llama source prefill and cold metadata for transferred arms. Percentages are medians of paired request-level savings, not ratios of the aggregate medians. Each length has 64 cases and three balanced repetitions.', '']
for length, bucket in metrics['per_bucket'].items():
    a = bucket['arms']; p = bucket['paired']['sparse_vs_native']; d = bucket['paired']['sparse_vs_dense']
    ci = p['case_cluster_95pct_ci_percent_saved']; saved = p['median_percent_saved']
    lines += [f"- **{int(length):,} tokens:** native {a['native']['median_total_first_logit_ms']:.2f} ms; dense {a['dense']['median_total_first_logit_ms']:.2f} ms; sparse {a['sparse']['median_total_first_logit_ms']:.2f} ms. Sparse has {abs(saved):.2f}% {'less' if saved >= 0 else 'more'} latency than native, and {d['median_percent_saved']:.2f}% less than dense. Paired savings vs native 95% case-cluster interval: [{ci[0]:.2f}%, {ci[1]:.2f}%].",
              f"  Quality: native {a['native']['correct']}/64; dense {a['dense']['correct']}/64; sparse {a['sparse']['correct']}/64. Native/dense/sparse p95 latency: {a['native']['p95_total_first_logit_ms']:.2f}/{a['dense']['p95_total_first_logit_ms']:.2f}/{a['sparse']['p95_total_first_logit_ms']:.2f} ms."]
a = metrics['arms']
lines += ['', f"Across the four lengths: native {a['native']['correct']}/256; dense {a['dense']['correct']}/256; sparse {a['sparse']['correct']}/256. These are 64 fresh fact sets reused at four lengths, not 256 independent fact sets.", '',
          f"Exact dense/sparse generated-token and EOS parity: {report['quality_gates']['sparse_dense_exact_generated_tokens_and_eos']}. Frozen quality/control acceptance: {report['quality_acceptance_passed']}.", '',
          '## What changed and what this establishes', '',
          'Dense alignment materializes the source-token × target-token weight matrix and multiplies it through every source layer. Sparse alignment gathers and weights only overlapping token spans. Avoiding the mostly-zero matrix removes a cost that grows rapidly with context length.', '',
          'The separate instrumented 8K preflight measured inverse-RoPE plus alignment at '
          f"{report['preflight']['diagnostic_stage_ms']['dense']['inverse_rope_pool']:.2f} ms dense versus {report['preflight']['diagnostic_stage_ms']['sparse']['inverse_rope_pool']:.2f} ms sparse. This is one development diagnostic, not the paired end-to-end result. Floating-point tensors were not bit-identical; the preflight maximum first-logit difference was {report['preflight']['numerical']['first_logits']['max_abs_diff']:.3f}.", '',
          'These results cover synthetic box-color recall. The mapper was trained through 1K tokens; 2K–8K results are length extrapolation. They do not establish general-language quality, production throughput, equal-GPU-budget throughput, or speed under another inference engine. Bootstrap intervals describe case variation within this run, not variability across independent hardware runs.', '',
          '## Validation and artifacts', '',
          f"Independent audit passed for {report['raw_rows']:,} final raw rows and {report['development_rows']:,} development raw rows, including complete balanced pairing, checkpoint/data/source hashes, frozen case identities, original and counterfactual correctness, token/cache geometry, all six controls and reported-summary reconciliation.", '',
          f"- [Independent validation and complete metrics]({ROOT / 'independent-final-validation.json'})",
          f"- [Raw final rows]({ROOT / 'remote-evidence/comparison-v2/final/rows.jsonl'})",
          f"- [Frozen protocol]({ROOT / 'PLAN.md'})",
          f"- [Quality figure (PNG)]({ROOT / 'sparse-alignment-quality.png'})",
          f"- [Quality figure (PDF)]({ROOT / 'sparse-alignment-quality.pdf'})",
          f"- [Latency figure (PNG)]({ROOT / 'sparse-alignment-results.png'})",
          f"- [Latency figure (PDF)]({ROOT / 'sparse-alignment-results.pdf'})", '']
if failed:
    lines += ['Failed frozen gates: ' + json.dumps(failed), '']
(ROOT / 'RESULTS.md').write_text('\n'.join(lines))
print(ROOT / 'RESULTS.md')
