# Service quality comparison with Lily's canonical campaign

**Verdict: does not reproduce Lily's chart under the current service-format pilot.**

The model revisions and G2n8-sup1k artifact match. The protocols do not: the service pilot uses Qwen3 chat-format prompts with 100 short or 20 long items, while Lily's canonical chart uses historical text-format prompts and 84–500 items. Differences in native arms show that the comparison is confounded before attributing changes to KV transfer.

| benchmark | n service / Lily | 1.7B service / Lily (delta) | mapped service / Lily (delta) | 8B service / Lily (delta) | Lily map inside service CI? |
|---|---:|---:|---:|---:|:---:|
| HellaSwag | 100 / 500 | 0.380 / 0.594 (-0.214) | 0.450 / 0.684 (-0.234) | 0.730 / 0.744 (-0.014) | no |
| PIQA | 100 / 500 | 0.790 / 0.734 (+0.056) | 0.750 / 0.768 (-0.018) | 0.900 / 0.790 (+0.110) | yes |
| ARC-Challenge | 100 / 500 | 0.530 / 0.382 (+0.148) | 0.590 / 0.460 (+0.130) | 0.830 / 0.552 (+0.278) | no |
| QuALITY | 20 / 500 | 0.600 / 0.552 (+0.048) | 0.450 / 0.634 (-0.184) | 0.850 / 0.768 (+0.082) | yes |
| ContractNLI | 20 / 500 | 0.400 / 0.478 (-0.078) | 0.400 / 0.652 (-0.252) | 0.800 / 0.636 (+0.164) | no |
| BAMBOO PaperQA | 20 / 84 | 0.500 / 0.679 (-0.179) | 0.650 / 0.833 (-0.183) | 0.750 / 0.869 (-0.119) | yes |
| LongHealth | 20 / 200 | 0.500 / 0.675 (-0.175) | 0.700 / 0.675 (+0.025) | 0.700 / 0.815 (-0.115) | yes |
| LongBench v2 | 20 / 97 | 0.200 / 0.258 (-0.058) | 0.150 / 0.464 (-0.314) | 0.100 / 0.443 (-0.343) | no |

Only **15 of 24** Lily source/map/target estimates fall inside the service-pilot confidence intervals. For the mapped arm, the count is **4 of 8**.

## Required reproduction run

Use the exact canonical mapper and model revisions already deployed, but rerun the base benchmark names without the `_chat` transformation, use Lily's full item counts and ordering, and retain the same clustered bootstrap scoring. Until that run is complete, this service-format pilot is a deployment smoke test, not a quality reproduction.

The production service exposes generation, not the per-choice-NLL evaluator used by Lily. Therefore exact quality reproduction must run through the repository's `evaluate-benchmark` CLI on the H200 rather than through `/v1/chat/completions`.
