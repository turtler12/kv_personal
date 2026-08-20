# Inference provider comparison sources

Retrieved 2026-08-20. The plotted values are not a head-to-head benchmark. They compare TrustAI measurements with providers' published prompt-cache claims.

## TrustAI measured results

- **Qwen 8B → 32B direct transfer:** 72.6% p50 TTFT saved and 72.5% active H100 cost saved at a 16K prefix. Held-out top-1 agreement: 41.7%.
  - Local report: `results/qwen3-8b-to-32b-20260819T030800Z/report/RESULTS.md`
  - Native: 2864.4 ms and $2.7848/1K requests.
  - Direct transfer: 786.0 ms and $0.7650/1K requests.
- **Minitron 4B → Llama 8B Source + NN:** 17.8% p50 TTFT saved and 17.8% active H100 cost saved at a 16K prefix. Held-out top-1 agreement: 82.52%.
  - Local report: `results/minitron-llama-blog-20260819T000500Z/report/BLOG_RESULTS.md`
  - Figure notes: `results/minitron-llama-blog-20260819T000500Z/report/figures/README.md`
  - Native: 700.5 ms and $0.681/1K requests.
  - Source + NN: 576.0 ms and $0.560/1K requests.

## Provider-published prompt caching claims

- **Anthropic:** “reducing costs by up to 90% and latency by up to 85% for long prompts.”
  - Official source: <https://www.anthropic.com/news/prompt-caching>
  - Mechanism: reuse frequently used context between API calls.
  - Values are “up to” claims and require reusable context/cache hits.
- **Fireworks AI:** prompt caching “can reduce time to first token (TTFT) by as much as 80%.” Serverless cached prompt tokens have a default 50% discount, varying by model.
  - Official source: <https://docs.fireworks.ai/guides/prompt-caching>
  - Mechanism: exact common-prefix cache reuse, enabled by default.
  - Values combine a maximum TTFT claim with the default token discount, not one controlled benchmark cell.
- **DeepSeek:** a 128K repeated prompt's first-token latency fell from 13 seconds to 500 milliseconds, a 96.2% reduction; the same official page reports up to 90% cost savings.
  - Official source: <https://api-docs.deepseek.com/news/news0802>
  - Mechanism: identical-prefix context caching on disk.
  - The latency example is at 128K, not TrustAI's 16K, and the service does not guarantee a cache hit.
- **OpenAI:** cached prompts receive a 50% input-token discount and faster prompt processing, but the current official announcement and guide do not publish a single numeric latency-reduction percentage.
  - Official announcement: <https://openai.com/index/api-prompt-caching/>
  - Official guide: <https://platform.openai.com/docs/guides/prompt-caching>
  - OpenAI is noted in the graphic but omitted from the two-axis scatter because no numeric latency percentage is published in these current official sources.

## Comparison boundary

Provider prompt caching and TrustAI KV transfer solve related but different problems:

- Prompt caching reuses an exact or shared prefix that the same model processed previously. Benefits depend on a cache hit and typically preserve the same model's output behavior.
- TrustAI performs a fresh prefill on a smaller model and transfers its KV state into a larger model. It does not require a prior identical request, but current quality retention is below native prefilling.

Accordingly, the graphic labels provider values as published claims and TrustAI values as measured operating points. It must not be described as an apples-to-apples provider benchmark.
