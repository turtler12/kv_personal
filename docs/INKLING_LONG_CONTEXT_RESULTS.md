# Measured long-context transfer, December 10

The genuine Mini route reaches **3.74× at 512K and 5.45× at maximum input**, using exact static input-table reconstruction while retaining live contextual Mini K/V. It stays below 3× at 64K–256K in the earlier transport implementation. The separately trained distilled-feature route reaches 5.74×–10.33× at 256K–maximum input. These are different recipes; the distilled speed cannot be attached to genuine-Mini quality.

Open [the measured graph and raw evidence](inkling/figures/compact-long-speed.html). Its adjacent JSON retains every trial, prompt hash, model/mapper identity, eight-rank receiver receipt, state audit, native warmup, failure and control match. PNG and SVG are available beside it.

| Original input tokens | Native Small, seconds | Genuine Mini + transfer, seconds | Native / genuine | Distilled features + transfer, seconds | Native / distilled |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 1.885 | 1.432, n=3 | 1.32× | — | — |
| 131,072 | 4.668 | 2.601, n=3 | 1.80× | — | — |
| 262,144 | 12.069 | 6.030, n=1 | 2.00× | 2.103, n=1 | 5.74× |
| 524,288 | 35.791 | 9.575, n=1 | 3.74× | 4.773, n=1 | 7.50× |
| 1,048,575 | 117.055 | 21.489, n=1 | 5.45× | 11.327, n=1 | 10.33× |

All ratios above match the **same host and exact original token hashes**. Maximum input leaves room for one output token within 1,048,576 total tokens. A dash is not an estimate. The 512K/maximum genuine requests use a separately validated exact static-input-table transport; the graph labels this physical difference explicitly.

## What the request actually runs

- **Genuine:** Mini computes its first five local blocks and the next global K/V projection over the full original prefix. Its captured features are copied through pinned CPU buffers, projected with the canonical 512-row BF16 arithmetic, pooled on the fixed 8-of-64 grid, and used to patch Small's global V banks in the same live Small request. Small reads the compact grid and an exact 1,024-token document tail plus the final boundary token.
- **Exact static table at 512K/maximum:** only Mini's normalized input embeddings are reconstructed from its pinned native vocabulary table. Actual contextual K/V still comes from the full original-prefix Mini forward. This removes about 9GiB of GPU0 paired-embedding export at 1M; the canonical CPU projection is unchanged. Fresh two-prompt final-cache gates passed before these timings.
- **Distilled:** a learned vocabulary-feature student replaces live Mini transformer computation. Every original prefix token contributes features, but this is a different information source and checkpoint. Small uses the same fixed-grid geometry. Whole-vocabulary preparation is amortized setup outside the request clock.
- **Native:** full Small prefill and one returned token, prefix caching disabled. The strongest successful measured native schedule for the same input is used; model loading is outside both clocks. Transfer includes request preparation, transport and HTTP overhead; native is synchronous local generation.

The main genuine map index is `72412f99919bd610d1e2ad0d932de7076c72f04d131a27617b92747e1fe7f4a5`. Distilled index is `1e2b69f821a66ee16266a33f5f981ad099d3b141f6ebe9ce408f03b294ba55ff`. Checkpoint details and source-code hashes are in each raw deployment/recipe.

## Validation and limits

Both genuine deployments (captured embeddings and exact static table), and the distilled deployment, passed two real development canaries, comparing all 2,304 receiver state groups per prompt. The live check uses `torch.equal` on BF16 tensors: **exact numerical equality**, not an independent int16/sign-of-zero byte audit. This gate establishes those short cache states, not long-context answer accuracy or all 100 generated answers.

All measured first-use trials remain included. Genuine 64K trials were 3.385, 1.407 and 1.432 seconds; 128K trials were 3.929, 2.601 and 2.447 seconds. Audit-only requests are excluded from latency cells. Native full-length uncached warmups at 256K/512K/maximum were separately 12.105/35.830/117.941 seconds. Producer and receiver diagnostics overlap and must not be added as a phase sum.

The initial genuine Mini 4-GiB reservation failed before generation; a recorded 8-GiB reservation passed initialization and the fresh cache gate. Native 256K at 16K chunks failed its capacity check (25.35 GiB required, 22.45 GiB available). The first 512K/maximum native attempts hit a daytime-only input validator before GPU work. The explicit `--window overnight` fix preserved the original input hashes and produced the successful 8K-chunk controls above. All failure envelopes remain in the report.

Larger deterministic native tails were slower: half the 64K document took 2.241 seconds; quarter took 1.603 seconds; quarter of the 128K document took 3.293 seconds. Their quality must be evaluated separately.

## Durable evidence

All prefixes below are within `r2:onetriangle-research/inkling-2/mini-to-small/`:

- `inkling-grid-long-20261210`: distilled long requests, controls and initial native attempts; read-back verified 16:33:06 UTC.
- `inkling-grid-true-20261210`: genuine cache gate, main/fractional-tail requests and capacity correction; verified 16:39:13 UTC.
- `inkling-native-long-recovery-20261210`: corrected 512K/maximum native controls; verified 16:47:30 UTC.
- `inkling-grid-true-max-table-20261210-deep`: genuine maximum/512K and fresh cache gates; control, plans and results verified 17:37:23 UTC.
- `inkling-grid-long-publication-20261210`: graph, HTML and aggregate JSON; four files republished after the genuine maximum-context results; latest verification is recorded beside the local publication.

Local raw roots are under `/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-speed/`: `compact-long`, `compact-true-streamed`, and `native-long-recovery`, and `genuine-max-table-deep`. Earlier exact-prompt 64K/128K controls remain in `compact-grid`.
