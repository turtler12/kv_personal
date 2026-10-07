# OneTriangle chat endpoint — implementation and deployment status

User authorization on 2026-10-07: implement the saved endpoint plan using an
already optimized model and test on the user's existing GPUs. Selected pair:
Qwen3-8B → Qwen3-32B, frozen V4 mapper. No retraining or new GPU rental.

## Completed result

The endpoint is running at **http://127.0.0.1:8780/v1** through the local SSH
tunnel, using Qwen3-8B → Qwen3-32B V4 on the existing H100 GPUs 0–2.
See [RUNBOOK.md](RUNBOOK.md) and [example-request.json](example-request.json).

Fresh full HTTP validation: **498/512 (97.27%) mapped**, **494/512 (96.48%)
native**. Every request stopped on EOS. All 20 controls passed. The original
V4 report recorded 498/512 mapped and 495/512 native in a different runtime;
this new environment reproduced the mapped score, with one fewer native answer.

Warmed median internal first-token times (three repetitions per mode):

- 3,904 prompt tokens: native 546 ms, mapped 253 ms — **2.16×**.
- 8,000 tokens: native 1,181 ms, mapped 484 ms — **2.44×**.
- 15,808 tokens: native 2,738 ms, mapped 986 ms — **2.78×**.

All 18 measured latency requests answered correctly. These timings include
source prefill, mapping, cache placement, suffix processing, and token selection.
The service is non-streaming: at 8K, median client full-response time was 1,630 ms
native versus 929 ms mapped, measured from a client on the GPU host.
This uses the same three-GPU allocation, with the native control active on two
target GPUs and the mapped path also using the source GPU. It is not a cost or
throughput claim. Timing prompts use neutral padding around one test example.

Raw responses: [endpoint-http-v3.json](endpoint-http-v3.json). Independent
recomputation: [endpoint-verification-v3.json](endpoint-verification-v3.json).
Live HTTP 429/400/recovery checks: [http-transport-v3.json](http-transport-v3.json).
The endpoint retained **zero sessions and zero session-cache bytes** after the
full benchmark and after transport/error tests.

## Implementation history

User approved the initial bundle upload and, subsequently, the new diagnostic
and subsequent endpoint fixes to `ubuntu@209.20.157.40`. The temporary automatic
approval blocks are resolved. Work uses only GPUs 0–2 under campaign and GPU
locks; unrelated services on GPUs 4–7 are untouched.

Benchmark v2 completed successfully as an experiment, but **failed mapped task
quality**: N−1 mapped chat answered 0/16 questions, versus native 15/16 and the
original context/query interface 16/16. All seven cache/mechanics checks passed;
split-native and reinjected logits were identical. This proves cache injection,
not the quality of mapping the question/assistant prefix. See `benchmark-v2.json`.
The v2 latency values are diagnostic only and must not be sold as useful endpoint
speedups because that boundary failed quality.

A development-only, frozen-mapper probe compared last-token, completed-user, and
original-context boundaries on four development documents (16 questions). The
endpoint now uses the context boundary that preserved useful answer quality, with
explicit diagnostics and no hidden native-prefill fallback.

Both pinned snapshots exist under `/dev/shm/onetriangle-qwen-cache/hub`.
Mapper SHA-256 was freshly verified as
`f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c` at
`/home/ubuntu/onetriangle-qwen-generalization-20261004/weights/best.pt`.
The alternate runtime is Python 3.10.12, Torch 2.7.0, Transformers 4.57.3,
Accelerate 1.14.0. This is separately validated, not an identical reproduction
of the original demo image.

`endpoint-v2.tar.gz` (475,062 bytes, 36 files) was hash-verified before extraction.
Archive SHA-256: `20e539a7a9eaba52186b0f628531f1aaa30a1abd84d25adf00818e59314e6532`.
The v1 bundle is a stale historical artifact and was never deployed.

## Implemented

- `/v1/chat/completions`, `/v1/models`, `/health`; public default is native mode.
- `mode=onetriangle` requires `context` and exactly one user message (the query).
  The source prefills only the context, the frozen mapper transfers it, and
  the target processes the query/assistant suffix followed by token generation.
- Exact V4 split serialization for native/mapped A/B controls, explicit positions,
  public DynamicCache population, per-layer cache validation, and actual forward
  hooks rejecting any target work during source prefill or mapping.
- Native general-chat mode, request-local sampling/cache state, bounded token and
  memory admission, 429 on overlap, explicit unsupported-option errors, no silent
  native fallback, and prompt-free chat audit logs.
- Hash-verified startup and preserved legacy session API.

## Fresh validation and deployment

- Core regression: **78 tests + 17 subtests passed**, Ruff passed, Pyright zero
  errors. HTTP benchmark client: **5 tests passed**, Ruff passed.
- N−1 diagnostic v2: all seven mechanics checks passed, mapped task quality failed
  0/16. Original context/query control 16/16; native 15/16. Raw data retained.
- Development boundary probe v2: context 16/16, completed user 0/16, last token
  0/16. No weights or training data were changed.
- Endpoint v3 uploaded with archive SHA-256
  `9a77ece48ac9f623d250cf4f9f85d1159dab5754b2ac1567b39996c9c4e30311`.
  Source workspace: `/home/ubuntu/onetriangle-inference-endpoint-20261007`.
- Running on port 8780, GPUs 0–2. Local SSH tunnel:
  `http://127.0.0.1:8780/v1`. Both native and mapped local HTTP smoke requests
  returned the correct answer with EOS stop. Native prompt 2,328 tokens; mapped
  target suffix 51 tokens. See `http-local-smoke-v3.json`.
- Full 128-document / 512-question test suite completed through both HTTP modes
  (1,024 quality calls), followed by controls and 4K/8K/near-16K timing.

## Final verification

- **83 local tests + 17 subtests passed** across the endpoint/legacy regression
  suite and HTTP benchmark client. Ruff, Pyright, Python compilation and shell
  syntax checks passed. See `local-tests-v3.xml` and `local-validation-v3.json`.
- Full 512-question raw-response verification passed: exact answers/EOS, complete
  coverage, usage arithmetic, actual target forward lengths, context boundary,
  V4 mapper hash, ≥95% mapped accuracy and within five points of native.
- Both sampled seed repeats passed. Changed-fact and absent-context controls
  passed on four test documents. This is a bounded causal check, not a domain-wide
  generalization result.
- Real simultaneous long requests produced 200 and 429. Missing mapped context
  and oversized input returned 400. Native and mapped requests recovered, and
  the simple README example answered `Ari Cho` correctly.
- All seven deployed runtime/benchmark source hashes matched local files.
  The code review found no material serving-boundary issue.
- One-second GPU memory samples through long-context serving observed maxima
  of 20,415 / 49,055 / 37,069 MiB on GPUs 0 / 1 / 2, below their 81,559 MiB capacity.
  These are sampled process/allocator occupancy, not exact live-tensor peaks.
  The separate N−1 diagnostic retains exact PyTorch peak allocation data.

Phase E (vLLM/SGLang) remains separate. No public hosting, billing, or provider
account changes occurred. The service is a local research endpoint on existing
GPUs, with one request at a time and a task-trained approximate mapper.
