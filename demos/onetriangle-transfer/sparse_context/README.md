# Llama 8B-guided Llama 70B sparse-context image

This is a runnable **custom inference runtime**, ready to package as a custom
container for a provider such as Baseten. It is not an integration with a
Baseten-managed decoder. Both models run inside this image: the source model
selects original context tokens and the target model performs native prefill and
generation.

The implementation preserves the validated model and method identities:

- source: `NousResearch/Meta-Llama-3.1-8B-Instruct` at
  `d10aef7999a2b5ba950ab3974312feeedbfe0b77`, BF16;
- target: `mlx-community/Llama-3.3-70B-Instruct-bf16` at
  `7ced2d99aa416177f4a9b582bb1d7f6f45457e44`, NF4 double quantization with
  BF16 compute;
- four source attention layers, 64-token blocks, 128 raw head/tail tokens,
  eight-token block halo, minimum 1,536 and maximum 39,680 selected tokens;
- 25% selection by default and 39.5% for explicit `Single-Document QA`.

Selected tokens retain their original RoPE positions. The returned metadata
contains the complete selected-position list and its SHA-256. Free-text
generation never blends source-model logits. The historical category-specific
source-logit fusion is used only when a caller supplies both an explicit
supported category and exactly four A/B/C/D choices.

## Resource contract

The default process keeps both models resident: source on `cuda:0`, target on
`cuda:1`. An 80 GB-class target GPU is the conservative starting point for the
70B NF4 model and runtime cache; the source GPU needs room for the 8B BF16 model,
its full-context cache, and attention-scoring intermediates. Actual maximum
context, concurrency, GPU memory and latency must be measured on the customer's
GPU type. The endpoint intentionally processes one request at a time.

Earlier 19.6 s versus 55.5 s HELMET numbers were non-resident research phase
timings and excluded model loading, transport and scheduling. They are not
serving benchmarks for this image. Use `benchmark_http.py` on the deployed
container to produce resident, full-HTTP measurements.

## Build and run

Build from the repository root. The allowlisted Docker build context excludes
weights, results, credentials and unrelated repository files.

```bash
docker build \
  -f demos/onetriangle-transfer/sparse_context/Dockerfile \
  -t onetriangle-llama-sparse-context:20261010 .

docker run --rm --gpus '"device=0,1"' --ipc host --network host \
  -v /path/to/huggingface-cache:/model-cache:ro \
  onetriangle-llama-sparse-context:20261010 \
  --host 127.0.0.1 --port 8782
```

The image is offline at runtime. The mounted cache must already contain both
exact revisions. Hugging Face cache snapshot files are often relative symlinks
into the cache's `blobs` directory, so mount the whole hub/cache root rather
than only a snapshot leaf. Operators may instead mount materialized snapshot
directories and pass `--source-model` and `--target-model`; each snapshot path
must end in its pinned revision hash. Revision overrides are rejected.
Device placement is explicit with `--source-device cuda:0` and
`--target-device cuda:1`.

For any non-loopback `--host`, set `ONETRIANGLE_API_KEY`; callers must send it as
a bearer token. A Baseten-style private deployment with authenticated provider
edge ingress may instead use `--trust-provider-ingress`. That flag must never be
used for a directly public, unauthenticated container port. TLS and external
identity belong at the provider's ingress.

## API

```bash
curl http://127.0.0.1:8782/health

curl http://127.0.0.1:8782/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary '{
    "context":"A long document...",
    "messages":[{"role":"user","content":"What is the deadline?"}],
    "mode":"optimized",
    "category":"Single-Document QA",
    "max_tokens":32
  }'
```

Use `mode: native` for the paired full-context target control. Optimized mode
rejects documents too short to remain sparse after applying the minimum budget;
it does not silently relabel native execution as optimized. Requests exceeding
the target context window are rejected rather than truncated. Responses that
reach `max_tokens` report `finish_reason: length`, `output_truncated: true`, and
`truncated: true`; `context_truncated` remains false.

## GPU benchmark

The utility runs the identical cases through native and optimized modes and
records full HTTP time, answers, finish reasons, truncation flags, phase timing,
and the selected-position provenance. With no cases file it generates one
simple long-document QA smoke case. For meaningful quality claims, pass a known
JSONL workload with `id`, `context`, `query`, optional `expected_contains`, and
optional `category`/`choices`.

```bash
python3 demos/onetriangle-transfer/sparse_context/benchmark_http.py \
  --url http://127.0.0.1:8782/v1/chat/completions \
  --cases /path/to/customer-cases.jsonl \
  --warmups 1 \
  --repetitions 3 \
  --output /path/to/paired-http-benchmark.json
```

This benchmark is sequential, alternates native/optimized order, and performs
separate excluded warmups for both modes. Unlabeled cases report `correct: null`;
quality counts include labeled cases only. Full endpoint responses and `/health`
model identity are retained. It supports same-case latency and answer checks, not
throughput, concurrency, provider billing or cost-savings claims.

## Local validation

```bash
python3 -m unittest discover -s demos/onetriangle-transfer/sparse_context -p 'test_*.py'
python3 -m compileall -q demos/onetriangle-transfer/sparse_context
```

CPU tests use fakes and do not claim that the image has completed a fresh GPU
run. A release tag requires building the image on a Linux CUDA host, starting
both resident models, checking `/health`, running the paired benchmark, and
recording GPU memory alongside the benchmark artifact.
