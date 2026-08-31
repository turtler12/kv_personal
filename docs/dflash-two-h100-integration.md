# DFlash integration route for two H100s

## Recommendation

Start with `Qwen/Qwen3-8B` plus `z-lab/Qwen3-8B-DFlash-b16` in BF16,
non-thinking, greedy mode. Run one complete native-versus-DFlash sweep per H100
with tensor parallelism disabled. This is the lowest-risk route because it is a
published pair, it fits target plus draft on one H100, and it lets the two GPUs
produce independent paired measurements instead of paying TP communication.

The checked-in Transformers harness is:

```text
research/kv-transfer/benchmark_dflash_transformers.py
```

It loads target, draft, and tokenizer once. It times a true
`target.generate(...)` native baseline, retains DFlash block size 1 only as a
separately labelled algorithmic control, and reports exact token matches and
paired latency speedups for every prompt and repetition. No GPU validation was
performed while preparing this plan.

## Inspected releases

These facts were checked on 2026-08-31:

| Component | Inspected release | DFlash state |
|---|---|---|
| `z-lab/dflash` | commit `07ebd93db9f472af339b644bb70221ad8428328a` | PyPI `dflash==0.1.0`; local Linux extra pins Torch 2.13 and Transformers 5.15 |
| SGLang | `v0.5.18` | DFlash 2 PR 35371 merged as `c14312a66420b75ca9a11bf1817c4db1fa26b097`; release contains `srt/models/dflash.py` |
| vLLM | `v0.28.0` | DFlash 2 PR 52816 merged as `b389ac29465b33f9e9c534df221ea3c129e9793f`; release contains `qwen3_dflash2.py` |

SGLang `v0.5.18` was present as a GitHub release but was not on the queried
PyPI index. Install its Git tag rather than an older PyPI wheel. vLLM 0.28.0 is
available on PyPI.

### Verified Qwen pairs

| Target | Draft | Target revision | Draft revision | Mode and width |
|---|---|---|---|---|
| `Qwen/Qwen3-4B` | `z-lab/Qwen3-4B-DFlash-b16` | `1cfa9a7208912126459214e8b04321603b3df60c` | `b74e3a329c4d963783143b1e970d95b002be72bd` | non-thinking; checkpoint block 16 |
| `Qwen/Qwen3-8B` | `z-lab/Qwen3-8B-DFlash-b16` | `b968826d9c46dd6066d109eabc6255188de91218` | `9b41424b7109f9c5413454f481b09a82b85333f4` | non-thinking; checkpoint block 16 |
| `Qwen/Qwen3.8-27B` | `z-lab/Qwen3.8-27B-DFlash2` | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` | `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` | reasoning effort supported; checkpoint block 8 |

The original Qwen3 4B and 8B drafters are explicitly trained for thinking mode
disabled. Their configs require five target hidden-state taps and exact target
geometry. Do not mix a draft with an Instruct/Thinking variant, a different
tokenizer revision, or another target size merely because tensor shapes look
similar.

Qwen3.8-27B DFlash 2 is a good second campaign, not the first smoke test. Its
published numbers use one H200, block size 8, temperature 1, top-p 0.95, top-k
20, and `xhigh` reasoning. A BF16 target plus draft is much closer to an H100
80 GB memory limit, particularly at larger concurrency.

## Fastest two-H100 experiment

### 1. Create an isolated Transformers environment

Do not install DFlash's pinned Torch and Transformers into the existing vLLM
environment.

```bash
cd "${KV_CACHE_REPO:-/home/ubuntu/kv_cache}"
uv venv .venv-dflash-transformers --python 3.12
uv pip install --python .venv-dflash-transformers/bin/python \
  'dflash[local]==0.1.0'

# Downloading is CPU/network work. It can be done before a GPU reservation.
.venv-dflash-transformers/bin/hf download Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218
.venv-dflash-transformers/bin/hf download z-lab/Qwen3-8B-DFlash-b16 \
  --revision 9b41424b7109f9c5413454f481b09a82b85333f4
```

### 2. CPU-only preflight

```bash
uv run --project research/kv-transfer ruff check \
  research/kv-transfer/benchmark_dflash_transformers.py \
  research/kv-transfer/tests/test_benchmark_dflash_transformers.py
uv run --project research/kv-transfer pytest -q \
  research/kv-transfer/tests/test_benchmark_dflash_transformers.py
.venv-dflash-transformers/bin/python \
  research/kv-transfer/benchmark_dflash_transformers.py --help
```

### 3. Run after the root reserves both GPUs

Use the same pinned model pair and prompts on both devices. Each process performs
its own paired native and DFlash sweep. This controls prompt mix and avoids
cross-GPU model parallelism. Split the prompt file instead if wall time matters
more than an independent replication.

```bash
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
RUN_DIR="results/dflash-qwen3-8b-$RUN_ID"
PROMPTS=results/kv-transfer/qwen3-32b-to-8b-three-arm-20260825T212500Z/repro/three-arm-latency-prompts.txt
mkdir -p "$RUN_DIR"

CUDA_VISIBLE_DEVICES=0 .venv-dflash-transformers/bin/python \
  research/kv-transfer/benchmark_dflash_transformers.py \
  --model Qwen/Qwen3-8B \
  --draft z-lab/Qwen3-8B-DFlash-b16 \
  --model-revision b968826d9c46dd6066d109eabc6255188de91218 \
  --draft-revision 9b41424b7109f9c5413454f481b09a82b85333f4 \
  --local-files-only --block-sizes 1 2 4 8 16 \
  --prompts-file "$PROMPTS" --warmups 2 --repetitions 5 \
  --max-new-tokens 256 --output "$RUN_DIR/gpu0.json" \
  >"$RUN_DIR/gpu0.log" 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 .venv-dflash-transformers/bin/python \
  research/kv-transfer/benchmark_dflash_transformers.py \
  --model Qwen/Qwen3-8B \
  --draft z-lab/Qwen3-8B-DFlash-b16 \
  --model-revision b968826d9c46dd6066d109eabc6255188de91218 \
  --draft-revision 9b41424b7109f9c5413454f481b09a82b85333f4 \
  --local-files-only --block-sizes 1 2 4 8 16 \
  --prompts-file "$PROMPTS" --warmups 2 --repetitions 5 \
  --max-new-tokens 256 --output "$RUN_DIR/gpu1.json" \
  >"$RUN_DIR/gpu1.log" 2>&1 &
PID1=$!

wait "$PID0"; STATUS0=$?
wait "$PID1"; STATUS1=$?
```

For a first smoke test, omit `--prompts-file`, use `--warmups 1
--repetitions 1 --max-new-tokens 64`, and run on only one root-assigned GPU.
Promote only if every DFlash row reports an exact native token match. Compare
paired speedups, not unpaired global means.

## Serving paths

### vLLM 0.28.0

vLLM uses **draft-token count**, so the block-16 Qwen3 checkpoint takes
`num_speculative_tokens=15`. DFlash 2 block 8 takes 7. This is deliberately one
less than SGLang's block-size argument.

```bash
uv venv .venv-dflash-vllm --python 3.12
uv pip install --python .venv-dflash-vllm/bin/python 'vllm==0.28.0'

# Launch the following two server commands in separate root-coordinated shells.
CUDA_VISIBLE_DEVICES=0 .venv-dflash-vllm/bin/vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --speculative-config '{
    "method":"dflash",
    "model":"z-lab/Qwen3-8B-DFlash-b16",
    "revision":"9b41424b7109f9c5413454f481b09a82b85333f4",
    "num_speculative_tokens":15
  }' \
  --attention-backend flash_attn --max-num-batched-tokens 32768 \
  --port 8000

# Plain target server for the serving-level native control.
CUDA_VISIBLE_DEVICES=1 .venv-dflash-vllm/bin/vllm serve Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --attention-backend flash_attn --max-num-batched-tokens 32768 \
  --port 8001
```

Run a separate no-spec server on the other H100 and benchmark both with the same
request stream. The official CPU client is installable without its local extra:

```bash
uv venv .venv-dflash-client --python 3.12
uv pip install --python .venv-dflash-client/bin/python 'dflash==0.1.0'

.venv-dflash-client/bin/dflash benchmark openai \
  --base-url http://127.0.0.1:8000 --model Qwen/Qwen3-8B \
  --dataset gsm8k --num-prompts 128 --concurrency 1 \
  --reasoning off --temperature 0 --max-new-tokens 512

.venv-dflash-client/bin/dflash benchmark openai \
  --base-url http://127.0.0.1:8001 --model Qwen/Qwen3-8B \
  --dataset gsm8k --num-prompts 128 --concurrency 1 \
  --reasoning off --temperature 0 --max-new-tokens 512
```

### SGLang 0.5.18

SGLang uses the checkpoint's full verification block size. It rejects pipeline
parallelism and DP attention for DFlash. Use TP1 for Qwen3-8B.

```bash
uv venv .venv-dflash-sglang --python 3.12
uv pip install --python .venv-dflash-sglang/bin/python \
  'sglang[all] @ git+https://github.com/sgl-project/sglang.git@v0.5.18#subdirectory=python'

CUDA_VISIBLE_DEVICES=0 .venv-dflash-sglang/bin/python -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B \
  --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path z-lab/Qwen3-8B-DFlash-b16 \
  --speculative-draft-model-revision 9b41424b7109f9c5413454f481b09a82b85333f4 \
  --speculative-dflash-block-size 16 \
  --tp-size 1 --dtype bfloat16 --attention-backend fa3 \
  --mem-fraction-static 0.75 --trust-remote-code --port 30000
```

The same `dflash benchmark openai` command works with port 30000. SGLang
defaults DFlash to one speculative step, top-k 1 in its generic scheduler, and
48 maximum running requests. It supports draft attention backends FlashInfer,
FA3, FA4, Triton, TensorRT-LLM MHA under additional causal/sliding constraints,
and Ascend.

## Compatibility and measurement risks

1. **The checkpoint-target pair is a hard contract.** The draft consumes exact
   target embeddings, LM head, tokenizer IDs, RoPE convention, and hidden taps.
   Revision drift can fail loudly or silently lower acceptance.
2. **Thinking mode mismatch is invalid for original Qwen3.** Both 4B and 8B
   model cards specify `enable_thinking=False`.
3. **Block-size semantics differ.** Transformers/SGLang block 16 means one
   verified anchor plus 15 draft slots. vLLM asks for 15 speculative tokens.
4. **A DFlash block-1 run is not a public native baseline.** The released
   implementation skips the draft branch at width 1, but still uses DFlash's
   custom target/DynamicCache loop. Use `target.generate` or a separate plain
   serving process as the native reference.
5. **Environment conflict is likely.** `dflash[local]==0.1.0` pins Torch 2.13
   and Transformers 5.15. Keep it separate from vLLM/SGLang environments.
6. **Quantization is not a first-run option.** The DFlash 2 selector path
   explicitly rejects a quantized target LM head in upstream tests. Establish
   BF16 exactness first.
7. **TP2 is not free speed.** Qwen3-8B plus its roughly 1B draft fits one H100.
   TP2 introduces communication into every verification step and prevents a
   concurrent baseline. Measure it only after TP1.
8. **Published H200 numbers are not H100 predictions.** DFlash 2 reports high
   gains at low concurrency, but gains shrink as target batching becomes
   compute-bound. Sweep concurrency 1, 8, and 32 for serving claims.
9. **Exactness and speed need paired controls.** Greedy DFlash should match the
   native target token-for-token. Sampling requires a distributional test, not
   one fixed-seed string comparison.
10. **Official OpenAI-client acceptance fields are backend-sensitive.** Its
    throughput works on both servers, but `spec_accept_length` and
    `spec_verify_ct` are returned through optional metadata surfaces. Treat
    missing acceptance output as a metrics limitation, not zero acceptance.

## Hybrid architectures with this repository

### 1. Nested DFlash proposer for the validated 8B-to-32B path

This is the strongest near-term hybrid:

```text
DFlash draft -> exact Qwen3-8B proposal tokens -> Qwen3-32B verifier
```

The repository's deployable result is Qwen3-8B proposing two tokens to
Qwen3-32B, with a 1.235 median paired speedup over four prompts. DFlash can make
the inner 8B proposal sequence cheaper without changing the outer proposal
distribution. The 32B verifier remains authoritative, so greedy output can stay
exact. GPU 0 runs DFlash plus 8B and GPU 1 runs 32B. The engineering task is to
expose accepted 8B-equivalent tokens from the inner loop to
`qwen3_speculative_greedy_benchmark.py`, then profile whether lower proposer
latency survives inter-GPU handoff. Start with outer `k=2`; increasing outer k
does not follow from DFlash's inner block 16.

### 2. Exact paired target-and-draft cache reuse

In a single DFlash engine, persist both the target KV groups and DFlash draft KV
groups under a cache key containing target revision, draft revision, tokenizer,
dtype, and block size. vLLM 0.28 has no configuration-time prohibition against
DFlash plus a KV connector, and its cache-group interface marks groups eligible
for transfer by default. This is promising but unvalidated. A target-only hit is
not enough if the draft state is absent: DFlash consumes selected target hidden
states to form its own context KV. The acceptance test must prove both cache
groups hit and output remains exact before claiming TTFT savings.

### 3. Transfer DFlash conditioning state instead of approximate target KV

DFlash needs five selected target hidden taps. A disaggregated prefiller could
store those features, or the resulting DFlash context KV, alongside exact target
KV. A decoder can then resume both target verification and block drafting without
replaying the whole prefix. This is a cleaner research target than mapping an
approximate source cache into the authoritative verifier. It requires a connector
payload extension and strict revision/layout keys.

### 4. Approximate mapped cache only in a non-authoritative proposal branch

The checked-in learned mapper is a no-go for authoritative target execution: its
best retained 1.7B-to-4B result reached 65% next-token agreement, and the latest
scaled proposer signal did not produce an end-to-end latency win. If combined
with DFlash, keep mapped state entirely in a proposal/ranking branch whose tokens
are reverified from exact target state. Do not seed the target verifier with the
mapped cache and call the result lossless.

### 5. Train a target-specific hybrid drafter later

A drafter conditioned directly on transferred 8B features but trained to propose
for 32B could collapse the nested architecture into one pass. The released
`z-lab/dflash` repository currently contains inference code, not a reusable
training recipe for an arbitrary Qwen3-32B target, so this is not the fastest
campaign path.

## Promotion gates

Promote from Transformers to a serving backend only when:

- all greedy DFlash outputs exactly match native target token IDs;
- the paired geometric-mean speedup is above 1 on both H100s;
- acceptance length and speedup are stable across at least several prompts;
- the same result survives a GPU swap or same-GPU sequential A/B run;
- peak memory leaves enough room for the intended context and concurrency.

Promote a KV-transfer hybrid only after separately proving exact cache-hit
identity, hit telemetry for every required target/draft group, and a TTFT or
end-to-end latency win over ordinary DFlash prefill.
