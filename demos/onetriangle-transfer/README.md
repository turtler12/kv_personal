# OneTriangle Cache Studio

## Inference endpoint

The new `--chat` service implements `POST /v1/chat/completions`, `GET /v1/models`,
and `GET /health` using the existing **Qwen3-8B → Qwen3-32B V4** mapper. Its
runtime and HTTP tests pass locally. GPU experiments found that mapping the
question/assistant prefix breaks V4 quality, so the supported mapped request
uses the original **context plus question** boundary. Deployment evidence and
current validation status are in
`results/onetriangle-inference-endpoint-20261007/STATUS.md`.

The deployed endpoint passed **498/512 mapped versus 494/512 native** held-out
synthetic questions. At 8,000 prompt tokens, warmed internal first-token latency
was **484 ms mapped versus 1,181 ms native (2.44×)**. This is the task-trained
context/question path; full-chat mapping failed quality and is not served.
Use the [runbook](../../results/onetriangle-inference-endpoint-20261007/RUNBOOK.md)
for the current local endpoint and tested example. Full evidence is in the
[validation record](../../results/onetriangle-inference-endpoint-20261007/STATUS.md).

Start it on a GPU host with the pinned models already cached and the V4 weights
available. The default model placement uses three visible GPUs, as below.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2
export ONETRIANGLE_MAPPER_PATHS='{"qwen3-8b->qwen3-32b":"/absolute/path/to/training-v4/best.pt"}'
export ONETRIANGLE_CHAT_MAPPER_SHA256=f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c
python demos/onetriangle-transfer/server.py --engine --chat --port 8780
```

Startup loads both models and the mapper, verifies model identities, geometry,
and the expected checkpoint SHA-256, and exits on failure before accepting
requests. For this pair, the expected hash defaults to the V4 value above.
An intentional checkpoint change requires an independently verified replacement
hash. Model revisions and dependencies are listed below in the original setup.

The service binds to loopback. An SSH tunnel can make it available on the
developer's machine at `http://127.0.0.1:8780/v1`:

```bash
ssh -N -L 127.0.0.1:8780:127.0.0.1:8780 YOUR_GPU_HOST
curl http://127.0.0.1:8780/health
curl http://127.0.0.1:8780/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-32b","mode":"onetriangle","context":"The release owner is Ari Cho.","messages":[{"role":"user","content":"Who is the release owner? Answer with the name only."}],"temperature":0,"max_tokens":32,"stream":false}'
```

Set `mode` to `normal` for native target prefill. **Omitting mode selects normal**;
approximate mapped inference requires `mode="onetriangle"`. A failed mapped
request returns an error and never falls back to native prefill. Existing
clients can change their base URL to the loopback `/v1` URL and send `mode` as an
extra JSON field, with the document in `context` and one user question in
`messages`. Local access does not require an API key. Public authenticated
hosting, billing, streaming, and a vLLM/SGLang adapter are separate work.

Supported fields are `model`, `messages`, `context`, `mode`, `max_tokens` (1–4096),
`temperature` (0–2, default 0), `top_p`, `top_k`, `seed`, and `stream:false`.
Native requests without `context` accept text-only system/user/assistant roles
and must end with a user message. Mapped requests require non-empty `context`
and exactly one user message containing the question. Native requests with
`context` use that same layout and token IDs for comparison. Unknown options, tools, multimodal input, and streaming receive a 400
error. Prompt plus output budget is capped at 16,384 tokens by default;
`ONETRIANGLE_MAX_CONTEXT_TOKENS` can lower that cap. One request runs at a time;
overlap returns 429. Readiness returns 503 until all configured artifacts load.

Responses include standard chat completion fields, finish reason, and token
usage (including generated EOS). The `onetriangle` extension records actual
target forward lengths, mapper identity, generated token IDs, and timings.
`timing_ms.first_token` measures internal time through selection of the first
token, including tokenization, source prefill, mapping and target boundary work.
The non-streaming client receives the response only after generation completes.
Stage fields and cumulative totals must not be added together. New chat audit
events omit prompt text, response text, and token IDs.

Mapped mode encodes the open user context with V4's exact serialization,
prefills it on 8B, and maps its cache into 32B. The target processes only the
question and assistant suffix, then one token per decode step. Explicit positions
and masks preserve cache alignment. The response reports `mapped_prefix_tokens`
and `target_prompt_tokens`; native controls receive identical full token IDs.
The two pieces are encoded separately, preserving V4's original whitespace/BPE
boundary. This profile is reported as `v4_context_query`.

The initial N−1 boundary experiment passed cache mechanics but scored **0/16**,
versus the original interface's **16/16**. A separate 16-question development
probe also failed when mapping the entire completed user message. These failed
boundaries remain diagnostic-only. General chat, history, and arbitrary document
domains have no mapped quality guarantee; V4 is a task-trained mapper.

Benchmark the supported endpoint against the frozen 512-question test split:

```bash
python demos/onetriangle-transfer/benchmark_endpoint.py \
  --base-url http://127.0.0.1:8780 \
  --dataset results/onetriangle-qwen-studio-20261003/datasets-v4.json \
  --output /absolute/path/to/new-endpoint-evidence.json \
  --documents 128 --request-format context
```

This runs both modes, sampling-repeat and changed-fact controls, cache/forward
audits, and warmed timing at approximately 4K/8K/16K tokens. Reported actual
token counts are authoritative. It retains each response and refuses to overwrite
evidence. Accuracy remains specific to these synthetic operational documents.

Reproduce the historical N−1 boundary diagnostic on otherwise idle GPUs:

```bash
python demos/onetriangle-transfer/benchmark_chat.py \
  --dataset results/onetriangle-qwen-studio-20261003/datasets-v4.json \
  --output /absolute/path/to/new-chat-evidence.json \
  --documents 4 --max-tokens 32 --lengths 4096 8192 16000 --repetitions 3
```

It records native, direct split-native, reinjected, and mapped outputs; logit
error/KL/top-k overlap; teacher-forced agreement; changed-fact controls;
original-interface scores; repeated generation; per-device peak memory; and
synchronized timings. Cache reinjection must match direct split-native
continuation. Full-prefill versus split numerical differences and mapped
quality are reported independently. Dataset slices are frozen and not used for
training or mapper selection.

```bash
research/kv-transfer/.venv/bin/python -m pytest -q \
  demos/onetriangle-transfer/tests/test_engine.py \
  demos/onetriangle-transfer/tests/test_chat_engine.py \
  demos/onetriangle-transfer/tests/test_server.py \
  demos/onetriangle-transfer/tests/test_benchmark_chat.py \
  tests/test_chat_api.py
```

## Original Cache Studio interface

OneTriangle Cache Studio is a localhost prefill → transfer → decode API and UI for **Qwen3-8B → Qwen3-32B**. Qwen3-8B reads the context, a learned translator converts its actual KV tensors into Qwen3-32B cache tensors, and Qwen3-32B receives only the question suffix before generating an answer. The translator removes source RoPE, applies a learned layer and feature map, then applies target RoPE.

This is an experimental cross-model cache service. Mapped state is approximate. A full target prefill is available as the explicit `native` control, and the UI can compare its answer. Matching cache geometry alone does not make caches semantically equivalent. Neither the API nor the UI silently replaces a failed transfer with target prefill.

The source and target models remain frozen; only the cache translator is trained. The experiment record, raw outputs, prior-result survey, and figures are in [results/onetriangle-qwen-studio-20261003](../../results/onetriangle-qwen-studio-20261003/). The accepted V4 findings and limits are summarized in [RESULTS.md](../../results/onetriangle-qwen-studio-20261003/RESULTS.md); the earlier failed robustness gate remains in [RESULTS-v3.md](../../results/onetriangle-qwen-studio-20261003/RESULTS-v3.md).

The high synthetic V4 accuracy applies only to the checked-in operational-document task family. On the separate frozen QASPER validation diagnostic, native Qwen3-8B scored 42.0 Answer F1, native Qwen3-32B scored 42.6, and V4 mapped transfer scored 23.6. The native receiver provided only 0.6 F1 points of headroom and the mapped path lost 19.0 points against native 32B, so the preregistered gate stopped QASPER training. See [QASPER-RESULTS.md](../../results/onetriangle-qwen-generalization-20261004/QASPER-RESULTS.md). The completed MuSiQue native preflight also failed its headroom gate: native 8B scored 47.9 F1, native 32B scored 26.4, and native 32B without passages scored 14.0, so no mapped arm ran. The frozen full-final-text metric penalized the much longer 32B answers (median 29 normalized tokens versus 2 for 8B), so this negative contract result does not establish blanket reasoning inferiority. See [MUSIQUE-RESULTS.md](../../results/onetriangle-qwen-generalization-20261004/MUSIQUE-RESULTS.md) and the post-hoc [format diagnostic](../../results/onetriangle-qwen-generalization-20261004/MUSIQUE-FORMAT-DIAGNOSTIC.md).

## API

Start the localhost UI, then use the dependency-free client from this directory:

```python
import onetriangle

source = onetriangle.prefill(
    "qwen3-8b",
    "Atlas reserves 7 primary and 5 standby units.",
)
large = onetriangle.transfer(source, "qwen3-32b", mode="mapped")
answer = onetriangle.decode(large, "Return only the total reserved units.")
print(answer["text"])

# Branch another question from the same immutable cache.
print(onetriangle.decode(large, "Return only the standby units.")["text"])

onetriangle.delete(large)
onetriangle.delete(source)
```

The browser exposes the same functions as `window.onetriangle`. The server returns opaque session IDs, actual token counts, and latency measurements. Sessions live in memory and expire when the worker restarts. Delete unused caches to release memory.

HTTP routes:

- `POST /api/prefill` with `{model, context}`
- `POST /api/transfer` with `{source, target, mode, refresh_tokens}`
- `POST /api/decode` with `{cache, query, max_new_tokens, thinking, temperature, top_p, top_k, seed}`; sampling fields are optional
- `POST /api/delete` with `{cache}`
- `GET /api/health`, `/api/models`, and `/api/results`
- `GET /api/qasper` and `/api/musique` for validated read-only real-data reports

Transfer modes:

- `mapped` uses the learned translator between the pinned 8B and 32B checkpoints. It requires a matching translator artifact. `refresh_tokens=0` performs no target context recomputation.
- `native` performs a full target prefill as the quality and performance reference. It saves no target context tokens.
- `direct` provides exact checkpoint reuse, or explicitly approximate reuse for compatible geometry. The 8B → 32B geometry mismatch is rejected.
- `refresh` reuses compatible-geometry cache state and recomputes a tail. Cross-depth 8B → 32B transfer instead uses `mapped` with a nonzero refresh length. Refresh is experimental and is not assumed to repair distant cache errors.

By default, both Qwen3 models use bounded greedy non-thinking output with an explicitly closed `<think>` prefix. Optional `decode(..., thinking=True, max_new_tokens=1024, temperature=0.6, top_p=0.95, top_k=20, seed=0)` enables reproducible Qwen reasoning sampling. Temperature `0` keeps the existing argmax path; positive temperature applies temperature scaling, top-k, then nucleus sampling with a request-local seeded generator. The response records the effective sampling policy. Reasoning tokens count toward the output budget, and raw returned text includes the reasoning block. Native and transferred generation use the same prompt and sampling contract.

## GPU worker and local UI

The reference environment uses Python 3.12, PyTorch 2.8.0+cu128, Transformers 4.57.1, Accelerate 1.10.1, and three H100 80GB GPUs. The source runs on GPU 0; the receiver is split 32 layers on GPU 1 and 32 layers on GPU 2. Native and mapped comparisons use the same receiver placement. The run uses BF16 SDPA, without CPU model offload or weight quantization.

Create the environment and download the pinned public checkpoints on the GPU host:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r demos/onetriangle-transfer/requirements.txt
.venv/bin/python demos/onetriangle-transfer/download_models.py

export ONETRIANGLE_MAPPER_PATHS='{"qwen3-8b->qwen3-32b":"/absolute/path/best.pt"}'
.venv/bin/python demos/onetriangle-transfer/server.py --engine --port 8776
```

Keep the worker in its own terminal or process supervisor. On the reference pod, the public model cache is stored under `HF_HOME=/dev/shm/onetriangle-qwen-cache` because the container disk is smaller than the two checkpoints. These memory-backed public-model files disappear when the pod stops.

The trained translator files are saved locally, but `*.pt` is intentionally ignored by Git because the v3 checkpoint is about 2.25 GB. The small hash manifests, logs, metrics, and provenance files are saved in the repository directory. Copy any needed weight file out of ephemeral pod storage before stopping the pod.

From a separate local terminal, keep an SSH loopback tunnel alive:

```bash
ssh \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=120 \
  -N -L 127.0.0.1:8776:127.0.0.1:8776 \
  YOUR_GPU_HOST
```

Run the local proxy/UI in another terminal:

```bash
python3 demos/onetriangle-transfer/server.py \
  --backend http://127.0.0.1:8776 \
  --port 8765
```

Open <http://127.0.0.1:8765>. Both services bind to loopback, reject foreign browser origins, and serialize inference. A local process that can access the loopback service can use its cache handles. This is a local research service, not an authenticated multi-tenant endpoint.

## Reproduce v3

The checked-in v3 artifact contains deterministic synthetic operational documents with four questions per document, disjoint train/development/test fact combinations, and changed-fact counterfactuals. `train_mapper.py` loads only training and development splits. It fits a normalized affine initialization in FP64, then optimizes answer/EOS cross-entropy, native-teacher KL, and normalized cache MSE. Development selection uses the same folded BF16 mapper path as serving. Test remains sealed until checkpoint selection is complete.

The paths below match the recorded v3 launch. `SOURCE` and `TARGET` must be the pinned local snapshot directories.

```bash
SOURCE=/dev/shm/onetriangle-qwen-cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
TARGET=/dev/shm/onetriangle-qwen-cache/hub/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137

.venv/bin/python demos/onetriangle-transfer/train_mapper.py \
  --source "$SOURCE" \
  --target "$TARGET" \
  --dataset results/onetriangle-qwen-studio-20261003/datasets-v3.json \
  --calibration-json results/onetriangle-qwen-studio-20261003/calibration-wikitext-training.json \
  --output /dev/shm/onetriangle-runs/train-v3/weights \
  --train-documents 256 \
  --calibration-documents 128 \
  --calibration-token-limit 512 \
  --ridge-documents 64 \
  --ridge-tokens 512 \
  --calibration-mse-weight 0.1 \
  --mse-weight 0.1 \
  --kl-weight 2.0 \
  --lr 5e-6 \
  --steps 512 \
  --eval-every 64 \
  --dev-documents 16 \
  --max-capture-gib 256
```

After selecting `best.pt` on development data, start the worker with that mapper and run the frozen public-API benchmark:

```bash
research/kv-transfer/.venv/bin/python \
  demos/onetriangle-transfer/benchmark.py \
  --dataset results/onetriangle-qwen-studio-20261003/datasets-v3.json \
  --output results/onetriangle-qwen-studio-20261003/benchmark-reproduction \
  --base-url http://127.0.0.1:8776 \
  --documents 128 \
  --latency-documents 4 \
  --repetitions 3 \
  --lengths 512 2048 8192

research/kv-transfer/.venv/bin/python \
  demos/onetriangle-transfer/plot_results.py \
  results/onetriangle-qwen-studio-20261003/benchmark-reproduction
```

The benchmark refuses to overwrite an existing result directory and fails closed if model pins, mapper hashes, or forward-audit evidence change.

## V4 follow-up

V3 passed its main 512-question task gate but failed its predeclared changed-fact threshold: 110/128, or 85.94%, against a required 90%. V4 is a separately named follow-up. It removes the correlation between service identifiers and rollback revision numbers, pairs 256 training records with independently randomized revision variants, and uses fresh development and sealed test splits from seed `20261005`. It does not replace or relabel v3.

V4 training completed from the frozen v3 step-320 checkpoint. It selected step 512 on development 64/64 and independently passed all 23 integrity checks plus all predeclared acceptance gates. Fresh held-out scores were transferred 498/512, native 32B 495/512, and source 8B 422/512; changed-revision controls were 128/128. These results cover the synthetic operational task family. The plan was fixed before v4 outcomes: 256 selected training documents, 64 natural calibration records, 256 updates at `3e-6`, teacher KL `2.0`, normalized cache MSE `0.1`, natural calibration MSE `0.1`, evaluation every 64 steps on 16 development documents, and selection by development exact+EOS followed by NLL.

```bash
research/kv-transfer/.venv/bin/python \
  demos/onetriangle-transfer/dataset_v4.py \
  --output results/onetriangle-qwen-studio-20261003/datasets-v4.json \
  --seed 20261005 \
  --train-documents 512 \
  --dev-documents 64 \
  --test-documents 128

.venv/bin/python demos/onetriangle-transfer/train_mapper.py \
  --source "$SOURCE" \
  --target "$TARGET" \
  --dataset results/onetriangle-qwen-studio-20261003/datasets-v4.json \
  --calibration-json results/onetriangle-qwen-studio-20261003/calibration-wikitext-training.json \
  --initial-checkpoint results/onetriangle-qwen-studio-20261003/training-v3/best.pt \
  --output /dev/shm/onetriangle-runs/train-v4/weights \
  --train-documents 256 \
  --calibration-documents 64 \
  --calibration-token-limit 512 \
  --calibration-mse-weight 0.1 \
  --mse-weight 0.1 \
  --kl-weight 2.0 \
  --lr 3e-6 \
  --steps 256 \
  --eval-every 64 \
  --dev-documents 16 \
  --max-capture-gib 256
```

V3 and V4 use different held-out records, so their accuracy values are not paired estimates. The V4 checkpoint SHA-256 is `f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c`; its local path is `results/onetriangle-qwen-studio-20261003/training-v4/best.pt`. Unseen cross-record question types remain weak: transferred 11/64 versus native 20/64 in the separate probe.

After development-only selection freezes the v4 mapper, start a worker with that checkpoint and write the v4 benchmark to a new directory. Do not reuse the v3 benchmark directory or copy the v3 `compositional.json` into the v4 directory. The plotter automatically skips an adjacent compositional artifact from a different mapper unless it is supplied explicitly with a separate version label.

```bash
research/kv-transfer/.venv/bin/python \
  demos/onetriangle-transfer/benchmark.py \
  --dataset results/onetriangle-qwen-studio-20261003/datasets-v4.json \
  --output results/onetriangle-qwen-studio-20261003/benchmark-v4 \
  --base-url http://127.0.0.1:8776 \
  --documents 128 \
  --latency-documents 4 \
  --repetitions 3 \
  --lengths 512 2048 8192

research/kv-transfer/.venv/bin/python \
  demos/onetriangle-transfer/plot_results.py \
  results/onetriangle-qwen-studio-20261003/benchmark-v4
```

If the v3 compositional probe should appear beside the v4 figures, render it as an explicitly separate graph. Its mapper hash will not be combined with v4 benchmark metrics:

```bash
research/kv-transfer/.venv/bin/python \
  demos/onetriangle-transfer/plot_results.py \
  results/onetriangle-qwen-studio-20261003/benchmark-v4 \
  --compositional results/onetriangle-qwen-studio-20261003/compositional-v3.json \
  --compositional-label V3
```

## Additional probe and tests

`compositional_probe.py` evaluates the frozen v3 mapper on two unseen cross-record question types: summing capacity across several services and selecting the owner of the largest-capacity service. It performs no training or checkpoint selection. The recorded 10/64 mapped result remains a v3 limitation and is not relabeled as v4 evidence.

```bash
research/kv-transfer/.venv/bin/python \
  demos/onetriangle-transfer/compositional_probe.py \
  --base-url http://127.0.0.1:8776 \
  --output results/onetriangle-qwen-studio-20261003/compositional-reproduction.json \
  --documents 32 \
  --seed 20261004 \
  --max-new-tokens 48

research/kv-transfer/.venv/bin/python -m pytest -q \
  demos/onetriangle-transfer/tests \
  tests/test_benchmark_results.py \
  tests/test_compositional_probe.py \
  tests/test_thinking_probe.py \
  tests/test_train_mapper.py
```

`gpu_job.py` can wrap a command to acquire per-device file locks and reject GPUs with existing allocations. It records launch and exit receipts. These locks coordinate this project; an external scheduler may not honor them, so inspect GPU activity before launch.

## Measurement boundaries

`prefill_ms` includes model prefill on the selected source. `transfer_ms` is the complete handoff operation; `refresh_ms` is a subtotal rather than an additional cost. `first_token_ms` includes receiver-cache cloning, query-suffix processing, and first-token selection. `decode_ms` includes the full cloned-cache response. GPU timings synchronize all participating devices. Warmed benchmark timings exclude checkpoint loading, HTTP, and SSH transport. Transfer occurs between GPUs on one host. The source uses one H100 in addition to the two receiving H100s; the native baseline uses the same receiver placement. These batch-size-one latency measurements do not establish production throughput, equal-total-GPU-budget efficiency, or cost savings in vLLM or another serving engine.

Complete transferred time to first token is:

```text
source.prefill_ms + transfer.transfer_ms + decode.first_token_ms
```

Fanout compares both paths while reusing their respective caches; it does not charge native Qwen3-32B a fresh prefill for every question. `target_forward_lengths` and `target_prefill_tokens` expose target calls made by the service.

Tests use tiny, randomly initialized real Qwen models for cache boundaries and gradients. A fake engine is used only for transport tests. These tests do not substitute for the recorded full-checkpoint H100 benchmark.

## Reasoning-mode extension

`thinking_probe.py` evaluates the same fixed first four documents from the 32-document cross-record probe: eight questions, three arms, a frozen V4 mapper, and a 1,024-token output cap. `plot_thinking.py` verifies exact case/mapper matching against the closed-thinking probe before producing its PNG/SVG comparison. It requires an explicit closing thinking delimiter and EOS, and scores only the final answer after that delimiter.

On these eight questions, closed-thinking source/native32B/transferred32B scored 2/8, 4/8, 0/8; reasoning mode scored 8/8, 8/8, 4/8, with one mapped truncation. This is a small exploratory result with different output budgets, and shows that the current translator does not preserve native reasoning performance. Full reasoning traces and final-answer scores are retained in `results/onetriangle-qwen-studio-20261003/thinking-v4/`.
