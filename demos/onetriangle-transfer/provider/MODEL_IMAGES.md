# Model-specific image handoff

These recipes package the previously trained model pairs. Fresh build and GPU
results are recorded separately in
`results/onetriangle-model-images-20261010/FINAL.md`; a Docker recipe alone is
not a successful benchmark or a Baseten deployment.

## Included runtimes

- `llama8b-to-qwen14b`: NousResearch Llama 3.1 8B source, learned sparse
  cross-tokenizer alignment, BF16 Qwen3-14B decoder. Reference topology: two
  H100s, one per model.
- `llama8b-to-qwen72b`: the same source, expanded-facts step-512 mapper, BF16
  Qwen2.5-72B decoder with tensor parallelism across two GPUs. Reference
  topology: three H100s total.
- `../sparse_context/`: Llama 3.1 8B selects context tokens; Llama 3.3 70B NF4
  computes its own native KV and generates the answer. Both models are in one
  custom runtime on two GPUs. This method does not export a mapped KV cache.

Exact revisions, mapper SHA-256 values, geometry and served model names for the
mapped pairs are in `profiles.py`. Both mapped profiles conservatively cap the
complete rendered context prefix at 8,192 target tokens and the whole request
including output budget at 9,216 tokens. Their validated research task is
synthetic box-color recall; general chat or customer-task quality is unproven.

## Build the mapped profiles

From the repository root:

```bash
docker build -f demos/onetriangle-transfer/provider/prefill.Dockerfile \
  -t onetriangle-prefill:models-20261010 .
docker build -f demos/onetriangle-transfer/provider/decoder.Dockerfile \
  -t onetriangle-decoder:models-20261010 .
for pair in qwen14b qwen72b; do
  for role in prefill decoder; do
    docker build -f demos/onetriangle-transfer/provider/profile.Dockerfile \
      --build-arg BASE_IMAGE=onetriangle-${role}:models-20261010 \
      --build-arg PROFILE=llama8b-to-${pair} \
      -t onetriangle-${role}-${pair}:20261010 .
  done
done
```

Model weights and private mapper checkpoints are mounted at runtime. They are
excluded from image build contexts. Use the original accepted checkpoint;
startup verifies its SHA-256. Source and target model caches must contain the
exact pinned Hugging Face snapshot revisions.

The built image IDs and host are recorded in
`results/onetriangle-model-images-20261010/mapped-image-manifest.json`.
These are local Docker image IDs, not published registry manifest digests.
For a file-based handoff, export the desired pair on the build host:

```bash
docker save -o onetriangle-qwen72b-images.tar \
  onetriangle-prefill-qwen72b:20261010 onetriangle-decoder-qwen72b:20261010
# On the customer's controlled build/deployment host:
docker load -i onetriangle-qwen72b-images.tar
```

A Baseten registry handoff instead requires tagging/pushing to the customer's
chosen registry and using the resulting registry digest. No registry destination
or publishing credentials have been provided here.

## Run and test on a customer-controlled GPU host

`compose.qwen14b.yaml` and `compose.qwen72b.yaml` specify the entire reference
deployment. Populate their required environment variables: source/decoder GPU
UUIDs, `MODEL_HUB` (the HF **hub** directory), `MAPPER`, `EXCHANGE`, and
`ONETRIANGLE_PD_API_KEY`. `EXCHANGE` must be a new private directory writable by
`RUN_UID:RUN_GID`. Do not share it with another deployment.

```bash
docker compose -f demos/onetriangle-transfer/provider/compose.qwen72b.yaml up
curl http://127.0.0.1:8781/health
curl http://127.0.0.1:8781/v1/chat/completions \
  -H "Authorization: Bearer $ONETRIANGLE_PD_API_KEY" \
  -H 'Content-Type: application/json' \
  --data-binary '{"model":"qwen2.5-72b","mode":"onetriangle", "context":"Box records:\nThe oak box is blue.\nThe pine box is red.","messages":[{"role":"user","content":"What color is the oak box?"}],"temperature":0,"max_tokens":16}'
```

Use `model: qwen3-14b` for the smaller pair. Use `mode: normal` for native
prefill in the same decoder. Requests are non-streaming and serialized; a
second concurrent request receives HTTP 429. Only the prefill API is exposed
to callers; the decoder remains on loopback. Put customer ingress/TLS in front
of the API. Stop the decoder before stopping the prefill process, allowing
every outstanding imported allocation to release.

The CUDA IPC transport requires Linux, a shared IPC namespace, the same
physical host, peer access among the selected GPUs, a shared private exchange,
and the same operator UID. Each decoder rank receives only its assigned KV
heads. Every rank must acknowledge the copy before the producer frees its
allocation. This is not a multi-host GPU transport.

For an independent, paired benchmark use `benchmark_models.py` in the prefill
image with the pinned model cache. It freezes fresh synthetic cases before
requests, warms both paths, alternates their order, records full responses and
reports end-to-end latency and answer quality. A wrong answer produces a
nonzero result; the report is still retained. `run_model_validation.py` adds
exclusive GPU leases, peer-access preflight, real vLLM connector tests, image
identities, readiness checks and automatic cleanup of its own containers.

## Baseten integration boundary

Giving a customer these images does not change an existing Baseten endpoint.
For the mapped pairs, Baseten must confirm a supported decoder receiver and
transport contract. The included receiver targets vLLM 0.31.0, BF16 full
attention, complete 16-token cache blocks and the pinned model identity. If
Baseten uses another receiver/version, the connector needs adaptation and
fresh tests. Its public custom-server configuration does not establish the
same-host, shared-IPC topology required by these two-image examples.

The Llama sparse-context image is a complete custom server, so it has a separate
Baseten custom-server template under `../sparse_context/baseten/`. Baseten hosts
the GPUs while our image owns both model runtimes. An enterprise contract does
not by itself verify external mapped-KV support.

Before a provider deployment, supply a registry-accessible immutable image
digest and the pinned model/mapper artifacts, confirm the customer's capacity
and receiver interface, and benchmark the actual endpoint on customer data.
No registry destination, Baseten deployment, production throughput, billing
reduction or customer-quality acceptance is implied by this handoff.

Official references checked October 10, 2026:

- https://docs.baseten.co/development/model/custom-server
- https://docs.baseten.co/reference/truss-configuration
- https://docs.baseten.co/inference/calling-your-model
