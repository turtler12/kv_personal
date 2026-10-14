# Additional model Docker images and GPU validation

Five images are built for three model paths. Qwen2.5-72B and Llama3.3-70B
passed fresh GPU container benchmarks. Qwen3-14B's images are built, but its
GPU validation remains blocked on access to the accepted private mapper.
No images have been published to a registry and no Baseten endpoint has been
deployed for these additional models.

The original Qwen8B-to-32B development endpoint was restored after testing and
independently verified ready at `127.0.0.1:8780` on the GPU host. Unrelated
GPU jobs were not stopped.

## Artifacts

- [Source kit](onetriangle-model-images-source-20261010.tar.gz): 217 source,
  Docker, Compose and runbook files; every file hash was checked against the
  packaged manifest. It contains no model weights or credentials.
- [Image identities](image-manifest.json) and [runtime assets](runtime-assets.json):
  exact image IDs, model revisions and mapper hashes. Images are stored on
  `ubuntu@209.20.157.40`; these IDs are not published registry digests.
- [Mapped Qwen build/run/integration guide](../../demos/onetriangle-transfer/provider/MODEL_IMAGES.md).
- [Llama70B build/run/API guide](../../demos/onetriangle-transfer/sparse_context/README.md)
  and [Baseten custom-server template](../../demos/onetriangle-transfer/sparse_context/baseten/config.yaml.template).
- [Saved implementation plan](../../docs/onetriangle-model-images-plan-20261010.md).

The private GPU-host handoff directory is:
`/home/ubuntu/onetriangle-model-images-20261010/handoff/`.
It contains the five-image Docker archive, the accepted Qwen72B mapper, the source
kit and checksum manifests. The image archive is 16.44 GiB; the separate mapper
is 2.62 GiB. All five archive entries were checked against the complete runtime
configuration, filesystem layers and platform of the intended images.
[Export checksums and paths](export-manifest.json),
[archive verification](archive-validation.json).

On an authorized Linux deployment host, transfer the image archive and run
`docker load -i onetriangle-model-images-20261010.tar`, then follow the appropriate
runbook and mount the pinned assets. The archive remains private on the GPU host;
no public download URL or registry publication has been created.

## Verified measurements

**Llama3.1-8B → Qwen2.5-72B-Instruct, mapped KV:** three H100 80 GB GPUs,
one for the source and two for the BF16 target decoder. All 72 measured requests
answered correctly across 12 synthetic cases: four fact sets at three context
lengths, repeated three times through each mode. Two warmups were excluded.
All measured answers stopped normally.

- Approximately 512 context tokens: native **126 ms**, mapped **172 ms**.
  The mapped path is slower here.
- Approximately 2,048 tokens: **333 ms → 242 ms**, **1.37×** speedup.
- Approximately 7,500 tokens: **1,058 ms → 581 ms**, **1.82×** speedup.

Eight tests also passed against the actual vLLM 0.31 container. A NaN introduced
only on decoder rank 1 and a consumed-cache replay both failed the affected
request, retained healthy service status and allowed the next native request
to succeed. Both decoder ranks released their imported allocations.
[Benchmark summary](qwen72b-final-v1/benchmark/summary.json),
[raw requests](qwen72b-final-v1/benchmark/requests.jsonl),
[independent audit](qwen72b-final-v1/independent-audit.json),
[cache-failure evidence](qwen72b-final-v1/ipc-failure.json).

**Llama3.1-8B-guided Llama3.3-70B NF4, sparse context:** two H100 80 GB GPUs,
one per resident model. The source selects context; the target computes native
KV at the original token positions. All 36 measured requests and 12 excluded
warmups answered correctly across six synthetic document-QA cases. All answers
stopped normally, with no context truncation or output-limit truncation.

- 3,913–3,915 context tokens: native **2.390 s**, optimized **1.617 s**,
  **1.48×** speedup.
- 15,613–15,615 tokens: **9.561 s → 4.257 s**, **2.25×** speedup.

Fourteen tests passed in the actual image. The first GPU startup exposed a
missing compiler required by Triton/bitsandbytes; the final Dockerfile includes
the compiler and Python headers. The successful rerun used the corrected image.
[Raw paired results](llama70b/gpu-validation-v2/paired-http-benchmark.json),
[audit and phase timings](llama70b/gpu-validation-v2/independent-audit.json),
[container tests](llama70b/container-tests-v7.txt),
[restored endpoint health](llama70b/gpu-validation-v2/restored-health.json).

A late background build replaced the original Llama image tag. The final image
was recovered and independently verified to have exactly the same 16 filesystem
layers, complete runtime configuration and platform as the GPU-tested image.
Only manifest/build metadata differs. Both IDs and the comparison are preserved
in the [image manifest](image-manifest.json) and
[runtime identity evidence](llama70b/image-recovery-comparison.json).

**Llama3.1-8B → Qwen3-14B:** the prefill and decoder images build successfully.
Real pinned-tokenizer preparation passed for 12 fresh synthetic cases.
The accepted mapper, SHA-256 `e1d56d4d36e15c9e5b1d7c11dbda4606bc6610747048e00274b04cfad132e0c5`,
is last known only on the protected host. Checkpoint-copy authorization is still
pending. No fresh GPU accuracy or latency claim is made for this image pair.
[Preparation evidence](qwen14b-cpu/prepared/preparation.json).

All timings measure complete, sequential HTTP requests with warm resident
models, including source work and generation. They exclude model loading.
They compare each implementation with its own native target path on the same
hardware. They do not establish production throughput, general customer-task
quality, performance against Baseten's engine, or billing savings. The mapped
Qwen tests cover synthetic box-color recall; the Llama tests cover synthetic
document fact retrieval.

## Customer and Baseten use

Customers can build or load the images, provision the pinned model snapshots
and mapper, and run the supplied launch examples. The Qwen profiles expose
`/v1/chat/completions` with native and mapped modes; the Llama image exposes the
same route with native and sparse-context modes.

For **Llama70B**, the included Baseten template runs our complete image on two
GPUs. A customer must supply an accessible registry digest, model mounts and
account capacity, then validate the deployed endpoint on their workload.
Baseten's pinned weight-mount feature is currently documented as Preview.

For the **mapped Qwen pairs**, Baseten must confirm a supported receiver and
transport. Our tested receiver is vLLM 0.31 with same-host CUDA IPC, a shared
private exchange and explicit tensor-parallel ownership. Baseten's public
custom-server configuration does not establish this two-image topology or
acceptance of externally mapped KV into its managed decoder. An enterprise
contract alone does not complete that integration.

Remaining work is the Qwen14B checkpoint and GPU test, registry publication in
the customer's chosen account, confirmation/adaptation of the managed KV
receiver, and actual Baseten/customer-workload validation. The runnable local
images and templates are integration artifacts; live provider deployment is
still pending.

Official references checked October 10, 2026:
[custom Docker servers](https://docs.baseten.co/development/model/custom-server),
[Truss configuration](https://docs.baseten.co/reference/truss-configuration),
[calling a deployed model](https://docs.baseten.co/inference/calling-your-model).
