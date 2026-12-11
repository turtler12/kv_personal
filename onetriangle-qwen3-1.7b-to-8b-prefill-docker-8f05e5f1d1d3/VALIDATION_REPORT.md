# Validation Report

Date: November 8, 2026

## Selected pair

- Source/prefill: `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Target/decode: `Qwen/Qwen3-8B` at revision `b968826d9c46dd6066d109eabc6255188de91218`
- Mapper: Lily canonical `G2n8-sup1k`, recipe `rc-8660e1807241`
- Mapper file SHA-256: `9cb42f6e83a5804c8e33966d579ffcd41b9ad4ab82df7f1d8efc5a5179e4fab6`
- Mapper semantic digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`

This was selected because it is the strongest fully reproduced source-to-Qwen3-8B path in the available Lily artifacts. The canonical H200 reproduction matched all 24 recorded source, mapped, and target cells to three decimal places. The mapper beat native Qwen3-1.7B on 12 of 18 evaluated cells, tied 5, and lost 1.

## Historical canonical performance

The canonical timing report measured approximately 16.6 ms per 1,000 prompt tokens for 1.7B prefill plus mapping, compared with 37.3 ms per 1,000 prompt tokens for native 8B prefill. This is about a 2.2x prefill speedup on the tested H200 setup. These are historical canonical measurements, not measurements of every customer GPU.

## Fresh H100 checks

A fresh deployment was run on one NVIDIA H100 80 GB with the exact pinned models, mapper file, semantic digest, tokenizer identity, and chat template identity.

### API behavior

- Health reached `ready` with fused mapping enabled.
- Capital-of-France completion passed.
- A 7,230-token retrieval prompt returned the hidden code `AMBER-7421` correctly.
- SSE streaming returned HTTP 200 and a final `data: [DONE]` marker.
- Malformed JSON, an unknown model ID, and an over-context request each returned HTTP 400.
- The loaded service used about 28.8 GiB of HBM on the tested H100.

### Fresh 100-example HellaSwag screen

| Arm | Accuracy |
|---|---:|
| Native Qwen3-1.7B | 49% |
| Unmapped direct 1.7B to 8B transfer | 19% |
| Mapped 1.7B to 8B | 58% |
| Native Qwen3-8B | 65% |

The canonical evaluator reported 82.5% retention relative to chance-adjusted target accuracy on this sample. The mapped path materially outperformed the unmapped transfer. The sample is a validation screen, not a replacement for the complete canonical benchmark suite.

## Docker acceptance

The final customer package was built as image `kvt-qwen3-1p7b-to-8b:2026-11-08` and run on H100 GPU 1 while GPU 0 remained isolated. The complete customer boundary passed:

- Public `/health`: HTTP 200
- Unauthenticated `/v1/models`: HTTP 401
- Authenticated `/v1/models`: HTTP 200 with the expected model ID
- Non-streaming completion: HTTP 200, returned `The capital of France is Paris.` in 0.188 seconds
- SSE completion: HTTP 200 with 11 events and a final `[DONE]` marker
- 13,837-token retrieval: returned `AMBER-7421` in 0.547 seconds
- Malformed JSON, unknown model, and over-context request: HTTP 400
- Four concurrent requests: 4 of 4 succeeded; the serialized service completed them in 0.064 to 0.307 seconds
- Runtime Python process ran as UID 10001, not root
- Mapper file and semantic digests were verified at startup

The image ID was `sha256:fe755b3e0719d92fa4efe68262a187ae5e10ca6db2de1aaf82907a8403f5d74c` and its local unpacked image size was about 7.08 GB. Exact machine-readable results are in `ACCEPTANCE_RESULTS.json`. An external HTTPS acceptance pass also returned health 200, unauthenticated 401, authenticated model listing 200, a correct Paris completion, and a complete SSE stream.

## Public launch acceptance

On November 11, 2026, the exact public Hugging Face repository was cloned onto a clean directory on an H100 host and launched with the documented `sh start.sh` command on GPU 2. The first clean launch, including the Docker build, public mapper download, model startup, and smoke test, completed successfully. A second launch from the exact public clone reused the persisted image, model cache, and mapper cache and reached a passing smoke test in 28 seconds.

The exact public clone passed:

- Public `/health`: HTTP 200
- Unauthenticated `/v1/models`: HTTP 401
- Authenticated `/v1/models`: HTTP 200
- Capital-of-France completion: HTTP 200 and contained `Paris`
- SSE completion: HTTP 200 with a final `[DONE]` marker
- Malformed JSON, unknown model, and over-context request: HTTP 400
- Downloaded mapper SHA-256 matched `9cb42f6e83a5804c8e33966d579ffcd41b9ad4ab82df7f1d8efc5a5179e4fab6`
- Runtime container reached healthy status and used about 23 GiB additional HBM on the acceptance GPU
- The release ZIP was extracted independently and passed the same static public-release checks

The acceptance containers were stopped after testing. Pre-existing workloads on GPUs 0 and 1 were not modified.
