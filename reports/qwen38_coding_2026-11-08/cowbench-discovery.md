# CowBench discovery record

Date: 2026-11-08 PST (2026-11-09 UTC)

## Requested run

- Benchmark: `cowbench`, n=100
- Models: native Qwen3.5-4B and native Qwen3.8-27B
- Requested backend: OpenRouter

## Interpretation and confidence

The request names `cowbench` but does not provide a repository, dataset ID, or
input/output contract. The coding-benchmark portion and the request for native
small/big OpenRouter baselines are explicit. Treating
`OpenRaiser/CoW-Bench` as the intended CowBench is an inference made only after
searching the active repository, adjacent workspaces, prior sessions, staged
benchmark directories, and supplied object storage without finding another
CowBench asset. This interpretation remains provisional until an internal
benchmark identifier is supplied.

## Discovery performed

1. Searched the active repository, adjacent YC workspaces, prior Jcode sessions, and the staged benchmark directories for `cowbench`, `CowBench`, `CoW-Bench`, and related aliases.
2. Queried the supplied `onetriangle-research` object-storage bucket for keys containing `cow`, `bench`, `OpenRaiser`, `CoW-Bench`, `Composition`, and `world-model`.
3. Checked the public OpenRouter model catalog for the exact Qwen model endpoints and their input/output modalities.
4. Inspected the official `OpenRaiser/CoW-Bench` dataset card, repository tree, and evaluation implementation.

## Findings

- No internal text benchmark, campaign, dataset, or object-storage artifact named CowBench was found.
- The identifiable public benchmark is `OpenRaiser/CoW-Bench`, a 1,435-row multimodal benchmark for image and video generation.
- Its records contain text plus an input image and an expected generated-media description. The official evaluator scores generated image/video artifacts after frame extraction. A text-only prediction is not an official benchmark output.
- `qwen/qwen3.8-27b` is currently available through OpenRouter and accepts text, image, and video input, but returns text only.
- No exact Qwen3.5-4B endpoint is present in the current OpenRouter public model catalog.

## Conclusion

A valid native-small/native-large n=100 run cannot be produced from the supplied assets:

1. the public CoW-Bench requires generated media outputs that these endpoints do not produce, and
2. the requested Qwen3.5-4B OpenRouter endpoint does not exist in the current catalog.

Running a custom image-to-text prediction task or substituting another small model would change the benchmark and model identity. The remaining unblocker is an exact internal CowBench repository/dataset identifier and, if OpenRouter is mandatory, the intended small-model endpoint.

## Live acceptance-path verification

The public integration boundaries were re-exercised on 2026-11-08 PST
(2026-11-09 UTC), rather than relying only on source inspection:

1. The Hugging Face dataset API reported task categories `text-to-video`,
   `text-to-image`, and `image-to-video`, with test data under `data/test-*`.
2. The official dataset card reported text-plus-image inputs and video/image
   outputs. The official `cut.py` public path discovers generated `.mp4` files
   and extracts four frames. The official `evaluate.py` public path discovers
   generated `.jpg` frame grids for scoring.
3. The live OpenRouter model catalog returned `qwen/qwen3.8-27b` with contract
   `text+image+video -> text`. It returned zero exact or near Qwen3.5-4B
   matches.
4. A real authenticated chat-completions request to `qwen/qwen3.8-27b`
   returned HTTP 200, a non-empty text response, and no generated image or
   video fields. This confirms that the endpoint works but cannot produce the
   artifact consumed by the official benchmark.
5. A real authenticated request to `qwen/qwen3.5-4b` returned HTTP 400 with
   `not a valid model ID`. This confirms the native-small baseline is blocked
   at the requested provider boundary.

No n=100 score or improvement claim is reported. The acceptance workflow is
externally blocked before sample generation, so claiming that a CowBench result
is better would be unsupported.

## Requirement-to-check traceability

| requirement | acceptance check | observed result | status |
|---|---|---|---|
| Identify `cowbench` | Search repository, adjacent workspaces, sessions, staged data, supplied object storage, and public benchmark registry | No internal benchmark found; public `OpenRaiser/CoW-Bench` is the only identified candidate | Provisional interpretation |
| Run n=100 | Exercise official dataset and evaluator contracts | Evaluator requires generated `.mp4` or `.jpg` media artifacts | Blocked before generation |
| Native Qwen3.8-27B baseline | Query live catalog and send authenticated completion | Endpoint exists and returns text only, with no generated-media fields | Incompatible output modality |
| Native Qwen3.5-4B baseline | Query live catalog and send authenticated completion | No catalog match; request returns HTTP 400 invalid model ID | Endpoint unavailable |
| Exact mapped-cache arm | Compare mapped system output boundary with benchmark output contract | System generates receiver text tokens, not image/video files | Incompatible output modality |
| Avoid silent substitutions | Check model identity and benchmark output contract before running | No alternate model or image-to-text proxy was used | Satisfied |
| Package and report outcome | Verify committed report exists, contains no supplied credentials, and repository is clean | Report is versioned and credential scan is clean | Satisfied |

## Edge cases and likely failure modes checked

- Input multimodality does not imply media generation. The 27B endpoint accepts
  image/video input but its declared and observed output is text.
- A text description of an imagined output is not accepted as a generated-media
  artifact by the official frame-extraction path.
- Substituting a nearby small Qwen model would invalidate the requested native
  Qwen3.5-4B comparison.
- Running only the evaluator against absent media directories would produce no
  benchmark samples, not a zero score.
- Credentials are intentionally omitted from all report and manifest artifacts.

## Sources

- Official dataset: `OpenRaiser/CoW-Bench`
- Official dataset card: `https://huggingface.co/datasets/OpenRaiser/CoW-Bench`
- OpenRouter catalog: `https://openrouter.ai/api/v1/models`
- Qwen3.8-27B model: `qwen/qwen3.8-27b`
