# CowBench discovery record

Date: 2026-11-08 PST (2026-11-09 UTC)

## Requested run

- Benchmark: `cowbench`, n=100
- Models: native Qwen3.5-4B and native Qwen3.8-27B
- Requested backend: OpenRouter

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

## Sources

- Official dataset: `OpenRaiser/CoW-Bench`
- Official dataset card: `https://huggingface.co/datasets/OpenRaiser/CoW-Bench`
- OpenRouter catalog: `https://openrouter.ai/api/v1/models`
- Qwen3.8-27B model: `qwen/qwen3.8-27b`
