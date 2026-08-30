# Ultravox 70B to 8B audio KV-transfer campaign

Campaign: `ultravox-v05-70b-to-8b-audio-20260830`

Protocol: `configs/kv-transfer/ultravox-70b-to-8b-audio-protocol.json`

## Result

The preregistered promotion criteria passed on pinned VoiceBench OpenBookQA audio.
The mapper was selected using validation indices 320 through 383. Indices 384
through 454 remained untouched until the final evaluation.

| Arm | Untouched heldout correct | Accuracy |
|---|---:|---:|
| Native Ultravox 8B | 49/71 | 69.0% |
| 70B KV mapped into frozen 8B | 58/71 | **81.7%** |
| Native Ultravox 70B | 64/71 | 90.1% |

The transferred arm improved over native 8B by 12.7 percentage points. It fixed
12 native errors and regressed 3 native successes. The one-sided exact paired
McNemar/binomial p-value is 0.0176. A deterministic 50,000-draw paired bootstrap
95% interval for the absolute gain is +2.8 to +22.5 points.

The selected mapper uses the two nearest normalized-depth 70B layers for each 8B
target layer, independently maps every K/V head with standardized ridge
regression, and uses ridge lambda 10. It was fit on 320 audio prefixes. Selection
validation was 56/64, or 87.5%, versus native 48/64, or 75.0%.

## Decode throughput

A paired H100 benchmark forced 128 generated tokens per trial for 12 trials after
3 warmups. Both arms executed the same frozen 8B language model. Mapping was done
before timing.

| Arm | Median decode-only TPS | Relative to native |
|---|---:|---:|
| Native 8B cache | 66.54 | 100.0% |
| Transferred 70B to 8B cache | 66.41 | **99.81%** |

The paired median ratio was 99.85%, with a paired-bootstrap 95% interval of
99.55% to 100.10%. This passes the protocol's 95% threshold. Cache mapping took
0.273 seconds for the measured 161-position sample and is explicitly excluded
from decode-only TPS.

This result establishes a quality and decode-throughput win on this benchmark.

## Normalized three-way comparison

A follow-up comparison ran native 70B, transferred 70B to 8B, and native 8B
under one timing protocol on the same 2 x H100 host. Timing used real audio sample
386, five measured repetitions after one warmup, and 128 forced output tokens.
Model loading was excluded.

| Arm | Heldout accuracy | Median TTFT | Median decode TPS | Audio + 128 tokens |
|---|---:|---:|---:|---:|
| Native Ultravox 8B | 49/71, 69.0% | **44.2 ms** | **63.82** | **2.035 s** |
| 70B KV mapped into 8B | 58/71, **81.7%** | 339.9 ms | 63.64 | 2.335 s |
| Native Ultravox 70B | 64/71, **90.1%** | 169.6 ms | 14.63 | 8.853 s |

Transfer recovers 12.7 accuracy points over native 8B and retains 99.72% of its
decode TPS. For a 128-token response it is 3.79x faster than native 70B, but it
remains 8.5 accuracy points behind 70B and takes 14.8% longer than native 8B.
Its TTFT is 7.69x native 8B and 2.00x native 70B because cache verification,
loading, and mapping dominate the first-token path.

The transfer timing combines the measured source-stage component medians with
each measured target-stage repetition. It uses local safetensors as the transport
proxy and excludes real network time, so it is an optimistic serialized-pipeline
result rather than a production serving latency claim. Raw trials and checksums
are in `raw/three-way-benchmark/`; `three_way_summary.json` is the derived result.

## Warm-model end-to-end TTFT

A follow-up benchmark timed sample 386 from audio input to the first generated
token. It used five measured repetitions after one warmup. Model loading was
excluded. The transferred pipeline includes 70B audio prefill, cache
canonicalization, 63.3 MB safetensors serialization, receiver verification and
loading, mapping, and the first 8B token. Local disk is used as the serialized
transport proxy. Network transfer time is not included, so the transferred
number is an optimistic lower bound for this implementation.

| Path | Median or component-median-sum TTFT | Relative to native |
|---|---:|---:|
| Native 8B audio to first token | **44.3 ms** | 1.00x |
| Serialized 70B to 8B transfer | 341.0 ms | **7.69x slower** |

The transferred component medians were 101.5 ms for 70B audio prefill, 20.0 ms
for cache canonicalization, 56.8 ms for serialization, 59.7 ms for verification
and loading, 86.2 ms for mapping, and 16.7 ms for the first 8B token. Native and
transferred first-token IDs were stable across all five trials. Therefore this
campaign demonstrates better quality at native 8B decode TPS, but **does not
demonstrate lower end-to-end TTFT**. A production in-memory transport and a much
faster mapper would reduce overhead, but the measured 70B prefill alone is still
more than twice the complete native 8B TTFT.

The 16.7 ms final component is not the full TTFT. It starts only after the mapped
cache is ready and times one position through the frozen 32-layer 8B decoder. It
is consistent with the measured 66.4 decode tokens/second, or about 15.1 ms per
token. All preceding stages are paid before this cache-ready decode step.

## Public-interface integration acceptance

The packaged public APIs were also exercised end to end on heldout gain sample
386 in two fresh processes. The source phase loaded pinned Ultravox 70B, processed
the real audio, captured and RoPE-normalized all 80 cache layers, wrote 10
safetensors shards plus metadata, and verified every SHA-256. The target phase
reverified and loaded that transport artifact, loaded the selected mapper and
pinned 8B model, independently processed the same audio through native 8B,
mapped the transported cache to 32 layers, reinjected it, and decoded through
EOS.

| Public workflow output | Result | Correct |
|---|:---:|:---:|
| Reference | C | |
| Native Ultravox 70B | C. | yes |
| Native Ultravox 8B | B | no |
| Transported 70B to 8B KV | C | **yes** |

The machine-readable result is `raw/public-acceptance/acceptance.json`.
`raw/public-acceptance/interface-provenance.json` records the fresh-run task
outcomes, exact imported public-package path and hash, artifact identity, and
acceptance scope. This validates the real audio, process, serialization,
integrity, mapper loading, target-cache construction, reinjection, and
EOS-decoding library boundaries. It is representative integration evidence, not
a deployed serving acceptance test: real network transport, concurrency, and
production endpoint behavior remain unvalidated.

## Controls and compatibility

- Exact native 8B cache slicing and reinjection preserved the full EOS-aware
  greedy token sequence `[32, 128009]`.
- Source and target vocabularies have the same SHA-256 digest, all relevant
  special token IDs match, and aligned audio prompts have identical token and
  audio geometry.
- The nearest-layer no-fit control scored 0%, confirming that matching cache
  tensor shapes alone is not useful transfer.
- Content-space RoPE round trips and source/target boundary tokens were checked
  per sample.
- The 70B wrapper was patched fail-closed so Accelerate dispatches only its
  nested Llama once. The immutable downloaded snapshot was not edited.
- Public boundary tests reject corrupted checksums, path traversal, duplicate
  tensors, missing K/V tensors, noncontiguous layers, and wrong layer counts.
- The real public run surfaced and fixed two likely deployment failures: the
  70B loader must preserve `low_cpu_mem_usage=True`, and VoiceBench uses the
  `prompt` field rather than an assumed `transcript` field.

## Reproducibility and artifacts

- Runtime: 2 x NVIDIA H100 80 GB, PyTorch recorded in the raw TPS artifact,
  `transformers==4.48.2`, `peft==0.11.1`.
- Pinned wrapper and BF16 mirror revisions are in `raw/model_snapshots.json` and
  `raw/patched_snapshots.json`.
- `dashboard.html` presents quality, paired outputs, TPS, TTFT, component latency,
  and estimated cost in one visual report. Regenerate it with `python3 visualize.py`.
- `three_way_accuracy.png`, `three_way_ttft.png`, `three_way_tps.png`, and
  `three_way_total_128_tokens.png` compare the three arms under the normalized
  protocol. Regenerate them with `python3 three_way_report.py`.
- `cost_estimate.json` uses Lambda's public 2026-08-30 H100 SXM prices and
  records all allocation and exclusion assumptions.
- `summary.json` is the machine-readable final report.
- `raw/end-to-end-ttft/` contains the five-repeat warm-model component timings
  and the serialized-pipeline TTFT result.
- `heldout_quality.png` and `decode_throughput.png` are generated figures.
- `paired_outputs.md` shows every heldout quality gain and regression side by
  side, while the raw JSON retains all 71 outputs and token lists.
- `raw/ridge-arms/` contains every mapper sweep result plus validation and final
  per-example outputs.
- `raw/artifact-manifest.json` contains SHA-256 hashes and sizes for all 930
  retained cache and mapper tensors, totaling 44,090,937,472 bytes. The 44 GB of
  tensors remain on the campaign host and are represented in Git by this full
  manifest.
- The selected mapper digest is
  `d719e8874bb4f7b9be8660b8c383ca9a80b4b508ade72a31392e88ceabe5b7d6`.
  Its file SHA-256 is
  `c2d4ba9621edb62bb360aa111b8f344a0eb55834e4b9811768542dcf7d9ab0e8`.
- Regenerate statistics and figures with `python3 analyze.py`.

The public BF16 mirrors were required because the available credential could
not download Meta's gated files. Provenance is pinned, but cryptographic identity
to the gated originals is not claimed.
