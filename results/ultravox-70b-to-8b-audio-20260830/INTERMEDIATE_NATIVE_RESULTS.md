# Intermediate native Ultravox comparison

Measured on the same 71-example VoiceBench OpenBookQA slice (indices 384–454) and the same audio-plus-forced-128-token latency protocol used by the launch comparison. Each latency result contains one paired warmup and five measured repetitions on two H100 80GB GPUs. Model loading is excluded.

| Candidate | Held-out accuracy | Median audio + 128-token latency | Selection result |
| --- | ---: | ---: | --- |
| Ultravox v0.6 Gemma 3 27B | 61/71 (85.92%) | 9.0785 s | Selected for the exploratory graph because its accuracy is closest to OneTriangle's 81.7% |
| Ultravox v0.6 Qwen 3 32B | 64/71 (90.14%) | 6.9178 s | Not selected because its accuracy matches the 70B endpoint rather than the transfer point |

The requested approximately six-second value was not imposed. The selected 27B measurement is 9.08 seconds.

## Comparability caveats

These are exploratory cross-family, cross-version native baselines. The launch endpoints use Ultravox v0.5 Llama checkpoints, while the intermediate candidates use official Ultravox v0.6 wrappers. The Gemma wrapper declares `google/gemma-3-27b-it`, whose repository was gated in this environment, so the runtime used the public BF16 mirror `callgg/gemma-3-27b-it-bf16@6ecf55db7d368d1eca849ac467838a77083aa50a`. Configuration and runtime compatibility were checked, but original-weight identity is not cryptographically established. This is not a controlled size-only ablation.

## Raw evidence

- `raw/intermediate-native-27b/voicebench-openbookqa-gemma27-v06-20260831.json`
  - SHA-256: `fda96566ff7bd117aad934b8ef0c6fdc661d537ed48345bce9947da04731bae3`
- `raw/intermediate-native-27b/voicebench-openbookqa-gemma27-v06-20260831.quality-checkpoint.json`
  - SHA-256: `3214dbf3ad9ce3aecbeb9ce86248655079c8370669d44d69f9192371a4d3d004`
- `raw/intermediate-native-32b/voicebench-openbookqa-qwen32-v06-20260831.json`
  - SHA-256: `d3feee832f8f4588ee8f765e749a3aba5621b1e102ea79cf19b87653d647d285`
- `raw/intermediate-native-32b/voicebench-openbookqa-qwen32-v06-20260831.quality-checkpoint.json`
  - SHA-256: `b3f3a67a6868d7597bb2479224b799bb1850aa90ef20294c72e3a688afb02b80`

Validation recomputed accuracy from every raw row, required contiguous indices 384–454, verified that the text transcript was absent from the rendered model prompt, checked five TTFT and five forced-128 trials, and confirmed every forced trial stored exactly 128 token IDs. The two focused benchmark-script suites passed 8/8 tests.
