# Minitron 4B -> Llama 3.1 8B four-way report

## Quality

| method | KL32 | SE | top1 | paired metric | paired n | mean paired delta KL32 |
|---|---:|---:|---:|---|---:|---:|
| direct | 0.200508 | 0.0236132 | 0.818359 | absent | absent | absent |
| ridge | 0.374886 | 0.0334048 | 0.750977 | ridge_minus_direct | 64 | 0.174377 |
| learned | 0.181377 | 0.0215894 | 0.825195 | learned_minus_direct | 64 | -0.0191307 |
| learned | 0.181377 | 0.0215894 | 0.825195 | learned_minus_ridge | 64 | -0.193508 |
| native | 0 | 0 | 1 | absent | absent | absent |

## Timing

See `ttft.csv` and `ttft_vs_prefix.{png,svg}`. The 256-token tradeoff is in `quality_vs_ttft_256.{png,svg}`.

## Training and selection cost

Worker result JSONs consumed: 62.
Total GPU-seconds: 8338.

| phase | GPU-seconds |
|---|---:|
| confirmation | 1982 |
| confirmation-validation | 1337 |
| screen | 3628 |
| validation | 1391 |

## Caveats

- Native quality is a reference row with KL32=0 and top1=1, not a measured final artifact.
- Learned paired deltas are reported separately as learned-minus-direct and learned-minus-ridge.
- Ridge paired deltas are reported as ridge-minus-direct where paired per-sample fields exist.
- TTFT ridge_online and learned_online are treated as inclusive online timings and are not double-counted with mapping phases.
