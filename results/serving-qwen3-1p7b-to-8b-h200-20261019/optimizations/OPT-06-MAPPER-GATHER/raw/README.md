# Raw evidence: OPT-06 mapper gather elimination

This directory contains the disposable default-off probe and the H200 outputs used by `../RESULT.md`.

## Files

- `opt06_gather_free_mapper_probe.py`: standalone opt-in Triton candidate. It is not production-integrated.
- `h200-smoke.json`: successful 1,024-token post-fix smoke, using two warmups and three measured repetitions.
- `h200-full.json`: decisive full gate at 1,024, 8,192, 13,350, and 32,768 tokens, using ten warmups and thirty measured repetitions for each key/value arm.

## Frozen environment

- GPU: NVIDIA H200, compute capability 9.0
- PyTorch: 2.8.0+cu128
- CUDA: 12.8
- Triton: 3.4.0
- Mapper semantic digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Mapper path on the runner: `/opt/kvt-artifacts/G2n8sup1k.safetensors`

The successful gate command was equivalent to:

```bash
python results/serving-qwen3-1p7b-to-8b-h200-20261019/optimizations/OPT-06-MAPPER-GATHER/raw/opt06_gather_free_mapper_probe.py \
  --enable-candidate \
  --output /opt/opt06-gather-free-mapper.json
```

## Compile iteration

The first H200 smoke with multi-stage Triton configurations failed during compilation. The indirect BF16 activation load was lowered to a two-byte `cp.async`, which Hopper does not support. No numerical or timing result came from that failed attempt.

The probe was then changed to `num_stages=1` for every configuration, disabling async staging. Local `py_compile`, default-off execution, Ruff, and `git diff --check` passed, and the H200 smoke and full gate completed. This synchronous-load requirement is the main candidate performance blocker.

## Integrity

- `h200-full.json`: `2357948a31de75ca0bc05056b1ccdd2ad0136a87fc8a3b5cd54ca9da146061d5`
- `h200-smoke.json`: `1faae1045a6ff0c8f41f6737c90743e81f35d7cd75bfa88081ab52828d58daa8`
- `opt06_gather_free_mapper_probe.py`: `fdeae9c74510422d9e0d924fbd40f3d9c392b70cec8888bbb27ffbdf4770dd4c`

The full gate elapsed time recorded in the JSON is 48.989 seconds. The evidence supports rejection by timing despite exact BF16 output and substantially lower peak request allocation.
