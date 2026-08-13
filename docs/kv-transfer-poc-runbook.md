# Qwen3 KV-cache transfer POC runbook

This runbook executes the real-checkpoint experiment defined in
[`qwen3-linear-kv-transfer-poc-plan.md`](../qwen3-linear-kv-transfer-poc-plan.md).
The code is a research harness. It does not enable mapped caches in the TrustRouter
gateway.

For the assumption-explicit cost model and machine-readable planning report, see
[`kv-transfer-economics.md`](kv-transfer-economics.md).

## What you must provision

Use one machine with all of the following:

| Resource | Acceptance machine |
|---|---|
| GPU | 1 NVIDIA L40S, 48 GB VRAM |
| Reservation | 24 hours for the pilot |
| CPU | 16 vCPU |
| RAM | 128 GB |
| Local disk | 200 GB free NVMe, mounted at `/mnt/kv-transfer` |
| OS | Ubuntu 22.04 or 24.04, x86-64 |
| Driver | NVIDIA driver compatible with the locked PyTorch CUDA 12.8 wheel |
| Network | Outbound HTTPS to Hugging Face and PyPI, at least 25 GB egress allowance |
| Credentials | Optional read-only `HF_TOKEN`; the checkpoints are public |

A 24 GB RTX 4090, L4, or A10G can run the cost-constrained pilot with
`ALLOW_UNDERSIZED=1`, 64 GB RAM, and 100 GB disk. It is not the acceptance
machine and cannot support the declared L40S latency gate. Do not provision more
than one GPU for the first experiment.

The current 32 GB M2 Max can run deterministic and CPU unit tests. It cannot run
the CUDA acceptance workflow or establish the latency claim.

## 1. Prepare the host

Choose a provider image with the NVIDIA driver already installed. A separate CUDA
toolkit is not required because the locked PyTorch wheel carries the CUDA runtime.
Confirm that `nvidia-smi` works before continuing.

Clone the repository and check out the revision containing this harness:

```bash
git clone <your-TrustRouter-repository-url> TrustRouter
cd TrustRouter
```

Create the local experiment configuration:

```bash
cp research/kv-transfer/env.example research/kv-transfer/.env
```

Edit `.env` only if the local NVMe mount is not `/mnt/kv-transfer`. If you use a
Hugging Face token, add a read-only token as `HF_TOKEN`. Never commit this file.

Run the resource checks and install the exact locked environment:

```bash
research/kv-transfer/bootstrap.sh
```

The script fails before downloading checkpoints if the GPU, VRAM, CPU, RAM, disk,
CUDA, or BF16 requirements are not met.

Load the same non-secret path settings into the current shell before running stages:

```bash
set -a
source research/kv-transfer/.env
set +a
```

## 2. Run local and deterministic controls

These checks do not download Qwen3:

On a macOS or other non-CUDA development host, do not run the Linux GPU
`bootstrap.sh`. Prepare the same isolated project directly. The lock selects CPU
PyTorch on macOS arm64 and the CUDA 12.8 wheel on Linux x86-64:

```bash
uv sync --project research/kv-transfer --locked
```

Expose the repository's research package to the isolated interpreter. Keep this
export in the shell used for every command below:

```bash
export PYTHONPATH="$PWD/research${PYTHONPATH:+:$PYTHONPATH}"
```

```bash
uv run --project research/kv-transfer \
  python -m pytest research/tests/test_kv_transfer.py research/tests/real_kv_transfer
uv run --project research/kv-transfer \
  python -m router.research.kv_transfer --json
```

On the GPU host, also run the POC doctor through its isolated environment:

```bash
uv run --project research/kv-transfer \
  python -m router.research.real_kv_transfer \
  --config configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml doctor
```

Do not proceed unless every Stage 0 control is green.

## 3. Execute the gated pilot

Create one immutable run directory and use it for every stage:

```bash
export RUN_ID="qwen3-0p6b-to-1p7b-pilot-$(date -u +%Y%m%dT%H%M%SZ)"
export RUN_DIR="${TRUSTROUTER_KV_RUN_ROOT}/${RUN_ID}"
mkdir -p "$RUN_DIR"
```

Run stages in order. Every command reads the checked-in pinned model revisions and
writes machine-readable artifacts into the same run directory.

```bash
KV='uv run --project research/kv-transfer python -m router.research.real_kv_transfer'
CFG='configs/kv-transfer/qwen3-0p6b-to-1p7b.yaml'

$KV --config "$CFG" --run-dir "$RUN_DIR" stage0
$KV --config "$CFG" --run-dir "$RUN_DIR" smoke
$KV --config "$CFG" --run-dir "$RUN_DIR" controls
$KV --config "$CFG" --run-dir "$RUN_DIR" capture
$KV --config "$CFG" --run-dir "$RUN_DIR" fit
$KV --config "$CFG" --run-dir "$RUN_DIR" evaluate
$KV --config "$CFG" --run-dir "$RUN_DIR" latency
$KV --config "$CFG" --run-dir "$RUN_DIR" report
```

`pilot` is the fail-fast convenience command for the same sequence:

```bash
$KV --config "$CFG" --run-dir "$RUN_DIR" pilot
```

A failed stage blocks later stages. Do not bypass a failed compatibility, cache
reinjection, RoPE, negative-control, quality, or timing gate.

## 4. What each stage proves

1. **Stage 0:** The existing deterministic same-model, shared-layer, changed-layer,
   and held-out mapper controls still pass.
2. **Smoke:** Downloads both pinned Qwen3 snapshots, records file and tokenizer
   hashes, verifies token and cache shape compatibility, captures 8 sequences of
   128 tokens, runs one `k=1` solve, and projects pilot duration.
3. **Controls:** Reinserts a saved target cache and checks it against the same live
   target cached-decode path. It separately bounds the expected BF16 SDPA drift
   between full prefill and incremental cached decode. It also checks RoPE round
   trips and verifies that layer, head, and position permutations are detected.
4. **Capture:** Selects and records exact FineWeb-Edu examples, captures source and
   target content-space K/V at stride 4, and writes local safetensor shards.
5. **Fit:** Scores every source-target layer pair, fits `k={1,2,4}`, and freezes one
   `k` using only the selection split.
6. **Evaluate:** Compares target prefill, target-cache reinjection, direct source
   injection, and mapped transfer on non-overlapping held-out data.
7. **Latency:** Runs synchronized batch-1 timings at 128, 512, 2,048, and 8,192
   tokens with 50 warmups and 100 measured repetitions.
8. **Report:** Checks every declared threshold and writes a one-page verdict.

## 5. Acceptance criteria

The pilot passes only if all correctness controls pass and the 8,192-token L40S
result has:

- total mapping plus boundary decode p50 at or below 250 ms;
- p95 at or below 400 ms;
- at least 2x p50 and p95 speedup over full target prefill;
- mapped perplexity at most 1.25x target-prefill perplexity;
- at least 80% next-token top-1 agreement;
- better KL, perplexity, and attention-output cosine than direct source injection;
- at least 80% mean floor-normalized task retention where the target is above chance.

Passing reconstruction R-squared alone is not success. The target model's held-out
behavior and the end-to-end latency are the deciding measurements. These thresholds
are TrustRouter POC gates, not paper-reported acceptance criteria. In particular, the
paper does not define an 80% next-token top-1 threshold or test this 0.6B to 1.7B pair.

## 6. Confirmation run

Do not spend the second allocation unless the pilot passes or narrowly misses a
quality gate with a predeclared sample-scaling reason. For confirmation, copy the
checked-in config, change only the calibration count from 50 to 200, retain the
pilot-selected `k`, and use a fresh run directory. The exact field is
`counts.train_prompts`. Repeat the frozen evaluation and
latency suites.

## 7. Required retained artifacts

Keep and upload the final run directory after the machine is released. It must
contain:

- model, tokenizer, dataset, environment, driver, and GPU manifests;
- exact calibration, selection, and held-out example IDs and content hashes;
- cache-control and negative-control results;
- layer R-squared matrices and selected source layers;
- mapper checksums, sizes, and fit settings;
- held-out metrics and bootstrap confidence intervals;
- raw latency samples, summaries, and plots;
- peak GPU and host-memory measurements;
- `verdict.md` and its machine-readable JSON source.

Do not commit checkpoint files, dataset rows, cache shards, or mapper tensors. The
repository ignores the top-level `artifacts/` directory for this reason.

## Accuracy and production boundary

The Qwen3 0.6B to 1.7B pair is a paper-aligned, matched-KV hypothesis, not a
prevalidated successful pair. An accurate experiment may produce a negative result.
Never relax the oracle comparisons to manufacture a pass. Preserve the canonical
transcript and token IDs, map only disposable acceleration state, and fall back to a
normal target prefill on any manifest mismatch or transfer failure.

## Local preflight evidence

The actual pinned checkpoints and upstream dataset interfaces were exercised on
the development M2 host before allocating a GPU. The full-count `k={1,2,4}`
diagnostic sweep, defects found, exact reduced held-out metrics, and remaining
acceptance boundary are recorded in
[`results/kv_transfer_local_checkpoint_report.md`](../results/kv_transfer_local_checkpoint_report.md).
The locally selected `k=1` mapper reached 67% top-1 agreement on 100 fresh
prefixes, below the 80% gate, although it substantially beat direct injection on
KL and logit NRMSE. Treat the current 50-sequence configuration as a quality
failure, not as a substitute for the full task suite or synchronized CUDA latency
gates above.
