# Specdec: Qwen3.8-27B verifier + Qwen3.5-0.8B/2B mapped drafts - RESULTS

Date: 2026-10-26. Campaign: `campaign/SPECDEC_QWEN38_27B_TO_QWEN35_0P8B_SWEEP.md`.
Fleet: deepseek_host 8x H100, hannah 4x, nipun 4x, megha 2x (lily 2x lost to a
fabricmanager failure mid-campaign; its lanes were absorbed by deepseek_host).
Harness: HF transformers 5.17, BF16, batch 1, greedy, explicit EOS [248046, 248044],
27B verifier tokenizer for all arms, `kvt/qwen35_specdec.py` loop (committed tokens are
always the verifier's own greedy decisions; DeltaNet-safe snapshot rollback).

## Question

Does initializing the small draft's full hybrid state (attention K/V + DeltaNet
conv/recurrent) from the 27B verifier's prefill cache, through a trained 27B->draft
mapper, make the draft agree with the verifier more often than the draft's own prefill?

## Answer: no - falsified as tested, on both drafts, every benchmark, every k

Mapped drafts (stage-1 ridge AND stage-2 verifier-agreement-distilled) propose *less*
acceptably than the same draft doing its own prompt prefill. Stage-2 distillation
recovered a small, consistent part of the gap but never crossed native. This replicates
the Ultravox 70B->8B negative result on a clean same-family text-only pair with ~6x more
distillation data and the pre-registered mixed-domain + low-rank + early-stop fixes.

### Headline: ARC-Challenge, 0.8B draft, 100 items, acceptance rate (mean)

| k | N (native draft) | M stage-1 | M stage-2 (verifier-KL) | s2 vs s1 | s2 vs N |
|---|---:|---:|---:|---:|---:|
| 2 | 0.564 | 0.472 | 0.485 | +0.013 | -0.079 |
| 4 | 0.421 | 0.323 | 0.346 | +0.023 | -0.074 |
| 8 | 0.271 | 0.194 | 0.203 | +0.009 | -0.068 |

**Significance (paired per-sample bootstrap, 2000 resamples, 95% CI of M-s2 minus N
acceptance): negative and excluding zero in all 12 cells** (4 lanes x 3 ks), e.g.
ARC-0.8B k=4 -0.074 CI [-0.088, -0.060]; LogiQA2-2B k=2 -0.054 CI [-0.067, -0.040].
The honest-negative conclusion is not sampling noise.

### Full stage-2 grid (100 items per lane, deepseek_host)

| lane | arm | k=2 acc | k=4 acc | k=8 acc | best TPS |
|---|---|---:|---:|---:|---:|
| ARC 0.8B | V | - | - | - | 15.6 |
| | N | 0.564 | 0.421 | 0.271 | 10.1 |
| | M-s2 | 0.485 | 0.346 | 0.203 | 9.2 |
| ARC 2B | V | - | - | - | 17.0 |
| | N | 0.621 | 0.483 | 0.322 | 11.2 |
| | M-s2 | 0.543 | 0.398 | 0.254 | 10.0 |
| HellaSwag 0.8B | V | - | - | - | 17.6 |
| | N | 0.677 | 0.540 | 0.377 | 12.6 |
| | M-s2 | 0.599 | 0.454 | 0.303 | 11.5 |
| LogiQA2 2B | V | - | - | - | 17.2 |
| | N | 0.721 | 0.587 | 0.432 | 13.0 |
| | M-s2 | 0.668 | 0.522 | 0.363 | 12.7 |

Baseline-only lanes (hannah/nipun/megha, V+N, 100 items each): ARC 0.8B/2B, HellaSwag
0.8B, LogiQA2 0.8B/2B, PIQA 0.8B/2B - same ordering everywhere; N acceptance 0.27-0.72
by task and k. Raw summaries: `raw/*/summary.json` (per-sample JSONs on the hosts).

## Quality

Exact by construction: every committed token is the verifier's greedy choice; the native
V arm is the reference. Token-level `exact_vs_native` 0.39-0.80 across lanes (0.40-0.65
on the 100-sample lanes) is k-token batch-shape BF16 numerics flipping near-ties
(native-vs-native probe was 3/3 bitwise stable; the Ultravox campaign measured the same
phenomenon under NF4) - answer-level behavior is verifier-level in all arms.

## TPS / TTFT

- Native 27B V: 13.5-18.5 TPS. Best spec arm (N, k=2): 10-13 TPS. **No spec arm beat
  native-27B decode TPS in this harness.** Measured cause: batch-1 single-token hybrid
  decode is overhead-bound, not weight-bound - 0.8B drafts decode at only ~22 TPS vs
  27B's ~16 (cost ratio ~0.75, not the ~0.03 weight ratio). Speculation economics need
  batched/compiled serving kernels or a server-grade stack; this is orthogonal to the
  mapper question.
- Mapped draft setup from the verifier cache is ~6x cheaper than draft self-prefill at
  ~100-token prompts (10 ms vs 66 ms) and scales with context; the TTFT benefit of
  cache transfer is real even though acceptance is not.

## Training detail

- Stage 1: ridge state maps (attn joint-fit 4->2 KV heads; conv Q/K identity-geometry,
  V-head and recurrent head/layer mixers 48->16), 96 generic-mix docs x 4096 tokens,
  snapshot stride 512. Artifacts: `specdec-27b-to-0p8b-s1.safetensors` (ab1947...),
  `specdec-27b-to-2b-s1.safetensors` (e7cbad...).
- Stage 2: NEW `--teacher source` mode in `kvt/qwen35_refine.py` - forward KL of the
  mapped draft's continuation logits against the **27B verifier's** logits (the direct
  acceptance proxy), rank-16 zero-init residuals on all slot families, receiver-policy
  mixed corpus (230 prompts, 64 heldout), AdamW 3e-4, early stop patience 4.
  - 0.8B: heldout KL 1.317 -> 0.556 (best step 340), artifact file sha256 2a29fb15...
  - 2B: -> 0.471 (best step 285), artifact file sha256 b75915e9...
  - Eval-lane provenance verified: each `*-s2` lane summary's `mapper_sha256` equals
    its artifact's file sha256 (2a29fb15/b75915e9), and the stage-1 lanes carry
    71ca35d7 (0.8B s1).
  - KL halved, acceptance moved only +1-2 pts: the residual learns the verifier's
    *distribution shape* but the mapped state still perturbs the draft's greedy path
    more than the draft's own exact prefill does.

## Why the hypothesis fails (consistent evidence across two campaigns)

A draft's own prefill is *self-consistent*: its state is exactly what its decode head
expects. A mapped verifier cache is a linear approximation of that state; its error
costs more greedy-token agreement than the verifier's extra context information buys.
The verifier-KL residual cannot close this because the binding constraint is state
fidelity at the draft's input, not the objective. Escalations that remain untested:
nonlinear (MLP) mappers, draft-side adapter fine-tuning (LoRA on the draft conditioned
on mapped state - changes the draft, unlike this campaign's frozen-draft design), and
mapped-state + native-tail hybrids (m>0 replay, which trades back some TTFT).

## Incidental findings

1. `kvt/qwen35_map.py` bug fixed: `project_joint` captured loop variables, so
   activation-checkpoint recompute during backward used the wrong chunk bounds
   (crash under stage-2 with joint attention fit). Commit on this branch.
2. `fit_qwen35_stage1.py` / `refine_qwen35_stage2.py` generalized with
   `--source/--target/--teacher` (defaults unchanged).
3. 27B tokenizer.json differs from the 0.8B/2B/9B ladder (verified SHAs); verifier
   tokenizer pinned everywhere.
4. lily host: nvidia-fabricmanager failed, CUDA error 802, needs reboot.

## Reproduce

```
# stage 1
python tools/fit_qwen35_stage1.py --source qwen38-27B --target qwen35-0.8B \
  --output artifacts/specdec-27b-to-0p8b-s1.safetensors --device cuda:0 \
  --documents 96 --sequence-length 4096 --snapshot-stride 512 --attention-fit-mode joint
# stage 2 (verifier-agreement)
python tools/refine_qwen35_stage2.py --source qwen38-27B --target qwen35-0.8B \
  --teacher source --base artifacts/specdec-27b-to-0p8b-s1.safetensors \
  --output artifacts/specdec-27b-to-0p8b-s2-vt.safetensors ...
# benchmark lane
python tools/specdec_qwen_lane.py --benchmark arc_challenge --draft qwen35-0.8B \
  --ks 2 4 8 --samples 100 --mapper artifacts/specdec-27b-to-0p8b-s2-vt.safetensors \
  --out-dir out/arc-0p8b-s2
```

## Reproducibility (Gate A, run post-campaign)

A fresh process re-ran ARC-0.8B items 0-9 (k=4, V/N/M-s2 arms, same devices/mapper):
per-item outputs are **identical** to the archived run - verifier text, spec token
counts, acceptance rates, and exactness flags all match on 10/10 items. The campaign's
per-sample numbers are deterministic at fixed hardware and software, satisfying the
plan's repeated-run gate.

## Evidence archive

- Per-sample JSONs + training/fit logs: `raw/{deepseek,hannah,nipun,megha}-evidence.tgz`
  in this directory (858 files from deepseek alone; summaries recomputed from the
  per-sample files and verified consistent on all 4 stage-2 lanes).
- Mapper artifacts (4 x ~50 MB safetensors, too large for this repo): primary on
  deepseek_host `~/specdec_kv/artifacts/`, SHA-verified replica on hannah
  `~/specdec-mapper-replica/`, local copy under the operator's scratch dir.
  sha256 prefixes: s1-0.8B 71ca35d7, s2-0.8B 2a29fb15, s1-2B 9919ce91, s2-2B b75915e9.
  (Note: 2B-s1's file sha 9919ce91 differs from its training-log digest e7cbad because
  the safetensors file embeds the manifest path; the eval lanes loaded by file path and
  recorded file-sha b75915e9/2a29fb15 as verified above.)
