# Worker 5 — anchor/refresh-tail recompute sweep, q25-14B → q25-72B (2026-10-15)

Branch `manifold-1015` @ `8a7914e0` (tools/anchor_eval.py from 6d9a212c + 47bd3104).
GPU: deepseek_host physical GPUs 0–3 (`CUDA_VISIBLE_DEVICES=0,1,2,3`,
`KVT_SHARD="q25-72B=cuda:0,1,2"`, eval driver cuda:3); checkout `~/kv_anchor`
(the warp worker's `~/kv_warp` untouched).

## Protocol

Identical to Worker 1's 7B sweep: `kvt evaluate-benchmark` via
`tools/anchor_eval.py`, prefill **q25-14B**, decode **q25-72B**, run-config
`sweeps/1015v_rank64.json` (run_hash `a8f1502cbf38`, distill rank 64, otherwise
the 1013 recipe), `--option-format letters`, n=150, `--transfer-split ctx`,
seed 0, paired rows. For each m, B natively recomputes the last m ctx tokens on
top of the mapped prefix (`--native-window m`); m=0 is the plain ctx arm.

Mapper: `mapper-k2-l0.01-s16-std0-2757de4fa3c3-ridge_distill.safetensors`
(calib `2757de4fa3c3`), rsynced from nipun's authoritative store, sha256
`3ccc35f672fb105363f22f2af093c839567270b47f29aac97e33cf6586dff932` verified
identical on both hosts; manifest entry merged on deepseek_host.

**Correctness gate: PASSED.** m=0 reproduced the 1015 iteration results exactly:
QuALITY **.720**, ContractNLI **.660**.

Paired baselines from these runs: QuALITY A→A (14B) .807, B→B (72B) .880;
ContractNLI A→A .680, B→B .767. 7B baselines (PLAN.md): QuALITY A .707 / B .880;
ContractNLI A .507 / B .767.

## Results — accuracy (and normalized headroom (A→B − A)/(B − A))

### QuALITY (quality_d50q10, letters, n=150, ctx)

| m | 14B→72B acc | 14B headroom | 7B→72B acc (W1) | 7B headroom |
|---|---|---|---|---|
| 0 | .720 | −1.18 | .680 | −0.16 |
| 16 | — | — | .687 | −0.12 |
| 64 | .713 | −1.27 | .720 | +0.08 |
| 256 | .693 | −1.55 | .707 | 0.00 |
| 1024 | **.767** | **−0.55** | .753 | +0.27 |
| 2048 | .727 | −1.09 | — | — |

### ContractNLI (contractnli_d50q10, letters, n=150, ctx)

| m | 14B→72B acc | 14B headroom | 7B→72B acc (W1) | 7B headroom |
|---|---|---|---|---|
| 0 | .660 | −0.23 | .687 | +0.69 |
| 16 | — | — | .647 | +0.54 |
| 64 | .700 | +0.23 | .680 | +0.67 |
| 256 | .667 | −0.15 | .660 | +0.59 |
| 1024 | **.713** | **+0.38** | .680 | +0.67 |

(Headroom per arm uses that pair's own paired A→A / B→B; negative = below the
source model's native score. 14B headroom looks worse than 7B mostly because
its A is much higher — QuALITY .807 vs .707, ContractNLI .680 vs .507 — so the
same absolute accuracy clears less of the remaining gap.)

## Reading

1. **m=1024 is the best anchor point for 14B on both benchmarks**, same as 7B
   on QuALITY: QuALITY .720 → .767 (+4.7 pts, closing ~30% of the remaining
   gap to B→B .880), ContractNLI .660 → .713 (+5.3 pts, crossing from
   negative to clearly positive headroom and beating the 7B ν4 champion's .687).
2. The non-monotone middle (m=64/256 flat-to-worse on QuALITY, mixed on
   ContractNLI) mirrors the 7B sweep's shape: small recompute windows mostly
   duplicate what the mapper already carries; the win comes from recomputing a
   big native tail.
3. **m=2048 regresses on QuALITY (.727)**: past ~1024 the recomputed tail
   starts displacing useful mapped long-range context (d50 ctx ≈ a few
   thousand tokens, so m=2048 natively recomputes most of it and the result
   drifts back toward the question-only regime).
4. 14B m=1024 (.767/.713) is the best transfer arm recorded this campaign so
   far on both benchmarks, ahead of the 7B ν4 champion (.680/.687), 7B m=1024
   (.753/.680), and the 14B rank64 baseline (.720/.660).

## Artifacts

- Raw: `raw/anchor-q25-14B-q25-72B-{quality_d50q10,contractnli_d50q10}-m{0,64,256,1024}.json`
  plus `raw/anchor-q25-14B-q25-72B-quality_d50q10-m2048.json` (quality-only bonus point).
- Per-run wall time 1.3–7 min; whole sweep ≈ 30 min GPU wall on 4×GPU.
- Run dirs + logs on deepseek_host `~/anchor_out_14b/` (gate.log, sweep.log).
