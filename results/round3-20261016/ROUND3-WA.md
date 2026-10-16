# ROUND 3 — W-A: anchor-aware distillation, 7B source (deepseek 8×H100, 2026-10-16)

Owner: W-A (raccoon). Host deepseek (209.20.157.40), checkout `~/kv_aa` @ `manifold-1015`,
venv `~/kv-venv`, `KVT_ROOT=~/kvt`, `KVT_SHARD="q25-72B=cuda:0,1,2"` within each 4-GPU bank.
Eval protocol unchanged (letters, n=150, ctx split, seed 0, paired rows; gates A→A .707/.507,
B→B .880/.767 reproduced on every run). TTFT via `tools/ttft_bench.py`, 10 reps, packed path
(W-B's `KVT_PACKED=1` default — note: ~250ms faster at m=0 than round 2's 2223ms; same machinery
for all arms in this report, so within-report comparisons are clean).

## The idea (and why it was the round's primary quality vector)

Our champion deploys as: A prefills ctx, the map bridges positions [0, L−m), B natively
recomputes the last m=1024 ctx tokens, then decodes. But every round-0/1/2 mapper was TRAINED
with the full prefix mapped — a train/deploy mismatch. Fix: reproduce the deployed configuration
inside the distillation objective (`DistillConfig.anchor_tokens`, commit `37dfe004`): per doc of
length S (P = S−128), the source prefills only [0, P−m); the map bridges those positions; B runs
the anchor span [P−m, P) + continuation in ONE forward over the mapped past (causally identical
to the eval's run-on-prefix recompute); loss = full-vocab forward KL on the 128 continuation rows
vs the unchanged native teacher. Gradients flow from the KL through B's frozen forward over the
anchor span into the mapped prefix (plain autograd; `recompute_layers_in_backward` keeps memory
flat — peak 42.4 GiB on the driver GPU at L4096, same as L1024 runs). **Held-out checkpoint KL
runs in the same anchored configuration**, so early stopping selects on the deployed objective;
anchored KLs are NOT comparable across anchor settings (documented in code + artifact metadata).

Correctness: `tests/kvt/test_distill_anchor.py` (CPU, tiny Qwen3): anchor_tokens=0 ==
the historical objective (loss+grads+pure_kl vs the plain reference), m>0 == a step-by-step
two-forward anchored reference (loss AND adapter grads), gradient-flows-through-anchor (detach
control), split-geometry spy, config validation, runconfig hash stability (anchor_tokens enters
hashes only when set; all 30 existing sweep configs rebuild). 35 distill + 34 runconfig/sweeps
tests green on deepseek; 2-doc GPU smokes green on both banks before the fits (rule 7).

## Arms (one knob each off the 1015v_nu4 champion recipe: + context_len, + anchor_tokens)

L4096 is REQUIRED for m=1024 (at L1024, P=896 < m — no mapped prefix; the config refuses it).
Both fits reused the cached nu4 stage-1 base (`7082156a8938f85f`); steps 160×8 budget-matched,
lr 3e-4 unchanged, early-stop p4/every5 on the anchored held-out KL.

| config | run_hash | store tag | mapper digest | fit |
|---|---|---|---|---|
| `1017_aa7b_m1024_L4096` | `a82233b6ae05` | kv-n1280-L4k-st160-8fab74a2 | `5948cab7f894` | full 160 steps, KL 2.18@5 → 0.124@159, monotone |
| `1017_aa7b_m512_L2048` | `403f8ffc8227` | kv-n1280-L2k-st160-f9984a87 | `59233a2fb33b` | early stop, KL 2.15@5 → 0.125@159, monotone |

The feared len4096+nu4 composition pathology did NOT reappear under the anchored objective
(the step-40 fallback gate passed; no nu2 variant was needed). Training was the healthiest-looking
of any 7B arm this campaign — which makes the eval verdict below instance #6 of
"KL ranks checkpoints, not configs".

## Results (letters n=150; baselines: champion+anc1k .753/.680, +sink1 .760/.720; 14B native .807/.680)

| arm | QuALITY | ContractNLI | mean | TTFT @32k |
|---|---|---|---|---|
| aa7b_m1024 @ win1024 (matched) | .713 | .633 | .673 | 2980 ms |
| aa7b_m1024 @ sink1+win1024 | .727 | **.733** | .730 | ~2980 ms |
| aa7b_m1024 @ m=0 (diagnostic) | .460 | .367 | .413 | 1972 ms |
| aa7b_m1024 @ win1536 (shift) | .713 | .667 | .690 | — |
| aa7b_m1024 @ win2048 (shift) | **.740** | **.727** | **.733** | 3719 ms (measured) |
| aa7b_m512 @ win512 (matched) | .753 | .593 | .673 | 2601 ms |
| aa7b_m512 @ sink1+win512 | .687 | .627 | .657 | — |

(TTFT raws: `raw/ttft-aa7b-m1024.json`, `raw/ttft-aa7b-m512.json`; native 72B 12103ms; packed m=0
control 1972ms.)

## Dominance verdict vs 14B native (paired per-doc bootstrap, 10k doc-clustered resamples, `raw/wa-dominance.json`)

| arm (pooled QuALITY+CNLI) | Δ vs 14B native | 95% CI | P(Δ>0) | verdict |
|---|---|---|---|---|
| aa7b_m1024 sink1+win1024 | −.013 | [−.070, +.040] | .32 | NO dominance |
| aa7b_m1024 win1024 | −.070 | [−.123, −.023] | .002 | significantly WORSE |
| aa7b_m512 win512 | −.070 | [−.120, −.020] | .003 | significantly WORSE |
| round-2 champion sink1+win1024, n=300 | −.038 | [−.078, +.003] | .032 | NO dominance |

**The W-A quality vector is falsified at the 7B source**, and the n=300 replicate (run here for
W-D) retires the round-2 near-miss framing too: at n=300 the champion is .780/.673 while 14B
native is .830/.700 — the ".004 away" gap was an n=150 artifact; the true pooled gap is −.038
with P(dominance)=.03. No 7B arm, trained anchor-aware or not, beats 14B native quality at any
measured TTFT ≤ 3267ms.

## What anchor-aware training actually does (the useful findings)

1. **It works as designed mechanically, not strategically.** The m=0 diagnostic collapses
   (.460/.367 vs the champion's .680/.687): the AA mapper co-adapts hard to the recomputed tail.
   Capacity was successfully reallocated toward long-range positions; it just wasn't the
   binding constraint at matched anchor.
2. **It SHIFTS the anchor optimum right (~2× the training m) instead of raising the matched
   point.** Champion m-grid fell past 1024 (.753 → .747@1536); the AA mapper RISES monotonically
   (.673 → .690@1536 → .733@2048, its best). The mapper learns to lean on the native tail even
   harder than it was trained with. At 7B the economics don't close (win2048 = 3719ms measured > 14B's
   3267ms at mean .733 < .744), but for the 14B line (W-A2, dominance target 32B native @ 5805ms)
   the same shift from a .767-class base is the one live path for this idea — forwarded to
   scorpion mid-campaign.
3. **sink1 interacts with anchor-aware training differently per m**: +CNLI at m=1024
   (.633 → .733, best-ever-7B tie) but negative at m=512. Same per-source/per-config
   caprice as round 2; still not a blanket lever.
4. **Anchored held-out KL is a co-adaptation score, not a config ranker** (#6). Both fits had
   textbook curves; both lost to the champion at deployment. Checkpoint selection within a run
   remains fine.

## Also delivered (W-D queue, run on freed slots)

n=300 extensions (row caches on deepseek + `raw/wd_*.json`): 14B r64+win1024 .797/.703;
32B r64_s480+win1024 .750/.730; 7B champion sink1+win1024 .780/.673; 14B/72B natives cached at
n=300 (.830/.700 and .880/.767-class). Generalization (7B champion arm,
`raw/wd_7b_champion_generalization.json`): bamboo_paperqa_16k .810 (n=84; A→A .821, B→B .869 —
transfer ≈ source, near-native) but longhealth_test .550 (n=200; A→A .800, B→B .860 — transfer
far BELOW even the 7B source). The champion's 2-bench story does not generalize to longhealth;
the bridged cache loses something that bench needs (per-patient numeric detail?) that even the
source model retains. Champion manifest row was missing on deepseek
(file present, record absent — the round-2 stale-config failure mode again); merged with digest
verification (`0c871984`).

## Recommendation

Close the 7B anchor-aware line. The two transferable artifacts are the mechanism (anchor_tokens,
fully tested, zero-cost default-off) and the optimum-shift finding: if W-A2's 14B AA arm shows
the same rising anchor curve, evaluate it at m=2048 against the 32B-native target where the TTFT
budget absorbs the extra recompute. Any future 7B-line dominance claim must build on W-B's
TTFT work (m=0 is now 1972ms packed) plus a quality lever that is NOT tail-recompute-shaped.

Raw: `raw/wa_eval_aa7b_*.json` (7 evals), `raw/wa_fit_aa7b_*.log` (full KL curves),
`raw/ttft-aa7b-*.json`, `raw/wa-dominance.json`, `raw/wd_*_n300.json`.
Configs: `sweeps/1017_aa7b_m1024_L4096.json`, `sweeps/1017_aa7b_m512_L2048.json`.
Code: `kvt/distill.py` (anchor_tokens), `kvt/runconfig.py`, `kvt/cli.py`,
`tests/kvt/test_distill_anchor.py` (commits `37dfe004`, `525aba53`, `c5db4f06`).
