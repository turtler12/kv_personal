# W-FIT-3B prep (kitten) — done while blocked, 2026-10-16

Line history: `results/round3-20261016/ROUND3-WC.md` (nu4+anc128 .640 @ 1377ms, missed strict
dominance vs 7B native by .008 pooled, QuALITY −.066 the deficit). Round-4 target: G2n8 port
(QuALITY +.070 / CNLI +.214 on lily) should clear it.

## Blocked on
1. `round4-g2n8` branch landing (stallion / W-INT) — this worktree is their mid-merge checkout,
   so nothing here is committed to the branch until they finish (generator script left untracked).
2. Corpus manifest (dromedary / W-DATA): generic-mix pool + pre-generated q25-72B self-study
   corpus (name TBD, placeholder `generic-selfstudy-q25`; dromedary will broadcast data string + sha256).

## Prep completed
- **hannah (192.222.53.65)**: 4×H100 idle, **885 GB RAM**, 11 TB free. venv torch 2.9.1+cu128,
  transformers 4.57.3 (same as nipun round 3 — capstore-key compatible for rsync of the shared
  72B captures). Repo `~/kv_cache` @ manifold-1015; KVT roots in `~/kvt` (`~/kvenv.sh`).
  Time-share agreed with W-DATA: they take 4×H100 for one 72B gen instance; my stage-1 is CPU and
  my 72B-student phase starts only after gen ends.
- **3B weights staged**: `Qwen/Qwen2.5-3B-Instruct` @ `aa8e72537993ba99e69dfaafa59ed015b17504d1`
  in `~/hf/hub` (moved from default cache — `hf download` ignored kvenv's HF_HOME). Config
  verified: 36 layers, 2 KV heads × d128, vocab 151643 (registry pin matches `kvt/registry.py:64`).
- **ν8 band 36→80 verified on hannah's checkout** (real `relative_depth_scores` +
  `select_top_k_source_layers`): all 80 target layers get 8 contiguous source layers nearest
  c(t)=t·35/79, lower-index ties, correct edge clamping (t=0 → 0–7, t=79 → 28–35).
- **Sweep generator**: `tools/make_g2n8_3b_sweep.py` (untracked until branch lands) emits
  `sweeps/1018_g2n8_3b.json`: stage-1 `domain:generic-mix` n200+32 L32768 s16 ν8 uncentered λ.01;
  stage-2 rank16 n1280+100 L12288 eff_batch 8 lr 3e-4 constant warmup .05, early-stop p4/every5
  cap 640, `data=reasoning:<selfstudy>` chat prompt layout, `continuation_mode=natural` cap 2048
  (PLAN decision 2, non-thinking), `continuation_source=next` (pre-generated 72B responses — lily
  used in-fit `policy`; flag for integrator review), seed 0, store_tag family **g2n8-3b-\***.
  Refuses to write hashes while the pool pin is `unbuilt` (calib_key embeds the pool sha256).
- **Memory plan (A-side, 3B source × ν8)**: suffstats fp64 per (target layer, kind):
  XtX 2048² ×8B = 32 MB, XtY 2048×1024 = 16 MB → 80 layers × 2 kinds ≈ **7.5 GiB total** —
  trivial on hannah's 885 GB; `KVT_STAGE1_MOMENTS=force --fit-device cpu` (14B/WA2 precedent)
  works with huge margin, no need to borrow deepseek CPU. Captures (240 docs × 32k, s16, bf16):
  3B ≈ 17 GiB (fresh, ~25 min on 1×H100), 72B ≈ 150 GiB (shared; rsync from deepseek per
  round-3 precedent, ~35 min, keys match if deepseek torch == 2.9.1).
- **Verdict inputs present**: `tools/dominance_stats.py`, `tools/ttft_bench.py`,
  `tools/anchor_eval.py` on hannah; committed native rows `raw/wc/native-7b-n{300,500}.json`.

## Run plan (once unblocked)
1. Pull round4-g2n8 on hannah; CPU tests; regenerate `sweeps/1018_g2n8_3b.json` with the final
   corpus name; commit generator + sweep.
2. Build/rsync pools + captures; stage-1 CPU fit (can overlap W-DATA's gen on the GPUs).
3. Stage-2 distill: 72B student `KVT_SHARD=q25-72B=cuda:0,1,2`, 3B source cuda:3.
4. Evals letters n=150 ctx seed 0: m=0 / m=128 / m=1024 / m=1024+sink1 on quality_d50q10,
   contractnli_d50q10, longhealth_test, bamboo_paperqa_16k. Anti-fluke: any arm pooled(Q,CNLI)
   ≥ .616 at m≤128 → extend to n=300 immediately → dominance verdict vs 7B native.
5. TTFT re-measure m0/m128 (ν8 doubles map FLOPs vs ν4; budget < 1453ms is decision-critical;
   if m128 over budget, also eval m64/m0 for the dominance row).
6. ROUND4-3B.md + raw JSONs + committed dominance rows.
