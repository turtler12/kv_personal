# Active 72B campaign: `campaign-v3`

**Current state — 2026-10-03 08:22 UTC.** The evaluation-only recovery is running
on four H100s. Supervisor `2279854`, development worker `2279860`, immutable
source `src-v2`, runtime `runtime-v2`, output `campaign-v3`. The live receipt and
process/GPU inspection agree. Checkpoint selection has completed and exactly
reproduced all five original scores and the selected step 512 hash. The full
paired development comparison has completed 208 of 256 cases (3,129 raw rows
including an in-progress case). No acceptance/rejection receipt exists yet.
**Do not launch a duplicate.**

All 512 training updates completed in `campaign-v2`, with finite losses and
gradients. Its selected step 512 scored **455/512 = 88.87%** on short-context
development questions, below the 95% target. This is development evidence only;
the fresh final set has never been evaluated. The full 1K–8K paired development
comparison must finish before deciding the next model-training change.

`campaign-v2` failed during development at `1791009787.3541`, worker `2273366`
exit 1: "original and counterfactual answers must differ for wrong-prefix arms".
Expanding eight questions per fact set creates 16 changed-answer and 48
unchanged-answer controls per length. The old guard rejected the unchanged
questions. Their inputs were valid; the recovery explicitly permits these
development controls, retains every case and all six control arms, and adds
separate changed/unchanged accuracy gates. Final evaluation remains strict.
All failed artifacts remain untouched. See `development-failure-analysis-v1.json`.

## Canonical paths and process contract

- Local record: `/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003`
- Remote root: `ubuntu@209.20.157.40:/home/ubuntu/cross-family-scale72-20261003`
- Immutable source/runtime/output: `src-v2` / `runtime-v2` / `campaign-v3`
- Launch: `python3 -u /home/ubuntu/cross-family-scale72-20261003/src-v2/supervise_v3.py`
  at `1791013537.387047`; receipt `campaign-v3-launch.json`.
- Exclusive lock: `/home/ubuntu/cross-family-scale72-20261003/h100-campaign.lock`.
  Receipt/log: `campaign-v3-launch.json`, `campaign-v3-supervisor.json`, and
  `campaign-v3-supervisor.log`; each new stage preserves its log/exit record.
- Smoke worker `2270923` exited `0` at `1791007802.0395`; smoke `DONE`, all five
  artifact hashes, 64 native-preflight rows, 128/1024 backward checks, and 8K
  optimized logits passed. The train worker `2271101` was then started by the
  original supervisor. Training worker `2271101` completed with exit 0 at
  `1791009220.7661164`.

The v3 supervisor truthfully marks smoke/train as inherited from v2 with matching
DONE hashes. On the original host, `campaign-v3/train` and `smoke` are symlinks
to v2; the trained tensors were not copied or retrained. It owns new
`development → final`, rechecks the source manifest before each stage, and
forbids final evaluation without `development/ACCEPTED.json`. Never recursively
retrieve the train symlink: retrieve JSON/raw rows only, leaving weights here.

`recovery.json` binds the parent failure, byte-identical frozen data and all five
checkpoint hashes. It requires the selected checkpoint and paired case file to
match the original development attempt. Its selected checkpoint SHA256 is
`35013d2a831027cb0ec41e800d0f5323c01b2d5fe018ec462fe52104bd7100da`.

The repaired evaluator passed 39 targeted tests, Ruff and Pyright (zero errors).
The independent validator supports inherited provenance and the stricter
stratified controls. `remote-evidence/independent-recovery-validation-v1.json`
passed the local recovery audit; its SHA256 is
`a1b2365175777b93cbb72ed6ffa8febe2d94c384c29b30b19a581d201fd714f0`.
This verifies metadata inheritance and frozen hashes, not completed GPU results.
The complete result audit still requires finished development/final raw rows.

Read-only contingency analysis is in `dev-next-iteration-analysis-v1.md`.
It recommends broader training identities only if the completed v3 quality or
control gates fail; a latency-only failure calls for runtime work instead.
No successor training has been prepared or launched. Selection scores are
394/512, 442/512, 442/512, 451/512 and 455/512 at steps 0/128/256/384/512;
the full-length gate check is still running. Final has not run.

## Immutable inputs and CPU preparation

The active `deploy-v2.tar.gz` SHA256 is
`14f24d9d8f33771db288a7adb3e05d296b9fee8b1babd1a67d9584e6cc1ca177`.
`deployment-manifest-v2.json` SHA256 is
`f8d085b5d20c168eada409d3eae85b901e6531aa2cc02816ab330ed70f6e8fbe`.
It binds 47 deployed files. Only three source modules and their tests changed;
recovery scripts were added. CPU recovery preparation completed at
`1791013521.1031833`, before supervisor launch. New config SHA256:
`52e568c0f1db8c577fee32558ea8f68d5b2d4cefe487f6126cef467dba9963e3`.
New prepare DONE SHA256:
`a2c94ace55178a305f7a99d92cb9410a35ef91b1b912a40ab61a5496052781e0`.
All model revisions, precision, placement, training and data hashes are unchanged.

The original attempt's provenance follows; preserve it.

`deploy-v1.tar.gz` SHA256 is
`f6fc470abd64354b535a15153d7ef836602dfc8c881a343b47f3f6f62fb90e99`.
`deployment-manifest-v1.json` SHA256 is
`f111b226afe8c7f65e5548715e76a30c38f7c1abfbc70f9e880bb69e5dfe0ec3`; it
matches remote `src-v1/deployment-manifest.json`. The remote source comprises
45 hash-verified files and must remain unchanged.

CPU-only public-model staging (PID `2265003`, completed `1791005554.1317`) uses
NousResearch/Meta-Llama-3.1-8B-Instruct revision
`d10aef7999a2b5ba950ab3974312feeedbfe0b77` and Qwen/Qwen2.5-72B-Instruct
revision `1793d8dc84ca3da170f80213bdb82b082f9a65c0`. Exact paths and all 54
file hashes are in `remote-evidence/public-model-manifest.json` and
`remote-evidence/staging-DONE.json`; staging-script SHA256 is
`19e7c53739c539b641d762e82f91e0244d2d11b71debb69092baddc3cab5957b`.

CPU prepare-v2 (PID `2268034`, `1791006323.8072–1791006398.2828`, CUDA hidden)
produced `remote-evidence/campaign-v2/`. Its config/data/exclusion hashes are:

- config `5fdfab174b188e1135eb48090853ee23f8fd158261164b01209d2ed25967ad18`
- data manifest `cdf0ff54329718c3c7876c37a1ca6c9535c9d23bf06b652b0f03e46f5a7862b1`
- exclusions `405afc5dfd4b4fd265725df1b7787c3d6a08bc77ad082e38af2e622255c85f5b`

The prepared protocol has 1,004 historical exclusions, 296 frozen identities,
and 848 audited data rows. `independent-prepare-validation-v1.json` recomputed
token IDs/hashes, answer geometry, split isolation, and the 64 final test facts
reused across 1K/2K/4K/8K; no CUDA was initialized. The final target ranges are
1024–1031, 2048–2055, 4096–4103, and 8192–8199 tokens.

## Evaluation contract and result handling

The 32-layer Llama source and 80-layer Qwen receiver are frozen BF16. Source and
mapper use GPU0; Qwen layers use GPUs1/2/3 in a 27/27/26 split. The FP32 rank-64
SiLU mapper trains for 512 updates at `lr=1e-5`, with normalized ridge and
answer/EOS CE plus `0.05` normalized cache MSE. Training is through 1K; the
1K–8K comparison is folded-BF16 dense/sparse, chunk-8, cold metadata, and fresh
source prefill. This is synthetic eight-record recall, not a general-language
claim.

Development selects a checkpoint by exact accuracy, then lower first-token NLL,
then earliest step; it requires per-length native/sparse accuracy ≥95%, gap ≤5pp,
finite logits, dense/sparse token-and-EOS equality, all six controls, and positive
8K sparse savings. Final uses that selected checkpoint and frozen facts.
`validate_results.py` independently validates remote source/model provenance,
raw development/final rows, checkpoint selection, gates, and artifact hashes.
Run `plot_results.py` and `plot_quality.py` only after independent validation
passes; never create placeholder graphs.

## Approval and protected hosts

The user explicitly approved the disclosed downtime with “start it bro”. All
listed service stops completed through systemd and are recorded in
`downtime-approval.json` and `service-release-completed.json`; no approval is
pending. Disk data and service definitions were preserved. `192.222.52.111` is
protected and untouched; its OLMo–Granite capture PID `460736` (supervisor
`460735`) and Ultravox PID `68068` must remain undisturbed.

The complete superseded history, including the first CPU-only campaign-v1
failure and prior approval-pending text, is preserved verbatim in
[`history/CONTINUATION-20261003T063239Z.md`](history/CONTINUATION-20261003T063239Z.md).
