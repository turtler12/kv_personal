# Active 72B campaign: `campaign-v2`

**Current state — 2026-10-03 06:45 UTC.** campaign-v2 FAILED in development,
worker2273366 exit1 at1791009787.3541. Exacterror: "original and counterfactual
answers must differ for wrong-prefix arms". Expanding8questions per devfactset
creates16changed/48unchangedanswercontrols perlength; unchangedones were wrongly
rejected. Alltraining/checkpoints remaincomplete. Five selection scores independently
recomputed; chosenstep512 SHA35013d2a831027cb0ec41e800d0f5323c01b2d5fe018ec462fe52104bd7100da,
455/512shortdevcorrect(88.867%). Finaltest hasNEVERrun. AllGPUsfree afterworkerexit.
Repair in progress: immutable src-v2/campaign-v3 eval-only recovery, retaining
exactfrozenJSON/checkpointbytes andallcases/controls, explicit unchanged-devcontrol
opt-in plus changed/unchanged groupgates. Do not relaunchcampaign-v2 or overwrite
failedoutputs. Wait forrecordednewsupervisorlaunch before claimingrunning.

## Canonical paths and process contract

- Local record: `/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003`
- Remote root: `ubuntu@209.20.157.40:/home/ubuntu/cross-family-scale72-20261003`
- Immutable source/runtime/output: `src-v1` / `runtime-v2` / `campaign-v2`
- Launch: `python3 -u /home/ubuntu/cross-family-scale72-20261003/supervise_v2.py`
  at `1791007739.5610`; supervisor SHA256
  `f357cf51d5441d4d717fd0186496aebc4e0270855ef54082f8d07f779a98c055`.
- Exclusive lock: `/home/ubuntu/cross-family-scale72-20261003/h100-campaign.lock`.
  Receipt/log: `campaign-v2-launch.json`, `campaign-v2-supervisor.json`, and
  `campaign-v2-supervisor.log`; each stage also preserves its log/exit record.
- Smoke worker `2270923` exited `0` at `1791007802.0395`; smoke `DONE`, all five
  artifact hashes, 64 native-preflight rows, 128/1024 backward checks, and 8K
  optimized logits passed. The train worker `2271101` was then started by the
  supervisor.

The supervisor owns `smoke → train → development → final`. It refuses an
existing receipt, rechecks the source manifest before each stage, and forbids
final evaluation without `development/ACCEPTED.json`. After training completes,
monitor the existing supervisor and retrieve artifacts; do not run a second
supervisor, worker, or manual stage.

## Immutable inputs and CPU preparation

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
