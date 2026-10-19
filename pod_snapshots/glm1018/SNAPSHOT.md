# GLM-4.7-Flash → GLM-5.3 snapshot (2026-10-19)

Frozen copy of the code and pod scripts behind the 1018 GLM-5 pair: one generic KVLingo sup1k map, ZebraLogic / QuALITY-think /
DevEval-think on the first 200 items. Branch `snapshot/glm5-1018-20261019` = lily `dd434e7e` + this directory (nothing else
changed).

## Code versions
- **Fit** (stage 1 + stage 2, 2026-10-18 21:44 → 10-19 11:56 UTC, one attempt): lily `5fa37748` (process started on it).
- **Mapped evals + scoring + plots**: lily `dd434e7e` (pulled onto the pod during the fit; it is a descendant of `5fa37748`).
- **OpenRouter natives / policy answers**: `tools/or_native.py` from lily `68f92830` / `662e9435` / `37f70f5` (the pod copy
  `/root/or_code` is at `37f70f5`, an ancestor of `dd434e7e`).
- venvs: `/opt/kv-venv` (uv.lock, transformers 4.57.3, torch 2.9.1+cu128) for scoring and plots; `/opt/kv-venv5` = the same plus
  transformers 5.20.1, huggingface_hub 1.33.0, tokenizers 0.23.3, safetensors 0.8.0, kernels 0.17.2 for GLM-5.

## Run
- run config `rc-0d2800dd76de` = `sweeps/1018_glm5_sup1k.json` (sup1k recipe; base context 31,488, tokenizer-forced).
- map: `mapper-k8-l0.01-s16-std0-d3ded72a5b6b-glm5_high-ridge_distill.safetensors` (digest `50ee6faa7536`, sha256
  `6b09cba88cfb671d…`, 714 MB). Stage-1 held-out NRMSE key .173 / latent .718 / index .153; stage 2 best held-out KL .2132 @
  step 270 (step 0: 1.642), early stop at step 290.
- stage-2 data: `glm5.3_cap1024.json` (sha256 `c98512e69587…`; GLM-5.3 via OpenRouter, effort high, 1,380 rows).
- protocol and deviations: `METHODS.md` §10; plan and decisions: `scratchpads/1018_glm5_plan.md`.

## Where the artifacts are
- pod `root@157.157.221.195 -p 17498` (8×H200): `/root/kvt/{mappers,runconfigs,policy,reason,plots}`, logs `/root/logs`.
- mirrored to the shared volume: `/workspace/lambda_OT/kvt/glm1018/{mappers,runconfigs,policy,reason,resume,logs,plots,pod_scripts}`.

## This directory
- `root/`: every script from the pod's `/root` (env `kvenv-glm.sh`, setup, fit + auto-restart, eval chains, scorers, plots,
  watcher, decision rule `decide.py`; `*.paused` / `*.disabled` = stopped chains, kept for the record).
- `root_dbg/`: the builder's crash bisects and speed benches (`/root/dbg`).
No secrets: the OpenRouter key lives only in the pod's `/root/.openrouter_key` (not copied).
