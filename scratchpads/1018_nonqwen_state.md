# 1018 non-Qwen generic map — live state (ERNIE-4.5 0.3B → 21B-A3B, G2n8-sup1k recipe)

Report: `reports/1018_nonqwen_generic.md`. Recipe: `sweeps/1017_receiver_sup1k.json` (rc-8660e1807241), unchanged;
only the pair changes (`--prefill ernie-0.3B --decode ernie-21B`).

## Pod
`ssh -o ConnectTimeout=15 root@213.181.111.129 -p 19659 -i ~/.ssh/id_ed25519` (4×H200). Local helper:
`.rs1018/pod.sh` (`pod.sh 'cmd'` or `pod.sh <<'EOF' ... EOF`). Helper scripts mirrored in `.rs1018/` (untracked).
- Env: `source /root/e18_env.sh` (= /root/rs_env.sh inputs + outputs under /root/e18: reason, cache, mappers,
  runconfigs, runs, plots, policy_cont; KVT_TEACHER_STORE=off).
- Weights: /root/hf-ernie (local disk, 42 GB), symlinked into $HF_HUB_CACHE=/dev/shm/hf-hub.
  ERNIE-4.5-0.3B-PT b565cf6caebdb7a1eadf00100857b1ed5e044f12; ERNIE-4.5-21B-A3B-PT
  87db95487941cb39592ee0abca3b9155a6d19c5c. Re-download: `bash /root/rs1018/dl_ernie.sh` (2 streams).
- sentencepiece 0.2.2 + protobuf 7.36.2 installed in /opt/kv-venv (tsinghua mirror; the ERNIE tokenizer needs them).
- Queue: /root/e18/q/gpu<G>.txt (`name<TAB>cmd`), workers `setsid nohup bash /root/e18/worker.sh <G> &`; a worker
  starts a job only when the other builder's /root/rs/q/gpu<G>.txt is empty AND GPU <G> has no compute process.
  Logs /root/e18/logs/<name>.log; STOP: touch /root/e18/q/STOP<G>.

## Status
- 05:00 UTC M0: freed the 5 Qwen capture-store entries (342 GB; /root/rs1018/m0_freed.log); /dev/shm 93% → 25%.
  ERNIE downloaded. Qwen weights kept (other builder's think evals still running).
- 05:10 M2 base docs: all 240 generic-mix pool docs reach 32,768 ERNIE tokens (ERNIE/Qwen token ratio median 1.06),
  so the base doc set is unchanged (no shortfall).
- Code (CPU, 3 sub-builders): arch (RoPE interleaved, KV-head mismatch 2→4, registry), chat/data (kvt/chat.py,
  stage-2 prompts, policy answers, QuALITY), kvt.reason (chat + ring decode + memory tables).
- 05:42 7-step smoke ERNIE: all pass except step 5 (ring vs HF generate) = bf16 near-ties only (margin <= .125 logit;
  .rs1018/diag5.py); CPU fp32 exact. 05:50 gen_ernie21B (1,380 answers, MoE eager, ~0.8 s/step at 64 slots, ~3 h).
  06:02 captures warm (0.3B 86 s, 21B 519 s; 31 GB in /dev/shm/kvt-cap). 06:05 stage-1 base (scratch learn stopped at
  stage 2, /root/e18/base1.sh): held-out NRMSE .4275; base cache copied to /root/e18/mappers/<pair>/_base_cache.
  ERNIE prompts: 20 / 1,380 over 8,192 ERNIE tokens (max 10,317), kept.
- 06:20 RE-PLAN (user): primary = Ministral-3-3B -> Mistral-Medium-3.5-128B; ERNIE = POC on GPU0 only (queue gpu0:
  gen -> fit_ernie -> QuALITY-off smoke -> natives -> map); Ling dropped. Mistral downloads: /root/rs1018/dl_mistral.sh
  (3B -> /root/hf-mistral, 128B FP8 model-*.safetensors -> /dev/shm/hf-mistral; 2 streams).
  Code: kvt/mistral3.py (4.57 Ministral3 + FP8-dequant loader + device_map), multi-GPU receiver (capture / distill /
  arm / reason), chat family mistral3 = the receiver's template, reasoning_effort none, for every arm.
