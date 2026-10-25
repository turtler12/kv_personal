# GLM-4.7-Flash -> GLM-5.3 on one big pod (lily, tensor parallel), 2026-10-23 morning

Plan of the day: stage-1 nu sweep -> pick nu -> stage 2 of the winner + the `think_only` evals (natives on
OpenRouter, the mapped arm local). The GLM-5.3 stage-2 answer set is already complete on durable
(`policy/glm5.3/a68edeaa46a6ebfa`, 1380 rows): `kvt restore` brings it to hot and the runner treats it as a hit.

## 0. Which pod, which layout (`tensor_parallel = "auto"`, planned 2026-10-22)

| pod | stats / nu sweep / fit (train) | map evals (infer) | per GPU (weights Flash + GLM-5.3, working set; usable) |
|---|---|---|---|
| **8x H200** (141 GB) | TP 8, Flash **expert-only** | TP 8, Flash expert-only | 10.4 + 98.3 GB, 11.1 GB (train) / 8.0 GB (infer); 123.4 GB usable |
| **8x B200** (180 GB) | TP 8, Flash expert-only | TP 8, Flash expert-only | same bytes; 157.5 GB usable |
| **4x B300** (288 GB) | TP 4, Flash head-sharded (5 of 20 heads per rank) | TP 4, same | 16.1 + 190.8 GB, 11.1 / 8.0 GB; 252.0 GB usable |
| 8x B300 | TP 4 (as 4x B300; two 4-GPU steps can run side by side) | TP 4 | as 4x B300 |
| 4x H200 | does not fit (207 GB per rank) | | |

GLM-5.3 is always head-sharded (64 heads) with experts split (256 / N per rank). Expert-only = GLM-4.7-Flash's 20
heads do not split 8 ways, so every rank holds its whole attention and only its 64 experts / MLP widths are split
(one all-reduce per block; checked TP4 vs TP1 on H200, `docs/TP_VALIDATION.md` section 7). Answers, natives and the
QMSum judge run on OpenRouter (0 GPUs). The nu sweep re-launches itself at the same degree as the fit node.

**Margin on 8x H200**: 119.8 GB planned per GPU. A real H200 reports 150.1 GB (`torch` total memory; `--gpus 8x141`
is the conservative proxy), so the pod plans with 131.3 GB usable and ≈30 GB stays free for CUDA / NCCL / the
working set and the stage-2 packs (they size themselves from free memory). `"auto"` first tries every degree
with the layer split's 25 % reserve and only then the lean 12.5 % (`placement.TP_RESERVE`): GLM-5.3 on 8x H200 is
the case that needs the lean one. Measured on 4x H200 with the 4-layer GLM-5.3 cut (section 4
command, TP 4, Flash expert-only): stage-1 capture peaked at 47 GiB per GPU over 24.5 GB of weights, i.e. ≈26 GB of
capture working set at 32768 tokens (more than the planner's 11.1 GB). At TP 8: ≈109 + 26 ≈ 135 GB of 150. If it
OOMs, fall back (section 7).

Pod requirements: **local disk >= 1.5 TB** where `/root/kvt` lives (GLM-5.3 745 GB + Flash 60 GB on disk:
`hf_cache = "disk"` = `$KVT_HOT/_hot/weights`; venv; moments; slot caches), **host RAM >= 1 TB** (1.5 TB is safer:
loads stream per rank, the stage-2 teacher memo takes its share of free host memory), `/workspace` mounted.

## 1. From the lead VM

lily (with tensor parallelism since 2026-10-22) must be pushed first (`git push ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git lily`; never main).
```
ssh-add ~/.ssh/id_ed25519      # the key that pushes to GitHub from the lead VM (agent forwarding: ssh -A)
ssh -p <PORT> -i ~/.ssh/id_ed25519 root@<IP> 'mkdir -p /root/.cache/huggingface'
scp -P <PORT> -i ~/.ssh/id_ed25519 ~/.openrouter_key root@<IP>:/root/.openrouter_key
scp -P <PORT> -i ~/.ssh/id_ed25519 ~/.cache/huggingface/token root@<IP>:/root/.cache/huggingface/token
ssh -A -p <PORT> -i ~/.ssh/id_ed25519 root@<IP>
```

## 2. Setup on the pod (≈1-1.5 h, mostly the 805 GB download)

```
df -h /root; free -g; nvidia-smi --query-gpu=name,memory.total --format=csv
git clone -b lily ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git /root/kvc
bash /root/kvc/scripts/pod_setup.sh configs/pipelines/archive/glm.toml --no-run
```
`--no-run` matters: without it the runner starts stage 2 at nu 8 right away. `pod_setup.sh` = venv (env artifact
from `/workspace/kvt/envs` + `uv sync --locked --extra scorers`), `kvt weights --pipeline` (glm4.7-flash + glm5.3,
pinned revisions) in parallel with `kvt restore --pipeline` (data pins, the answer set), the scorer envs, then the
plan. Logs: `$KVT_HOT/_hot/setup/`. A weight download that died: `python -m kvt weights --model glm5.3` resumes.

FP8 kernel prefetch (once, online; every rank otherwise asks the Hub for `kernels-community/finegrained-fp8` and 8
ranks get HTTP 429):
```
source /root/kvc/scripts/env.sh && cd /root/kvc
for i in 1 2 3 4 5 6 7 8 9 10; do CUDA_VISIBLE_DEVICES=0 python -c "
from transformers.integrations.hub_kernels import lazy_load_kernel
assert lazy_load_kernel('finegrained-fp8') is not None; print('FP8 kernel ok')" && break; sleep 60; done
ls -d $HF_HUB_CACHE/kernels--kernels-community--finegrained-fp8/snapshots/*/      # exactly ONE line
cat > /root/glm.env <<'EOF'
source /root/kvc/scripts/env.sh
export KVT_FP8_KERNEL_DIR=$(ls -d $HF_HUB_CACHE/kernels--kernels-community--finegrained-fp8/snapshots/*/ | head -1)
export HF_HUB_OFFLINE=1
cd /root/kvc
EOF
source /root/glm.env; echo $KVT_FP8_KERNEL_DIR
```
Every later shell: `source /root/glm.env`. Without `KVT_FP8_KERNEL_DIR` a GLM-5.3 load still uses the single snapshot
in `$HF_HUB_CACHE` (`mla_dsa.fp8_kernel_dir`); `HF_HUB_OFFLINE=1` alone fails (the kernels package cannot resolve
its version offline), so keep both. `HF_HUB_OFFLINE=1` needs the weights and tokenizers already local (step 2).

## 3. Plan check (CPU, seconds)

```
python -m kvt run configs/pipelines/archive/glm.toml --plan | head -4
```
Expect `tensor parallel 8, source sharded, receiver head-sharded (source expert-only (attention whole per rank);
per GPU: weights 10.4 + 98.3 GB ...)` for train and infer on 8x H200 / B200; `tensor parallel 4, source sharded`
on 4x B300. No `ERROR` lines.

## 4. Smoke first (≈10-20 min: load + Triton autotune + 4 synthetic docs)

```
python -m kvt perf --pair glm4.7-flash__glm5.3 --map sup1k --stage nu --nu 4,8 --n 4 --out /root/perf_nu.json 2>&1 | tail -40
```
The nu sweep's own code path on synthetic docs (stage-1 capture, moments, two solves, the held-out NLL pass). It
re-launches itself under torchrun at the fit's degree (TP 8 / TP 4), loads both models sharded (rank 0 refuses a
missing shard with a `kvt weights` hint) and prints the per-phase times, `peak_gib` and `tensor_parallel` in the
JSON (the NLL / NRMSE of 4 synthetic docs mean nothing). Watch `nvidia-smi` for per-GPU memory (≈109 GB of weights per GPU at TP 8). Optional, a
stage-2 shape check (a few minutes more): `python -m kvt perf --pair glm4.7-flash__glm5.3 --map sup1k --stage stage2
--steps 3 --out /root/perf_stage2.json` (its KL is meaningless on synthetic data; only s/step and memory matter).

## 5. The nu sweep

```
setsid nohup python -m kvt fit --pair glm4.7-flash__glm5.3 --map sup1k --stage1-only --nu 4,8,12,16 \
  > $KVT_HOT/_hot/nu_sweep.log 2>&1 < /dev/null &
tail -f $KVT_HOT/_hot/nu_sweep.log
```
It captures the nu-free stage-1 moments once (`stats/glm4.7-flash__glm5.3/82c2f324/`, the pipeline's stats node:
the later fit reuses them), solves every nu, and scores each on the held-out select docs (canonical boundary NLL +
pooled NRMSE). Output: `$KVT_HOT/stats/glm4.7-flash__glm5.3/82c2f324/nu-sweep-<key>/table.md` (also printed),
`table.json`, `knee.png`; `python -m kvt push` mirrors them to durable. It resumes per doc after a crash (same nu
list). Time: the old layer-split capture was 55.8 s/doc, ≈3.1 h for 200 docs (`docs/RUN.md`); TP should be faster
(not measured on the full model).

## 6. Set the chosen nu, then stage 2 + evals

nu 8 = `sup1k` itself (nothing to change); nu 16 = the existing `sup1k_nu16`. Any other value, e.g. 12, in
`configs/recipes.toml` next to `sup1k_nu16`:
```
[maps.sup1k_nu12]
preset = "kvlingo"
evals = "selection"
override = { "stage1.nu" = 12 }
```
and in `configs/pipelines/archive/glm.toml`: `maps = ["sup1k_nu12"]`, `arms = ["native:source", "map:sup1k_nu12",
"native:receiver"]`. Then
```
python -m kvt run configs/pipelines/archive/glm.toml --plan | head -4
setsid nohup python -m kvt run configs/pipelines/archive/glm.toml --replan > $KVT_HOT/_hot/runner.log 2>&1 < /dev/null &
python -m kvt status configs/pipelines/archive/glm.toml
```
The fit logs "stage 1 restored" (the sweep stored each nu's stage-1 map) and goes to stage 2; the natives start at
once on OpenRouter; map evals follow the fit. Old layer-split estimates (`docs/RUN.md`): stage 2 ≈100-130 s/step to
the legacy early stop at ~290 steps (8-11 h), map evals ≈8-15 h; TP should cut stage 2 (Mistral-128B: 2.2x at TP4)
but MLA decode under TP runs eager (no CUDA graphs), so the eval speedup is unproven.

## 7. When something fails

* **Fall back to the layer split** (the 1018 layout: Flash + map on GPU 0, GLM-5.3 over the 8 GPUs; 4x B300: 4 GPUs)
  for the pipeline AND the nu sweep: stop (`python -m kvt stop '*' --pause`), append to
  `configs/pairs/glm4.7-flash__glm5.3.toml`
  ```
  [speed]
  tensor_parallel = "off"
  ```
  and rerun with `--replan` (the pair's `[speed]` overrides the pipeline's; `kvt fit --stage1-only` reads the
  pair's). A degree by hand: `tensor_parallel = 8` (or 4). TP is a speed knob only: keys, answers and finished
  artifacts stay valid across the switch.
* **CUDA OOM in a TP step**: the runner retries with halved auto knobs (`retries = 3`); if it keeps failing on 8x
  H200, use the fallback above.
* **HTTP 429 / "kernels" errors**: the shell that started the runner lacked `/root/glm.env`
  (`tr '\0' '\n' < /proc/<runner pid>/environ | grep -E 'FP8|OFFLINE'`); stop, `source /root/glm.env`, restart.
* **"no complete local snapshot" / "shards missing locally"**: `python -m kvt weights --model glm5.3` (and
  `--model glm4.7-flash`) without `HF_HUB_OFFLINE`, then restart.
* **A hung rank** (no log progress, GPUs idle): collectives time out after 2 h (`KVT_TP_TIMEOUT_S`, e.g. 1800 to fail
  sooner); `python -m kvt stop '*' --pause`, then restart (steps resume from their checkpoints).
