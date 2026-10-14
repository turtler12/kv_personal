# Ready: main Qwen → Ministral transfer run on lily

The completed source64 check remains recorded as native32K10/12 and YaRN64K3/12.
This proposed next run resumes the main two-model transfer campaign. No new
GPU job or private-source upload was started during this preparation.

## Exact payload and destination

Upload deployment-bundles/src-v004-lily.tar.gz (31,363 bytes) to:
ubuntu@68.209.73.165:/home/ubuntu/qwen-ministral-long-context-20261007/src-v004.
Archive SHA256:80aeda8d86608575ee0b9645b6d0fa6678dc47bea2eb16471c26b4c74fe4811a.
Contains exactly seven Python files plus deployment.json:

- experiment.py
- modeling.py
- tokenization.py
- chat_protocol.py
- data.py
- natural_data.py
- run_stage.py

The only files beyond the approved source64 shared modules are experiment.py,
natural_data.py and run_stage.py. All seven hashes match the unchanged historical
v004 package; src-v004-lily-prepared.json binds every hash to this destination.
No credentials, datasets, model weights or private trained checkpoints are included.
The allowlisted installer deploy_transfer_lily.py is prepared locally; it verifies
archive/member/content hashes, refuses existing destinations, installs once and
writes a separate deployment receipt. It has NOT been executed.

## Readiness evidence

Fresh local validation:156passed,1skipped in13.20seconds. The skip requires
Ministral support absent from local Transformers4.57.3; real remote model
validation remains necessary. The deployment helper passed syntax and Ruff checks.

Fresh CPU-only lily inspection confirms both exact public model revisions and
all indexed weight shards are cached. Both tokenizer chat protocols work. Runtime:
Torch2.9.1+cu128, Transformers5.0.0, mistral-common1.12.0, accelerate1.12.0,
datasets4.4.1. Two H10080GB GPUs are idle, with no compute jobs or held GPU locks.
No new rental, model download or checkpoint transfer is needed for the first run.
See transfer-lily-readiness-20261014T0059.json. Recheck admission immediately before launch.

The original209.20.157.40 host remains occupied:3391547 onGPUs0–2 and3450926 on3;
shared lock held by3391533. GPUs4–7 jobs are preserved. No campaign worker is live.
Do not duplicate the completed/cancelled source64 queues or stop unrelated services.

## Execution after this payload-and-host approval

1. Upload the exact archive once with deploy_transfer_lily.py. Verify all seven
   installed hashes and run CPU import/configuration checks on the actual runtime.
2. Bind target-path.json to the cached exact Ministral revision and set the
   experiment SOURCE_PATH to the durable cached Qwen revision in the launch
   invocation. Avoid the vanished /dev/shm alias; record the exact invocation.
3. Acquire the campaign lock, existing host-local source64-resource.lock, and
   both existing /tmp/onetriangle-gpu-0.lock and -1.lock; verify both GPUs are
   empty again. Preserve all other jobs. Source usesGPU0;receiver usesGPU1.
4. Run approved experiment.main with phase native-smoke, seed20261016 and
   chunk-size512 in a fresh attempt. This fixed implementation evaluates12DEV
   cases per2K/16K/32K budget, native/split-native/no-context arms, with the
   corrected prose answer format. Keep all failed cases; no outcome-based filtering.
5. Audit native quality, numerical reconstruction and repeated-case GPU memory
   before mapper work. Native must satisfy the original95%contract. If it fails,
   diagnose on development; do not weaken the gate or proceed to final evaluation.
6. With valid prerequisites, calibrate/train a separately documented fresh mapper
   on lily using the explicit16K/32K curriculum and per-budget indices. Earlier
   private checkpoints stay on the original host. Both LMs remain frozen.

Primary quality, causal controls, source baseline, natural-document and warm/cold
latency gates in PLAN.md remain unchanged. This first prerequisite run cannot be
called full campaign success. Every attempt and source/config/input hash is retained.

## Why explicit approval is pending

Automatic approval review previously rejected the main v004 private-source
payload. The later user approvals specifically covered the different source64
bundle. This preparation respects that unresolved boundary: no retry, alternative
transport, remote reconstruction or copy of the blocked main package occurred.
The new request is to upload this exact seven-file package to lily and run the
main16K/32K campaign there. Once approved, do not ask for the same action again.
