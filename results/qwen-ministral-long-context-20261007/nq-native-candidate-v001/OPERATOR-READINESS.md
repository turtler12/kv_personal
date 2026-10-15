# Native NQ Lily operator candidate

Ready for independent review; no deployment, SSH, GPU work or tokenizer/model loading was performed by this preparation task. `operate_native_lily.py` is an explicit CLI which never initiates SSH. It packages only the exact candidate harness/contracts, frozen scorer, reviewed gradient operator, generated reviewed helper sources, and fixed native-development plan.

The remote install directory is **`/home/ubuntu/qwen-ministral-long-context-20261007/nq-native-operator-v001`**, a fresh directory separate from the exporter-pinned `nq-native-candidate-v001/contracts.py`. Installation rejects existing destinations and non-allowlisted/nonregular/archive-path members. The executable CLI and every payload are hash-bound in the deployment receipt.

## Fixed prerequisites and behavior

The bundle seals native-development plan SHA `b704c456ad1bb1880017a3b41060545f209bfb14df17a8d201d9c8115e61a431` and DEV manifest SHA `1e576e92113b371ef817b0408d968ceb84f463e1e4a412a5153261ff7148e112`. Binding rejects a different manifest. The actual DEV export contains 48 cases, 240 original annotations, and three complete receipts; local read-only contract validation passed (`operator-real-input-verification.json`). No FINAL model cases are admitted.

Existing reviewed asset/runtime binding:
`/home/ubuntu/qwen-ministral-long-context-20261007/runs/mapper-gradient-v001-lily-bind-20261014T075934079251Z/cpu-bindings.json`, SHA `cb1b3a9406772bece51e4701cc43e2e56f448f65e04452c69e0dde50924027b3`.

DEV input:
`/home/ubuntu/qwen-ministral-long-context-20261007/nq-native-export-v001/dev48-20261014T080046446458Z/bundle/manifest.json`.

The new binding copies the reviewed pinned model/runtime inventories, omits checkpoint/mapper use, and binds the exact deployment, manifest and exporter completion receipts. Workers rehash the original binding, runtime executable, complete runtime package inventory (including versioned shared libraries), model snapshot inventories, target-path receipt and used source/scoring code before tokenizer or model loading. Inventory attestation reads source asset bytes, including source weight files; **no source model weights are instantiated**. CPU execution loads only the pinned tokenizers and source configuration, proves context40960, validates all48 original contracts/sidecars and exact per-component framed lengths, and stores token-stream hashes. It must leave CUDA uninitialized.

CPU and GPU are separately and explicitly admitted. A complete CPU supervisor receipt, complete worker receipt, positive48-case preflight and exact original binding/deployment/manifest/plan hashes are mandatory for GPU admission. The GPU worker redoes CPU tokenization and requires identical preflight evidence before loading the frozen BF16 Ministral target alone on physical GPU1 (`CUDA_VISIBLE_DEVICES=0,1`, logical`cuda:1`). Target generation uses the existing SDPA configuration and unmodified harness. It runs only native, split-native and no-context DEV arms; no source baseline, mapped arm or campaign success is claimed.

The exact reviewed gradient operator SHA `28fdea762fce314a9d43f727fe1b3495f5587451a5b9f06e61b97c75bc35860f` supplies the external supervisor and reviewed helper namespace. GPU admission acquires all four existing nonblocking locks, checks the two pinned physical GPU UUIDs and no compute processes, and requires48GiB available host memory. Any busy/held resource is an immediate refusal. All four descriptors are inherited by supervisor and worker; parents close their copies without unlocking. No preemption, queue or automatic retry is implemented.

Each stage creates an exclusive persistent intent and fresh attempt directory before admission/spawn; ambiguity or refusal consumes that stage intent. Do not delete it for a blind retry. A reviewed recovery/new version is needed after inspecting the preserved attempt. The external supervisor independently enforces **2700seconds and64GiB aggregate worker-process-group RSS**, including asset verification, and kills only its new worker group on a cap or failure. No CUDA `RLIMIT_AS` is set. Worker launch commands, admission, logs, preflight, completed arm/vector outputs and terminal statuses remain durable. A killed worker may leave its last nonterminal receipt; the supervisor's failed/timeout receipt prevents completion admission.

The unchanged harness limitation remains explicit: the immutable decode API does not return partially generated token IDs on a mid-generation exception. Traceback/forward trace are retained, partial IDs are labeled unavailable, and that prediction remains a failed null in the denominator. No partial text/IDs are fabricated.

## Explicit command sequence for the parent

1. Locally package with `python3 operate_native_lily.py package --output <fresh-archive.tar>`. Preserve the returned archive/deployment hashes. The caller transports the archive separately.
2. Remotely install with the same reviewed CLI: `python3 operate_native_lily.py install --archive <uploaded-archive> --archive-sha256 <archive-SHA> --deployment-sha256 <deployment-SHA>`. No destination override is accepted.
3. Run the installed CLI's `bind` under `CUDA_VISIBLE_DEVICES=''`, with `--deployment-sha256`, `--asset-bindings` and `--asset-bindings-sha256` from above, `--manifest` and `--manifest-sha256` from above, and a fresh `--output <native-binding.json>`. Preserve its returned hash.
4. `python3 <installed-CLI> admit --mode cpu-preflight --deployment-sha256 <deployment-SHA> --binding <native-binding.json> --binding-sha256 <native-binding-SHA> --attempt nq-native-v001-lily-cpu-preflight-<unique-UTC>`. This launches only the bounded CPU stage. It uses no GPU locks and may coexist with an unrelated GPU experiment.
5. Only after independent CPU review and existing GPU work completes, explicitly call `admit --mode gpu` with the same three hashes/binding, `--cpu-directory <ROOT/runs/completed-CPU-attempt>` and `--attempt nq-native-v001-lily-gpu-<unique-UTC>`. No automatic transition exists. An occupied GPU host is rejected even after CPU success.

## Verification and bounded gaps

37 operator tests and124 combined operator/harness/exporter tests pass, with clean Ruff/compile. Tests cover real reviewed lock/UUID refusal, inherited descriptors, busy GPU/lock refusal with durable intent, immutable archive/deployment checks, device/cap/identity mismatches, CPU preflight tampering, source/target/runtime byte mutation, CPU48 framing through the real harness with synthetic tokenizers, and real tiny subprocess watchdog completion/timeout/RSS termination preserving partial artifacts.

Local transformers4.57 does not expose the Lily runtime's MistralCommonBackend, so tokenizer loaders in CPU integration tests are explicitly stubbed. Lily's real tokenizer/config loading and full runtime/model inventory validation remain prerequisites to the remote CPU stage; real target inference/hook behavior remains a GPU-stage validation, not a local claim. No new dependencies were installed. The parent alone owns deployment and either explicit stage invocation.
