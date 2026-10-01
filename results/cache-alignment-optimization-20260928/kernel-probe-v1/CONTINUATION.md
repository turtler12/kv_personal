# Focused alignment kernel probe

Latest: kernelprobe mps-v1 completed16rows/4warmups andexited1 afterrecordingpreservation-gatefailure. NoGPUjobactive. Independent-review-mps-v1 confirms validinventory/evidence: current-sparse4/4fail, BMM3/4fail, direct-sparse-dense-GEMM0/4fail andbit-exact vsnewandhistoricdense; everyanswerandtracepreserved. Experiment-release-mps-v1 records resourcehandoff only. Fourselectedcases do notcertifyqualityorspeed. Fullcompatibilitybenchmark planning isCPU-only; nativeparityprobe hasprioritynextGPU. Historicalrunning/preparationnotesbelowaresuperseded.

Current update (2026-09-28T18:39Z continuation): the counterfactual diagnostic finished and received an independent valid-but-insufficient evaluation; all its processes exited. `experiment-release-v2.json` authorizes resource handoff only. This kernel probe now runs as the sole GPU job: PID89303/launcher89302/assertion89304,session97561; output `kernel-probe-v1/mps-v1` (relative to the alignment folder), log/launch/exit alongside. Use **protocol-v3.json/review-v3.json/cpu-verification-v3.json** in the kernel folder. A preflight mkdir-order bug superseded v2 before launch; v2 snapshots and `preflight-failure-v2.json` remain intact. The bounded repair passed17tests and independent review; scientific selections, gates and30bindings otherwise unchanged. Inspect terminal evidence and process exit before any next GPU work. Historical preparation descriptions below are superseded by this paragraph.

Prepared and independently reviewed on CPU; **no GPU run has started**. Use `protocol-v2.json`, `review-v2.json`, and `cpu-verification-v2.json`. The runner and its 30 bound inputs are frozen. Sixteen tests passed; Ruff, Pyright, compilation, and actual protocol validation passed. This preparation does not demonstrate GPU speed or model quality.

The separate counterfactual diagnostic owns the sole GPU lane: source PID67504 has exited, recipient68213 and supervisor67495 are active under the persistent shared `.mps-benchmark.lock`. Its output is `../../four-model-communication-20260926/counterfactual-logit-diagnostic/mps-v2`. Inspect the parent status and actual process/terminal evidence first. Never duplicate that job or unlink the lock.

Before running this probe, the diagnostic must finish, all three recorded processes must exit, and an independent evaluation must be saved. The runner requires a real `counterfactual-diagnostic-experiment-release/v1` record binding the exact diagnostic output, terminal marker, exit record, and independent review. It verifies the three process IDs and file hashes. Do not fabricate a release or weaken this condition. A valid release may preserve a failed diagnostic; it never certifies quality. No release exists at preparation time.

The probe compares four implementations on four deliberately selected failures from the completed benchmark: original dense preprocessing/GEMM, direct sparse construction/current reducer, direct sparse construction/compact BMM, and direct sparse construction materialized back to dense/GEMM. It runs four excluded warmups and sixteen measurements, with fresh source prefill and caches each time. Model/checkpoint/tokenizer bindings, source-only controls, numerical tolerances, and output checks are inherited unchanged. Saved historical dense logits are also hash-bound and compared, so a shifted dense baseline cannot silently explain a candidate improvement. Timing is descriptive; these selected cases cannot certify speed, general quality, or checkpoint promotion.

From the workspace root, CPU validation is:

```sh
research/kv-transfer/.venv/bin/python results/cache-alignment-optimization-20260928/kernel-probe-v1/runner.py --validate --protocol results/cache-alignment-optimization-20260928/kernel-probe-v1/protocol-v2.json
```

After the release requirements are actually satisfied, the runner accepts `--run --protocol <protocol-v2 path> --review <review-v2 path> --release <evaluated diagnostic release path> --output <new output directory>`. Use a new output directory and preserve launch, logs, exit status, raw rows, and failure evidence. A passing probe only supports considering a full unchanged benchmark; no default changes follow automatically.

Preserve `protocol-v1.json`, its sidecar, and `preparation-failure-v1.json`: a late author edit after the first freeze caused binding validation to fail before any model/GPU execution. The current hashes were independently reviewed again before protocol-v2 was prepared and validated. Do not repair v1 in place.

Current hashes:

- Runner: `4ced46c5f477d8243586404cd389f58eb3c98ea867c5d1d86acc90480f934b73`
- Tests: `9065922a31ac57c7607fd65708ba97cd8c43c2f58f8b8337d5400585d91d8024`
- Protocol-v2 file: `a5c13f9d3a192e46ad48932ac7780ab763a5008dbdab6a06eca159d5ef2dc30d`
- Protocol-v2 canonical: `5f02d474da45cf5b77089d62c9452925d813321fbdb4988ab5c1f0962d822fef`
- Review-v2: `38512aa5524305d68f60e00e336b9a4dea280499030a428bdd1057345ae8942e`
- CPU verification-v2: `55e88e6be2f83d3caf4f4d1b47f9e091fb814533235e5b4554029b11c80b1f88`

No remote contact, private upload, training, default change, or quality certification occurred during this preparation. The four-model task remains incomplete with 0/48 qualified paths.
