# OneTriangle Qwen Cache Studio — small to large

Latest user correction: inspect prior results and make a useful small → big model system, not another Qwen3-4B Instruct/Thinking repeat. Main pair is pinned Qwen3-8B → Qwen3-32B. All 4B scaffolding is superseded by a configurable serving registry. The original downloaded public 4B assets are not used for the main claim.

Objective: a real prefill → learned cross-model KV transfer → decode service with localhost OneTriangle-themed UI, saved GPU results, graphs, and multi-query reuse. Source model and target model are frozen. Mapped transfer is approximate; native-target prefill is the explicit control. Do not claim general native equivalence.

Evidence basis: see PRIOR_RESULTS.md and COMPLETE_KV_CACHE_TRANSFER_EXPERIMENTS.md. Prior 8B→32B ridge and tail repair had fast provisional TTFT but poor target fidelity. New intervention trains normalized affine/rank64 nonlinear cache translation against native target teacher distributions and answer+EOS behavior, evaluated on mixed operational-document tasks beyond the old box-color task. It is a hypothesis until measured.

Models: Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218; Qwen/Qwen3-32B@9216db5781bf21249d130ec9da846c4624c16137. BF16 SDPA frozen inference. Source GPU0, receiver32 layers onGPU1 and32 onGPU2. All native/transfer comparisons share target placement. Canonical open user context tokens and closed-think bounded response mode are identical across native and mapped.

Data: datasets.json sealed before training. 128 training,32development,64heldout synthetic operational documents,4queries each; source and wrong-context/no-context controls. Select checkpoint only by development exact-answer accuracy thenNLL. Heldout scores never drive checkpoint selection. Report exact answer separately from raw token agreement and termination. Initial256steps, retain all negative/failed attempts; extend training only using development results. Any changed design gets a new run and new heldout identities.

Benchmarks: source-native, target-native, mapped target; native reinjection/fanout exactness; heldout accuracy and wrong-context control; length-dependent latency from512to8192tokens after warmup with3repeats; multi-query break-even from1,4,16queries. Report source prefill + map + receiver suffix/first token, and separately cache-already-exists handoff. Compare fair target-native cached fanout too; never imply native needs to re-prefill every repeated question. No hidden receiver context replay for mapped mode; record target forward lengths.

Hardware: user-provided free RunPod with6H10080GB confirmed idle2026-10-03UTC. Dedicated serialized worker, isolated code/runtime directory, loopback-only listener viaSSH. Public model downloads use351GB available sharedmemory to avoid30GBcontainer-disk limit. No other host workloads stopped or modified.

Edits confined to demos/onetriangle-transfer and this results folder. Existing unrelated dirty work is preserved. Completion requires actualGPU results, independently checked metrics, UI/SDKworkflow, raw outputs, reproducible source and rendered graphs. No task done claim from unit tests or a launched process alone.
