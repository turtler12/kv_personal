# Direct Qwen-to-Granite layer mapping result

The fixed GH200 diagnostic completed successfully in 137.14 seconds. The independently accepted result favors the selected nondecreasing layer map over normalized depth for cache prediction on its 64 probe-internal validation articles. These articles come from previously exposed TRAIN; this is not fresh answer-quality evidence.

Mean key R² increased from 0.166364 to 0.219195 (paired difference 0.052831, 95% document-bootstrap interval 0.050126 to 0.055578). Keys improved at 35 of 40 target layers.

Mean value R² increased from -0.132577 to -0.072384 (difference 0.060193, interval 0.057750 to 0.062644). Values improved at 34 of 40 layers, but their mean R² remains negative. The absolute predictive performance is still poor.

The map uses Qwen layer 22 for Granite layers 11–24 and Qwen layer 27 for Granite layers 25–37 (zero-based indices). It was frozen on 32 selection articles after fitting on 32 separate articles; the remaining 64 were evaluated afterward. All 1,440 source–target layer pairs were considered within the predeclared model class. This does not establish a globally optimal translator.

![Layer mapping and representation R²](/Users/medha/Desktop/yc/kv_cache/results/four-model-communication-20260926/qwen-granite-layer-correspondence-v1/layer-correspondence-diagnostic.png)

The next supported step is a separately specified matched answer-quality experiment comparing this frozen map with normalized depth, with fresh article-disjoint evaluation, equal training budgets, and unchanged source-zero, wrong-source, seeded, and native-parity controls. No follow-up GPU experiment has been queued by this result alone. The full four-model system remains unqualified: 0/48 required routes.

Acceptance: `diagnostic-independent-acceptance-v1.json` (c415d54d). All 147 original output files, initial collection failures, and unaccepted retrieval labels are preserved. A separate acceptance binds the original result `ff6b4570`; it does not rewrite the evidence. Additive validation repairs exactly replay producer math.fsum and bootstrap-alpha arithmetic; all original numerical, provenance, resource, lifecycle, and cleanup checks remain. Zero durable tensor outputs and zero historical tensor hashes.
