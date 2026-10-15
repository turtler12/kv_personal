# Joint128 development results, October14,2026

Qwen3-8B → Ministral-3-14B-Instruct-2512-BF16, immutable src-v004, both LMs frozen.
Training completed128updates (64perbudget) with unique synthetic TRAINcases. The
selected step128 mapper is best.pt SHA256
12b3d66fc6a3b3b98f0b266cddf872b486cc40a5bc4bb65a6df5422822acef1c.

The complete seven-arm DEVELOPMENT evaluation used12cases at each16K/32K. Native
and split-native scored12/12at both lengths. Mapped scored5/12(41.7%)at16K and
4/12(33.3%)at32K. Source scored11/12and8/12. Zero and no-context scored0/12at both.
Counterfactual wrong-source following scored2/12at16K and0/12at32K. Mapped
composition scored0/4at both. These fail the unchanged quality and source-following
gates. No final outcomes have been read; no final success is claimed.

All24case hashes and reloaded mapper outputs match the selected training
checkpoint. Every mapped receiver trace is exactly query suffix followed by
single-token decoding. Both models have zero trainable parameters and are in
eval mode. Native vs split-native greedy IDs match throughout; minimum first-logit
cosine0.9998868704 and maximum absolute error0.28125 pass the original thresholds.
Cache reconstruction is verified separately from the failing learned task quality.

Paired mean first-token timing across eight development cases perbudget (three
retained repetitions each, following one warmup) is808.15mswarm vs1104.33msnative
at16K, and1520.66mswarm vs2659.26msnative at32K:1.37×and1.75×warm speedups.
Paired bootstrap95%mean savings are291.10–301.56ms and1132.21–1144.27ms.
Derived source-inclusive means are1493.38ms and3324.72ms, slower than native.
Each derived cold sample adds one measured source-prefill time to a warm sample;
independently repeated cold end-to-end trials remain required for stronger timing
claims. Full-answer and peak allocated/reserved memory are retained in rawrows.

Source and mapper are on Lily GPU0; receiver is onGPU1. Both are H100s connected
byNV18according to nvidia-smi. CUDA peer access is available; local Tensor.to
copy cost is included in translation. LMs/transferred KV areBF16, mapperFP32.
Warm timing includes tokenization/alignment,translation,devicecopy,receiverquery
and firsttoken; no network transfer is measured. The source accuracy baseline
uses reconstructed augmented Qwen cache; a separate full-prompt Qwen comparison
would strengthen its validation before final reporting.

Evidence:dev-joint128-controls-audit.json (Wilson and paired intervals),
dev-joint128-controls-independent-verification.json,
transfer-lily-snapshot-20261014T025305556210Z.json (allcases,rawIDs,traces,timing),
train-v004-lily-completion-audit.json, and lily-gpu-topology-20261014T0253.txt.
The next run evaluates native natural-document headroom on24DEVcases perbudget.
The frozen natural bundle retains all truncation risks and actual lengths; no
case selection is based on native outcomes. Overall campaign remains incomplete.
