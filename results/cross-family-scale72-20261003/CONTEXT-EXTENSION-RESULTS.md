# Context extension results

## Observed result

The fixed expanded-facts step-512 mapper completed the full 8K/16K/32K context-extension protocol, but **did not meet the scientific acceptance criteria**: protocol validity passed, while 54 of 60 quality gates passed and six failed. Native Qwen answered all 64 cases at every length. Dense and sparse transfer were identical on correctness, scoring 61/64 at 8K, 60/64 at 16K, and 58/64 at 32K.

The mapper checkpoint is SHA256 `6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2`. It was trained only through 8K. This experiment trained no new parameters, selected no new checkpoint, performed no outcome-based retry, and did no final tuning. The canonical validation is SHA256 `c67986965acd053dc6749fd98811393107a5a3ce10b50114d8726243265f5ed5`.

## Quality and controls

Quality uses 64 unique cases per length; the three timing repeats do not multiply that denominator.

| Total token budget | Native | Dense transfer | Sparse transfer | Sparse gap from native |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 64/64 (100.00%) | 61/64 (95.31%) | 61/64 (95.31%) | -4.69 pp |
| 16,384 | 64/64 (100.00%) | 60/64 (93.75%) | 60/64 (93.75%) | -6.25 pp |
| 32,768 | 64/64 (100.00%) | 58/64 (90.63%) | 58/64 (90.63%) | -9.38 pp |

The six failed gates were the sparse accuracy and native-to-sparse gap gates at both 16K and 32K, plus two 32K wrong-source controls: aggregate counterfactual selection and the changed-case subgroup. At 32K, wrong-source transfer selected the counterfactual answer on 57/64 cases (89.06%), below the 90% threshold, and selected the original answer once. The corresponding counterfactual counts were 60/64 at 8K and 59/64 at 16K. Wrong-native selected the counterfactual answer on 64/64 cases at every length and never selected the original answer. Source-zero and target-zero were 0/64 throughout. No-context selected the original answer on 5/64 and the counterfactual answer on 6/64 at every length.

These controls still show strong dependence on the supplied facts, but the 32K wrong-source result missed the prespecified control threshold. Dense and sparse generated token IDs, text, termination, and observed terminal EOS were exactly equal across 576 measured pairs. Native and split-native outputs were exactly equal across 192 measured pairs. The independent CPU audit recomputed exact decoding and termination status for all measured and smoke rows, including the exact EOS ID wherever emitted. The 384 measured zero-control rows reached the decode limit without EOS; the other 2,496 measured rows emitted EOS token 151645.

The 64 fresh bases were shared across all three lengths, with one balanced question per base. More padding did not add factual records: every case remained padded eight-record synthetic recall. Because the same bases recur across lengths, the 8K, 16K, and 32K observations are dependent.

![Context-extension quality](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/context-extension-v1-layout-v2-quality.png)

## Latency and capacity

The latency figures are medians over 192 matched observations per length. Savings were computed for each matched case/repeat pair before aggregation. The 95% intervals are 5,000-sample case-cluster bootstrap intervals over 64 bases, preserving the three repeats.

| Total token budget | Native median | Dense median | Sparse median | Dense vs native paired saving (95% CI) | Sparse vs native paired saving (95% CI) | Sparse vs dense paired saving (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2,170.43 ms | 669.26 ms | 512.18 ms | 69.16% (69.12–69.19%) | 76.38% (76.35–76.41%) | 23.41% (23.35–23.52%) |
| 16,384 | 4,910.33 ms | 1,684.81 ms | 1,051.89 ms | 65.68% (65.66–65.72%) | 78.58% (78.53–78.63%) | 37.63% (37.41–37.75%) |
| 32,768 | 11,864.24 ms | 5,065.71 ms | 2,439.53 ms | 57.29% (57.25–57.31%) | 79.43% (79.35–79.47%) | 51.82% (51.66–51.90%) |

Timing covers fresh Llama source prefill and cold metadata/cache construction through the first answer logit. It excludes model loading and full-answer decoding. Terminal-token hook bookkeeping was applied uniformly. Transfer used four H100s while the native receiver occupied three, so these results do not establish equal-GPU throughput. The run preserved the preceding placement, SDPA attention, BF16 models, folded-BF16 mapper, and layer chunk size eight.

![Context-extension latency](/Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003/context-extension-v1-layout-v2-latency.png)

The length labels are total target-token budgets, not exact prefix lengths. Each budget includes the question suffix and eight reserved decode tokens. Measured suffixes were 15–16 tokens, unused budget was 0–7 tokens, and the observed ranges were:

| Total budget | Target prefix tokens | Source tokens |
| --- | ---: | ---: |
| 8,192 | 8,161–8,169 | 8,185–8,194 |
| 16,384 | 16,353–16,361 | 16,377–16,386 |
| 32,768 | 32,737–32,745 | 32,761–32,770 |

Peak GPU memory was recorded outside the timed interval. Maximum allocated memory on devices 0–3 was 58.20, 57.29, 54.47, and 55.04 GiB; maximum reserved memory was 74.62, 61.59, 58.79, and 59.47 GiB. The 32K target budget remained within Qwen's unchanged 32,768-position limit without RoPE scaling; the Llama source limit was 131,072 positions.

## Scope and evidence

This is synthetic eight-record recall. The new 8K point controls for fresh data and the total-budget definition; it is not a direct replacement for the preceding final's 8K result. The mapper was trained through 8K, so 16K and 32K measure context extrapolation. They do not establish general-language capability.

Generation used the prespecified seed `202610067`. The exclusion audit found no overlap between the 128 measured original/counterfactual identities and the 2,196-identity exclusion union covering historical data, expanded training, and the consumed final. The complete four-stage graph delivered all 28 artifacts. The independent CPU proof checked 2,925 rows: 2,880 measured rows plus 45 separately labeled smoke rows. No private input cases, input token arrays, checkpoints, tensors, or logs are included in the local delivery.

Root visually inspected both final PNGs and both Poppler-rendered PDFs. Layout v2 splits an overflowing footnote into two lines; the earlier figure files remain preserved. An independent review verified that this presentation repair changed no metrics or scientific logic. The original 1K–8K report and artifacts remain unchanged.

Artifacts:

- [Canonical independent validation](remote-evidence/context-extension-v1/independent-context-extension-validation.json)
- [Independent CPU proof](remote-evidence/context-extension-v1/audit/CPU-proof.json)
- [Transfer receipt](remote-evidence/context-extension-v1-transfer-1791341031191347000.json)
- [Complete raw JSON](context-extension-v1-raw.json) · [Raw delivery check](context-extension-v1-raw-delivery-check.json)
- [Independent delivery review](remote-evidence/independent-context-extension-delivery-review-v1.json)
- [Visual review](context-extension-v1-layout-v2-visual-review.json) · [Layout-only source review](remote-evidence/context-extension-layout-v2-review.json)
- [Plot data JSON](context-extension-v1-layout-v2-plot-data.json) · [Figure manifest](context-extension-v1-layout-v2-figure-manifest.json)
- Quality: [PNG](context-extension-v1-layout-v2-quality.png) · [PDF](context-extension-v1-layout-v2-quality.pdf)
- Latency: [PNG](context-extension-v1-layout-v2-latency.png) · [PDF](context-extension-v1-layout-v2-latency.pdf)
