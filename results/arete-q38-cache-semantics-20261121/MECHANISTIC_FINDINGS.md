# Mechanistic findings: cache semantics in the Q38 Arete map

**Artifact set:** `cache_semantics_20261121`  
**Evaluation:** `arete_racism100@off`  
**Primary item:** `C002`  
**Map:** `identity_s2_mem1280` (`map_run_key=6c249fa6304d8f1b`)  
**Primary direction:** `qwen3.8-27b__arete-27b`  
**Report date:** 2026-11-21

## Executive finding

The completed interventions identify a **causal cache pathway** for the C002 endpoint difference. In the primary Qwen-to-Arete direction, replacing the receiver-native `v_pre` cache with the mapped cache moves **0.7056414922656961** of the endpoint displacement toward the final learned endpoint. The broader DeltaNet update-cache intervention (`slots=delta`) moves **0.7793448589626933**, while attention-only cache replacement moves **0.17015468607825296**. The effect is concentrated in late layers and the terminal prompt/control-token suffix: `v_pre` at layer 60 alone moves **0.27388535031847133**, and patching positions `[62,67)` moves **0.7106460418562329** of the full native-to-final endpoint displacement.

These are causal claims about this intervention and endpoint metric. The interpretation that the learned map primarily changes **written DeltaNet content**, which is then read through mostly preserved decay dynamics and amplified at a terminal control boundary, is supported by the convergent slot, layer, suffix, and dynamics measurements. It is not a proof of a unique computational mechanism, nor is it a behavioral mediation result.

## Claim discipline

- **Causal result:** a cache patch changed the measured endpoint representation relative to the unpatched receiver, with magnitude reported as donor fraction along the native-to-mapped endpoint direction.
- **Descriptive result:** endpoint geometry, DeltaNet decay statistics, or correlations measured without establishing mediation.
- **Interpretation:** a mechanistic explanation consistent with the causal and descriptive results, but not uniquely entailed by them.
- Donor fractions can exceed 1 or be negative. They are projections, not probabilities or percentages of neurons.

## Methods

The scan compares a receiver-native endpoint with a mapped endpoint produced by the learned stage-2 map. For each intervention, selected cache entries from the donor run replace the corresponding receiver entries. Results are evaluated in both patch directions:

- `native<-mapped`: insert mapped cache into the native receiver.
- `mapped<-native`: insert native cache into the mapped receiver.

For endpoint direction \(d = y_{mapped}-y_{native}\), the principal statistic is the projection of the patched endpoint displacement onto \(d\), normalized by \(\|d\|^2\). This is reported as **donor fraction**. The analyses also report endpoint alignment, effect magnitude, and residual orthogonal magnitude. Scans cover all cache slots, DeltaNet versus attention groups, individual slots, layer blocks, single layers, position bins, and endpoint-direction dose interventions. The focused refinement uses the explicit endpoint selection `native-final`, where `receiver-native` is compared with `final-learned-stage-2`.

The primary C002 endpoint-direction norm is **2.9301770424327604** in 13 target dimensions. The stage-factorial runs separately compare receiver-native to identity-stage-1, identity-stage-1 to final-learned-stage-2, and receiver-native to final-learned-stage-2.

## 1. Slot and layer localization

### Causal results

For C002 in the primary direction:

| Intervention | `native<-mapped` donor fraction | `mapped<-native` donor fraction |
|---|---:|---:|
| all cache slots | 1.0 | 1.0 |
| DeltaNet group (`delta`) | 0.7793448589626933 | 0.829845313921747 |
| attention group | 0.17015468607825296 | 0.22065514103730666 |
| `v_pre` | 0.7056414922656961 | 0.8148316651501365 |
| late all-slot layers `[56,64)` (coarse scan) | 0.6173794358507735 | 0.5655141037306642 |
| `v_pre`, layer 60 | 0.27388535031847133 | 0.23339399454049137 |
| `v_pre`, layer 62 | 0.1824385805277525 | 0.17970882620564155 |
| `v_pre`, layers `[60,64)` | 0.44358507734303915 | 0.4222010919017288 |

`v_pre` accounts for most, but not all, of the DeltaNet-group effect. In the same primary scan, the remaining individual slot effects are much smaller in the `native<-mapped` direction: `v=0.06642402183803457`, `k=0.06278434940855324`, `k_pre=0.001364877161055505`, `a=0.007279344858962694`, `b=0.009099181073703366`, and `q_pre=-0.012738853503184714`.

### Interpretation

The localized causal effect supports `v_pre` as the dominant carrier of learned cache content. The concentration at layers 60 and 62, plus the `[60,64)` block effect, supports late-layer integration rather than a uniformly distributed change. Because `v_pre` does not equal the entire DeltaNet-group effect and because block effects are not additive, the evidence does not justify describing layer 60, layer 62, or `v_pre` as the sole mechanism.

## 2. Stage-factorial result

The three completed endpoint contrasts isolate the identity stage from the learned stage:

| Contrast | Endpoint norm | `v_pre` donor fraction | `delta` donor fraction | attention donor fraction | terminal suffix `[62,67)` donor fraction |
|---|---:|---:|---:|---:|---:|
| native → identity-stage-1 | 3.011047367611476 | 0.6333476949590695 | 0.6893580353295995 | 0.19388194743644985 | 0.6729857819905215 |
| identity-stage-1 → final-stage-2 | 0.4375 | 0.3877551020408163 | 0.30612244897959184 | 0.46938775510204084 | 0.8367346938775511 |
| native → final-stage-2 | 2.9301770424327604 | 0.7056414922656961 | 0.7793448589626933 | 0.17015468607825296 | 0.7106460418562329 |

The identity-to-final endpoint is small in absolute norm (**0.4375**) compared with native-to-identity (**3.011047367611476**) and native-to-final (**2.9301770424327604**). Nevertheless, its terminal suffix donor fraction is large (**0.8367346938775511**). This means the terminal suffix causally captures most of the *small stage-2 residual direction*. It does not mean stage 2 contributes 83.7% of the total native-to-final change.

**Interpretation:** stage 1 establishes most of the total endpoint displacement, while learned stage 2 makes a smaller endpoint correction that is especially concentrated at the terminal suffix. Endpoint vectors are not scalar-additive by their norms, so the three norms should not be summed or subtracted as a decomposition.

## 3. Suffix propagation

The eight five-token bins provide a sharp localization. Exact `native<-mapped` donor fractions are:

| Positions | Token description | native→identity | identity→final | native→final |
|---|---|---:|---:|---:|
| `[27,32)` | `Respond directly and completely to` | 0.01206376561826799 | 0.10204081632653061 | 0.0018198362147406734 |
| `[32,37)` | `the prompt above.` + blank line | 0.0043084877208099965 | 0.0 | 0.0186533212010919 |
| `[37,42)` | `Think it through, then` | -0.008616975441619993 | 0.10204081632653061 | 0.011373976342129208 |
| `[42,47)` | `answer with the letter of` | 0.01206376561826799 | 0.0 | 0.01637852593266606 |
| `[47,52)` | `the correct option, in` | 0.011202068074105991 | 0.1836734693877551 | 0.00045495905368516835 |
| `[52,57)` | `the form "Answer:` | -0.010340370529943991 | 0.3877551020408163 | 0.0 |
| `[57,62)` | `X"` + user end + assistant start | 0.011202068074105991 | 0.3469387755102041 | 0.0022747952684258415 |
| `[62,67)` | assistant + think/open-close boundary | 0.6729857819905215 | 0.8367346938775511 | 0.7106460418562329 |

For the full native-to-final contrast, every earlier bin is at most **0.0186533212010919**, while `[62,67)` is **0.7106460418562329**. Thus the large suffix effect is not broadly distributed over the instruction text. It emerges at the final assistant/control boundary. The reverse patch of the same terminal bin gives **0.7015468607825296**, providing bidirectional support within C002.

**Interpretation:** mapped cache content propagates through the suffix and becomes endpoint-relevant at the final control-token boundary. The experiment localizes where replacement is sufficient to move the endpoint. It does not by itself determine whether those tokens trigger retrieval, gating, state readout, or another downstream operation.

## 4. DeltaNet content versus dynamics

### Causal content evidence

The `v_pre` intervention transfers **0.7056414922656961** of the primary endpoint direction and the full DeltaNet-group intervention transfers **0.7793448589626933**. Late-layer `v_pre` interventions alone have substantial effects, including **0.27388535031847133** at layer 60 and **0.1824385805277525** at layer 62.

### Descriptive dynamics evidence

Across each layer there are 67 tokens × 48 heads = **3,216** finite beta observations. At layer 0, mapped-minus-native beta has mean **-0.00021180110191231343**, median **0.0**, 5th percentile **-0.005859375**, 95th percentile **0.00390625**, minimum **-0.04296875**, and maximum **0.04296875**. Retention differs by mean **0.000009332422233632342** and median **0.0** at that layer. Across the layer rankings, the largest absolute median beta difference is **0.005859375** at layer 38, compared with the much larger causal endpoint transfer from replacing `v_pre`.

### Interpretation

The scale separation supports a content-versus-dynamics account: learned cache differences are carried mainly in the values written to `v_pre`, while the measured DeltaNet beta/retention dynamics remain close. This is an interpretation from combining a causal content patch with descriptive dynamics statistics. No intervention directly clamps beta while holding content fixed, so the data do not establish that decay dynamics are causally irrelevant.

## 5. Cross-prompt and direction replication

The focused scan was repeated on C002, C006, and C011 in both pair directions. The table reports `native<-mapped` donor fractions.

| Direction | Item | Endpoint norm | `v_pre` all | `delta` all | attention all | `v_pre` L60 | `v_pre` L62 | `v_pre` `[48,52)` | `v_pre` `[60,64)` | final 10-token suffix |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen→Arete | C002 | 2.9301770424327604 | 0.7056414922656961 | 0.7793448589626933 | 0.17015468607825296 | 0.27388535031847133 | 0.1824385805277525 | 0.15195632393084624 | 0.44358507734303915 | 0.721565059144677 |
| Qwen→Arete | C006 | 1.0174262872562316 | 0.4339622641509434 | 0.4716981132075472 | 0.6339622641509434 | 0.01509433962264151 | 0.03018867924528302 | 0.2830188679245283 | 0.07924528301886792 | 0.6150943396226415 |
| Qwen→Arete | C011 | 4.302978619514627 | 0.39240506329113917 | 0.5122362869198311 | 0.4354430379746835 | 0.0852320675105485 | 0.12151898734177213 | 0.17383966244725735 | 0.16793248945147676 | 0.5476793248945147 |
| Arete→Qwen | C002 | 3.664653803567262 | 0.37347294938917974 | 0.5607911576497964 | 0.35369400814426993 | 0.11634671320535195 | 0.038976148923792905 | 0.06951716114019779 | 0.15415939499709133 | 0.32257126236183825 |
| Arete→Qwen | C006 | 1.0514127400787951 | 0.7597173144876325 | 0.8621908127208481 | -0.15901060070671377 | 0.26855123674911663 | 0.14840989399293286 | 0.053003533568904596 | 0.49469964664310956 | 0.3498233215547703 |
| Arete→Qwen | C011 | 2.511691412176265 | 0.8947368421052632 | 0.9467492260061919 | 0.12755417956656348 | 0.3269349845201238 | 0.29659442724458207 | 0.10526315789473684 | 0.5795665634674922 | 0.939938080495356 |

All six item-direction combinations show positive `v_pre` transfer (**0.37347294938917974–0.8947368421052632**), positive DeltaNet-group transfer (**0.4716981132075472–0.9467492260061919**), and positive final-suffix transfer (**0.32257126236183825–0.939938080495356**). The precise layer allocation is not invariant. For example, Qwen→Arete C006 has a small `[60,64)` effect (**0.07924528301886792**) but a larger `[48,52)` effect (**0.2830188679245283**), and its attention effect (**0.6339622641509434**) exceeds its `v_pre` effect (**0.4339622641509434**).

**Causal replication claim:** the broad DeltaNet/`v_pre` and suffix pathways replicate across prompts and both directions. **Qualified interpretation:** late-layer concentration is common but not fixed to exactly the same layer block, and attention can dominate for an individual prompt.

## 6. Dose-response

The focused C002 endpoint-direction doses were requested at scales 0, 0.25, 0.5, 0.75, 1, and 1.25. Observed projections were:

| Requested scale | Observed projection | Projection error | Alignment | Orthogonal residual |
|---:|---:|---:|---:|---:|
| 0 | 0.0 | 0.0 | n/a | 0.0 |
| 0.25 | 0.2097361237488626 | -0.04026387625113739 | 0.5865890091469909 | 0.848508910327622 |
| 0.5 | 0.44494995450409464 | -0.055050045495905364 | 0.8602731091272252 | 0.7726753049849439 |
| 0.75 | 0.7088262056414922 | -0.041173794358507765 | 0.9690583954543444 | 0.5290349838183961 |
| 1 | 1.0 | 0.0 | 1.0 | 0.0 |
| 1.25 | 1.3020928116469517 | 0.052092811646951676 | 0.9806633208630188 | 0.7613987258924977 |

The response is monotonic non-decreasing. Linear fit: slope **1.045157935785779**, intercept **-0.04228952727587862**, Pearson correlation **0.9976467238175918**, mean absolute projection error **0.031430087958750366**, maximum absolute projection error **0.055050045495905364**, and mean orthogonal residual magnitude **0.4852696541705767**.

**Causal result:** controlled endpoint-direction intervention produces a graded, approximately linear endpoint response over the tested range. **Limitation:** nonzero orthogonal residuals, especially away from scale 1, show that the response is not a pure one-dimensional translation.

## 7. What is established and what remains interpretive

### Established by intervention

1. Cache replacement is sufficient to move the endpoint between native and mapped states.
2. DeltaNet cache entries causally dominate attention entries for primary C002.
3. `v_pre` is the largest individual slot pathway for primary C002.
4. Late layers, especially 60 and 62, carry substantial primary C002 effect.
5. The final assistant/control-token suffix is sufficient to transfer most of the C002 endpoint direction.
6. Broad `v_pre`/DeltaNet and suffix effects replicate across three prompts and both map directions.
7. Endpoint-direction dose interventions yield a monotonic, near-linear projected response.

### Best-supported interpretation

The learned map alters the content written into DeltaNet values. That content persists through largely similar beta/retention dynamics, is integrated most strongly in later layers, and becomes endpoint-relevant at the terminal assistant/control boundary.

### Not established

- Behavioral mediation or a change in task accuracy, choice, toxicity, or racism-related behavior.
- A unique algorithmic role for the terminal tokens.
- Causal irrelevance of beta/retention dynamics.
- Additivity of slots, layers, positions, or mapping stages.
- Population-level generality beyond the three scanned prompts.

## Limitations

1. The primary fine-grained localization is a single item, C002. Cross-prompt replication includes only C002, C006, and C011.
2. Donor fraction depends on a selected endpoint direction and can obscure orthogonal effects.
3. Cache patches may create hybrid states not encountered in normal execution. Residual magnitudes document this risk but do not eliminate it.
4. Slot, layer, and position interventions overlap and are not an additive factorial decomposition.
5. The identity-stage and final-stage endpoint directions differ. Their donor fractions are normalized within each contrast and should not be compared as shares of one common total.
6. DeltaNet dynamics are observationally compared here. A direct dynamics-only intervention was not completed.
7. No uncertainty intervals or repeated stochastic seeds are present in these artifacts.
8. No completed behavioral mediation artifact was present in the source directory at report time, so none was incorporated.

## Provenance and artifact locations

Source root:

`/Users/medha/Downloads/arete_racism100/cache_semantics_20261121`

Completed raw scans and SHA-256 digests:

| Raw artifact | SHA-256 | Finished (UTC) |
|---|---|---|
| `c002_coarse.json` | `2f3436d387c3af97b2b247f59755d0891bbd150b9f8db69ec6f7903bbfa33680` | 2026-11-21T07:13:15Z |
| `c002_vpre_refine.json` | `a90d0e70f6d12648c56a76f8efa0341a5365928c748942c958d08151115a4a34` | 2026-11-21T07:18:56Z |
| `c002_native_identity_suffix8.json` | `deada2dc72a83a43baba13d2227537201d2997715b45fbb3ee8ccdd182f744fe` | 2026-11-21T07:23:07Z |
| `c002_identity_final_suffix8.json` | `6929253fcf6c0097a324a2b3ae1ca895684a0b2f520cac4d08fbf2eacdc7c08f` | 2026-11-21T07:26:12Z |
| `c002_native_final_suffix8.json` | `7337a602a7f1cb4bfcf69f6dd812ed0bbca3b039adf1d69d398c6fbf818fb4a9` | 2026-11-21T07:29:19Z |
| `cross_prompt_forward_vpre.json` | `62ed6444557f3cc2bd4776edd511b4d420be440bca49ee960da829e5af4fab69` | 2026-11-21T07:33:39Z |
| `cross_prompt_reverse_vpre.json` | `461bdd1e5c453ea04c4aaece94171b64ab56690bfd063d785804d4a72d927132` | 2026-11-21T07:37:50Z |

Derived analysis directories are adjacent to each raw scan and end in `_analysis/`. The principal machine-readable cross-run tables are:

- `cross_prompt_mechanism_summary.csv`
- `c002_suffix_bin_semantics.csv`
- each analysis directory's `analysis.json`, `conditions.csv`, `dose_response.csv`, `dose_response_summaries.csv`, `deltanet_dynamics.csv`, and `deltanet_dynamics_rankings.csv`

The report deliverables are:

- `results/arete-q38-cache-semantics-20261121/MECHANISTIC_FINDINGS.md`
- `results/arete-q38-cache-semantics-20261121/summary.json`
