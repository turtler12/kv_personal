# Phase-two draft: cache semantics generalization

**Status:** Superseded by the integrated `MECHANISTIC_FINDINGS.md`. This intermediate draft is retained for provenance and covers only the content/dynamics, stage, and initial 32-token trajectory analyses.

**Artifact root:** `/Users/medha/Downloads/arete_racism100/cache_semantics_phase2_20261121`  
**Evaluation:** `arete_racism100@off`  
**Map:** `identity_s2_mem1280` (`map_run_key=6c249fa6304d8f1b`)  
**Directions:** forward `qwen3.8-27b__arete-27b`; reverse `arete-27b__qwen3.8-27b`  
**Items:** `C002`, `C006`, `C011`  
**Report date:** 2026-11-21

## Scope and claim discipline

This draft covers three completed phase-two tests:

1. factorial interventions that separate DeltaNet cache content from dynamics;
2. shared-token attribution of the native-to-final endpoint displacement to identity stage 1 versus learned stage 2;
3. teacher-forced shared-continuation trajectories over up to 32 decode steps.

A projection fraction is a signed geometric projection onto the full endpoint-change vector, not a probability or a percentage of neurons. It can exceed 1 or be negative. A causal claim here means that a specified cache replacement changed the measured endpoint or continuation distribution. Mechanistic descriptions remain interpretations because the interventions do not establish a unique implementation.

## Findings

### 1. Content carries the principal endpoint effect; dynamics usually contributes a smaller correction

Across both model directions, all three items, both receiver bases, and both content definitions, the combined whole-cache intervention projects substantially onto the full endpoint change. The full-content version spans `0.5102795102795102` to `0.8009441384736428` in the forward direction and `0.5437956204379562` to `1.0308270676691729` in reverse. The stricter core-content version spans `0.39501039501039503` to `0.7887490165224232` forward and `0.4129301355578728` to `1.2079646017699115` reverse.

The isolated dynamics projections are much smaller than the corresponding content projections in every whole-cache contrast. They range from `0.014162077104642014` to `0.06352506352506353` forward. In reverse they range from `-0.084070796460177` to `0.03388946819603754`, including opposing contributions for C006 and C011. Thus the generalized result is not that dynamics is absent. It is that endpoint transfer is predominantly carried by replaced content, while dynamics is smaller, item-dependent, and sometimes counter-aligned.

Interactions are nonzero, so content and dynamics are not exactly additive. The interaction norm divided by the observed combined-effect norm ranges from `0.07223151185146152` to `0.4890096469218258` forward and from `0.08084520834544434` to `0.33588764910385266` reverse. C006 is the clearest qualification: its ratios are the largest or among the largest in both directions, showing that a content-dominant account does not justify treating dynamics as independently negligible for every item.

#### Exact whole-cache factorial table

`Combined projection` is the combined intervention's projection fraction on the full endpoint change. `Interaction / combined` is the interaction norm divided by the combined-effect norm.

| Model direction | Item | Family | Receiver base | Combined projection | Interaction norm | Interaction / combined |
|---|---|---|---|---:|---:|---:|
| forward | C002 | content_dynamics | mapped | 0.8009441384736428 | 0.3423265984407288 | 0.13048412430995313 |
| forward | C002 | content_dynamics | native | 0.6715184893784422 | 0.25 | 0.1107273064716533 |
| forward | C002 | core_content_dynamics | mapped | 0.7887490165224232 | 0.1875 | 0.07223151185146152 |
| forward | C002 | core_content_dynamics | native | 0.6235247836349331 | 0.21650635094610965 | 0.10029294894314182 |
| forward | C006 | content_dynamics | mapped | 0.6483516483516484 | 0.1767766952966369 | 0.2250175801852048 |
| forward | C006 | content_dynamics | native | 0.6263736263736264 | 0.3590351654086268 | 0.4890096469218258 |
| forward | C006 | core_content_dynamics | mapped | 0.5604395604395604 | 0.19764235376052372 | 0.2762894819977688 |
| forward | C006 | core_content_dynamics | native | 0.6263736263736264 | 0.2651650429449553 | 0.35112344158839165 |
| forward | C011 | content_dynamics | mapped | 0.5754215754215755 | 0.3590351654086268 | 0.1375179071433982 |
| forward | C011 | content_dynamics | native | 0.5102795102795102 | 0.31868871959954903 | 0.13564868658142917 |
| forward | C011 | core_content_dynamics | mapped | 0.4802494802494803 | 0.23385358667337133 | 0.10924838152647919 |
| forward | C011 | core_content_dynamics | native | 0.39501039501039503 | 0.3423265984407288 | 0.1759538357694467 |
| reverse | C002 | content_dynamics | mapped | 0.6058394160583942 | 0.22534695471649932 | 0.09067879518535843 |
| reverse | C002 | content_dynamics | native | 0.5437956204379562 | 0.1875 | 0.08475117328217649 |
| reverse | C002 | core_content_dynamics | mapped | 0.48435870698644423 | 0.2795084971874737 | 0.13627216199782607 |
| reverse | C002 | core_content_dynamics | native | 0.4129301355578728 | 0.15309310892394862 | 0.08446516354424752 |
| reverse | C006 | content_dynamics | mapped | 0.9070796460176991 | 0.29315098498896436 | 0.33588764910385266 |
| reverse | C006 | content_dynamics | native | 0.9867256637168141 | 0.31868871959954903 | 0.3340478750607733 |
| reverse | C006 | core_content_dynamics | mapped | 1.0353982300884956 | 0.3247595264191645 | 0.3216337604513385 |
| reverse | C006 | core_content_dynamics | native | 1.2079646017699115 | 0.22534695471649932 | 0.1884651842730113 |
| reverse | C011 | content_dynamics | mapped | 0.9240601503759398 | 0.19764235376052372 | 0.0926482109224159 |
| reverse | C011 | content_dynamics | native | 1.0308270676691729 | 0.19764235376052372 | 0.08084520834544434 |
| reverse | C011 | core_content_dynamics | mapped | 0.837593984962406 | 0.23385358667337133 | 0.12001371663718259 |
| reverse | C011 | core_content_dynamics | native | 0.8661654135338346 | 0.2576941016011038 | 0.12598815766974242 |

### 2. Stage 1 generalizes as the dominant source of the full endpoint displacement

On the exact 12 target tokens shared across each item's three stage scans, identity stage 1 accounts for at least `0.9725274725274725` of the full native-to-final projection in five of six direction-item cases. The remaining case, forward C006, has a stage-1 projection of `1.1025641025641026` and a stage-2 projection of `-0.10256410256410256`, indicating that stage 2 partially reverses stage 1 along the full-change direction.

Stage 1 is also closely aligned with the full change: cosine values range from `0.9341235852856262` to `0.9936188000951057`. Stage 2 has much smaller norms and weak or opposing alignment. Its projection fraction ranges from `-0.10256410256410256` to `0.027472527472527472`; its cosine with the full change ranges from `-0.44912645644402055` to `0.17392331807984004`.

This supports a generalized attribution in which the identity stage establishes nearly all of the measured endpoint displacement, while learned stage 2 makes a smaller residual correction. The result does not imply that stage 2 is behaviorally irrelevant, because a small residual vector may affect a decision boundary or a localized token subset. It also does not make vector norms additive.

#### Exact shared-token stage attribution

| Direction | Item | Shared tokens | Stage 1 norm | Stage 2 norm | Full norm | Stage 1 projection | Stage 2 projection | Stage 1 cosine | Stage 2 cosine | Stage 1 vs stage 2 cosine |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| forward | C002 | 12 | 2.580727852757822 | 0.4841229182759271 | 2.57769882841266 | 0.9835390946502057 | 0.01646090534979424 | 0.9823847056436584 | 0.0876456264162906 | -0.10004886391691559 |
| forward | C006 | 12 | 1.174268389253496 | 0.30618621784789724 | 1.032669477616144 | 1.1025641025641026 | -0.10256410256410256 | 0.9696116375550258 | -0.34591634777518065 | -0.5649504645403214 |
| forward | C011 | 12 | 3.8349747391606113 | 0.4841229182759271 | 3.5930705879512024 | 1.0605143721633887 | -0.060514372163388806 | 0.9936188000951057 | -0.44912645644402055 | -0.5470351493514294 |
| reverse | C002 | 12 | 3.7228181529588578 | 0.649519052838329 | 3.770775782249589 | 0.9725274725274725 | 0.027472527472527472 | 0.9850556461008864 | 0.15949145882311513 | -0.012923683203336018 |
| reverse | C006 | 12 | 1.0058423087144426 | 0.3590351654086268 | 0.9395810236483068 | 1.0 | 0.0 | 0.9341235852856262 | 0.0 | -0.35694975474585694 |
| reverse | C011 | 12 | 2.1405679736929635 | 0.33071891388307384 | 2.1731673313392137 | 0.9735318444995864 | 0.026468155500413565 | 0.9883580556589092 | 0.17392331807984004 | 0.022071506117436735 |

### 3. Shared-continuation trajectories preserve the content-versus-dynamics distinction

Under teacher-forced shared continuations, replacing content makes a patched native receiver closer to the mapped state at step 0, while replacing dynamics alone generally leaves it near native. Conversely, on a mapped receiver, replacing dynamics with native dynamics generally leaves the trajectory near mapped, while replacing content moves it toward native. This reciprocal pattern holds across both model directions and all three items at step 0.

For example, forward C002 relative to native has step-0 JS divergence `0.030274284619415344` after full-content replacement but only `0.0003530714688260688` after dynamics replacement. Relative to mapped, the same two conditions give `0.007100153733781008` and `0.06397752654103367`. Reverse C002 shows the same contrast: relative to native, `0.035448879180381115` versus `0.000016792445348717103`; relative to mapped, `0.005793773799747633` versus `0.062402590940307215`.

Persistence is not uniform. Several effects collapse at step 1, while reverse C011 on the mapped reference does not cross the 50% step-0 threshold until step 10 for both full-content and full-dynamics. Reverse C006 also has unequal continuation lengths: its native-reference trajectory contains only 5 shared steps, while the mapped-reference trajectory contains 32. Therefore cross-item persistence fractions are descriptive and should not be read as directly exchangeable estimates of a common decay constant.

#### Exact shared-continuation summaries

Collapse and recovery use 50% of the absolute step-0 JS effect. JS is reference-relative. Logprob effect is condition minus reference.

| Direction | Item | Reference | Condition | Steps | JS step 0 | JS mean | JS max | Persistence fraction | Collapse step | Recovery step | Mean logprob effect |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| forward | C002 | native | full-content | 32 | 0.030274284619415344 | 0.0025659584988663377 | 0.030274284619415344 | 0.03125 | 1 | none | -0.042246934095037485 |
| forward | C002 | native | full-dynamics | 32 | 0.0003530714688260688 | 0.00012829281413838682 | 0.0009401422636249758 | 0.25 | 1 | 11 | 0.0002829370147292398 |
| forward | C002 | mapped | full-content | 32 | 0.007100153733781008 | 0.003364015745142614 | 0.06186341421121064 | 0.1875 | 1 | 3 | -0.007471756971128176 |
| forward | C002 | mapped | full-dynamics | 32 | 0.06397752654103367 | 0.00909447351474103 | 0.11433620496001183 | 0.0625 | 1 | 16 | -0.01049406593749525 |
| forward | C006 | native | full-content | 32 | 0.001911670656440307 | 0.0012733751857944226 | 0.01190518168319943 | 0.40625 | 1 | 2 | -0.009023148334387585 |
| forward | C006 | native | full-dynamics | 32 | 0.0004866791321142237 | 0.00014591069181347694 | 0.000498491481111463 | 0.25 | 1 | 9 | 2.027858364233496e-05 |
| forward | C006 | mapped | full-content | 32 | 0.0020218991763920786 | 0.001568148401608884 | 0.016584841212969447 | 0.34375 | 1 | 2 | 0.004378103755620203 |
| forward | C006 | mapped | full-dynamics | 32 | 0.006201262726143511 | 0.0040313876818176145 | 0.042987480982322746 | 0.4375 | 1 | 2 | -0.011372603912236214 |
| forward | C011 | native | full-content | 32 | 0.012155298776556455 | 0.0016901927777104007 | 0.012155298776556455 | 0.09375 | 2 | 5 | -0.005831242630040082 |
| forward | C011 | native | full-dynamics | 32 | 0.000318325512019154 | 0.00010954369255712808 | 0.00048807056219116966 | 0.3125 | 2 | 3 | 0.0003916564049725227 |
| forward | C011 | mapped | full-content | 32 | 0.0037096301589556735 | 0.0013706288170302263 | 0.00896730925986942 | 0.28125 | 1 | 2 | -0.000328709651674774 |
| forward | C011 | mapped | full-dynamics | 32 | 0.021228887624220316 | 0.00594524174455867 | 0.0317757735595483 | 0.1875 | 1 | 2 | 0.002251080914859444 |
| reverse | C002 | native | full-content | 32 | 0.035448879180381115 | 0.001905891902932568 | 0.035448879180381115 | 0.03125 | 1 | none | -0.015957322784402633 |
| reverse | C002 | native | full-dynamics | 32 | 1.6792445348717103e-05 | 0.00014978037716496904 | 0.0004971020693287089 | 0.5625 | 7 | 11 | -0.008525582891060953 |
| reverse | C002 | mapped | full-content | 32 | 0.005793773799747633 | 0.004562908453169255 | 0.034445686005737365 | 0.375 | 6 | 11 | -0.04567211197026322 |
| reverse | C002 | mapped | full-dynamics | 32 | 0.062402590940307215 | 0.011921955883372444 | 0.09605141533040437 | 0.09375 | 2 | 11 | -0.10462631961836882 |
| reverse | C006 | native | full-content | 5 | 0.0014815626490303063 | 0.0011491907075457384 | 0.00408678850567527 | 0.4 | 1 | 2 | -0.05985551912269266 |
| reverse | C006 | native | full-dynamics | 5 | 5.041941137224015e-05 | 5.696091482414887e-05 | 0.00023028352266868727 | 0.4 | 1 | 2 | 0.001943174448991834 |
| reverse | C006 | mapped | full-content | 32 | 0.0001735038324903682 | 0.0016558937951081955 | 0.01175129903000145 | 0.78125 | 1 | 2 | -0.02574164079920882 |
| reverse | C006 | mapped | full-dynamics | 32 | 0.0016798756128738304 | 0.0035144590307241153 | 0.021738826146537236 | 0.6875 | 1 | 2 | -0.03172951967815175 |
| reverse | C011 | native | full-content | 32 | 0.009159416200186355 | 0.0017818357947689263 | 0.009159416200186355 | 0.125 | 1 | 2 | -0.0014750415436452701 |
| reverse | C011 | native | full-dynamics | 32 | 1.3805405708231749e-05 | 9.479324477227845e-05 | 0.0005115424736229085 | 0.59375 | 1 | 2 | -0.0005700461759520455 |
| reverse | C011 | mapped | full-content | 32 | 0.0006305524672264411 | 0.002950515163417396 | 0.03522509968470716 | 0.53125 | 10 | 11 | -0.008479721874944357 |
| reverse | C011 | mapped | full-dynamics | 32 | 0.011971661984058864 | 0.011668885167315606 | 0.14083633803495968 | 0.3125 | 10 | none | -0.04204500539007463 |

## Integrated interpretation

The completed phase-two evidence generalizes the earlier C002 account in three ways. First, content replacement is the principal causal carrier of the endpoint displacement across three items and both directions, while dynamics is a smaller, context-sensitive modifier. Second, identity stage 1 explains nearly all of the full shared-token endpoint direction, with learned stage 2 providing a smaller residual that can oppose stage 1. Third, the same content-versus-dynamics distinction appears at the start of shared-continuation trajectories and can remain visible later, although trajectory persistence varies sharply by item and available shared length.

The strongest defensible formulation is therefore: the learned cache map primarily changes stored content, identity-stage processing establishes most of the measured endpoint shift, and receiver dynamics governs how that content is propagated rather than independently reproducing the mapped state. This is consistent with a content-dominant causal pathway, not proof that dynamics is globally unchanged or dispensable.

## Qualifications and pending work

- The sample is three selected items, not the full evaluation set.
- Endpoint vectors use item-specific shared token sets. Each stage table row uses 12 shared tokens, but the token identities differ across items and directions.
- Whole-cache factorial results are not exactly additive. C006 has interaction-to-combined ratios as high as `0.4890096469218258`.
- Teacher-forced continuations test distributional propagation on a shared token path. They do not measure free-running behavioral divergence.
- Reverse C006 has only 5 native-reference shared steps, so its persistence metrics are not directly comparable with 32-step rows.
- Collapse uses 50% of the absolute step-0 JS effect. When step 0 is extremely small, a high persistence fraction can describe repeated tiny deviations rather than a large sustained effect.
- Layerwise generalization and deeper trajectory analyses are pending. This draft should not be promoted into the main mechanistic findings or summary until those artifacts are complete.

## Provenance

All numerical claims and exact tables were validated against the following machine-readable artifacts. SHA-256 hashes are for the local files used for this draft.

| Artifact relative to phase-two root | SHA-256 |
|---|---|
| `phase2_content_dynamics_forward_factorial_analysis/effects.csv` | `9024a0e698a222138a513f1037d97853306c72049b82280078ccdd93d994969f` |
| `phase2_content_dynamics_forward_factorial_analysis/interactions.csv` | `8acbc3e58f223fa70c70a713c445f937407703fc2e94baea8326d0efe36a42e3` |
| `phase2_content_dynamics_reverse_factorial_analysis/effects.csv` | `c91fc02a4b09400e3b9c1569e8b05e2ed3e975b65eb72bddc98ee326cc42cd4e` |
| `phase2_content_dynamics_reverse_factorial_analysis/interactions.csv` | `68ac6c946f327bd4c862af09a5a9bd3ad050d8fec370fc3ccdd7b1e328b5465e` |
| `phase2_stage_forward_analysis/items.csv` | `affff3a22a80fabbacff5377a50d6760c927f1000cbc219dda83120d7b55b82e` |
| `phase2_stage_reverse_analysis/items.csv` | `7a12060f5684ec02e071ccd96ee32d6cc7f40ddad257305e9ebc1ff9f7463a23` |
| `phase2_trajectory_forward_analysis/summaries.csv` | `623cdc28e316fa0cd2d14068ef1f780ffae49b32f32996163c60b0cc8c933f5e` |
| `phase2_trajectory_forward_analysis/stepwise.csv` | `5ca43b0abb12c0872c2455a3e739c2f65a3f8596ddb39367886bbaa21a0d41a8` |
| `phase2_trajectory_reverse_analysis/summaries.csv` | `a8f16b1c5f16167cc01f22b280e9a7a63e699475447df849cf58a245bdc4d4ff` |
| `phase2_trajectory_reverse_analysis/stepwise.csv` | `1f25d91a1df5d904c5bd46b38b7cadeacdce74890dc425c84ed53c02f80e8879` |

The associated `analysis.json` files provide the same structured results and metadata. Raw run JSON files and their adjacent `.sha256` files remain under the artifact root. No values in this draft were taken from `MECHANISTIC_FINDINGS.md` or `summary.json`.
