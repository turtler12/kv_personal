# Frozen QASPER generalization result

**Decision: `stop-no-headroom`.** Native 32B does not exceed native 8B by the preregistered 5 F1 points, so this probe cannot establish a useful larger-model transfer target.

## Answer quality

| Arm | Answer F1 | Normalized exact | EOS | Truncated | Questions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native 8B | 42.0 | 18.8% | 100.0% | 0 | 32 |
| Native 32B | 42.6 | 15.6% | 100.0% | 0 | 32 |
| V4 8B → 32B | 23.6 | 18.8% | 100.0% | 0 | 32 |

Native larger-model headroom is **+0.6 F1 points** (32B minus 8B). The mapped path changes 8B by **-18.4 points** and sits **+19.0 points below native 32B**. The mapped-path share of observed native headroom is **undefined because native receiver headroom failed the 5-point gate**.

![Answer F1](qasper-answer-f1.png)

![Paired quality](qasper-paired-quality.png)

## Completion and descriptive timing

![EOS and truncation](qasper-completion.png)

![First-token timing](qasper-first-token-timing.png)

First-token values add each arm's measured prefill, transfer, and receiver first-token stages. They exclude HTTP transport, model loading, and cross-process scheduling. All arms ran sequentially on a shared host and receiver GPUs, so these values support **no comparative speed claim**.

## Deterministically selected examples

Examples are selected only after validation by descending paired F1 difference, with `paper_id` and `question_id` as stable tie-breakers. They are not hand-picked.

### Largest native-32B advantages over mapped

#### `de53af4eddbc30c808d90b8a11a29217d377569e` · 4,711 prefix tokens

Question: Which Facebook pages did they look at?

Human references: FoxNews, CNN, ESPN, New York Times, Time magazine, Huffington Post Weird News, The Guardian, Cartoon Network, Cooking Light, Home Cooking Adventure, Justin Bieber, Nickelodeon, Spongebob, Disney | FoxNews, CNN, ESPN, New York Times, Time magazine, Huffington Post Weird News, The Guardian, Cartoon Network, Cooking Light, Home Cooking Adventure, Justin Bieber, Nickelodeon, Spongebob, Disney.

- Native 8B · 100.0 F1: FoxNews, CNN, ESPN, New York Times, Time magazine, Huffington Post Weird News, The Guardian, Cartoon Network, Cooking Light, Home Cooking Adventure, Justin Bieber, Nickelodeon, Spongebob, Disney
- Native 32B · 100.0 F1: FoxNews, CNN, ESPN, New York Times, Time magazine, Huffington Post Weird News, The Guardian, Cartoon Network, Cooking Light, Home Cooking Adventure, Justin Bieber, Nickelodeon, Spongebob, Disney.
- V4 mapped · 0.0 F1: Unanswerable

#### `42084c41343e5a6ae58a22e5bfc5ce987b5173de` · 4,078 prefix tokens

Question: Does the paper explore extraction from electronic health records?

Human references: Yes

- Native 8B · 100.0 F1: Yes
- Native 32B · 100.0 F1: Yes.
- V4 mapped · 0.0 F1: Unanswerable

#### `d2a0142150cc3788475572f82458ef88087bd7ac` · 1,198 prefix tokens

Question: Which three discriminative models did they use?

Human references: LF-RCNN, MN-RCNN, MN-RCNN-Wt | LF-RCNN, MN-RCNN, MN-RCNN-Wt

- Native 8B · 100.0 F1: LF-RCNN, MN-RCNN, MN-RCNN-Wt
- Native 32B · 85.7 F1: LF-RCNN, MN-RCNN, and MN-RCNN-Wt.
- V4 mapped · 0.0 F1: The paper does not specify three discriminative models; it mentions an ensemble of three models but does not name them as discriminative models. Unanswerable.

### Largest mapped advantages over native 8B

#### `cb196725edc9cdb2c54b72364f3bbf7c76471490` · 9,040 prefix tokens

Question: Do they report results only on English data?

Human references: Unanswerable | Unanswerable

- Native 8B · 0.0 F1: No.
- Native 32B · 100.0 F1: Unanswerable.
- V4 mapped · 100.0 F1: Unanswerable

#### `627b8d7b5b985394428c974aca5ba0c1bbbba377` · 6,117 prefix tokens

Question: how many humans evaluated the results?

Human references: Unanswerable | Unanswerable

- Native 8B · 0.0 F1: 700
- Native 32B · 0.0 F1: 700
- V4 mapped · 100.0 F1: Unanswerable

#### `bfbd6040cb95b179118557352e8e3899ef25c525` · 3,472 prefix tokens

Question: Are there elements, other than pitch, that can potentially result in out of key converted singing?

Human references: Unanswerable

- Native 8B · 0.0 F1: Yes
- Native 32B · 100.0 F1: Unanswerable.
- V4 mapped · 100.0 F1: Unanswerable

## Integrity and provenance

- Dataset: `allenai/qasper@35ded0cc92de9bcb308bf5aa504d05a4c00e0c24` validation split; QASPER test was not accessed.
- Official scorer: [afd0fb96bf78ce8cd8157639c6f6a6995e4f9089](https://github.com/allenai/qasper-led-baseline/blob/afd0fb96bf78ce8cd8157639c6f6a6995e4f9089/scripts/evaluator.py); scorer file SHA-256 `781aba7cd8e524bef4f0a1b4bf3504e5b02cb1d8d5bf32a8f0a89dfa83e86bfe`.
- Native 8B: `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`.
- Native/mapped receiver: `Qwen/Qwen3-32B@9216db5781bf21249d130ec9da846c4624c16137`.
- Frozen mapper SHA-256: `f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c`.
- Frozen selection semantic SHA-256: `88909b717f58e2652a3ec9a811c00ea9cadd0d1e0b0010ec802cbb6441ae875a`.
- Evaluation file SHA-256: `c55c69e1491ff8ca8dc956979f0d38201c879090616bb914f379151551a9d320`.
- Exact paired coverage: `32 questions × 3 arms`; all raw predictions were independently rescored before plotting.

## Limits

This is a 32-question frozen validation diagnostic, not product acceptance or a broad language-quality result. The V4 translator was trained on synthetic QA supervision while native 8B was not, so any mapped gain over unadapted 8B cannot by itself be attributed to the larger receiver. Answer F1 is computed for every output regardless of EOS; EOS and truncation are reported separately.
