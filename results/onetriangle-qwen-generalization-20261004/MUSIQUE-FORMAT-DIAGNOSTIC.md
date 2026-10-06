# MuSiQue post-hoc answer-format diagnostic

**Status:** complete post-hoc diagnostic over the frozen 128-row native and 64-row no-context artifacts. The original MuSiQue metric, receiver-headroom gate, cases, and outputs remain unchanged.

Exact contiguous reference-span presence below uses the official MuSiQue normalization and checks literal normalized token spans. It is a string-format diagnostic only. It is not semantic accuracy, correctness, or an acceptance criterion.

## Overall format results

| Arm | Rows | Normalized tokens median | Mean | Full-answer F1 | Full-answer EM | Span present | Present, not exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `source_native` | 64 | 2 | 10.5625 | 0.4788 | 26.0 | 34 | 8 |
| `target_native` | 64 | 29 | 29.7188 | 0.2643 | 9.0 | 45 | 36 |
| `target_native_no_context` | 64 | 15.5 | 19.0000 | 0.1398 | 2.0 | 6 | 4 |

## By hop

### `source_native`

| Hops | Rows | Median tokens | Mean tokens | Mean F1 | EM count | Span present | Present, not exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 22 | 2 | 8.5455 | 0.5195 | 11.0 | 12 | 1 |
| 3 | 21 | 2 | 12.1905 | 0.5190 | 9.0 | 13 | 4 |
| 4 | 21 | 2 | 11.0476 | 0.3961 | 6.0 | 9 | 3 |

### `target_native`

| Hops | Rows | Median tokens | Mean tokens | Mean F1 | EM count | Span present | Present, not exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 22 | 14.5 | 21.1364 | 0.3246 | 3.0 | 18 | 15 |
| 3 | 21 | 36 | 34.9048 | 0.1809 | 2.0 | 13 | 11 |
| 4 | 21 | 30 | 33.5238 | 0.2846 | 4.0 | 14 | 10 |

### `target_native_no_context`

| Hops | Rows | Median tokens | Mean tokens | Mean F1 | EM count | Span present | Present, not exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 22 | 11.5 | 17.8182 | 0.1581 | 0.0 | 3 | 3 |
| 3 | 21 | 21 | 22.8095 | 0.0305 | 0.0 | 1 | 1 |
| 4 | 21 | 6 | 16.4286 | 0.2300 | 2.0 | 2 | 0 |

## Fixed illustrative cases

These are the first four cases in frozen selection order. They were not selected by score or output. References and final answers are reproduced verbatim for auditability.

### 1. `2hop__203955_25719` (2-hop)

**Question**

```text
At the end of which year did the tribes from where the Michelsberg culture is from invade the Roman Empire?
```

**References**

```json
[
  "406"
]
```

**source_native final answer**

```text
The provided passages do not mention the invasion of the Roman Empire by tribes associated with the Michelsberg culture. The Michelsberg culture is part of the Neolithic period (around 4500–4000 BCE), long before the Roman Empire existed. No specific year or invasion related to this culture is detailed in the text. 

**Answer:** The information is not present in the provided passages.
```

**target_native final answer**

```text
The tribes associated with the region of the Michelsberg culture (Central Europe) invaded the Roman Empire during the Migration Period. Specifically, the Alans, Vandals, and Suevi crossed into Gaul in **406 AD**, marking a significant invasion. 

**Answer:** 406 AD.
```

**target_native_no_context final answer**

```text
The question contains a historical inaccuracy. The Michelsberg culture (c. 5000–4000 BCE) predates the Roman Empire by millennia and was a Neolithic farming society, not an invading force. Tribes from Central Europe associated with the Roman Empire's decline (e.g., the Visigoths, Vandals) invaded during the 4th–5th centuries CE, but they are unrelated to the Michelsberg culture. If the query intends to reference the end of the Western Roman Empire, the correct year is **476 CE**.
```

### 2. `2hop__552607_126089` (2-hop)

**Question**

```text
Who was in charge of the province which contains Zeevang?
```

**References**

```json
[
  "Johan Remkes"
]
```

**source_native final answer**

```text
Johan Remkes
```

**target_native final answer**

```text
The province containing Zeevang is North Holland. According to Passage 5, the King's Commissioner of North Holland is Johan Remkes, serving since 2010. 

**Answer:** Johan Remkes.
```

**target_native_no_context final answer**

```text
The current head of the province of Zeeland (which contains Zeevang) is **Kees van der Staaij**, appointed as King's Commissioner in 2021.
```

### 3. `2hop__435184_67370` (2-hop)

**Question**

```text
When does real time with the pizza man cast member start again in 2018?
```

**References**

```json
[
  "January 19, 2018"
]
```

**source_native final answer**

```text
January 19, 2018
```

**target_native final answer**

```text
The 2018 season of *Real Time with Bill Maher* started on **January 19, 2018**.
```

**target_native_no_context final answer**

```text
The show "Real Time with the Pizza Man" is not a recognized or widely known program. If referring to a cast member from "The Office" (U.S.) returning in 2018, they appeared in a special titled "The Office: Hollywood Blunders" in March 2018.
```

### 4. `2hop__123148_5385` (2-hop)

**Question**

```text
How many people work in Susan Winchester's alma mater?
```

**References**

```json
[
  "11,900"
]
```

**source_native final answer**

```text
11900
```

**target_native final answer**

```text
The University of Oklahoma, Susan Winchester's alma mater, employs 11,900 people. 

**Answer:** 11,900.
```

**target_native_no_context final answer**

```text
The question cannot be answered with the given information as there is no publicly known individual named Susan Winchester whose alma mater's workforce size is available.
```

## Interpretation boundary

This diagnostic describes answer length and literal normalized string inclusion. Full-answer F1 and EM remain the official quality measures reported here. The span counts cannot establish that a longer answer is semantically correct, grounded in the cached document, or acceptable under any protocol.
