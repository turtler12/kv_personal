# Qwen2.5 context-quality results

Official RULER-compatible cells and synthetic extensions are reported separately. Synthetic 64K/128K cells must not be described as official RULER.

| Class | Context | Arm | n | F1 | Exact match | Truncation |
|---|---:|---|---:|---:|---:|---:|
| synthetic-extension | 2,048 | native-3b | 5 | 1.000 | 1.000 | 0.800 |
| synthetic-extension | 2,048 | native-72b | 5 | 0.867 | 0.600 | 1.000 |
| synthetic-extension | 2,048 | native-7b | 5 | 1.000 | 1.000 | 1.000 |
| synthetic-extension | 2,048 | transfer-3b-72b | 5 | 0.000 | 0.000 | 1.000 |
| synthetic-extension | 8,192 | native-3b | 5 | 1.000 | 1.000 | 1.000 |
| synthetic-extension | 8,192 | native-72b | 5 | 0.867 | 0.600 | 1.000 |
| synthetic-extension | 8,192 | native-7b | 5 | 1.000 | 1.000 | 0.800 |
| synthetic-extension | 8,192 | transfer-3b-72b | 5 | 0.000 | 0.000 | 1.000 |
| synthetic-extension | 16,384 | native-3b | 5 | 1.000 | 1.000 | 0.800 |
| synthetic-extension | 16,384 | native-72b | 5 | 0.800 | 0.400 | 0.800 |
| synthetic-extension | 16,384 | native-7b | 5 | 0.933 | 0.800 | 1.000 |
| synthetic-extension | 16,384 | transfer-3b-72b | 5 | 0.000 | 0.000 | 1.000 |
| synthetic-extension | 32,768 | native-3b | 5 | 1.000 | 1.000 | 0.800 |
| synthetic-extension | 32,768 | native-72b | 5 | 0.733 | 0.200 | 1.000 |
| synthetic-extension | 32,768 | native-7b | 5 | 0.633 | 0.400 | 1.000 |
| synthetic-extension | 32,768 | transfer-3b-72b | 5 | 0.000 | 0.000 | 1.000 |
| synthetic-extension | 65,536 | native-3b | 5 | 0.733 | 0.600 | 1.000 |
| synthetic-extension | 65,536 | native-7b | 5 | 0.800 | 0.800 | 0.800 |
| synthetic-extension | 131,072 | native-3b | 5 | 0.000 | 0.000 | 1.000 |
| synthetic-extension | 131,072 | native-7b | 5 | 0.000 | 0.000 | 0.800 |

## Paired F1 deltas versus native 72B

| Class | Context | Candidate | n | Mean delta | Paired bootstrap 95% CI |
|---|---:|---|---:|---:|---:|
| synthetic-extension | 2,048 | native-3b | 5 | +0.133 | [+0.000, +0.267] |
| synthetic-extension | 2,048 | native-7b | 5 | +0.133 | [+0.000, +0.267] |
| synthetic-extension | 2,048 | transfer-3b-72b | 5 | -0.867 | [-1.000, -0.733] |
| synthetic-extension | 8,192 | native-3b | 5 | +0.133 | [+0.000, +0.267] |
| synthetic-extension | 8,192 | native-7b | 5 | +0.133 | [+0.000, +0.267] |
| synthetic-extension | 8,192 | transfer-3b-72b | 5 | -0.867 | [-1.000, -0.733] |
| synthetic-extension | 16,384 | native-3b | 5 | +0.200 | [+0.067, +0.333] |
| synthetic-extension | 16,384 | native-7b | 5 | +0.133 | [+0.000, +0.267] |
| synthetic-extension | 16,384 | transfer-3b-72b | 5 | -0.800 | [-0.933, -0.667] |
| synthetic-extension | 32,768 | native-3b | 5 | +0.267 | [+0.133, +0.333] |
| synthetic-extension | 32,768 | native-7b | 5 | -0.100 | [-0.400, +0.167] |
| synthetic-extension | 32,768 | transfer-3b-72b | 5 | -0.733 | [-0.867, -0.667] |

## Reporting guardrail

Repository-style stress test only; not an official RULER result.
