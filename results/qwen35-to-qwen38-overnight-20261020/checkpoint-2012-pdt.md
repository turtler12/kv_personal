# Qwen3.5-9B to Qwen3.8-27B overnight checkpoint

Checkpoint: 2026-10-19 20:12 PDT

## Completed

- Six real-weight stage-1 structured hybrid-state maps trained on H100s.
- Real-weight mapped continuation smoke passed for all six artifacts.
- Deterministic held-out diagnostics completed on 8 generic-mix prompts and 4 generic-selfstudy prompts at native tails 1, 256, and 1024.
- Four 100-example canonical M0 screens completed for `a001` and `nu2`.

## Stage-1 diagnostics

| map | generic-mix M0 KL | selfstudy M0 KL | attention NRMSE, mix | conv NRMSE, mix | recurrent NRMSE, mix |
|---|---:|---:|---:|---:|---:|
| `a001` | 0.6212 | 8.5806 | 0.5350 | 0.6876 | 0.8136 |
| `a01` | 0.6485 | 8.9812 | 0.5352 | 0.6873 | 0.8137 |
| `a1` | 0.7530 | 9.5761 | 0.5438 | 0.6887 | 0.8145 |
| `ctx8192` | 0.6728 | 8.8309 | 0.5360 | 0.6874 | 0.8144 |
| `nu2` | 1.0593 | 10.9681 | 0.5897 | 0.7572 | 0.8168 |
| `nu8` | 0.6429 | **7.8503** | **0.5086** | **0.6465** | **0.8122** |

No mapped prompt met the collapse criterion. The 1,024-token receiver-native tail reduced generic-mix boundary KL to 0.0647 for `a001` and 0.0676 for `nu8`. This validates native replay as the strongest immediate repair, while also showing that recurrent-state reconstruction remains the dominant state-error weakness.

## Canonical 100-example screens

| mapper | benchmark | A native | mapped M0 | B native | chance | retention |
|---|---|---:|---:|---:|---:|---:|
| `a001` | QuALITY letters | 0.83 | 0.42 | 0.83 | 0.25 | 0.2931 |
| `nu2` | QuALITY letters | 0.83 | 0.41 | 0.83 | 0.25 | 0.2759 |
| `a001` | ContractNLI letters | 0.76 | 0.33 | 0.77 | 0.3333 | -0.0076 |
| `nu2` | ContractNLI letters | 0.76 | 0.42 | 0.77 | 0.3333 | 0.1985 |

These are preliminary screens, not final claims. The mapped arm remains substantially below both native models.

## Running

- `nu8` M0 QuALITY and ContractNLI, 100 examples each.
- `nu2` with a 1,024-token receiver-native window on QuALITY and ContractNLI, 100 examples each.
- Split-GPU TTFT timing for `a001` M0 and `nu2` with a 1,024-token native window.
- Stage-2 rank and learning-rate ablations are blocked on the legacy batched policy generator assuming tuple K/V caches. A typed-cache policy-generation fix is in progress.

## Evidence

Raw deterministic diagnostics: `raw/stage1-six-map-diagnostics.json`.
