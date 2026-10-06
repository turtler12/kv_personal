# Nemotron SFT Chat v2 pinned corpus census

This is an aggregate-only, CPU-only streaming census. It makes no model calls,
does not score records, and does not select a subset. Raw JSONL files remain only
on the supplied remote host.

## Source and verification

- Dataset: [`nvidia/Nemotron-SFT-Instruction-Following-Chat-v2`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v2)
- Revision: `df5d0311e86d1471d413f3aec4fdee338e6de51c`
- Pinned card: <https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v2/blob/df5d0311e86d1471d413f3aec4fdee338e6de51c/README.md>
- Licence: ODC-By is declared by the card. Per-record `license` is `cc-by-4.0` for every parsed record; preserve both facts rather than treating them as interchangeable.
- Remote location: `/home/ubuntu/onetriangle-qwen-generalization-20261004/data/nemotron/`
- Acquisition receipt: `receipt.df5d0311e86d1471d413f3aec4fdee338e6de51c.tsv`
- Census script: `census_pinned_nemotron.py` (SHA-256 `ba27258644cd1eb4e367163d4f09ca02c44c011d35a0385387a176a0a5594574`)
- Aggregate JSON: `census.df5d0311e86d1471d413f3aec4fdee338e6de51c.json` (SHA-256 `ee2b03121a9b0fc2454ba8b2074b23f8f24e0c64db68820d1fe27d7c6cefb651`)

The download checks were exact: `reasoning_off.jsonl` is 5,950,367,329 bytes with
SHA-256 `1be27a012f6064bbefc47fc111e33ad87d8f98f0f5a055f496b81dd15dba1e81`, and
`reasoning_on.jsonl` is 10,059,294,013 bytes with SHA-256
`b0c09df222dafe1fdcec988e374993d03034e6ef0bcc9b08f44f153951f3943c`.

## Definitions

- A valid terminal pair ends with `user`, then `assistant`.
- A genuine multi-turn record has at least one earlier adjacent `user`, `assistant`
  exchange before that terminal pair.
- Prior-history characters sum `content` and `reasoning_content` for every message
  before the terminal user, including the system message. This is a prompt-length
  proxy, not a token count.
- No record text, response, or reasoning trace appears in this report or its JSON
  evidence.

## Results

| Split | Records | Valid terminal pairs | Genuine multi-turn | Nonempty terminal reasoning |
| --- | ---: | ---: | ---: | ---: |
| `reasoning_off` | 1,069,126 | 1,069,126 | 344,281 | 0 |
| `reasoning_on` | 929,442 | 929,442 | 248,026 | 929,442 |
| **Total** | **1,998,568** | **1,998,568** | **592,307** | **929,442** |

All records parsed as valid JSON and had a `messages` list. The record-level
`reasoning` values were respectively `off` and `on`. `used_in` was empty for the
remainder after 12,850 `reasoning_off` and 12,664 `reasoning_on` records carrying
the sole observed non-empty value `super_v3`; exact empty/non-empty list-pattern
counts are in the JSON report.

Role patterns were always alternating system/user/assistant sequences. The
`reasoning_off` file has 724,845 one-turn (`system > user > assistant`) records and
344,281 two-turn records. `reasoning_on` has 681,416 one-turn records; the remaining
248,026 are multi-turn, including 236,364 with exactly two exchanges and 11,662 with
three or more exchanges.

### Multi-turn prior-history character bins

| Split | <2K | 2–8K | 8–16K | 16–32K | >=32K |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reasoning_off` | 138,229 | 176,094 | 25,430 | 3,838 | 690 |
| `reasoning_on` | 22,524 | 110,935 | 91,244 | 19,260 | 4,063 |

The complete all-terminal-pair histograms for prior history, last user query,
final `reasoning_content`, and final `content` are retained in the aggregate JSON.

## Capability implication

The corpus does support a late-private-query boundary: it contains 592,307 genuine
multi-turn terminal user-to-assistant continuations, including 4,063 reasoning-on
records with at least 32K prior-history characters. `reasoning_on` provides a
separate, nonempty final `reasoning_content` on every valid terminal pair; the final
assistant `content` remains a separate string. This only establishes corpus
availability and structure. It does not establish mapper quality or choose training
examples.
