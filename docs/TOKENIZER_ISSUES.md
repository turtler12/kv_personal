# Tokenizer and chat-format rules

**Rule (user): never use a common default (Qwen) tokenizer or chat format.** Every token count, length rule, pool /
prompt-set build, filter, eval item selection and chat rendering of a pair uses that pair's own tokenizer and chat
format; chats are always real turns in the model's own template. Training uses 32,768-token docs; eval windows are
pair-dependent (`kvt/evals/lengths.py`).

## Enforcement
* `configs/data_tokenizers.toml` records which tokenizer counted each pool, prompt set, task data file and generated
  eval set; `kvt.config.validate.check_data_tokenizers` refuses a mismatch at plan time, the pool source at run time.
* `kvt/models/chat.py` has no default format; message text never carries special tokens (`chat.check_plain`).
* `tests/models/test_chat_multiturn.py` pins multi-turn rendering against every template.

## Status of the data

| item | state |
|---|---|
| stage-1 chat units | stored in Qwen3 markup in `generic-mix-units-v1`, parsed back into messages (`kvt/data/chatunits.py`, lossless) and rendered in each build model's template (`chat_render = "receiver"`); every current pool (v4) is per tokenizer + template |
| stage-2 prompt sets | v1's length rule counted in each receiver's own tokenizer and chat head; Qwen3 keeps v1's rows byte for byte |
| tasks family chat rows | real turns (`messages`), the question a new native user turn (`generic-selfstudy-tasks-qwen3-v3`) |
| MRCR / LoCoMo | real multi-turn chats in each receiver's format |
| self-study web candidates | the frozen units pin's web candidates omit 5 self-study-side docs that a legacy Qwen-counted exclusion removed (kept; decision log) |
| DevEval eval file | `eval-deveval-v2`, no length rule |
| task data (`taskdata/<bench>-v1.json`, `configs/methods/_tasks.toml`) | Qwen3-1.7B counts and head: Qwen3 pairs only; a non-Qwen3 task map / control is refused at plan time. Rebuild per tokenizer before a non-Qwen task run |

## Legacy
Maps and results built on the Qwen-counted / Qwen-markup data (v1 pools for non-Qwen3 pairs, `legacy_sup1k*`) are
labelled legacy and never compared with current results. The original findings and fix log:
`reports/docs_history/MIGRATION.md` (tracks A / B / C).
