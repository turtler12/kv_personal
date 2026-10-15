# Riddle-frame reread test (chat_arena rows 11, 12, 37)

## Background

In the 1013 chat_arena run (pair 1.7B-8B, generic maps), the transfer arms reframe
puzzle-shaped prompts as "a classic riddle" where neither native does. Exactly 3 of 100
prompts show this, and only in mapped arms:

- row 11 (two bowls in a desert): ridge + KVLingo say "classic riddle"; KVLingo answers the
  riddle-template with broken mechanics ("pour into both, first to overflow is smaller")
- row 12 (two women, five babies): ridge
- row 37 (lion + X = three lions): all three maps

Hypothesis: the translated cache preserves the prompt's topic neighborhood but blurs the
question span. The decoder, reading a fuzzy question, falls back on its prior over prompt
types and answers the nearest template ("riddle"), with hedging meta-language
("interpreting the question carefully").

## Experiment

Lesion/restoration: re-prefill a chosen span of prompt positions natively with 8B
(replace the mapped K/V at those positions with 8B's own), keep the translated cache
everywhere else, then decode as usual.

### Step 0 — stability check (do first, cheap)

Regenerate rows 11, 12, 37 for all 5 arms with 5 seeds each (same settings as
tools/chat_arena.py: thinking off, sampled, max_new 2048). Count riddle-framing
occurrences ("riddle" / "trick" / "classic" in reply) per arm.

Gate: proceed only if transfers frame >= 3/5 seeds and natives 0/5 on at least 2 of the
3 rows. If not stable, stop and report.

### Conditions (KVLingo map, rc-a11b3dc31fd7; ridge optional second)

1. full transfer (baseline, from step 0)
2. transfer + native reread of the **question span** = final sentence of the prompt
   (row 11: final sentence "How can I determine..."; row 12: whole prompt is one
   sentence, use final 20 tokens; row 37: final 20 tokens)
3. transfer + native reread of a **random middle span of equal token length** (control;
   fix one offset per row, record it)
4. native 8B (from step 0)

5 seeds per condition per row. Note: positions must keep their original RoPE offsets;
the reread span's K/V come from an 8B forward over the full original token sequence
(teacher-forced), sliced to the span.

## Outcome readout

Per reply, record: (a) riddle-framing yes/no (string match above, then eyeball),
(b) answer-correctness 0/1 by hand, (c) the reply text.

- framing gone in cond 2, persists in cond 3 -> blur is localized to the question span;
  supports "transfer the bulk, always reread the tail" as a cheap fix
- framing gone in both 2 and 3 -> any crisp native span re-anchors decoding (global effect)
- framing persists in cond 2 -> hypothesis wrong; damage is elsewhere (early context) or
  mixed caches themselves keep the decoder hedging

## Deliverable

One JSONL of all generations + a short table (row x condition x seed: framed?, correct?)
and 2-3 sentences of verdict. Reuse kvt/reason.py generation settings so results are
comparable to the 1013 run.

Data: the 100-prompt run is reason/chat_arena (bench chat_arena, pair 1.7B-8B); the two
CSVs are chat_arena_1.7B-to-8B.csv and chat_arena_1.7B-to-8B_interesting.csv.
