"""2-example GPU smoke of the G2 self-study policy layout (CLAUDE.md rule 7): one thinking-ON and one thinking-OFF row
of reasoning:generic-selfstudy, B (8B) samples its natural turn through EXACTLY the fit's code path
(kvt.distill.mixed_thinking_turns -> policy_continuations), short cap; prints the prompt tail and the decoded turns.

    KVT_SELFSTUDY_DIR=/root/r4/data KVT_POLICY_STORE=/root/r4/policy_smoke \\
      python tools/selfstudy_smoke.py --device cuda:0 --cap 512
"""

from __future__ import annotations

import argparse
import json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--decode", default="8B")
    ap.add_argument("--cap", type=int, default=512, help="continuation_len of the smoke (tail + turn)")
    ap.add_argument("--n", type=int, default=1380)
    a = ap.parse_args()

    from kvt.distill import mixed_thinking_turns
    from kvt.reasoning_corpus import selfstudy_rows
    from kvt.registry import load_model

    rows = selfstudy_rows("generic-selfstudy", a.n, None)
    pick = [next(r for r in rows if r["thinking"]), next(r for r in rows if not r["thinking"])]
    m = load_model(a.decode, device=a.device, dtype="bfloat16")
    tok = m.tokenizer
    prompts = [tok.encode(r["prefix"], add_special_tokens=False) for r in pick]
    tails, turns = mixed_thinking_turns(m.model, a.decode, tok, prompts, [r["thinking"] for r in pick], a.cap)
    for r, p, t, c in zip(pick, prompts, tails, turns):
        print(json.dumps({"id": r["id"], "family": r["family"], "thinking": r["thinking"], "prompt_tokens": len(p),
                          "tail": tok.decode(t), "turn_tokens": len(c)}))
        print("--- prompt end:", repr(tok.decode(p[-60:])))
        print("--- turn:", tok.decode(c)[:1500], "\n")
    on, off = (tok.decode(c) for c in turns)
    print("CHECK thinking-off turn has no <think> block:", "<think>" not in off)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
