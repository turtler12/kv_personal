"""1018 #2 data: `generic-selfstudy-qa` = generic-selfstudy v1 with the code / dialogue / web rows' instruction replaced by
ONE free-form reading-comprehension question about the SAME context, written by the 8B (thinking off); puzzle and chat
rows unchanged (same ids, order, thinking flags, contexts -> same doc counts). The answers are NOT stored: the fit
samples the 8B's own natural turn on the new prompt (continuation_source="policy"), as for v1.

    KVT_POLICY_STORE=/root/bs/policy_qa python tools/build_qa_selfstudy_1018.py [--write]

Question generation: prompt = '<|im_start|>user\\n' + context + '\\n\\n' + Q_INSTR, Qwen3 non-thinking sampling
(kvt.reason.SAMPLING_NOTHINK), per-row stream item_seed(0, row id), cap 160 tokens, stop at <|im_end|>; whitespace
collapsed to one line (so the context / question boundary is the prompt's last blank line). Writes
<KVT_ROOT>/reasoning_corpus/generic-selfstudy-qa-v1.jsonl (+ .meta.json); register its sha256 in
kvt/reasoning_corpus.CORPORA["generic-selfstudy-qa"]."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

Q_INSTR = ("Write one question about a specific detail, relationship or inference in the text above that can only be "
           "answered from the text. Output only the question.")
QA_FAMILIES = ("code", "dialogue", "web")


def main(argv: list[str] | None = None) -> int:
    from kvt.distill import chat_stop_ids, policy_continuations
    from kvt.generic_data import selfstudy_path
    from kvt.reason import NO_THINK, SAMPLING_NOTHINK
    from kvt.reasoning_corpus import HEAD, TAIL, selfstudy_rows
    from kvt.registry import load_model, load_tokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--n", type=int, default=1380)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    rows = selfstudy_rows("generic-selfstudy", a.n, None)
    tok = load_tokenizer("8B")
    idx, prefixes, contexts = [], [], []
    for i, r in enumerate(rows):
        if r["family"] not in QA_FAMILIES:
            continue
        pre = r["prefix"]
        cut = pre.rfind("\n\n")
        assert pre.startswith(HEAD) and cut > len(HEAD), r["id"]
        ctx = pre[len(HEAD):cut]
        idx.append(i)
        contexts.append(ctx)
        prefixes.append(tok.encode(HEAD + ctx + "\n\n" + Q_INSTR + TAIL + NO_THINK, add_special_tokens=False))
    print(f"{len(idx)} QA rows ({', '.join(QA_FAMILIES)}); prompt tokens max {max(map(len, prefixes))}", flush=True)
    if not a.write:
        return 0
    model = load_model("8B", device=a.device).model
    stop = chat_stop_ids(tok)
    gen = policy_continuations(model, "8B", prefixes, 160, seed=0, sampling=dict(SAMPLING_NOTHINK), stop_ids=stop,
                               item_keys=[rows[i]["id"] for i in idx])
    out_rows = [dict(r) for r in rows]
    capped = empty = 0
    for i, ctx, g in zip(idx, contexts, gen):
        if g and g[-1] in stop:
            g = g[:-1]
        else:
            capped += 1
        q = re.sub(r"\s+", " ", tok.decode(g, skip_special_tokens=True)).strip()
        if not q:
            empty += 1
            q = "What is the main point of the text above?"
        prefix = HEAD + ctx + "\n\n" + q
        r = out_rows[i]
        r.update({"prefix": prefix, "template": "qa", "prefix_tokens": len(tok.encode(prefix, add_special_tokens=False)),
                  "qa_question": q})
    path = selfstudy_path("generic-selfstudy-qa")
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows).encode()
    path.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    meta = {"name": "generic-selfstudy-qa", "sha256": sha, "rows": len(out_rows), "qa_rows": len(idx),
            "qa_families": QA_FAMILIES, "question_writer": "8B thinking off, SAMPLING_NOTHINK, cap 160",
            "q_instr": Q_INSTR, "capped": capped, "empty_fallback": empty, "parent": "generic-selfstudy v1 41ee9cde",
            "max_prefix_tokens": max(int(r["prefix_tokens"]) for r in out_rows)}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    for i in idx[:3]:
        print("Q:", out_rows[i]["qa_question"][:200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
