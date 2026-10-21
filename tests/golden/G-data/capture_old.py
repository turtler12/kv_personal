"""Golden capture for agent G (data): doc selections and stage-2 example layouts from the OLD builders (~/kvt_ref),
run in a separate process with the old venv:

    cd /tmp && HF_DATASETS_OFFLINE=1 PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 \
        /home/xiaoqingsun004/kvt_ref_venv/bin/python /home/xiaoqingsun004/kv_cache/tests/golden/G-data/capture_old.py

The generic pool and the self-study prompt set are not on this node, so both are SYNTHETIC fixtures written here in
the old on-disk formats (old pool sidecar / prompt rows; the old sha pin of the prompt set is patched to the fixture's
sha) and in the new pin formats (``inputs.json``). Task documents and task items come from the real frozen task files
(``$HF_HOME/kvt-raw/taskdata``); traces rows are synthetic.

Outputs (``tests/golden/G-data/``): ``inputs.json`` (fixture rows), ``pool.json`` (stage-1 + corpus selections per
tokenizer), ``task_docs.json``, ``selfstudy.json`` (prompt ids + tails per chat family), ``traces.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parent
FAMILIES = ("code", "dialogue", "web", "puzzle", "chat")
THINKING = {"code": False, "dialogue": False, "web": False, "puzzle": True, "chat": True}
WORDS = ("the of and to in is was for that on with as by at from his her an which be this are or it not but had "
         "they have one all were when there their more can said will would about into time some could them what "
         "river stone garden window letter market village engine signal harbor ladder lantern compass meadow "
         "valley forest bridge castle mirror silver orange purple yellow quickly slowly gently loudly almost "
         "never always often 1 2 3 7 42 2024 (x) [y] {z} x+y=z; café naïve über — – … ✓ 東京 数据").split()
POOL_L, POOL_TRAIN, POOL_SELECT, CORPUS_L, CORPUS_TRAIN, CORPUS_HELD = 64, 6, 3, 48, 5, 3
SS_TRAIN, SS_HELD, SS_CONT, SS_MAXLEN = 10, 5, 32, 4096
TRACE_TOKENS = 16


def text(seed: int, n_words: int) -> str:
    rng = random.Random(seed)
    paras, words = [], []
    for i in range(n_words):
        words.append(rng.choice(WORDS))
        if i % 23 == 22:
            paras.append(" ".join(words) + ".")
            words = []
    if words:
        paras.append(" ".join(words) + ".")
    return "  \n" + "\n\n".join(paras) + "\n  "        # surrounding whitespace: selection strips it


def ids_sha(ids) -> str:
    return hashlib.sha256(json.dumps([int(i) for i in ids], separators=(",", ":")).encode()).hexdigest()[:16]


def qwen_tok():
    from kvt.registry import resolve
    from transformers import AutoTokenizer

    spec = resolve("1.7B")
    return AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision, local_files_only=True)


def mistral_tok():
    from kvt.mistral3 import load_tokenizer

    return load_tokenizer(local_files_only=True)


def ernie_tok():
    from kvt.registry import resolve
    from transformers import AutoTokenizer

    spec = resolve("ernie-0.3B")
    return AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision, local_files_only=True)


def enc(tok, s: str) -> list[int]:
    return [int(i) for i in tok.encode(s, add_special_tokens=False)]


# ------------------------------------------------------------------------------------------------- fixtures
def pool_rows() -> list[dict]:
    rows = []
    for i in range(40):
        fam = FAMILIES[i % 5]
        rng = random.Random(1000 + i)
        rows.append({"id": f"{fam}-{i // 5}~n{i}", "family": fam, "text": text(i, rng.randint(8, 90))})
    return rows


def selfstudy_rows() -> list[dict]:
    from kvt.generic_data import TEMPLATES

    rows = []
    for i in range(SS_HELD + SS_TRAIN):
        fam = FAMILIES[i % 5]
        ctx = text(5000 + i, 30 + 7 * i).strip()
        ins = TEMPLATES[fam][i % len(TEMPLATES[fam])][1].format(speaker="Speaker 2", topic="the river bridge")
        rows.append({"id": f"{fam}:u{i}#0", "family": fam, "thinking": THINKING[fam], "context": ctx,
                     "instruction": ins})
    return rows


def trace_texts() -> dict:
    """Synthetic traces rows per item position: normal, looped, missing, short, out of budget, empty, normal."""
    return {"0": {"text": text(7000, 40).strip() + "<|im_end|>", "looped": False, "finished": True},
            "1": {"text": text(7001, 60).strip(), "looped": True, "finished": False},
            "3": {"text": "Yes.<|im_end|>", "looped": False, "finished": True},
            "4": {"text": text(7004, 80).strip(), "looped": False, "finished": False},
            "5": {"text": "<|im_end|>", "looped": False, "finished": True},
            "6": {"text": text(7006, 12).strip() + "<|im_end|>", "looped": False, "finished": True}}


# ------------------------------------------------------------------------------------------------- captures
def capture_pool(rows: list[dict], name: str, tok, bos: bool) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="g_pool_"))
    os.environ["KVT_DOMAIN_DIR"] = str(tmp)
    from kvt import domain

    old = [{"row": i, "id": r["id"], "text": r["text"], "family": r["family"],
            "n_tokens": len(enc(tok, r["text"].strip()))} for i, r in enumerate(rows)]
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old).encode()
    domain.pool_path("generic-mix").write_bytes(payload)
    domain.meta_path("generic-mix").write_text(json.dumps({"sha256": hashlib.sha256(payload).hexdigest(),
                                                            "docs": len(old)}))
    domain._RECORDS.clear()
    from kvt.calibration import CalibrationSpec, disjoint_docs, select_calibration_tokens

    spec = CalibrationSpec(train_sequences=POOL_TRAIN, selection_prompts=POOL_SELECT, sequence_length=POOL_L,
                           capture_stride=1, scan_limit=1000, dataset=domain.pin("generic-mix"), bos=bos)
    train, select = select_calibration_tokens(spec, tok)
    ctrain, cheld = disjoint_docs(spec, tok, length=CORPUS_L, n_train=CORPUS_TRAIN, n_heldout=CORPUS_HELD,
                                  dataset=domain.pin("generic-mix"), heldout_first=True, overlap="allow")
    return {"tokenizer": name, "bos": bos, "train": train, "select": select, "corpus_train": ctrain,
            "corpus_heldout": cheld}


def capture_task_docs(tok) -> dict:
    from kvt.task_corpus import documents

    out = {}
    for bench in ("zebralogic", "longhealth", "bamboo"):
        rec = {}
        for split in ("train", "val"):
            docs, ids, total = documents(bench, split, tok, max_tokens=32768, token_cap=6_553_600 if split == "train"
                                         else 0)
            rec[split] = [{"id": i, "n": len(d), "sha": ids_sha(d), "head": d[:8], "tail": d[-4:]}
                          for i, d in zip(ids, docs, strict=True)]
        _d, capped, _t = documents(bench, "train", tok, max_tokens=32768, token_cap=40_000)
        rec["capped_40000"] = capped
        out[bench] = rec
    return out


def capture_selfstudy(rows: list[dict], toks: dict) -> dict:
    import kvt.reasoning_corpus as rc
    from kvt.distill import mixed_thinking_requests
    from kvt.reasoning_corpus import HEAD

    tmp = Path(tempfile.mkdtemp(prefix="g_ss_"))
    os.environ["KVT_SELFSTUDY_DIR"] = str(tmp)
    out = {}
    for name, tok in toks.items():
        old = []
        for r in rows:
            prefix = HEAD + (r["context"].rstrip() + ("\n\n" + r["instruction"] if r["instruction"] else ""))
            old.append({"id": r["id"], "family": r["family"], "category": r["family"], "thinking": r["thinking"],
                        "prefix": prefix, "response": "", "prefix_tokens": len(enc(tok, prefix))})
        payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in old).encode()
        (tmp / "generic-selfstudy-v1.jsonl").write_bytes(payload)
        rc.CORPORA["generic-selfstudy"]["rev"] = hashlib.sha256(payload).hexdigest()
        tr, he, trc, hec = rc.distill_docs("reasoning:generic-selfstudy", tok, n_train=SS_TRAIN, n_heldout=SS_HELD,
                                           cont_len=SS_CONT, max_len=SS_MAXLEN, mode="natural")
        flags_tr, flags_he = rc.row_thinking("reasoning:generic-selfstudy", n_train=SS_TRAIN, n_heldout=SS_HELD)
        prompts = [d[:-c] for d, c in zip([*tr, *he], [*trc, *hec], strict=True)]
        thinking = [*flags_tr, *flags_he]
        tails, _reqs = mixed_thinking_requests(tok, prompts, thinking, SS_CONT)
        ids = [r["id"] for r in rows[SS_HELD:SS_HELD + SS_TRAIN]] + [r["id"] for r in rows[:SS_HELD]]
        out[name] = [{"id": i, "prompt": p, "tail": t, "thinking": f}
                     for i, p, t, f in zip(ids, prompts, tails, thinking, strict=True)]
    return out


def capture_traces(tok) -> dict:
    from kvt.task_stage2 import build_trace_items
    from kvt.taskdata import task_items

    items = task_items("zebralogic", "train")[:7]
    synth = trace_texts()
    rows = {items[int(k)].id: v for k, v in synth.items()}
    out = {"items": [it.id for it in items], "rows": {items[int(k)].id: v for k, v in synth.items()}}
    for thinking in (True, False):
        got, info = build_trace_items(tok, items, rows, TRACE_TOKENS, thinking=thinking)
        out["think" if thinking else "nothink"] = {
            "examples": [{"id": t.id, "doc": t.doc_id, "ids": list(t.ids), "split": t.split, "q_len": t.q_len,
                          "t_len": t.t_len, "rows": [t.rows.start, t.rows.stop]} for t in got],
            "info": {k: info[k] for k in ("missing_trace", "looped", "empty", "out_of_budget", "used")}}
    return out


def dump(name: str, rec: object) -> None:
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n")
    print(f"wrote {path} ({path.stat().st_size // 1024} KB)", flush=True)


def main() -> int:
    q = qwen_tok()
    m = mistral_tok()
    pool = pool_rows()
    ss = selfstudy_rows()
    dump("inputs", {"pool": pool, "selfstudy": ss, "params": {
        "pool_l": POOL_L, "pool_train": POOL_TRAIN, "pool_select": POOL_SELECT, "corpus_l": CORPUS_L,
        "corpus_train": CORPUS_TRAIN, "corpus_held": CORPUS_HELD, "ss_train": SS_TRAIN, "ss_held": SS_HELD,
        "ss_cont": SS_CONT, "ss_maxlen": SS_MAXLEN, "trace_tokens": TRACE_TOKENS}})
    dump("pool", [capture_pool(pool, "qwen3", q, False), capture_pool(pool, "mistral3", m, True)])
    dump("task_docs", capture_task_docs(q))
    toks = {"qwen3": q, "mistral3": m}
    try:
        toks["ernie4_5"] = ernie_tok()
    except OSError as e:
        print(f"ERNIE tokenizer missing: {e}", file=sys.stderr)
    dump("selfstudy", capture_selfstudy(ss, toks))
    dump("traces", capture_traces(q))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
