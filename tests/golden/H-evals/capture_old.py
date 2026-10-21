"""Golden capture for agent H (evals): item ids and prompt token ids from the OLD loaders (~/kvt_ref), run in a
separate process with the old venv. Only benches whose data is cached on this node are captured (see MISSING).

    cd /tmp && HF_DATASETS_OFFLINE=1 PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 \
        /home/xiaoqingsun004/kvt_ref_venv/bin/python /home/xiaoqingsun004/kv_cache/tests/golden/H-evals/capture_old.py

Per captured (bench, format, tokenizer) one JSON file: every item id in the old order plus, for the first ITEMS items,
the prompt ids as (length, split, sha256 of the id list, first 8 ids, the ids after the split) and the option ids
(choice formats). Context spans are long, so only their sha / length / head are stored.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ITEMS = 5
MISSING = ("hellaswag", "piqa", "arc_challenge", "qmsum", "deveval", "bcb", "qmsum task split", "deveval task split",
           "bcb task split")


def ids_sha(ids) -> str:
    return hashlib.sha256(json.dumps([int(i) for i in ids], separators=(",", ":")).encode()).hexdigest()[:16]


def prompt_entry(ids, split, **extra) -> dict:
    ids = [int(i) for i in ids]
    return {"n": len(ids), "split": int(split), "sha": ids_sha(ids), "head": ids[:8], "rest": ids[split:], **extra}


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


def dump(name: str, rec: dict) -> None:
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n")
    print(f"wrote {path} ({path.stat().st_size // 1024} KB)", flush=True)


def letters(bench: str, tok, tok_name: str, *, bos: bool = False, qonly: bool = False, n_items: int = ITEMS) -> None:
    """Choice letters rows (old evaluate-benchmark --option-format letters [--bos]; qonly = the <bench>_qonly spec)."""
    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_bos, with_letter_options
    from kvt.evaluate_benchmark import _split_tokens

    spec = with_letter_options(get_specs([f"{bench}_qonly" if qonly else bench])[0])
    if bos:
        spec = with_bos(spec)
    rows = load_benchmark_rows(spec, examples=500)
    items = []
    for r in rows[:n_items]:
        ctx, tail = _split_tokens(tok, r)
        items.append({"id": r.exact_id, "gold": "ABCDEFGHIJ"[r.label],
                      "doc": "doc:" + hashlib.sha1(r.context.encode()).hexdigest()[:12],
                      **prompt_entry(list(ctx) + list(tail), len(ctx)),
                      "options": [tok.encode(c, add_special_tokens=False) for c in r.choices]})
    tag = "_qonly" if qonly else ""
    dump(f"letters_{bench}{tag}_{tok_name}", {"bench": bench, "format": "letters", "tokenizer": tok_name, "bos": bos,
                                             "qonly": qonly, "ids": [r.exact_id for r in rows], "items": items})


def cluster(bench: str, it) -> str:
    """Old tools/reason_ci.item_cluster."""
    meta = it.meta or {}
    for k in ("patient", "paper", "document", "doc", "puzzle"):
        if meta.get(k):
            return f"{k}:{meta[k]}"
    if bench.startswith("zebralogic"):
        return "puzzle:" + str(it.id).split("#")[0]
    return "doc:" + hashlib.sha1(str(it.context).encode()).hexdigest()[:12]


def chat(reason_bench: str, tok, tok_name: str, chat_fmt, *, thinking: bool, out: str, n_items: int = ITEMS,
         qonly: bool = False) -> None:
    """kvt.reason items + build_ids (thinking-on / -off chat prompts)."""
    import kvt.reason_benches  # noqa: F401
    from kvt.reason import REASON_BENCHES, build_ids

    its = REASON_BENCHES[reason_bench].load()
    items = []
    for it in its[:n_items]:
        ids, split = build_ids(tok, it, with_context=not qonly, thinking=thinking, chat=chat_fmt)
        items.append({"id": it.id, "gold": None if it.answer is None or not isinstance(it.answer, str)
                      or len(it.answer) > 4 else it.answer, "doc": cluster(reason_bench, it),
                      **prompt_entry(ids, split)})
    dump(out, {"bench": reason_bench, "format": "chat", "tokenizer": tok_name, "thinking": thinking, "qonly": qonly,
               "ids": [it.id for it in its], "items": items})


def main() -> int:
    from kvt.chat import MISTRAL3, QWEN3

    q, m, e = qwen_tok(), mistral_tok(), ernie_tok()
    long_qa = ("quality_d50q10", "contractnli_d50q10", "bamboo_paperqa_16k", "longhealth_test", "longbench2_28k")
    for b in long_qa:
        letters(b, q, "qwen3")
        chat(f"{b}_think", q, "qwen3", QWEN3, thinking=True, out=f"chat_{b}_think_qwen3")
    letters("quality_d50q10", m, "mistral3", bos=True, n_items=2)
    letters("quality_d50q10", q, "qwen3", qonly=True, n_items=2)
    letters("quality_d50q10", e, "ernie4_5", n_items=2)
    chat("quality_d50q10_think", q, "qwen3", QWEN3, thinking=True, out="chat_quality_d50q10_think_qonly_qwen3",
         n_items=2, qonly=True)
    chat("zebralogic", q, "qwen3", QWEN3, thinking=True, out="chat_zebralogic_qwen3")
    chat("zebralogic_cot", m, "mistral3", MISTRAL3, thinking=False, out="chat_zebralogic_cot_mistral3")
    chat("math500", q, "qwen3", QWEN3, thinking=False, out="chat_math500_qwen3")
    chat("math500_think", q, "qwen3", QWEN3, thinking=True, out="chat_math500_think_qwen3", n_items=2)
    for b, thinking in (("zebralogic", True), ("quality", True), ("contractnli", True), ("longhealth", True),
                        ("bamboo", True), ("longbench2", True), ("math500", False)):
        for s in ("train", "val"):
            chat(f"{b}_task_{s}", q, "qwen3", QWEN3, thinking=thinking, out=f"task_{b}_{s}_qwen3", n_items=3)
    (OUT / "MISSING.json").write_text(json.dumps({"not_cached_on_hpc": list(MISSING)}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    sys.exit(main())
