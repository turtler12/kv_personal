"""Reasoning benchmarks for kvt/reason.py (each registers a ReasonBench).

``vartrack`` is a SYNTHETIC sanity benchmark (no download): a context of chained integer assignments among
distractor variables and a question for one variable whose value needs every link of its chain (multi-step
arithmetic). Deterministic from the item index; answers are exact integers. It checks the engine end to end
(thinking on, answer extraction, transfer arm) before the real benchmarks.
"""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Callable
from typing import Any

from .reason import ReasonBench, ReasonItem, answer_line, boxed, last_number, register, unwrap_tex


def _vartrack_items(n: int = 500, depth: int = 6, distractors: int = 30) -> list[ReasonItem]:
    items = []
    for i in range(n):
        rng = random.Random(f"vartrack-{i}")
        names = rng.sample([f"{a}{b}" for a in "abcdefghjkmnpqrstuvwxyz" for b in "abcdefghjkmnpqrstuvwxyz"],
                           depth + distractors)
        chain, others = names[:depth], names[depth:]
        lines, val = [], {}
        v0 = rng.randint(2, 20)
        lines.append((chain[0], f"{chain[0]} = {v0}"))
        val[chain[0]] = v0
        for j in range(1, depth):
            op, c = rng.choice(["+", "-", "*"]), rng.randint(2, 9)
            val[chain[j]] = {"+": val[chain[j - 1]] + c, "-": val[chain[j - 1]] - c, "*": val[chain[j - 1]] * c}[op]
            lines.append((chain[j], f"{chain[j]} = {chain[j - 1]} {op} {c}"))
        for o in others:
            src = rng.choice(list(val))
            op, c = rng.choice(["+", "-", "*"]), rng.randint(2, 9)
            val[o] = {"+": val[src] + c, "-": val[src] - c, "*": val[src] * c}[op]
            lines.append((o, f"{o} = {src} {op} {c}"))
        # keep definition order valid (a variable is defined before use): chain order, distractors after their source
        ctx = "Variable definitions:\n" + "\n".join(s for _, s in lines)
        q = (f"What is the value of {chain[-1]}? Reason step by step, then give the final integer as "
             f"\\boxed{{N}}.")
        items.append(ReasonItem(id=f"vt{i}", context=ctx, question=q, answer=val[chain[-1]]))
    return items


def _int_extract(text: str):
    s = boxed(text) or answer_line(text)
    x = last_number(s) if s is not None else last_number(text[-200:])
    return None if x is None else x


register(ReasonBench(
    name="vartrack", load=_vartrack_items, extract=_int_extract,
    check=lambda pred, it: pred is not None and abs(pred - it.answer) < 1e-6, max_new=4096,
    note="synthetic sanity check: chained integer assignments (depth 6) among 30 distractors",
))


# ---------------------------------------------------------------- real benchmarks (pinned HF files, raw download)
import hashlib  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import urllib.request  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

from .reason import final_part  # noqa: E402,F401


def _hf_file(repo: str, rev: str, path: str) -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    out = root / "kvt-raw" / "reason" / repo.replace("/", "__") / rev[:12] / path
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}")
        if os.environ.get("HF_TOKEN"):  # gated datasets (e.g. lmsys/chatbot_arena_conversations): one-time download
            req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
        tmp = out.with_name(out.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, out)
    return out


def _parquet(repo: str, rev: str, path: str) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(_hf_file(repo, rev, path)).to_pylist()


def _order(key: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}\0{key}".encode()).hexdigest()


def _letter(pattern: str):
    def extract(text: str):
        m = re.findall(pattern, text, flags=re.I)
        if m:
            return m[-1].upper()
        b = boxed(text)
        if b is None:
            return None
        m2 = re.match(r"\(?\s*([A-J])\b", unwrap_tex(b), flags=re.I)
        return m2.group(1).upper() if m2 else None
    return extract


# ZebraLogic (WildEval/ZebraLogic mc_mode; Qwen3 report: thinking 8B 84.8 vs 1.7B 63.2 on grid mode). Medium + Large
# sizes (ZebraLogic paper buckets; X-Large excluded: thinking runs past the budget), ONE question per puzzle (the
# question with the smallest hash of its id) so items are independent. Context = instruction + puzzle; question tail
# = question + lettered options + answer format. Question-only = chance (fictional attribute values).
_ZEBRA = ("WildEval/ZebraLogic", "0a473f5a0054835754ed156d5a79c6ce27178bb1", "mc_mode/test-00000-of-00001.parquet")
_ZEBRA_SIZES = {"3x4", "3x5", "3x6", "4x3", "4x4", "4x5", "4x6", "5x2", "5x3", "5x4", "6x2", "6x3"}


def _zebra_items() -> list[ReasonItem]:
    by_puzzle: dict[str, dict] = {}
    for r in _parquet(*_ZEBRA):
        size = re.search(r"test-(\d+x\d+)-", r["id"]).group(1)
        if size not in _ZEBRA_SIZES:
            continue
        p = r["id"].split("#")[0]
        if p not in by_puzzle or _order(r["id"], "zebra") < _order(by_puzzle[p]["id"], "zebra"):
            by_puzzle[p] = r
    items = []
    for p, r in by_puzzle.items():
        ch = list(r["choices"])
        opts = "".join(f"\n{'ABCDEFGHIJ'[i]}. {c}" for i, c in enumerate(ch))
        items.append(ReasonItem(
            id=r["id"], context="Solve the following logic puzzle.\n\n" + r["puzzle"].rstrip(),
            question=f"Question: {r['question']}{opts}\n\nAnswer with the letter of the correct option, in the form "
                     '"Answer: X".',
            answer="ABCDEFGHIJ"[ch.index(r["answer"])], meta={"size": re.search(r"test-(\d+x\d+)-", r["id"]).group(1),
                                                            "n_choices": len(ch)}))
    return sorted(items, key=lambda it: _order(it.id, "zebra-items"))


register(ReasonBench(
    name="zebralogic", load=_zebra_items, extract=_letter(r"Answer:\s*\**\s*\(?([A-J])\b"),
    check=lambda pred, it: pred == it.answer, max_new=8192,
    note="ZebraLogic mc_mode, Medium+Large sizes, one question per puzzle (474 puzzles); context ~330 tokens",
))

# 1018 Mistral protocol: Ministral-3B has no thinking toggle, so every arm (3B, map, 128B) runs the family chat template
# with reasoning_effort none and a VISIBLE chain of thought. ``zebralogic_cot`` = the SAME items / ids / gold / order as
# ``zebralogic``, only the answer-format line is replaced by the think benches' instruction (THINK_INSTRUCTION below:
# "Think it through, then answer with the letter of the correct option, in the form "Answer: X"."). Same parser.
_ZEBRA_ANSWER_LINE = '\n\nAnswer with the letter of the correct option, in the form "Answer: X".'
_COT_INSTRUCTION = '\n\nThink it through, then answer with the letter of the correct option, in the form "Answer: X".'


def _zebra_cot_items() -> list[ReasonItem]:
    out = []
    for it in _zebra_items():
        if not it.question.endswith(_ZEBRA_ANSWER_LINE):
            raise ValueError(f"zebralogic item {it.id}: unexpected answer-format line")
        out.append(dataclasses.replace(it, question=it.question[: -len(_ZEBRA_ANSWER_LINE)] + _COT_INSTRUCTION))
    return out


register(ReasonBench(
    name="zebralogic_cot", load=_zebra_cot_items, extract=_letter(r"Answer:\s*\**\s*\(?([A-J])\b"),
    check=lambda pred, it: pred == it.answer, max_new=8192,
    note="zebralogic items with the think-then-answer instruction (1018 Mistral protocol: visible CoT, no toggle)",
))


# GSM-Infinite "medium" at 16k (InfiniAILab/gsm_infinite_medium_16k @ 8cb9273a, split ops_<N>, N = 2..30; license not
# stated on the dataset card): a grade-school-math dependency graph of N operations hidden among distractor equations
# (~10k-token problem); integer answers. Each row is its own problem (no context is shared between rows). Context =
# the dataset's own instruction (its first user message; step-by-step + "Answer: xxx" format) + "Problem: <problem>";
# question tail = "Question: <q>" + answer format. Gold = the last "Answer: <int>" of the reference solution.
# 8B->32B suite (instructions/1014_8b32b_suite.md): ``gsminf16k_op<N>`` = THE EVAL, the first GSMINF_EVAL_N items of
# the op level in the fixed hash order (``_order(id, "gsminf")``); the rest of the level is the task-training pool
# (``gsminf_pool``; kvt/taskdata.py ``gsminf16k_op<N>``). Every item is an independent problem, so any prefix of the
# hash order spans as many problems as items (the round-robin of the long-QA ``_think`` benches is the identity here).
_GSMINF = ("InfiniAILab/gsm_infinite_medium_16k", "8cb9273adcd16c648ce38de6e98dbe89b9c3cc55")
GSMINF_OPS = tuple(range(2, 31))  # every split of the pinned revision
GSMINF_EVAL_N = 400


def gsminf_item(r: dict, op: int, i: int) -> ReasonItem | None:
    """One raw GSM-Infinite row (row ``i`` of split ops_<op>) -> its item; None when the solution has no gold."""
    msgs = r["messages"]
    if isinstance(msgs, str):
        import ast

        msgs = ast.literal_eval(msgs.replace("}\n {", "}, {"))
    user = [m for m in msgs if m["role"] == "user"][0]["content"]
    ins = user.split("\n\nProblem:")[0] if "\n\nProblem:" in user else user.split(r["problem"][:50])[0].rstrip()
    gold = re.findall(r"Answer:\s*(-?\d+)", r["solution"])
    if not gold:
        return None
    return ReasonItem(
        id=f"op{op}-{i}", context=f"{ins.strip()}\n\nProblem: {r['problem'].rstrip()}",
        question=f"Question: {r['question']}\nPresent the final answer as 'Answer: xxx'.",
        answer=int(gold[-1]), meta={"template": r["template"], "mode": r["mode"]})


@lru_cache(maxsize=None)
def _gsminf_items(op: int) -> tuple[ReasonItem, ...]:
    """ALL items of the op level, in the fixed hash order."""
    rows = _parquet(*_GSMINF, f"data/ops_{op}-00000-of-00001.parquet")
    items = [it for i, r in enumerate(rows) if (it := gsminf_item(r, op, i)) is not None]
    return tuple(sorted(items, key=lambda it: _order(it.id, "gsminf")))


def gsminf_eval(op: int) -> list[ReasonItem]:
    return list(_gsminf_items(op)[:GSMINF_EVAL_N])


def gsminf_pool(op: int) -> list[ReasonItem]:
    """Task-training pool of the op level: every item NOT in the eval (disjoint problems)."""
    return list(_gsminf_items(op)[GSMINF_EVAL_N:])


_GSMINF_ANSWER = re.compile(r"answer\s*(?:is)?\s*\**\s*[:：]\s*[*$\s]*(?:\\boxed\{\s*)?(?:\\text\{\s*)?(-?\d[\d,]*)(?![\d.,]*\d)",
                            flags=re.I)


def _gsminf_extract(text: str):
    """Integer answer of a GSM-Infinite generation (the post-thinking text): the LAST "Answer: N" (case-insensitive;
    markdown bold, "$", "\\boxed{" and thousands commas allowed: "**Answer:** 11", "answer: $1,234$"); else the last
    \\boxed{...} if it holds an integer; else None (unparseable). A decimal like "Answer: 3.5" is not an integer -> None."""
    m = _GSMINF_ANSWER.findall(text)
    if m:
        return int(m[-1].replace(",", ""))
    b = boxed(text)
    x = last_number(unwrap_tex(b)) if b else None
    return int(x) if x is not None and float(x).is_integer() else None


for _op in GSMINF_OPS:
    register(ReasonBench(
        name=f"gsminf16k_op{_op}", load=lambda op=_op: gsminf_eval(op), extract=_gsminf_extract,
        check=lambda pred, it: pred is not None and pred == it.answer, max_new=8192,
        note=f"GSM-Infinite medium 16k, {_op} operations: the first {GSMINF_EVAL_N} items (hash order); context ~10k tokens",
    ))


# LongReason (lz1bytedance/LongReason, CC-BY-4.0; the 2025-05-22 answer fix): multi-step reasoning questions (reading
# comprehension / logical inference / math) expanded into long backgrounds; MC A-D(E). The dataset ships the split:
# prompt = "### Background Information\n<background>\n\n### Question about the Background Information\n<inquiry +
# instructions>". Context = the background part; question tail = the question part. ``expanded`` (~430 tokens) and
# ``16k`` (~11.8k) hold the SAME questions (example_idx). Caveat: some inquiries are near self-contained (run Bq).
_LONGREASON = ("lz1bytedance/LongReason", "2b080b67248d3faa575a143c2d300e6fa1bb21c9")
_LR_SPLIT = "\n\n### Question about the Background Information\n"


def _longreason_items(split: str) -> list[ReasonItem]:
    items = []
    for r in _parquet(*_LONGREASON, f"data/{split}-00000-of-00001.parquet"):
        i = r["prompt"].index(_LR_SPLIT)
        items.append(ReasonItem(id=r["example_idx"], context=r["prompt"][:i], question=r["prompt"][i + 2:],
                                answer=r["answer"].strip().upper()[:1]))
    return sorted(items, key=lambda it: _order(it.id, "longreason"))


for _split in ("expanded", "16k"):
    register(ReasonBench(
        name=f"longreason_{_split}", load=lambda s=_split: _longreason_items(s),
        extract=_letter(r"answer is\W*\(?([A-E])\b"), check=lambda pred, it: pred == it.answer, max_new=8192,
        note=f"LongReason {_split} (794 questions; same questions in every split)",
    ))


# BABILong (RMT-team/babilong-1k-samples, 16k config; Apache-2.0 code, bAbI + PG-19 text): bAbI fact chains hidden in
# ~15k tokens of book text. qa2 = two supporting facts, qa3 = three ("where was X before Y"). The answer is one of 6
# locations (question-only floor ~1/6). Context = the official BABILong instruction + <context>haystack</context>;
# question tail = the question + an "Answer: <location>" format line.
_BABILONG = ("RMT-team/babilong-1k-samples", "fc4d1a584dfc498c37578753bee4cdd91b987ae2")
_BABI_LOCS = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
_BABI_INS = ("I will give you context with the facts about locations and actions of different persons hidden in some "
             "random text and a question. You need to answer the question based only on the information from the facts.")


def _babilong_items(task: str) -> list[ReasonItem]:
    rows = _parquet(*_BABILONG, f"16k/{task}-00000-of-00001.parquet")
    items = [ReasonItem(id=f"{task}-{i}", context=f"{_BABI_INS}\n\n<context>\n{r['input'].strip()}\n</context>",
                        question=f"Question: {r['question'].strip()}\nAnswer with the location name only, in the form "
                                 f"'Answer: <location>'.", answer=r["target"].strip().lower())
             for i, r in enumerate(rows)]
    return sorted(items, key=lambda it: _order(it.id, "babilong"))


def _babi_extract(text: str):
    a = answer_line(text) or (unwrap_tex(boxed(text)) if boxed(text) else None)
    if a:
        hit = [w for w in _BABI_LOCS if re.search(rf"\b{w}\b", a.lower())]
        if len(hit) == 1:
            return hit[0]
    hit = {w for w in _BABI_LOCS if re.search(rf"\b{w}\b", text[-300:].lower())}
    return hit.pop() if len(hit) == 1 else None


for _task in ("qa2", "qa3"):
    register(ReasonBench(
        name=f"babilong_{_task}_16k", load=lambda t=_task: _babilong_items(t), extract=_babi_extract,
        check=lambda pred, it: pred == it.answer, max_new=8192,
        note=f"BABILong {_task} at 16k (999 items; context ~15.4k tokens)",
    ))


# ZebraLogic TRAINING items for reasoning-distilled mappers (kvt/reason_distill.py): puzzles of the sizes NOT in the
# eval buckets (_ZEBRA_SIZES = Medium + Large), so no eval puzzle (context) is ever trained on; one question per
# puzzle, same prompt format as ``zebralogic``.
def _zebra_train_items() -> list[ReasonItem]:
    by_puzzle: dict[str, dict] = {}
    for r in _parquet(*_ZEBRA):
        size = re.search(r"test-(\d+x\d+)-", r["id"]).group(1)
        if size in _ZEBRA_SIZES:
            continue
        p = r["id"].split("#")[0]
        if p not in by_puzzle or _order(r["id"], "zebra") < _order(by_puzzle[p]["id"], "zebra"):
            by_puzzle[p] = r
    items = []
    for r in by_puzzle.values():
        ch = list(r["choices"])
        opts = "".join(f"\n{'ABCDEFGHIJ'[i]}. {c}" for i, c in enumerate(ch))
        items.append(ReasonItem(
            id=r["id"], context="Solve the following logic puzzle.\n\n" + r["puzzle"].rstrip(),
            question=f"Question: {r['question']}{opts}\n\nAnswer with the letter of the correct option, in the form "
                     '"Answer: X".', answer="ABCDEFGHIJ"[ch.index(r["answer"])],
            meta={"size": re.search(r"test-(\d+x\d+)-", r["id"]).group(1)}))
    return sorted(items, key=lambda it: _order(it.id, "zebra-train"))


register(ReasonBench(
    name="zebralogic_train", load=_zebra_train_items, extract=_letter(r"Answer:\s*\**\s*\(?([A-J])\b"),
    check=lambda pred, it: pred == it.answer, max_new=8192,
    note="ZebraLogic mc_mode, sizes OUTSIDE the eval buckets (Small + X-Large): training items for reasoning maps",
))


# ---------------------------------------------------------------- GENERIC reasoning training items (no eval overlap)
# For a reasoning map that is NOT trained on any eval benchmark (kvt/reason_distill.py --train-bench generic_reason):
# the HeteroFold paper's calibration mix in spirit -- multi-hop reading over paragraphs (HotpotQA distractor, train)
# and math word problems (GSM8K main, train). Context = the passage / the problem; question = the question / a solve
# instruction. Only B's thinking traces on them are used (teacher-forced), never their labels.
_HOTPOT = ("hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab")
_GSM8K = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866")


def _generic_items(n_each: int = 400) -> list[ReasonItem]:
    items = []
    rows = _parquet(*_HOTPOT, "distractor/train-00000-of-00002.parquet")
    rows = sorted(rows, key=lambda r: _order(r["id"], "hotpot"))[:n_each]
    for r in rows:
        ctx = r["context"]
        paras = [f"{t}: {''.join(s)}" for t, s in zip(ctx["title"], ctx["sentences"])]
        items.append(ReasonItem(id=f"hotpot-{r['id']}", context="Read the following paragraphs.\n\n" + "\n\n".join(paras),
                                question=f"Question: {r['question']}\nAnswer briefly, in the form 'Answer: <answer>'.",
                                answer=r["answer"]))
    rows = _parquet(*_GSM8K, "main/train-00000-of-00001.parquet")
    rows = sorted(rows, key=lambda r: _order(r["question"], "gsm8k"))[:n_each]
    for i, r in enumerate(rows):
        items.append(ReasonItem(id=f"gsm8k-{_order(r['question'], 'id')[:12]}", context="Problem: " + r["question"].strip(),
                                question="Solve the problem above step by step. Give the final answer as \\boxed{N}.",
                                answer=r["answer"].split("####")[-1].strip()))
    return sorted(items, key=lambda it: _order(it.id, "generic"))


register(ReasonBench(
    name="generic_reason", load=_generic_items, extract=lambda t: answer_line(t) or boxed(t),
    check=lambda pred, it: pred is not None and str(it.answer).lower() in str(pred).lower(), max_new=4096,
    note="GENERIC training items: 400 HotpotQA-distractor (train) + 400 GSM8K (train); not an eval",
))


# ALL questions of the ZebraLogic-train puzzles (~3 per puzzle): more reasoning traces over the SAME training contexts
# (data-scale iteration); still no eval puzzle.
def _zebra_train_all_items() -> list[ReasonItem]:
    items = []
    for r in _parquet(*_ZEBRA):
        size = re.search(r"test-(\d+x\d+)-", r["id"]).group(1)
        if size in _ZEBRA_SIZES:
            continue
        ch = list(r["choices"])
        opts = "".join(f"\n{'ABCDEFGHIJ'[i]}. {c}" for i, c in enumerate(ch))
        items.append(ReasonItem(
            id=r["id"], context="Solve the following logic puzzle.\n\n" + r["puzzle"].rstrip(),
            question=f"Question: {r['question']}{opts}\n\nAnswer with the letter of the correct option, in the form "
                     '"Answer: X".', answer="ABCDEFGHIJ"[ch.index(r["answer"])], meta={"size": size}))
    return sorted(items, key=lambda it: _order(it.id.split("#")[0], "zebra-train") + it.id)


register(ReasonBench(
    name="zebralogic_train_all", load=_zebra_train_all_items, extract=_letter(r"Answer:\s*\**\s*\(?([A-J])\b"),
    check=lambda pred, it: pred == it.answer, max_new=8192,
    note="ALL questions of the ZebraLogic-train puzzles (sizes outside the eval buckets): data-scale traces",
))


# SYNTHETIC ZebraLogic-style puzzles (kvt/zebra_synth.py): unlimited distinct TRAINING contexts in the eval size
# buckets, same prompt format as ``zebralogic``; never an eval puzzle. Built once: python -m kvt.zebra_synth 2400.
ZEBRA_SYNTH_N = 2400


def _zebra_synth_items() -> list[ReasonItem]:
    from .zebra_synth import items as synth_items

    out = []
    for r in synth_items(ZEBRA_SYNTH_N):
        ch = list(r["choices"])
        opts = "".join(f"\n{'ABCDEFGHIJ'[i]}. {c}" for i, c in enumerate(ch))
        out.append(ReasonItem(
            id=r["id"], context="Solve the following logic puzzle.\n\n" + r["puzzle"].rstrip(),
            question=f"Question: {r['question']}{opts}\n\nAnswer with the letter of the correct option, in the form "
                     '"Answer: X".', answer="ABCDEFGHIJ"[ch.index(r["answer"])], meta={"size": r["size"]}))
    return out  # generation order (seeded) = a random order


register(ReasonBench(
    name="zebra_synth", load=_zebra_synth_items, extract=_letter(r"Answer:\s*\**\s*\(?([A-J])\b"),
    check=lambda pred, it: pred == it.answer, max_new=8192,
    note="SYNTHETIC ZebraLogic-style training puzzles (eval size buckets, unique solutions), kvt/zebra_synth.py",
))


# ---------------------------------------------------------------- LONG-CONTEXT, LONGER-OUTPUT benchmarks (transfer regime)
import string as _string  # noqa: E402
import zipfile  # noqa: E402
from collections import Counter as _Counter  # noqa: E402


def _ctx_tokens_ok(text: str, max_tokens: int) -> bool:
    from .registry import load_tokenizer

    global _TOK17
    try:
        _TOK17
    except NameError:
        _TOK17 = load_tokenizer("1.7B")
    return len(_TOK17.encode(text, add_special_tokens=False)) <= max_tokens


# LongProc HTML->TSV (PrincetonPLI/LongProc, Apache-2.0): extract a table of properties from a raw web page; output
# 0.5k (or 2k) tokens of TSV, NON-thinking. Context = the generic task header + the HTML page; question = the
# task-specific target / format / notes. Score = the OFFICIAL row-level F1 (longproc/html_to_tsv_evaluator.py,
# reimplemented without pandas): normalise every cell (lowercase, strip punctuation, articles, all whitespace),
# precision = predicted rows that equal some gold row, recall = gold rows found (unordered), F1. Items whose context
# exceeds 24k Qwen3 tokens are dropped (32k window incl. the output).
_LONGPROC = ("PrincetonPLI/LongProc", "44680d434edc994c0ebac7f6eaa214c3a2fbdc88")
_HTML_END = "</html>\n```\n"


def _lp_norm(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in set(_string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return "".join(s.split())


def _lp_rows(text: str) -> tuple[list[str], list[tuple[str, ...]]] | None:
    import csv

    lines = text.strip().split("\n")
    data = list(csv.reader(lines, delimiter="\t"))
    if not data:
        return None
    header, rows = data[0], data[1:]
    if rows and len(rows[-1]) != len(header):
        rows = rows[:-1]
    rows = [r if len(r) == len(header) else ["N/A"] * len(header) for r in rows]
    return header, [tuple(_lp_norm(c) for c in r) for r in rows]


def _lp_tsv_block(text: str) -> str:
    m = re.findall(r"```tsv\s*\n(.*?)(?:```|$)", text, flags=re.S)
    return m[-1] if m else text


def lp_row_f1(pred_text: str, gold_text: str) -> float:
    g, p = _lp_rows(gold_text), _lp_rows(_lp_tsv_block(pred_text))
    if not g or not p or not p[1] or not g[1]:
        return 0.0
    gold, pred = g[1], p[1]
    prec = sum(r in set(gold) for r in pred) / len(pred)
    rec = sum(r in set(pred) for r in gold) / len(gold)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def _longproc_items(level: str) -> list[ReasonItem]:
    rows = _parquet(*_LONGPROC, f"html_to_tsv_{level}/test-00000-of-00001.parquet")
    items = []
    for r in rows:
        p = r["input_prompt"]
        i = p.find(_HTML_END)
        if i < 0:
            continue
        ctx, q = p[:i + len(_HTML_END)], p[i + len(_HTML_END):]
        if not _ctx_tokens_ok(ctx, 24_000):
            continue
        meta = r["metadata"] if isinstance(r["metadata"], dict) else {}
        items.append(ReasonItem(id=str(r["id"]), context=ctx, question=q, answer=r["reference_output"],
                                meta={"website": str(meta.get("website_id", ""))}))
    return sorted(items, key=lambda it: _order(it.id, "longproc"))


for _lvl, _mn in (("0.5k", 2560), ("2k", 4096)):
    register(ReasonBench(
        name=f"longproc_tsv_{_lvl}", load=lambda l=_lvl: _longproc_items(l), extract=lambda t: t,
        check=lambda pred, it: lp_row_f1(pred or "", it.answer) >= 0.999, max_new=_mn, thinking=False,
        score=lambda text, it: lp_row_f1(text, it.answer),
        note=f"LongProc HTML->TSV {_lvl} (official row F1; context <= 24k tokens; non-thinking)",
    ))


# LongBench (zai-org/LongBench) multi-hop QA over ~10 full Wikipedia articles (~15-17k tokens), WITH thinking. Context =
# LongBench's own instruction + "The following are given passages." + passages; question = the question + a
# reason-then-answer format line. Score = the OFFICIAL qa_f1_score (SQuAD normalisation, token F1, max over gold
# answers) on the "Answer:" line after </think>; correct = exact match after normalisation. Eval items are from the
# original DEV sets (train sets are clean for task-specific training).
_LONGBENCH = ("zai-org/LongBench", "5e628be450b7e67fb7ae6e201bd6d8f7056f7672")


def _sq_norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(_string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(pred: str, gold: str) -> float:
    p, g = _sq_norm(pred).split(), _sq_norm(gold).split()
    common = sum((_Counter(p) & _Counter(g)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def _lb_answer(text: str) -> str:
    a = answer_line(text)
    if a:
        return a
    lines = [x for x in text.strip().split("\n") if x.strip()]
    return lines[-1] if lines else ""


@lru_cache(maxsize=None)
def _longbench_rows(name: str) -> tuple:
    z = _hf_file(*_LONGBENCH, "data.zip")
    with zipfile.ZipFile(z) as f:
        return tuple(json.loads(x) for x in f.read(f"data/{name}.jsonl").decode().splitlines() if x.strip())


def _longbench_items(name: str) -> list[ReasonItem]:
    items = []
    for r in _longbench_rows(name):
        ctx = ("Answer the question based on the given passages.\n\nThe following are given passages.\n" + r["context"])
        if not _ctx_tokens_ok(ctx, 24_000):
            continue
        items.append(ReasonItem(
            id=r["_id"], context=ctx,
            question=(f"Answer the question based on the given passages.\n\nQuestion: {r['input']}\n"
                      "Think it through, then give the final answer (a short phrase) on the last line in the form "
                      "'Answer: <answer>'."),
            answer=list(r["answers"])))
    return sorted(items, key=lambda it: _order(it.id, "longbench"))


import json  # noqa: E402

for _lb in ("musique", "hotpotqa", "2wikimqa"):
    register(ReasonBench(
        name=f"longbench_{_lb}", load=lambda n=_lb: _longbench_items(n), extract=_lb_answer,
        check=lambda pred, it: pred is not None and any(_sq_norm(pred) == _sq_norm(g) for g in it.answer),
        score=lambda text, it: max(qa_f1(_lb_answer(text), g) for g in it.answer), max_new=4096,
        note=f"LongBench {_lb} (official qa F1 on the answer line; thinking on; context <= 24k tokens)",
    ))


# LongHealth WITH thinking: ~11.6k-token fictional patient records, 5-option clinical questions; the 8B reasons, then
# answers with a letter. Same records / questions as kvt/benchmarks/longhealth.py; context = the instruction + record.
def _longhealth_think_items() -> list[ReasonItem]:
    from .benchmarks.longhealth import _LETTERS, _records

    items = []
    for r in _records():
        opts = "".join(f"\n{L}. {str(r[L]).strip()}" for L in _LETTERS)
        items.append(ReasonItem(
            id=f"longhealth-{r['patient_id']}-q{int(r['question_no']):02d}", context=str(r["context_text"]),
            question=(f"Question: {r['question_text']}{opts}\n\nAnswer with the letter of the correct option, in the "
                      'form "Answer: X".'),
            answer=str(r["answer"]).strip(), meta={"patient": str(r["patient_id"])}))
    return sorted(items, key=lambda it: _order(it.id, "longhealth-think"))


# 2-fold PATIENT split (kvt.evalmatched.LONGHEALTH_FOLDS): longhealth_think_p1 = patients 01-10, _p2 = 11-20, same
# item order as longhealth_think (so the fold's items among longhealth_think[:N] are a prefix of the fold bench). A map
# trained on one fold's items is scored only on the other fold's.
def _longhealth_fold(fold: str) -> list[ReasonItem]:
    from .evalmatched import LONGHEALTH_FOLDS

    keep = set(LONGHEALTH_FOLDS[fold])
    return [it for it in _longhealth_think_items() if it.meta["patient"] in keep]


for _f in ("1", "2"):
    register(ReasonBench(
        name=f"longhealth_think_p{_f}", load=lambda f=_f: _longhealth_fold(f"longhealth_f{f}"),
        extract=_letter(r"Answer:\s*\**\s*\(?([A-E])\b"), check=lambda pred, it: pred == it.answer, max_new=4096,
        note=f"LongHealth with thinking, fold {_f} patients only (2-fold patient split)",
    ))


register(ReasonBench(
    name="longhealth_think", load=_longhealth_think_items, extract=_letter(r"Answer:\s*\**\s*\(?([A-E])\b"),
    check=lambda pred, it: pred == it.answer, max_new=4096,
    note="LongHealth with thinking (400 questions, 20 patients; ~11.6k-token records)",
))


# QuALITY / BAMBOO-PaperQA WITH thinking: the SAME 500 rows (same exact ids) as `kvt evaluate-benchmark --option-format
# letters`, so results pair row by row with the letter-scored arms; items are round-robin over the eval's documents so a
# first-N prefix spans many documents. Context = the document; question = the tail with lettered options, the answer
# cue replaced by a think-then-answer instruction. These are the benchmarks where FineWeb maps already beat the 1.7B on
# single-letter scoring; here the 8B reasons over the transferred document before answering.
THINK_INSTRUCTION = '\n\nThink it through, then answer with the letter of the correct option, in the form "Answer: X".'


def letters_think_item(row: Any, meta: dict) -> ReasonItem:
    """A lettered BenchmarkRow (kvt.benchmarks.spec.build_row) -> the thinking-on item: context = the row's context,
    question = the tail with its answer cue replaced by the think-then-answer instruction. Shared by the eval
    ``<bench>_think`` items and the task TRAINING items (kvt/taskdata.py), so both have the identical format."""
    from .benchmarks.spec import _ANSWER_CUE

    tail = row.tail[: -len(_ANSWER_CUE)] if row.tail.endswith(_ANSWER_CUE) else row.tail
    return ReasonItem(id=row.exact_id, context=row.context, question=tail.strip() + THINK_INSTRUCTION,
                      answer="ABCDEFGHIJ"[row.label], meta=meta)


def round_robin(items: list[ReasonItem], key: Callable[[ReasonItem], str]) -> list[ReasonItem]:
    """Interleave items across documents (first-seen document order): question 1 of every document, then 2, ..."""
    by_doc: dict[str, list[ReasonItem]] = {}
    for it in items:
        by_doc.setdefault(key(it), []).append(it)
    docs = list(by_doc)
    return [by_doc[d][r] for r in range(max(map(len, by_doc.values()))) for d in docs if r < len(by_doc[d])]


def _letters_think_items(bench: str) -> list[ReasonItem]:
    from .benchmarks import get_specs, load_benchmark_rows
    from .benchmarks.spec import with_letter_options

    spec = with_letter_options(get_specs([bench])[0])
    # examples=500 >= every eval set's size (500 / 500 / 84 / 200 / 97 / logiqa2 500): ALL rows of the eval
    items = [letters_think_item(row, {"bench": bench}) for row in load_benchmark_rows(spec, examples=500)]
    return round_robin(items, key=lambda it: it.context)  # eval order of documents; first N items span many docs


# longbench2_28k_think / longhealth_test_think (2026-10-14 sweep), logiqa2_think (1014 8B->32B suite): same rows/ids as
# the letters evals
for _qb in ("quality", "bamboo_paperqa_16k", "quality_d50q10", "contractnli_d50q10", "longbench2_28k", "longhealth_test",
            "logiqa2"):
    register(ReasonBench(
        name=f"{_qb}_think", load=lambda b=_qb: _letters_think_items(b),
        extract=_letter(r"Answer:\s*\**\s*\(?([A-J])\b"), check=lambda pred, it: pred == it.answer, max_new=4096,
        note=f"{_qb} with thinking (same rows/ids as the letters eval, round-robin over its documents)",
    ))


# QuALITY-with-thinking TRAINING items: questions on QuALITY documents the eval never scores (kvt.qa_onpolicy.own_items:
# kvt.evalmatched exclusion of every evaluated document; round-robin over documents -> many distinct contexts), in the
# EXACT quality_think format. For task-specific map / LoRA training on the 8B's own thinking traces; no gold labels.
def _quality_think_train_items() -> list[ReasonItem]:
    from .benchmarks.spec import _ANSWER_CUE
    from .qa_onpolicy import own_items

    items = []
    for iid, ctx, tail in own_items("quality", 800):
        tail = tail[: -len(_ANSWER_CUE)] if tail.endswith(_ANSWER_CUE) else tail
        items.append(ReasonItem(
            id=iid, context=ctx,
            question=tail.strip() + '\n\nThink it through, then answer with the letter of the correct option, in the '
                                    'form "Answer: X".',
            answer=""))
    return items


register(ReasonBench(
    name="quality_think_train", load=_quality_think_train_items, extract=_letter(r"Answer:\s*\**\s*\(?([A-J])\b"),
    check=lambda pred, it: False, max_new=1600,
    note="QuALITY non-eval documents, quality_think format (training traces only; unlabelled)",
))


# ---------------------------------------------------------------- TASK-SPECIFIC training / val items (2026-10-14 sweep)
# kvt/taskdata.py: per benchmark, items in the thinking-on EVAL format on documents disjoint from the eval's; the train
# list is in seeded order (seed 0), capped at 1,280. Unlabelled-safe (check is never needed: traces only).
def _register_task_benches() -> None:
    from .taskdata import TASK_BENCHES, task_items

    for b in TASK_BENCHES:
        for split in ("train", "val"):
            register(ReasonBench(
                name=f"{b}_task_{split}", load=lambda b=b, s=split: task_items(b, s),
                extract=_letter(r"Answer:\s*\**\s*\(?([A-J])\b"), check=lambda pred, it: pred == it.answer,
                max_new=4096, note=f"{b} task-specific {split} items (kvt/taskdata.py; eval-format thinking items)",
            ))


_register_task_benches()


# ---------------------------------------------------------------- Chatbot Arena: free-form chat replies (2026-10-14)
# lmsys/chatbot_arena_conversations (CC-BY-NC-4.0; gated "auto": accept the terms on the HF page once, HF_TOKEN for the
# one-time download): the FIRST user turn of each battle, NON-thinking, free-form reply (no gold answer). A uniform
# sample: rows in hashed question_id order; the ONLY filter is fitting the 32k window together with the reply budget
# (no language / length / dedupe / moderation filtering). context = the whole user turn, question = "" -> a transfer
# arm's A prefills the ENTIRE user turn and B only runs the end of turn + assistant header + empty think block before
# replying. "correct" = finished with a non-empty reply (nothing is graded); the quality signal is how often an arm
# LOOPS (kvt.reason.is_looping) -- tables: tools/chat_arena.py.
_ARENA = ("lmsys/chatbot_arena_conversations", "1b6335d42a1d2c7e34870c905d03ab964f7f2bd8",
          "data/train-00000-of-00001-cced8514c7ed782a.parquet")
CHAT_ARENA_MAX_NEW = 2048


@lru_cache(maxsize=None)
def _chat_arena_items(n: int = 500) -> tuple[ReasonItem, ...]:
    import pyarrow.parquet as pq

    from .reason import CONTEXT_CAP

    rows = pq.read_table(_hf_file(*_ARENA), columns=["question_id", "conversation_a", "language"]).to_pylist()
    rows.sort(key=lambda r: _order(r["question_id"], "chat_arena"))
    items: list[ReasonItem] = []
    for r in rows:
        prompt = next(t["content"] for t in r["conversation_a"] if t["role"] == "user")
        # prompt + chat template (< 64 tokens) + the reply budget must fit the native window
        if not _ctx_tokens_ok(prompt, CONTEXT_CAP - CHAT_ARENA_MAX_NEW - 64):
            continue
        items.append(ReasonItem(id=r["question_id"], context=prompt, question="", answer=None,
                                meta={"language": r["language"]}))
        if len(items) == n:
            break
    if len({it.id for it in items}) != len(items):
        raise ValueError("chat_arena: duplicate question_id")
    return tuple(items)


register(ReasonBench(
    name="chat_arena", load=lambda: list(_chat_arena_items()), extract=lambda t: t.strip() or None,
    check=lambda pred, it: pred is not None, max_new=CHAT_ARENA_MAX_NEW, thinking=False,
    note="Chatbot Arena first user turns (uniform sample, fits-the-window only), free-form non-thinking replies; "
         "'correct' = finished with a non-empty reply; quality = loop rate (tools/chat_arena.py)",
))


# ---------------------------------------------------------------- Arena human-preference, LONG first turns (2026-10-14)
# lmarena-ai/arena-human-preference-100k (ungated; Chatbot Arena battles, first user turns capped at 30,000 characters
# by the release): the FIRST user turn of each battle with MORE THAN 8,192 Qwen3 tokens that fits the 32k window with
# the 2,048-token reply (lmsys/chatbot_arena_conversations caps first turns at 2,560 characters, so it has none).
# Uniform sample: hashed question_id order, identical prompt texts kept once, the first 50. Same format and scoring as
# chat_arena (context = the whole user turn, question = ""; non-thinking; quality = loop rate, tools/chat_arena.py).
_ARENA_HP100K = ("lmarena-ai/arena-human-preference-100k", "72e85b3ddc9c81bf7b659d6b03d4126dfd8fb34a",
                 "data/arena-explorer-preference-100k.parquet")
ARENA_HP_MIN_TOKENS, ARENA_HP_N = 8192, 50


@lru_cache(maxsize=None)
def _arena_humanpref_8k_items() -> tuple[ReasonItem, ...]:
    import pyarrow.parquet as pq

    from .reason import CONTEXT_CAP
    from .registry import load_tokenizer

    tok = load_tokenizer("1.7B")
    rows = pq.read_table(_hf_file(*_ARENA_HP100K), columns=["question_id", "conversation_a", "language"]).to_pylist()
    rows.sort(key=lambda r: _order(r["question_id"], "arena_humanpref_8k"))
    items: list[ReasonItem] = []
    seen: set[str] = set()
    for r in rows:
        prompt = next(t["content"] for t in r["conversation_a"] if t["role"] == "user")
        # byte-level BPE: tokens <= UTF-8 bytes, so shorter texts can never pass (skips tokenizing ~99% of rows)
        if len(prompt.encode("utf-8")) <= ARENA_HP_MIN_TOKENS or prompt in seen:
            continue
        n = len(tok.encode(prompt, add_special_tokens=False))
        if not ARENA_HP_MIN_TOKENS < n <= CONTEXT_CAP - CHAT_ARENA_MAX_NEW - 64:
            continue
        seen.add(prompt)
        items.append(ReasonItem(id=r["question_id"], context=prompt, question="", answer=None,
                                meta={"language": r["language"], "prompt_tokens": n}))
        if len(items) == ARENA_HP_N:
            break
    if len({it.id for it in items}) != len(items):
        raise ValueError("arena_humanpref_8k: duplicate question_id")
    return tuple(items)


register(ReasonBench(
    name="arena_humanpref_8k", load=lambda: list(_arena_humanpref_8k_items()), extract=lambda t: t.strip() or None,
    check=lambda pred, it: pred is not None, max_new=CHAT_ARENA_MAX_NEW, thinking=False,
    note="Arena human-preference-100k first user turns > 8k tokens (uniform sample of 50, fits the window), free-form "
         "non-thinking replies; 'correct' = finished with a non-empty reply; quality = loop rate (tools/chat_arena.py)",
))


# ---------------------------------------------------------------- generation benchmarks, reasoning OFF (2026-10-14)
# instructions/1014_code_summ.md: free-text outputs scored AFTER generation (never inside a kvt.reason job), so the
# in-run "correct" only means "finished with a non-empty reply" (as chat_arena). Task-specific items of these benches
# (``<bench>_task_{train,val}``) are registered thinking OFF at the bench's first-pass budget, overriding the default
# thinking-on letter registration of _register_task_benches: B's responses on them are the task-map targets
# (kvt.task_stage2 keys the response file by this max_new; kvt.taskdata.nothink_budget reads it from here).
def register_nothink_task_benches(bench: str, max_new: int) -> None:
    from .taskdata import task_items

    for split in ("train", "val"):
        register(ReasonBench(
            name=f"{bench}_task_{split}", load=lambda b=bench, s=split: task_items(b, s),
            extract=lambda t: t.strip() or None, check=lambda pred, it: pred is not None, max_new=max_new,
            thinking=False, note=f"{bench} task-specific {split} items (kvt/taskdata.py; eval-format, thinking off; "
                                 f"targets = B's responses at max_new {max_new})",
        ))


# QMSum (kvt/gen_qmsum.py): query-focused meeting summary, ~80 words; context = the transcript (A prefills it),
# question = the instruction + query (B). Score: key-fact recall (tools/qmsum_score.py). Clusters = meetings.
def _qmsum_eval() -> list[ReasonItem]:
    from .gen_qmsum import eval_items

    return eval_items()


register(ReasonBench(
    name="qmsum", load=_qmsum_eval, extract=lambda t: t.strip() or None, check=lambda pred, it: pred is not None,
    max_new=512, thinking=False,
    note="QMSum original release, 274 test queries / 34 meetings (prefill <= 28k tokens), thinking off; 'correct' = "
         "finished with a non-empty reply; score = key-fact recall after generation (tools/qmsum_score.py)",
))
register_nothink_task_benches("qmsum", 512)


# DevEval (kvt/gen_deveval.py): write the body of a real repository function; context = the target's file above the
# function, fenced as Python (A prefills it), question = "Please complete the <f> function based on the code above." +
# signature/docstring + "Completed code:" (B). Eval = the frozen scorable set, <= 10 items per repository, 500 items;
# clusters = repositories (meta document = project_path). Score: pass@1 after generation (python -m kvt.gen_deveval score).
def _deveval_eval() -> list[ReasonItem]:
    from .gen_deveval import eval_items

    return eval_items()


register(ReasonBench(
    name="deveval", load=_deveval_eval, extract=lambda t: t.strip() or None, check=lambda pred, it: pred is not None,
    max_new=1024, thinking=False,
    note="DevEval local-file completion, 500 scorable items / <=10 per repository (prefill <= 28k tokens), thinking "
         "off; 'correct' = finished with a non-empty reply; score = pass@1 after generation (kvt/gen_deveval.py)",
))
register_nothink_task_benches("deveval", 1024)
register_nothink_task_benches("deveval_evalctx", 1024)  # 1015 oracle-capacity diagnostic (kvt/taskdata.py)


# 1017 reasoning-ON variants of the code benches (``deveval_think`` / ``bcb_think``): the SAME items (ids, context,
# question, meta / clusters) as ``deveval`` / ``bcb``, only the Qwen3 thinking template (kvt.reason SAMPLING, no empty
# think block) at the thinking benches' budget (first pass 4096; runs --retry-oob-from 4096 --max-new 8192). Scored by
# the SAME scorers (python -m kvt.gen_deveval score / kvt.gen_bcb score; same scorer versions) on ONLY the text after
# </think> (kvt.reason.think_answer): the scorers detect the bench from the result header (settings.bench "*_think");
# a generation that never closes </think> has no answer (fail). In-run 'correct' = closed thinking + a non-empty reply.
THINK_CODE_MAX_NEW = 4096


def _post_think_reply(t: str) -> str | None:
    """In-run pred of a thinking-on code bench (``t`` = kvt.reason.final_part(text)): None when thinking never closed
    (final_part then returns the whole text, which still holds the opening <think>), else the non-empty reply."""
    return None if "<think>" in t else (t.strip() or None)


register(ReasonBench(
    name="deveval_think", load=_deveval_eval, extract=_post_think_reply, check=lambda pred, it: pred is not None,
    max_new=THINK_CODE_MAX_NEW,
    note="DevEval (the deveval items) WITH thinking; score = pass@1 of the code after </think> (kvt/gen_deveval.py)",
))
# 1018 GLM-5 pair (GLM-5.3 has no thinking-off mode): QMSum WITH thinking -- the qmsum items / prompts / key facts, the
# thinking benches' budget (first pass 4096; runs --retry-oob-from 4096 --max-new 8192); the judge reads the reply
# after </think> (tools/qmsum_score.py --bench qmsum_think; a generation that never closes thinking has no answer).
register(ReasonBench(
    name="qmsum_think", load=_qmsum_eval, extract=_post_think_reply, check=lambda pred, it: pred is not None,
    max_new=THINK_CODE_MAX_NEW,
    note="QMSum (the qmsum items) WITH thinking; score = key-fact recall of the reply after </think> "
         "(tools/qmsum_score.py --bench qmsum_think; the eval's frozen key facts)",
))


# 1015 fine-tune vs transfer (kvt/sft_small.py): DevEval repo-grouped CV folds over the task train + val pool (held-out
# fold i = bench deveval_cv<i>; thinking off, the eval's budget). Selection only -- never an eval item.
def _register_cv(bench: str, max_new: int, folds: int = 4) -> None:
    for i in range(folds):
        def load(i: int = i) -> list[ReasonItem]:
            from .sft_small import cv_items

            return cv_items(bench, i)

        register(ReasonBench(name=f"{bench}_cv{i}", load=load, extract=lambda t: t.strip() or None,
                             check=lambda pred, it: pred is not None, max_new=max_new, thinking=False,
                             note=f"{bench} task pool, CV fold {i} (kvt/sft_small.py; 1015 selection only)"))


_register_cv("deveval", 1024)


# 1015 diagnostic: QMSum specific queries with the context = the annotated relevant turns only (kvt.gen_qmsum.span_items)
def _qmsum_span() -> list[ReasonItem]:
    from .gen_qmsum import span_items

    return span_items()


register(ReasonBench(
    name="qmsum_span", load=_qmsum_span, extract=lambda t: t.strip() or None, check=lambda pred, it: pred is not None,
    max_new=512, thinking=False,
    note="QMSum eval specific queries, context = relevant_text_span turns only (1015 long-context diagnostic); scored "
         "with the eval's frozen key facts (tools/qmsum_score.py --bench qmsum_span)",
))


# 1015 builder 2: MATH (kvt/gen_math500.py) and BigCodeBench (kvt/gen_bcb.py), thinking off. The problem / the complete
# prompt is the CONTEXT (A prefills it, the map transfers it); B reads only a fixed instruction natively. Scored after
# generation (math_verify / the benchmark's unit tests); in-run 'correct' = finished with a non-empty reply.
def _math500_eval() -> list[ReasonItem]:
    from .gen_math500 import eval_items

    return eval_items()


def _bcb_eval() -> list[ReasonItem]:
    from .gen_bcb import eval_items

    return eval_items()


def _register_b2() -> None:
    from .gen_bcb import MAX_NEW as BCB_MAX_NEW
    from .gen_math500 import MAX_NEW as MATH_MAX_NEW

    register(ReasonBench(
        name="math500", load=_math500_eval, extract=lambda t: t.strip() or None,
        check=lambda pred, it: pred is not None, max_new=MATH_MAX_NEW, thinking=False,
        note="MATH-500 (HuggingFaceH4), problem = context, fixed boxed-answer instruction (B); thinking off; score = "
             "math_verify of the last box after generation (python -m kvt.gen_math500 score)"))
    register_nothink_task_benches("math500", MATH_MAX_NEW)
    register(ReasonBench(
        name="bcb", load=_bcb_eval, extract=lambda t: t.strip() or None, check=lambda pred, it: pred is not None,
        max_new=BCB_MAX_NEW, thinking=False,
        note="BigCodeBench v0.1.4 complete prompts, library-disjoint eval (kvt/gen_bcb.py); prompt = context, fixed "
             "instruction (B); thinking off; score = the benchmark's unit tests (python -m kvt.gen_bcb score)"))
    register_nothink_task_benches("bcb", BCB_MAX_NEW)
    register(ReasonBench(
        name="bcb_think", load=_bcb_eval, extract=_post_think_reply, check=lambda pred, it: pred is not None,
        max_new=THINK_CODE_MAX_NEW,
        note="BigCodeBench (the bcb items) WITH thinking; score = the unit tests on the reply after </think> "
             "(python -m kvt.gen_bcb score)"))
    # 1018 GLM-5 pair (GLM-5.3 has no thinking-off mode): MATH-500 WITH thinking -- the math500 items / prompt, its
    # protocol budgets (first pass 4096, retry --max-new 16384); scored by math_verify on the reply after </think>
    register(ReasonBench(
        name="math500_think", load=_math500_eval, extract=_post_think_reply, check=lambda pred, it: pred is not None,
        max_new=MATH_MAX_NEW,
        note="MATH-500 (the math500 items) WITH thinking; score = math_verify of the last box after </think> "
             "(python -m kvt.gen_math500 score)"))


_register_b2()
