"""Reasoning benchmarks for kvt/reason.py (each registers a ReasonBench).

``vartrack`` is a SYNTHETIC sanity benchmark (no download): a context of chained integer assignments among
distractor variables and a question for one variable whose value needs every link of its chain (multi-step
arithmetic). Deterministic from the item index; answers are exact integers. It checks the engine end to end
(thinking on, answer extraction, transfer arm) before the real benchmarks.
"""

from __future__ import annotations

import random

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
        with urllib.request.urlopen(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}", timeout=600) as r:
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


# GSM-Infinite "medium" at 16k (InfiniAILab/gsm_infinite_medium_16k, split ops_<N>): a grade-school-math dependency
# graph hidden among distractor equations (~10k tokens); integer answers. Context = the dataset's own instruction +
# "Problem: <problem>"; question tail = "Question: <q>" + answer format. Gold = last "Answer: <int>" of the solution.
_GSMINF = ("InfiniAILab/gsm_infinite_medium_16k", "8cb9273adcd16c648ce38de6e98dbe89b9c3cc55")


@lru_cache(maxsize=None)
def _gsminf_items(op: int) -> tuple[ReasonItem, ...]:
    rows = _parquet(*_GSMINF, f"data/ops_{op}-00000-of-00001.parquet")
    items = []
    for i, r in enumerate(rows):
        msgs = r["messages"]
        if isinstance(msgs, str):
            import ast

            msgs = ast.literal_eval(msgs.replace("}\n {", "}, {"))
        user = [m for m in msgs if m["role"] == "user"][0]["content"]
        ins = user.split("\n\nProblem:")[0] if "\n\nProblem:" in user else user.split(r["problem"][:50])[0].rstrip()
        gold = re.findall(r"Answer:\s*(-?\d+)", r["solution"])
        if not gold:
            continue
        items.append(ReasonItem(
            id=f"op{op}-{i}", context=f"{ins.strip()}\n\nProblem: {r['problem'].rstrip()}",
            question=f"Question: {r['question']}\nPresent the final answer as 'Answer: xxx'.",
            answer=int(gold[-1]), meta={"template": r["template"], "mode": r["mode"]}))
    return tuple(sorted(items, key=lambda it: _order(it.id, "gsminf")))


def _gsminf_extract(text: str):
    m = re.findall(r"Answer:\s*\**\s*(-?\d+)", text)
    if m:
        return int(m[-1])
    b = boxed(text)
    x = last_number(b) if b else None
    return int(x) if x is not None and float(x).is_integer() else None


for _op in range(2, 9):
    register(ReasonBench(
        name=f"gsminf16k_op{_op}", load=lambda op=_op: list(_gsminf_items(op)), extract=_gsminf_extract,
        check=lambda pred, it: pred is not None and pred == it.answer, max_new=8192,
        note=f"GSM-Infinite medium 16k, {_op} operations; context ~10k tokens",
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
