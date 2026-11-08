"""1015 "fine-tune on gold answers" for the six thinking-on benches: GOLD-QUALITY REASONING targets (kind ``bigqwen``).

These benches have gold LABELS but no gold reasoning. A frontier teacher (via OpenRouter; 1015 decision: Gemini 3 Flash, VISIBLE mode; the network
runner is ``tools/ft1015/or_traces.py``) answers each task-train item of ``kvt.taskdata.task_items(bench, "train")``
(= the task map's train ids) and rejection sampling keeps one trace per item:

* prompt = EXACTLY the eval's thinking-on user turn (:func:`user_text`; the student's prompt ids are
  ``kvt.reason.build_ids(tok, item, thinking=True)``, so the teacher reads the same text and answer-format instruction);
  VISIBLE mode (the 1015 teacher, Gemini 3 Flash: no raw thoughts) appends :data:`VISIBLE_INSTRUCTION` for the teacher
  only, sets thinking to the minimum and splits the VISIBLE response (:func:`split_visible`): reasoning = all lines
  before the last, answer = the last line (must parse as the eval's ``Answer: X``);
* sampling = recorded per row (Qwen3 thinking defaults t .6 / top-p .95 / top-k 20 where supported; Gemini: t 1.0 /
  top-p .95, no top-k); output cap = the student's
  thinking-on eval budget for that prompt (:func:`budget`: the out-of-budget retry, min(8,192, 32,768 - prompt));
* up to 4 samples per item: :data:`FIRST_SAMPLES` first, :data:`EXTRA_SAMPLES` more only for items without a keeper;
* keeper = the SHORTEST sample that (i) finished (the API reports a stop, reasoning and answer both non-empty),
  (ii) is CORRECT under the bench's own extractor + check (``kvt.reason_benches`` ``<bench>_task_train``: the eval's
  ``Answer: X`` letter rule on the text after ``</think>``) against the gold letter, and (iii) FITS the budget, counted
  as the student's token ids of the target (:func:`target_ids`, stop token included); ties -> lower sample index;
* target text = the student's thinking-on chat format ``<think>\\n{reasoning}\\n</think>\\n\\n{answer}<|im_end|>`` (the
  1.7B's / 8B's own outputs have exactly this shape: kvt.reason generations retokenise to their generated ids); rows
  carry ``gen_ids`` = the Qwen3 tokenisation of that text (+ <|im_end|>), so ``kvt.sft_small.build_example`` trains
  on them as given.

Target file (kvt.reason result-file format, like ``8b_think``): ``$KVT_ROOT/reason/<bench>_task_train/targets/
bigqwen.jsonl`` -- header {settings, stats, files, task_digest, built} + ONE row per train id. Items without a keeper
have ``keeper: false``, ``finished: false``, empty text / ids (dropped by ``--finished-only``; without it
``build_example`` refuses the empty target). No val targets: epoch selection scores the student on val gold labels.

    python -m kvt.gold_traces build  <bench> --raw <local raw.jsonl> --out <local bigqwen.jsonl>
    python -m kvt.gold_traces publish <bench> --src <local bigqwen.jsonl>     # ONE copy to the shared store
    python -m kvt.gold_traces stats  <bench> --raw <local raw.jsonl>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

BENCHES = ("zebralogic", "longhealth", "bamboo", "quality", "contractnli", "longbench2")  # generation order
KIND = "bigqwen"
FIRST_SAMPLES, EXTRA_SAMPLES = 2, 2
THINK_RETRY = 8192  # = kvt.sft_small.THINK_RETRY: the thinking-on eval's out-of-budget retry budget
RULE = ("shortest sample that finished, is correct under the eval extractor + check, and fits min(8192, 32768 - prompt) "
        "student tokens; 2 samples, 2 more only for items without a keeper; ties -> lower sample index")


# ------------------------------------------------------------------------------------------------ prompt / budget
def user_text(item: Any) -> str:
    """The user turn of ``kvt.reason.build_ids`` (context + blank line + question), verbatim."""
    ctx = item.context.strip() + "\n\n" if item.question.strip() else item.context
    return ctx + item.question.strip()


def prompt_ids(tok: Any, item: Any) -> list[int]:
    from .reason import build_ids

    return build_ids(tok, item, thinking=True)[0]


def budget(n_prompt: int) -> int:
    """The student's largest thinking-on generation for this prompt (kvt.reason retry: min(max_new, CAP - prompt))."""
    from .reason import CONTEXT_CAP

    return min(THINK_RETRY, CONTEXT_CAP - n_prompt)


def bench_of(bench: str) -> Any:
    from . import reason_benches  # noqa: F401  (registers the benches)
    from .reason import REASON_BENCHES

    return REASON_BENCHES[f"{bench}_task_train"]


# ------------------------------------------------------------------------------------------------ target text / ids
# VISIBLE mode (Gemini: the API exposes only thought SUMMARIES, so the thought field is never used; thinking is set to
# the minimum and the model writes its reasoning in the answer). Appended to the eval prompt for the TEACHER only; the
# student trains on the eval prompt alone.
VISIBLE_INSTRUCTION = ("\n\nWrite out your complete step-by-step reasoning first. Then end your response with one final "
                       'line of the form "Answer: X" (X = the letter of the correct option) and nothing after it.')


def split_visible(content: str, bench: Any) -> tuple[str, str]:
    """(reasoning, answer) of a visible-reasoning response: answer = the LAST non-empty line, which must parse under
    the bench's own extractor; reasoning = everything before it. ("", "") when the last line is not an answer."""
    lines = (content or "").rstrip().split("\n")
    if not lines or bench.extract(lines[-1]) is None:
        return "", ""
    return "\n".join(lines[:-1]).strip(), lines[-1].strip()


def split_response(raw: dict, bench: Any = None) -> tuple[str, str, str]:
    """(reasoning, answer, source) of one API response row. source = "field" (the API's reasoning field) or "inline"
    (the provider left ``<think>...</think>`` in the content) or "none"; "visible" rows (VISIBLE mode) split the content
    with :func:`split_visible` and never read the reasoning field."""
    if raw.get("mode") == "visible":
        r, a = split_visible(raw.get("content") or "", bench)
        return r, a, "visible"
    reasoning = (raw.get("reasoning") or "").strip()
    content = raw.get("content") or ""
    if reasoning:
        return reasoning, content.strip(), "field"
    i = content.find("</think>")
    if i >= 0:
        r = content[:i].replace("<think>", "", 1).strip()
        return r, content[i + len("</think>"):].strip(), "inline"
    return "", content.strip(), "none"


def target_text(reasoning: str, answer: str) -> str:
    """The student's thinking-on response (without the stop token)."""
    return f"<think>\n{reasoning.strip()}\n</think>\n\n{answer.strip()}"


def target_ids(tok: Any, text: str) -> list[int]:
    """Student token ids of a FINISHED response: the text's Qwen3 tokens + <|im_end|> (what the 1.7B would generate)."""
    return tok.encode(text, add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]


def judge(tok: Any, item: Any, raw: dict, n_prompt: int, bench: Any = None) -> dict:
    """Score one teacher sample with the eval's own rules (module doc). Returns the candidate row."""
    from .reason import final_part

    bench = bench or bench_of(item.meta.get("bench", "") if isinstance(item.meta, dict) else "")
    reasoning, answer, src = split_response(raw, bench)
    api_stop = raw.get("finish_reason") == "stop" and not raw.get("error")
    finished = bool(api_stop and reasoning and answer)
    text = target_text(reasoning, answer) if finished else ""
    ids = target_ids(tok, text) if finished else []
    pred = bench.extract(final_part(text)) if finished else None
    correct = bool(finished and bench.check(pred, item))
    cap = budget(n_prompt)
    fits = finished and len(ids) <= cap
    return {"sample": raw["sample"], "finished": finished, "api_stop": api_stop, "reasoning_source": src,
            "pred": pred, "correct": correct, "fits": fits, "gen_tokens": len(ids), "budget": cap,
            "provider": raw.get("provider"), "text": text, "gen_ids": ids,
            "keeper_ok": bool(finished and correct and fits)}


def select_keeper(cands: list[dict]) -> dict | None:
    ok = [c for c in cands if c["keeper_ok"]]
    return min(ok, key=lambda c: (c["gen_tokens"], c["sample"])) if ok else None


def needs_extra(cands: list[dict]) -> bool:
    """True when the FIRST_SAMPLES samples gave no keeper (the runner then draws EXTRA_SAMPLES more)."""
    return select_keeper([c for c in cands if c["sample"] < FIRST_SAMPLES]) is None


# ------------------------------------------------------------------------------------------------ raw rows
def read_raw(paths: list[Path]) -> dict[str, dict[int, dict]]:
    """{item id: {sample: raw row}} of the runner's append-only jsonl (the LAST complete row per (id, sample) wins;
    error rows are kept only when no success row exists)."""
    out: dict[str, dict[int, dict]] = {}
    for p in paths:
        if not Path(p).exists():
            continue
        for line in Path(p).read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a torn last line of a killed run
                continue
            if "id" not in r or "sample" not in r:
                continue
            cur = out.setdefault(r["id"], {}).get(r["sample"])
            if cur is None or cur.get("error") or not r.get("error"):
                out[r["id"]][r["sample"]] = r
    return out


# ------------------------------------------------------------------------------------------------ target file
def build(bench: str, raw_paths: list[Path], out: Path, tok: Any | None = None, items: list[Any] | None = None,
          task_digest: str | None = None, allow_partial: bool = False) -> dict:
    """Write the ``bigqwen`` target file of ``bench`` (train split) to ``out`` (LOCAL; :func:`publish` copies it)."""
    from .reason import outcome

    if tok is None:
        from .registry import load_tokenizer

        tok = load_tokenizer("1.7B")
    if items is None:
        from .taskdata import task_items

        items = task_items(bench, "train")
    if task_digest is None:
        from .taskdata import task_digest as td

        task_digest = td(bench)
    rb = bench_of(bench)
    raw = read_raw(raw_paths)
    rows, cand_all = [], []
    stats = {"items": len(items), "keepers": 0, "samples": 0, "api_errors": 0, "finished": 0, "correct": 0,
             "correct_and_fits": 0, "finished_over_budget": 0, "items_extra_drawn": 0, "missing_items": 0,
             "incomplete_items": 0, "reasoning_source": {}, "providers": {}, "keeper_sample": {}, "cost_usd": 0.0,
             "prompt_tokens": 0, "completion_tokens": 0}
    for it in items:
        samples = raw.get(it.id, {})
        n_prompt = len(prompt_ids(tok, it))
        cands = []
        for s in sorted(samples):
            r = samples[s]
            c_usd = (r.get("usage") or {}).get("cost")
            stats["cost_usd"] += float(c_usd if c_usd is not None else r.get("cost_est") or 0.0)
            stats["prompt_tokens"] += int((r.get("usage") or {}).get("prompt_tokens") or 0)
            stats["completion_tokens"] += int((r.get("usage") or {}).get("completion_tokens") or 0)
            if r.get("error"):
                stats["api_errors"] += 1
                continue
            c = judge(tok, it, r, n_prompt, rb)
            cands.append(c)
            stats["samples"] += 1
            stats["finished"] += c["finished"]
            stats["correct"] += c["correct"]
            stats["correct_and_fits"] += c["keeper_ok"]
            stats["finished_over_budget"] += c["finished"] and not c["fits"]
            stats["reasoning_source"][c["reasoning_source"]] = stats["reasoning_source"].get(c["reasoning_source"], 0) + 1
            stats["providers"][str(c["provider"])] = stats["providers"].get(str(c["provider"]), 0) + 1
        cand_all.extend(cands)
        done = {c["sample"] for c in cands}
        first_done = all(s in done for s in range(FIRST_SAMPLES))
        extra = any(c["sample"] >= FIRST_SAMPLES for c in cands)
        stats["items_extra_drawn"] += extra
        if not cands:
            stats["missing_items"] += 1
        k = select_keeper(cands)
        # complete = the rule has run its course: a keeper, or all 4 samples drawn without one
        complete = k is not None or all(s in done for s in range(FIRST_SAMPLES + EXTRA_SAMPLES))
        if not complete:
            stats["incomplete_items"] += 1
        meta = {"n_samples": len(cands), "n_correct": sum(c["correct"] for c in cands),
                "n_keeper_ok": sum(c["keeper_ok"] for c in cands), "prompt_tokens": n_prompt,
                "budget": budget(n_prompt), "first_done": first_done}
        if k is not None:
            stats["keepers"] += 1
            stats["keeper_sample"][str(k["sample"])] = stats["keeper_sample"].get(str(k["sample"]), 0) + 1
            row = {"id": it.id, "text": k["text"] + "<|im_end|>", "finished": True, "looped": False, "pred": k["pred"],
                   "gold": it.answer, "correct": True, "gen_tokens": k["gen_tokens"], "think_closed": True,
                   "retried": False, "keeper": True, "sample": k["sample"], "provider": k["provider"],
                   "gen_ids": k["gen_ids"], **meta}
        else:
            row = {"id": it.id, "text": "", "finished": False, "looped": False, "pred": None, "gold": it.answer,
                   "correct": False, "gen_tokens": 0, "think_closed": False, "retried": False, "keeper": False,
                   "sample": None, "provider": None, "gen_ids": [], **meta}
        row["outcome"] = outcome(row)
        rows.append(row)
    if (stats["incomplete_items"] or stats["missing_items"]) and not allow_partial:
        raise SystemExit(f"{bench}: {stats['incomplete_items']} items incomplete ({stats['missing_items']} without any "
                         "sample): finish the run first (or --partial for a smoke)")
    kl = [r["gen_tokens"] for r in rows if r["keeper"]]
    stats["keeper_tokens"] = _dist(kl)
    stats["sample_tokens_finished"] = _dist([c["gen_tokens"] for c in cand_all if c["finished"]])
    stats["correct_rate_per_sample"] = round(stats["correct"] / max(stats["samples"], 1), 4)
    stats["yield"] = round(stats["keepers"] / max(len(items), 1), 4)
    stats["cost_usd"] = round(stats["cost_usd"], 4)
    hdr = {"settings": {"targets": KIND, "bench": f"{bench}_task_train", "teacher": _teacher(raw), "thinking": True,
                        "sampling": _sampling(raw), "first_samples": FIRST_SAMPLES, "extra_samples": EXTRA_SAMPLES,
                        "retry_max_new": THINK_RETRY, "rule": RULE, "partial": allow_partial},
           "files": [str(p) for p in raw_paths], "stats": stats, "task_digest": task_digest,
           "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.part")
    tmp.write_text("\n".join([json.dumps(hdr)] + [json.dumps(r, ensure_ascii=False) for r in rows]) + "\n")
    tmp.replace(out)  # same (local) filesystem
    return hdr


def _dist(xs: list[int]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    q = lambda f: s[min(len(s) - 1, int(f * len(s)))]  # noqa: E731
    return {"n": len(s), "mean": round(statistics.fmean(s), 1), "p10": q(.1), "p50": q(.5), "p90": q(.9), "max": s[-1]}


def _teacher(raw: dict[str, dict[int, dict]]) -> list[str]:
    return sorted({str(r.get("model_requested")) for d in raw.values() for r in d.values()})


def _sampling(raw: dict[str, dict[int, dict]]) -> list[dict]:
    seen = {json.dumps(r.get("sampling"), sort_keys=True) for d in raw.values() for r in d.values()}
    return [json.loads(s) for s in sorted(seen)]


def target_path(bench: str) -> Path:
    from .reason import _reason_root

    return _reason_root() / f"{bench}_task_train" / "targets" / f"{KIND}.jsonl"


def publish(bench: str, src: Path) -> Path:
    """ONE whole-file copy of a finished local target file to the shared store (geesefs: copy, no rename)."""
    hdr = json.loads(Path(src).read_text().split("\n", 1)[0])
    if hdr["settings"].get("partial"):
        raise SystemExit(f"{src}: a partial (smoke) target file is never published")
    dst = target_path(bench)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def load_targets(bench: str, path: Path | None = None) -> dict[str, dict]:
    """{item id: row} -- the loader ``kvt.sft_small.target_rows(bench, "train", "bigqwen")`` reproduces once the kind is
    registered (it reads :func:`target_path` with ``kvt.reason.read_results``)."""
    from .reason import read_results

    return read_results(Path(path) if path else target_path(bench))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.gold_traces")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("bench", choices=BENCHES)
    b.add_argument("--raw", nargs="+", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--partial", action="store_true")
    s = sub.add_parser("stats")
    s.add_argument("bench", choices=BENCHES)
    s.add_argument("--raw", nargs="+", required=True)
    p = sub.add_parser("publish")
    p.add_argument("bench", choices=BENCHES)
    p.add_argument("--src", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "publish":
        print(f"[gold_traces] {a.src} -> {publish(a.bench, Path(a.src))}")
        return 0
    out = Path(a.out) if a.cmd == "build" else Path("/tmp") / f".gold_traces_stats_{os.getpid()}.jsonl"
    hdr = build(a.bench, [Path(x) for x in a.raw], out, allow_partial=a.cmd == "stats" or a.partial)
    print(json.dumps(hdr["stats"], indent=1))
    if a.cmd == "stats":
        out.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
