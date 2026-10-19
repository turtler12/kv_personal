#!/usr/bin/env python3
"""QMSum scoring AFTER generation (instructions/1014_code_summ.md §2 "key facts", §4): key-fact recall with an API judge
(Gemini 2.5 Flash via OpenRouter), plus ROUGE-L (stemmed) and answer length in words. CPU + network; never inside a
kvt.reason generation job.

1. ``facts``: key facts of every EVAL reference (the 274 items of kvt.reason ``qmsum``), extracted ONCE with
   :data:`FACTS_PROMPT` (= tools/gen_pilot.py JUDGE_FACTS) and frozen in ``<reason root>/qmsum/keyfacts_gemini-2.5-flash
   .json`` with a header (model id, reasoning setting, max_tokens, temperature, date, prompt sha256, eval-set sha256).
   Every item must get 2-8 facts (re-asked up to ``--attempts`` times, else the command stops and reports; nothing is
   written). An existing file is never overwritten (``--force`` to rebuild deliberately).
2. ``judge``: ONE ``.scores.jsonl`` per kvt.reason result file (first pass and out-of-budget retry are separate files),
   written beside it in a ``_scores/`` subdirectory (``<dir>/_scores/<result>.scores.jsonl``). A row per item: item id, sha256 of that row's generated text, who
   generated it (native files are model-keyed: ``native:<model>:<full|qonly>``; transfer files: the arm), outcome,
   ``score`` = key-fact recall = supported / total, the supported fact numbers, ``rougeL``, ``words``, scorer version,
   judge model + reasoning setting, the key-fact file's sha256, the judge's finish_reason / provider.
   * looped / out_of_budget / empty answers: recall 0 without a judge call (``judged`` false; counted).
   * a judge reply with empty content, no parsable list (or numbers outside 1..n), or a finish_reason other than
     "stop" is MISSING, never 0: retried with backoff (``--attempts``); still missing -> the row is written with
     ``score`` null and the arm is incomplete (tools/gen_analyze.py leaves it pending). A re-run re-judges only missing
     rows and rows whose text / key facts / scorer version / judge changed.
3. Python API for analyzers: ``kvt.gen_qmsum.arm_scores(first, retry, ids)`` (first pass + retry merged, each item's
   score from the file its row came from; the same shape as kvt.gen_deveval.arm_scores), ``kvt.gen_qmsum.load_scores``.

The OpenRouter key: ``$OPENROUTER_API_KEY`` (export it into THIS job's environment only, e.g.
``OPENROUTER_API_KEY="$(cat /root/.openrouter_key)" python tools/qmsum_score.py ...``) or ``--key-file`` (default
/root/.openrouter_key). It is never printed, logged or written anywhere; without it the command stops before any call.

    python tools/qmsum_score.py facts                          # once (frozen)
    python tools/qmsum_score.py judge --pair 1.7B-8B           # every qmsum result file of the pair (+ natives)
    python tools/qmsum_score.py judge --file <result.jsonl> ...
    python tools/qmsum_score.py summary --pair 1.7B-8B         # per-arm recall / ROUGE-L / words / missing (no API)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BENCH = "qmsum"
SCORER_VERSION = "qmsum-score-v1"
JUDGE_MODEL = "google/gemini-2.5-flash"     # OpenRouter model id (pinned; the stable GA model, not a preview alias)
TEMPERATURE = 0
REASONING = {"max_tokens": 1024, "exclude": True}  # pinned thinking budget (OpenRouter `reasoning`); text not returned
FACTS_MAX_TOKENS = 4096                     # completion budget incl. reasoning (a small one gets eaten by thinking)
JUDGE_MAX_TOKENS = 4096
FACT_RANGE = (2, 8)
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
KEY_FILE = "/root/.openrouter_key"
KEYFACTS_NAME = "keyfacts_gemini-2.5-flash.json"
# the pilot's prompts (tools/gen_pilot.py JUDGE_FACTS / JUDGE_API_SUPPORT), frozen here verbatim
FACTS_PROMPT = ("Below is a reference answer to a query about a meeting. List its key facts as short, self-contained "
                "statements (one fact each, no pronouns without referents), one per line, each line starting with "
                "'- '. List between 2 and 8 facts; only facts actually stated in the reference.\n\nQuery: {query}\n\n"
                "Reference answer:\n{ref}")
SUPPORT_PROMPT = ("Below are numbered facts and a summary. For each fact, decide whether it is stated in, or clearly "
                  "implied by, the summary. Reply with JSON only: a list of the numbers of the supported facts, e.g. "
                  "[1, 3]. Reply [] if none.\n\nFacts:\n{facts}\n\nSummary:\n{summary}")
ZERO_OUTCOMES = ("looped", "out_of_budget")  # scored 0 without a judge call (as an empty answer)


from kvt.gen_qmsum import load_scores, read_score_rows, scores_path, sha256_text  # noqa: E402,F401  (the API)


# ------------------------------------------------------------------------------------------------ parsing (pure)
def parse_facts(text: str | None) -> list[str] | None:
    """Key facts of an extraction reply: lines starting with '- ' (stripped). None = unusable (no fact lines)."""
    if not text:
        return None
    facts = [ln.strip()[2:].strip() for ln in text.splitlines() if ln.strip().startswith("- ")]
    facts = [f for f in facts if f]
    return facts or None


def parse_support(text: str | None, n_facts: int) -> list[int] | None:
    """Supported fact numbers of a judge reply: the reply must hold exactly one JSON list of integers (a ```json fence
    is allowed), every number in 1..n_facts. None = missing (empty, no list, several lists, numbers out of range)."""
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t).strip()
    lists = re.findall(r"\[[^\[\]]*\]", t)
    if len(lists) != 1:
        return None
    try:
        vals = json.loads(lists[0])
    except json.JSONDecodeError:
        return None
    if not isinstance(vals, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
        return None
    if any(v < 1 or v > n_facts for v in vals):
        return None
    return sorted(set(vals))


def words(text: str) -> int:
    return len(text.split())


_ROUGE = None


ROUGE_REQ = "rouge-score==0.1.2"  # + nltk (Porter stemmer); not in the kvt lockfile: install into the scoring venv


def rouge_l(reference: str, text: str) -> float:
    """ROUGE-L F-measure, stemmed (rouge-score; the pilot's setting)."""
    global _ROUGE
    if _ROUGE is None:
        from rouge_score import rouge_scorer

        _ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return float(_ROUGE.score(reference, text)["rougeL"].fmeasure)


def answer_text(row: dict) -> str:
    """The visible answer of a stored kvt.reason row (stop token removed; thinking off has no think text)."""
    from kvt.chat import ERNIE4_5
    from kvt.reason import final_part

    text = final_part(row["text"])
    for stop in ERNIE4_5.stop_tokens:  # 1018: an ERNIE row ends with its stop token (suffix only; Qwen text unchanged)
        text = text.removesuffix(stop)
    return text.strip()


# ------------------------------------------------------------------------------------------------ API
class Judge:
    """OpenRouter chat completion with the pinned settings. ``post(body) -> response dict`` is injectable (tests)."""

    def __init__(self, key: str | None, *, post: Callable[[dict], dict] | None = None, attempts: int = 6,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._key = key
        self.post = post or self._http_post
        self.attempts = attempts
        self.sleep = sleep

    def _http_post(self, body: dict) -> dict:
        import urllib.request

        req = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {self._key}",
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())

    def body(self, prompt: str, max_tokens: int) -> dict:
        return {"model": JUDGE_MODEL, "temperature": TEMPERATURE, "max_tokens": max_tokens, "reasoning": REASONING,
                "messages": [{"role": "user", "content": prompt}]}

    def ask(self, prompt: str, max_tokens: int, accept: Callable[[str], Any]) -> tuple[Any, dict]:
        """(parsed value or None, info). A reply counts only with finish_reason "stop", non-empty content and
        ``accept(content)`` not None; otherwise retried with exponential backoff + jitter (HTTP errors too)."""
        info: dict[str, Any] = {"attempts": 0, "finish_reason": None, "provider": None, "error": None}
        for attempt in range(self.attempts):
            info["attempts"] = attempt + 1
            try:
                resp = self.post(self.body(prompt, max_tokens))
                choice = (resp.get("choices") or [{}])[0]
                content = (choice.get("message") or {}).get("content")
                info.update(finish_reason=choice.get("finish_reason"), provider=resp.get("provider"),
                            model=resp.get("model"), error=(resp.get("error") or {}).get("message"))
                if info["finish_reason"] == "stop" and content and content.strip():
                    val = accept(content)
                    if val is not None:
                        info["error"] = None
                        return val, info
                    info["error"] = "unparsable reply"
                elif not info["error"]:
                    info["error"] = f"finish_reason {info['finish_reason']!r}, content {'empty' if not content else 'set'}"
            except Exception as e:  # noqa: BLE001  (rate limits / transient network errors: back off and retry)
                info["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            if attempt + 1 < self.attempts:
                self.sleep(min(60.0, 2.0 ** attempt) * (1 + 0.25 * random.random()))
        return None, info


def read_key(key_file: str) -> str | None:
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key.strip()
    p = Path(key_file)
    return p.read_text().strip() or None if p.exists() else None


# ------------------------------------------------------------------------------------------------ files
def reason_root() -> Path:
    from kvt import reason as R

    return R._reason_root()


def keyfacts_path() -> Path:
    # qmsum_span (1015 diagnostic) = a subset of the eval items with the same queries / references: the eval's file
    # qmsum_think (1018: the eval's items generated with thinking) = the eval's items too
    return reason_root() / ("qmsum" if BENCH in ("qmsum_span", "qmsum_think") else BENCH) / KEYFACTS_NAME


def eval_items() -> list[Any]:
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    return R.REASON_BENCHES[BENCH].load()


def eval_sha(items: list[Any]) -> str:
    return sha256_text(json.dumps([[it.id, it.meta.get("query"), it.answer] for it in items], ensure_ascii=False))


def query_of(it: Any) -> str:
    """The item's query: eval items carry it in meta; task items (kvt.taskdata) only in the question text."""
    q = it.meta.get("query")
    return q if q else it.question.split("Query:", 1)[1]


def load_keyfacts(path: Path | None = None) -> tuple[dict, str]:
    """(file dict, sha256 of the file bytes)."""
    p = path or keyfacts_path()
    data = p.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def who_of(settings: dict) -> str:
    """Model-keyed for native files (shared across pairs), the arm for pair-keyed files."""
    if "native" in settings:
        return f"native:{settings.get('model')}:{settings['native']}"
    return str(settings.get("arm"))


def _header(path: Path) -> dict:
    with path.open() as f:
        return json.loads(f.readline() or "{}")


# ------------------------------------------------------------------------------------------------ commands
def extract_facts(items: list[Any], judge: Judge, *, workers: int = 8) -> tuple[dict[str, list[str]], dict]:
    """Key facts per eval item; failures (no 2-8 facts after the retries) are returned, not raised."""
    lo, hi = FACT_RANGE

    def accept(text: str) -> list[str] | None:
        f = parse_facts(text)
        return f if f is not None and lo <= len(f) <= hi else None

    def one(it: Any) -> tuple[str, list[str] | None, dict]:
        val, info = judge.ask(FACTS_PROMPT.format(query=query_of(it).strip(), ref=it.answer.strip()),
                              FACTS_MAX_TOKENS, accept)
        return it.id, val, info

    facts, failed = {}, {}
    with ThreadPoolExecutor(workers) as ex:
        for i, val, info in ex.map(one, items):
            if val is None:
                failed[i] = info
            else:
                facts[i] = val
    return facts, failed


def cmd_facts(a: argparse.Namespace) -> int:
    out = Path(a.out) if a.out else keyfacts_path()
    if out.exists() and not a.force:
        print(f"[qmsum_score] {out} exists (frozen); --force to rebuild")
        return 0
    key = read_key(a.key_file)
    if not key:
        print(f"[qmsum_score] BLOCKED: no OpenRouter key ($OPENROUTER_API_KEY unset and {a.key_file} missing); "
              "no API call made", file=sys.stderr)
        return 2
    items = eval_items()
    facts, failed = extract_facts(items, Judge(key, attempts=a.attempts), workers=a.workers)
    if failed:
        print(f"[qmsum_score] STOP: {len(failed)} eval items without 2-8 key facts after {a.attempts} attempts "
              f"(nothing written): " + json.dumps({k: v for k, v in list(failed.items())[:10]}), file=sys.stderr)
        return 1
    rec = {"header": {"model": JUDGE_MODEL, "reasoning": REASONING, "temperature": TEMPERATURE,
                      "max_tokens": FACTS_MAX_TOKENS, "date": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                      "prompt": FACTS_PROMPT, "prompt_sha256": sha256_text(FACTS_PROMPT), "fact_range": FACT_RANGE,
                      "bench": BENCH, "n_items": len(items), "eval_sha256": eval_sha(items),
                      "scorer_version": SCORER_VERSION},
           "facts": {it.id: facts[it.id] for it in items}}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".{os.getpid()}.part")
    tmp.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    n = [len(v) for v in facts.values()]
    print(f"[qmsum_score] key facts for {len(facts)} items ({min(n)}-{max(n)} each, mean {sum(n) / len(n):.2f}) -> "
          f"{out} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()[:16]}")
    return 0


def score_row(row: dict, item: Any, facts: list[str], judge: Judge | None, base: dict) -> dict:
    """One score row (see the module doc). ``judge`` None = do not call the API (judgment stays missing)."""
    text = answer_text(row)
    out = {**base, "id": row["id"], "text_sha256": sha256_text(row["text"]), "outcome": row["outcome"],
           "words": words(text), "rougeL": rouge_l(item.answer, text) if text else 0.0, "n_facts": len(facts)}
    if row["outcome"] in ZERO_OUTCOMES or not text:
        return {**out, "score": 0.0, "supported": [], "judged": False,
                "zero_reason": row["outcome"] if row["outcome"] in ZERO_OUTCOMES else "empty"}
    if judge is None:
        return {**out, "score": None, "supported": None, "judged": False, "missing": "no judge call"}
    prompt = SUPPORT_PROMPT.format(facts="\n".join(f"{n + 1}. {x}" for n, x in enumerate(facts)), summary=text)
    sup, info = judge.ask(prompt, JUDGE_MAX_TOKENS, lambda t: parse_support(t, len(facts)))
    out.update(finish_reason=info.get("finish_reason"), provider=info.get("provider"), attempts=info["attempts"])
    if sup is None:
        return {**out, "score": None, "supported": None, "judged": False, "missing": info.get("error")}
    return {**out, "score": len(sup) / len(facts), "supported": sup, "judged": True}


def judge_file(result: Path, items: dict[str, Any], kf: dict, kf_sha: str, judge: Judge | None, *,
               workers: int = 8, flush_every: int = 20) -> dict[str, int]:
    """Score every row of one result file into its .scores.jsonl (resumable; see the module doc)."""
    from kvt import reason as R

    head = _header(result)
    settings = head.get("settings") or {}
    if settings.get("bench") != BENCH:
        raise ValueError(f"{result}: not a {BENCH} result file (bench {settings.get('bench')!r})")
    from kvt import reason_benches  # noqa: F401

    # answers re-extracted from the stored text with the registered bench (outcome: correct = finished, non-empty)
    rows = {i: r for i, r in R.read_results(result, R.REASON_BENCHES[BENCH], items).items() if i in items}
    spath = scores_path(result)
    base = {"who": who_of(settings), "scorer_version": SCORER_VERSION, "judge_model": JUDGE_MODEL,
            "reasoning": REASONING, "keyfacts_sha256": kf_sha}
    have = read_score_rows(spath)

    def current(i: str) -> bool:
        r = have.get(i)
        return bool(r) and r.get("score") is not None and r.get("text_sha256") == sha256_text(rows[i]["text"]) \
            and all(r.get(k) == v for k, v in base.items())

    todo = [i for i in rows if not current(i)]
    if not spath.exists():
        spath.parent.mkdir(parents=True, exist_ok=True)
        spath.write_text(json.dumps({"scores_of": str(result), "result_settings": settings, **base,
                                     "keyfacts_file": str(keyfacts_path())}) + "\n")
    lock, pending = threading.Lock(), []

    def flush() -> None:
        with lock:
            if pending:
                with spath.open("a") as f:
                    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in pending)
                pending.clear()

    def one(i: str) -> dict:
        r = score_row(rows[i], items[i], kf["facts"][i], judge, base)
        with lock:
            pending.append(r)
            n = len(pending)
        if n >= flush_every:
            flush()
        return r

    done = []
    try:
        with ThreadPoolExecutor(workers) as ex:
            done = list(ex.map(one, todo))
    finally:
        flush()
    final = load_scores(result, rows)
    missing = sum(1 for r in final.values() if r.get("score") is None)
    counts = {"rows": len(rows), "scored_now": len(done), "missing": missing,
              "zero": sum(1 for r in final.values() if r.get("zero_reason")), "unscored": len(rows) - len(final)}
    print(f"[qmsum_score] {result.parent.name}/{result.name}: {json.dumps(counts)} -> {spath.name}", flush=True)
    return counts


def result_files(pair: str | None, files: list[str]) -> list[Path]:
    import reason_ci as RC

    out = [Path(f) for f in files]
    if pair:
        for af in RC.discover(BENCH, pair, first_max_new=_first_max_new()).values():
            out += [p for p in (af.first, af.retry) if p is not None]
    return list(dict.fromkeys(out))


def _first_max_new() -> int:
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    return R.REASON_BENCHES[BENCH].max_new


def cmd_judge(a: argparse.Namespace) -> int:
    try:
        rouge_l("a b", "a b")
    except ModuleNotFoundError as e:
        raise SystemExit(f"{e}: install {ROUGE_REQ} into this venv first (uv pip install --python {sys.executable} "
                         f"{ROUGE_REQ})") from e
    kf, kf_sha = load_keyfacts(Path(a.keyfacts) if a.keyfacts else None)
    items = {it.id: it for it in eval_items()}
    if BENCH == "qmsum_span":  # subset of the eval
        from kvt import reason as R  # noqa: N812
        from kvt import reason_benches  # noqa: F401
        # (the span items are the eval's specific queries): every item must be an eval item with the same query + reference
        full = {it.id: it for it in R.REASON_BENCHES["qmsum"].load()}
        if kf["header"]["eval_sha256"] != eval_sha(list(full.values())) or not set(items) <= set(kf["facts"]) or any(
                (query_of(it), it.answer) != (query_of(full[i]), full[i].answer) for i, it in items.items()):
            raise SystemExit("qmsum_span items do not match the frozen eval key facts")
    elif kf["header"]["eval_sha256"] != eval_sha(list(items.values())) or set(kf["facts"]) != set(items):
        raise SystemExit("key-fact file does not match the current qmsum eval set")
    files = result_files(a.pair, a.file)
    if not files:
        print("[qmsum_score] no result files found")
        return 0
    key = read_key(a.key_file)
    if not key:
        print(f"[qmsum_score] BLOCKED: no OpenRouter key ($OPENROUTER_API_KEY unset and {a.key_file} missing); "
              "no API call made", file=sys.stderr)
        return 2
    judge = Judge(key, attempts=a.attempts)
    bad = 0
    for p in files:
        c = judge_file(p, items, kf, kf_sha, judge, workers=a.workers)
        bad += c["missing"]
    if bad:
        print(f"[qmsum_score] {bad} judgments still MISSING (score null; arms incomplete) -- re-run to retry them")
        return 1
    return 0


def cmd_summary(a: argparse.Namespace) -> int:
    """Per arm (first pass + retry): items, scored, missing judgments, recall / ROUGE-L / words over the scored."""
    import reason_ci as RC
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    bench = R.REASON_BENCHES[BENCH]
    items = {it.id: it for it in bench.load()}
    for arm, f in sorted(RC.discover(BENCH, a.pair, first_max_new=bench.max_new).items()):
        first = {i: r for i, r in R.read_results(f.first, bench, items).items() if i in items}
        retry = {i: r for i, r in R.read_results(f.retry, bench, items).items() if i in items} if f.retry else {}
        sa, sb = load_scores(f.first, first), (load_scores(f.retry, retry) if f.retry else {})
        rows = [(sb if m["retried"] else sa).get(i) for i, m in R.merge_retry(first, retry).items()]
        sc = [r for r in rows if r is not None and r.get("score") is not None]
        miss = sum(1 for r in rows if r is not None and r.get("score") is None)
        mean = lambda k: sum(float(r[k]) for r in sc) / max(len(sc), 1)  # noqa: E731
        print(f"{arm:40s} items={len(rows):4d}/{len(items)} scored={len(sc):4d} missing={miss:3d} "
              f"recall={mean('score'):.3f} ROUGE-L={mean('rougeL'):.3f} words={mean('words'):.0f} "
              f"zero(looped/oob/empty)={sum(1 for r in sc if r.get('zero_reason'))}")
    return 0


BENCHES = ("qmsum", "qmsum_task_val", "qmsum_task_train", "qmsum_span", "qmsum_think")


def set_bench(name: str) -> None:
    """Which kvt.reason bench the commands work on (default the eval, ``qmsum``). ``qmsum_task_val`` (1015 val
    selection): its own frozen key-fact file <reason root>/qmsum_task_val/keyfacts_..., the SAME prompt / judge /
    settings; items = the task val split (references = the release's answers)."""
    global BENCH
    if name not in BENCHES:
        raise SystemExit(f"--bench {name!r}: one of {BENCHES}")
    BENCH = name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/qmsum_score.py")
    ap.add_argument("--bench", default="qmsum", help=f"one of {BENCHES} (default the eval)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("facts", help="extract + freeze the eval references' key facts (once)")
    f.add_argument("--out", default=None)
    f.add_argument("--force", action="store_true")
    j = sub.add_parser("judge", help="score result files into <result>.scores.jsonl")
    j.add_argument("--pair", default=None, help="every qmsum result file of this pair (first pass + retry, natives)")
    j.add_argument("--file", nargs="*", default=[])
    j.add_argument("--keyfacts", default=None)
    s = sub.add_parser("summary", help="per-arm recall / ROUGE-L / words / missing judgments (no API)")
    s.add_argument("--pair", required=True)
    for p in (f, j):
        p.add_argument("--key-file", default=KEY_FILE)
        p.add_argument("--attempts", type=int, default=6)
        p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    set_bench(a.bench)
    return {"facts": cmd_facts, "judge": cmd_judge, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
