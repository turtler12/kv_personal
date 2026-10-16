"""Off-policy stage-2 responses for the generic self-study prompts (arm G2n8-q38: qwen/qwen3.8-2.4t-a95b; earlier R1-0528 / deepseek-v4-pro-0813 runs were stopped, unused): the EXACT 1,380 rows of
generic-selfstudy v1 answered by an external reasoning model via OpenRouter, packaged as a ``localtext`` corpus
(kvt/reasoning_corpus.py; continuation_source "next": the row's response is the supervised span).

Layout (mirrors G2n8's policy docs, kvt.distill.mixed_thinking_turns): response text =
  thinking-on rows (puzzle, chat):   TAIL + "<think>\\n" + raw reasoning + "\\n</think>\\n\\n" + answer + "<|im_end|>"
  thinking-off rows (code, dialogue, web): TAIL + NO_THINK + answer + "<|im_end|>"
(TAIL = '<|im_end|>\\n<|im_start|>assistant\\n'; NO_THINK = the empty think block). The fit keeps the first
continuation_len (4,096) tokens of it -- the same cap rule as the policy turns (tail + turn <= 4,096).
Thinking-off rows are requested with the reasoning EXCLUDED from the reply (OpenRouter ``reasoning.exclude``; a reasoning
model still reasons internally, only the visible answer is used); thinking-on rows with the raw reasoning returned.

The OpenRouter key is read from $OPENROUTER_API_KEY or /root/.openrouter_key (tools/qmsum_score.read_key) and never
printed, logged or written. Raw replies (+ usage / cost / provider) go to --raw-dir, one json per row; resumable.

    python tools/selfstudy_teacher.py models --match deepseek
    python tools/selfstudy_teacher.py probe --model qwen/qwen3.8-2.4t-a95b
    python tools/selfstudy_teacher.py generate --model qwen/qwen3.8-2.4t-a95b --raw-dir /root/r4/data/q38_raw --workers 8
    python tools/selfstudy_teacher.py package --raw-dir /root/r4/data/q38_raw --name generic-selfstudy-q38
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
MODELS = "https://openrouter.ai/api/v1/models"
KEY_FILE = "/root/.openrouter_key"
SETTINGS = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 12_000}
REASONING = {True: {"enabled": True}, False: {"exclude": True}}  # per thinking flag; --on-reasoning / --off-reasoning
SOURCE = "generic-selfstudy"


def read_key() -> str:
    from qmsum_score import read_key as rk

    key = rk(KEY_FILE)
    if not key:
        raise SystemExit("no OpenRouter key ($OPENROUTER_API_KEY unset and /root/.openrouter_key missing)")
    return key


def messages(prefix: str) -> list[dict]:
    """The chat messages of a rendered prompt ('<|im_start|>role\\ncontent<|im_end|>\\n' turns, the last one open)."""
    out = []
    for seg in prefix.split("<|im_start|>")[1:]:
        role, _, body = seg.partition("\n")
        out.append({"role": role, "content": body.removesuffix("<|im_end|>\n").removesuffix("<|im_end|>")})
    if not out or out[-1]["role"] != "user":
        raise ValueError("prompt does not end in a user turn")
    return out


def body(model: str, row: dict) -> dict:
    b = {"model": model, **SETTINGS, "messages": messages(row["prefix"]), "usage": {"include": True},
         "reasoning": REASONING[bool(row["thinking"])]}
    return b


def post(key: str, b: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(ENDPOINT, data=json.dumps(b).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ask(key: str, model: str, row: dict, attempts: int = 6) -> dict:
    """One row's reply: {content, reasoning, finish_reason, usage, model, provider, attempts, error}. Accepted when
    content is non-empty (thinking-on rows: also a non-empty reasoning) or the reply hit the length limit."""
    info: dict[str, Any] = {"attempts": 0}
    for a in range(attempts):
        info["attempts"] = a + 1
        try:
            resp = post(key, body(model, row))
            ch = (resp.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            info["reasoning_details_types"] = sorted({str(d.get("type")) for d in msg.get("reasoning_details") or []})
            info.update(content=msg.get("content") or "", reasoning=msg.get("reasoning") or "",
                        finish_reason=ch.get("finish_reason"), usage=resp.get("usage"), model=resp.get("model"),
                        provider=resp.get("provider"), error=(resp.get("error") or {}).get("message"))
            ok = (info["content"].strip() and (info["reasoning"].strip() or not row["thinking"])) or \
                info["finish_reason"] == "length"
            if ok and not info["error"]:
                return info
            info["error"] = info["error"] or f"finish {info['finish_reason']!r}, content {len(info['content'])} " \
                                             f"chars, reasoning {len(info['reasoning'])} chars"
        except Exception as e:  # noqa: BLE001  (rate limits / transient errors: back off and retry)
            info["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        time.sleep(min(60.0, 2.0 ** a) * (1 + 0.25 * random.random()))
    return info


def rows() -> list[dict]:
    from kvt.reasoning_corpus import selfstudy_rows

    return selfstudy_rows(SOURCE, 1380, None)


def raw_name(row: dict) -> str:
    return hashlib.sha256(row["id"].encode()).hexdigest()[:20] + ".json"


# ---------------------------------------------------------------------------------------------- commands
def cmd_models(a: argparse.Namespace) -> None:
    with urllib.request.urlopen(MODELS, timeout=60) as r:
        data = json.loads(r.read())["data"]
    for m in data:
        if a.match.lower() in m["id"].lower():
            p = m.get("pricing", {})
            print(m["id"], m.get("created"), m.get("context_length"), "prompt", p.get("prompt"), "completion",
                  p.get("completion"), "params", ",".join(m.get("supported_parameters") or [])[:200])


def cmd_probe(a: argparse.Namespace) -> None:
    key = read_key()
    rs = rows()
    pick = [next(r for r in rs if r["thinking"]), next(r for r in rs if not r["thinking"] and r["prefix_tokens"] < 2500)]
    for r in pick:
        t0 = time.time()
        info = ask(key, a.model, r, attempts=2)
        print(json.dumps({"id": r["id"], "thinking": r["thinking"], "model": info.get("model"),
                          "provider": info.get("provider"), "finish": info.get("finish_reason"),
                          "reasoning_chars": len(info.get("reasoning") or ""), "content_chars": len(info.get("content") or ""),
                          "reasoning_details_types": info.get("reasoning_details_types"),
                          "usage": {k: (info.get("usage") or {}).get(k) for k in ("prompt_tokens", "completion_tokens",
                                                                                   "cost")},
                          "error": info.get("error"), "s": round(time.time() - t0)}))
        print("  reasoning head:", repr((info.get("reasoning") or "")[:300]))
        print("  content head:", repr((info.get("content") or "")[:300]))


def cmd_generate(a: argparse.Namespace) -> None:
    key = read_key()
    rd = Path(a.raw_dir)
    rd.mkdir(parents=True, exist_ok=True)
    rs = rows()
    todo = [r for r in rs if not (rd / raw_name(r)).exists()]
    lock = threading.Lock()
    tot = {"cost": 0.0, "done": 0, "failed": 0}

    def one(r: dict) -> None:
        info = ask(key, a.model, r)
        ok = bool(info.get("content", "").strip() or info.get("finish_reason") == "length") and not info.get("error")
        rec = {"id": r["id"], "family": r["family"], "thinking": r["thinking"], "request_model": a.model,
               "settings": SETTINGS, "reasoning_request": REASONING[bool(r["thinking"])], **info,
               "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with lock:
            tot["cost"] += float((info.get("usage") or {}).get("cost") or 0.0)
            if ok:
                (rd / raw_name(r)).write_text(json.dumps(rec))
                tot["done"] += 1
            else:
                tot["failed"] += 1
                (rd / ("failed-" + raw_name(r))).write_text(json.dumps(rec))
            if (tot["done"] + tot["failed"]) % 20 == 0:
                print(f"[teacher] {tot['done']} ok / {tot['failed']} failed of {len(todo)}; cost ${tot['cost']:.2f}",
                      flush=True)
            if tot["cost"] > a.max_cost:
                print(f"[teacher] cost cap ${a.max_cost} reached; stopping", flush=True)
                os._exit(4)

    print(f"[teacher] {len(todo)} rows to request ({len(rs) - len(todo)} stored), model {a.model}, {a.workers} workers",
          flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    print(f"[teacher] done: {tot['done']} ok, {tot['failed']} failed; this run's cost ${tot['cost']:.2f}", flush=True)


def redo_needed(rec: dict) -> bool:
    """A thinking-off row whose visible answer is missing or unfinished (empty content, or finish != stop): the model
    spent max_tokens on its excluded internal reasoning (or the provider errored)."""
    return (not rec["thinking"]) and (not (rec.get("content") or "").strip() or rec.get("finish_reason") != "stop")


def cmd_redo(a: argparse.Namespace) -> None:
    """Re-request the thinking-off rows flagged by redo_needed with a larger max_tokens (same model, sampling and
    reasoning request); old replies are archived to <raw-dir>/_superseded/<round>/ (never deleted). Up to --rounds
    tries per row; rows still flagged after the last round are listed (their newest reply is kept)."""
    key = read_key()
    rd = Path(a.raw_dir)
    SETTINGS["max_tokens"] = a.max_tokens
    rs = {raw_name(r): r for r in rows()}
    total = 0.0
    for rnd in range(1, a.rounds + 1):
        todo = [(n, r) for n, r in rs.items() if (rd / n).exists() and redo_needed(json.loads((rd / n).read_text()))]
        print(f"[redo] round {rnd}: {len(todo)} rows flagged (max_tokens {a.max_tokens})", flush=True)
        if not todo:
            break
        arch = rd / "_superseded" / f"round{rnd}"
        arch.mkdir(parents=True, exist_ok=True)

        def one(nr: tuple) -> float:
            n, r = nr
            info = ask(key, a.model, r)
            rec = {"id": r["id"], "family": r["family"], "thinking": r["thinking"], "request_model": a.model,
                   "settings": dict(SETTINGS), "reasoning_request": REASONING[bool(r["thinking"])], **info,
                   "redo_round": rnd, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            if info.get("error") and not (info.get("content") or "").strip():
                (arch / ("failed-" + n)).write_text(json.dumps(rec))  # keep the old reply in place
            else:
                (rd / n).replace(arch / n)
                (rd / n).write_text(json.dumps(rec))
            return float((info.get("usage") or {}).get("cost") or 0.0)

        with ThreadPoolExecutor(a.workers) as ex:
            c = sum(ex.map(one, todo))
        total += c
        print(f"[redo] round {rnd} cost ${c:.2f}", flush=True)
    left = [r["id"] for n, r in rs.items() if (rd / n).exists() and redo_needed(json.loads((rd / n).read_text()))]
    print(f"[redo] done; cost ${total:.2f}; still flagged {len(left)}: {left}", flush=True)


def response_text(rec: dict) -> str:
    from kvt.reason import NO_THINK
    from kvt.reasoning_corpus import TAIL

    ans = (rec.get("content") or "").strip()
    end = "<|im_end|>" if rec.get("finish_reason") == "stop" else ""
    if rec["thinking"]:
        return f"{TAIL}<think>\n{(rec.get('reasoning') or '').strip()}\n</think>\n\n{ans}{end}"
    return f"{TAIL}{NO_THINK}{ans}{end}"


def cmd_package(a: argparse.Namespace) -> None:
    from collections import Counter

    from kvt.generic_data import selfstudy_path
    from kvt.registry import load_tokenizer

    tok = load_tokenizer("8B")
    rd = Path(a.raw_dir)
    rs = rows()
    out, models, providers, cost = [], Counter(), Counter(), 0.0
    maxtok, finish = Counter(), Counter()
    for r in rs:
        p = rd / raw_name(r)
        if not p.exists():
            raise SystemExit(f"missing reply for {r['id']} ({p}); rerun generate")
        rec = json.loads(p.read_text())
        text = response_text(rec)
        n = len(tok.encode(text, add_special_tokens=False))
        models[rec.get("model")] += 1
        maxtok[str((rec.get("settings") or {}).get("max_tokens"))] += 1
        finish[f"{'on' if rec['thinking'] else 'off'}:{rec.get('finish_reason')}"] += 1
        providers[rec.get("provider")] += 1
        cost += float((rec.get("usage") or {}).get("cost") or 0.0)
        out.append({**{k: r[k] for k in ("id", "family", "category", "source", "parts", "template", "thinking",
                                         "prefix", "prefix_tokens")},
                    "response": text, "response_tokens": n, "teacher_finish": rec.get("finish_reason")})
    path = selfstudy_path(a.name)
    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out).encode("utf-8")
    path.write_bytes(payload)
    meta = {"name": a.name, "n": len(out), "sha256": hashlib.sha256(payload).hexdigest(), "from": f"{SOURCE} v1",
            "teacher_models": dict(models), "providers": dict(providers), "settings": SETTINGS,
            "max_tokens_per_row": dict(maxtok), "finish_per_row": dict(finish),
            "empty_answers_off": sum(1 for x in out if not x["thinking"] and x["response"].endswith("</think>\n\n")),
            "reasoning_requests": sorted({json.dumps(json.loads(p.read_text()).get("reasoning_request"), sort_keys=True)
                                         for p in rd.glob("*.json") if not p.name.startswith("failed")}),
            "cost_usd_usage_field": round(cost, 4), "layout": "TAIL + <think>\\n{reasoning}\\n</think>\\n\\n{answer}"
                                                               "<|im_end|> (on) / TAIL + NO_THINK + answer + <|im_end|> (off)"}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("models")
    p.add_argument("--match", default="deepseek")
    p = sub.add_parser("probe")
    p.add_argument("--model", required=True)
    p = sub.add_parser("generate")
    p.add_argument("--model", required=True)
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-cost", type=float, default=60.0, help="stop when this run's usage cost exceeds it (USD)")
    p = sub.add_parser("redo")
    p.add_argument("--model", required=True)
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=32_000)
    p.add_argument("--rounds", type=int, default=2)
    p = sub.add_parser("package")
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--name", required=True)
    for q in (sub.choices["probe"], sub.choices["generate"], sub.choices["redo"]):
        q.add_argument("--on-reasoning", default=None, help='JSON reasoning object for thinking-on rows, e.g. {"effort": "high"}')
        q.add_argument("--off-reasoning", default=None, help='JSON reasoning object for thinking-off rows, e.g. {"enabled": false}')
    a = ap.parse_args()
    if getattr(a, "on_reasoning", None):
        REASONING[True] = json.loads(a.on_reasoning)
    if getattr(a, "off_reasoning", None):
        REASONING[False] = json.loads(a.off_reasoning)
    {"models": cmd_models, "probe": cmd_probe, "generate": cmd_generate, "redo": cmd_redo,
     "package": cmd_package}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
