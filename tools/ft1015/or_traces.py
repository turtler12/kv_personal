"""1015 bigqwen targets: sample a big open-weight Qwen's thinking-on answers to a task bench's TRAIN items via
OpenRouter (rejection-sampling rule and target format: kvt/gold_traces.py).

Append-only, resumable raw jsonl keyed by (item id, sample index): one row per API response (or a final error row);
a re-run skips every (id, sample) with a success row and retries error rows. Phase 1 draws samples 0..1 for every item;
phase 2 draws samples 2..3 only for items whose first two gave no keeper (kvt.gold_traces.needs_extra). A running cost
tally over every raw file of the ledger (all benches) stops new requests at --cap USD.

The API key is read from the environment (OPENROUTER_API_KEY) and is never printed or written: rows hold the response
body fields only (no request / response headers).

    OPENROUTER_API_KEY="$(cat /root/.openrouter_key)" python tools/ft1015/or_traces.py --bench zebralogic \\
        --model qwen/qwen3-235b-a22b-thinking-2507 --provider venice --out /root/b3/or/raw/zebralogic.<slug>.jsonl \\
        --ledger '/root/b3/or/raw/*.jsonl' --cap 200 --concurrency 24 [--limit 5]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kvt import gold_traces as G  # noqa: E402
from kvt.reason import SAMPLING  # noqa: E402

URL = "https://openrouter.ai/api/v1/chat/completions"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


def err_text(e: object) -> str:
    """An API error as code + message only (never its metadata: OpenRouter attaches response headers there)."""
    if isinstance(e, dict):
        return f"{e.get('code')} {str(e.get('message'))[:300]}"
    return str(e)[:300]


def row_cost(row: dict) -> float:
    """USD of one raw row: the API's usage.cost, else the estimate stored at write time (cost_est)."""
    c = (row.get("usage") or {}).get("cost")
    return float(c) if c is not None else float(row.get("cost_est") or 0.0)


class Ledger:
    """Running USD total over the ledger files (read once at start) + this run's rows."""

    def __init__(self, pattern: str, cap: float):
        self.cap, self.lock, self.total = cap, threading.Lock(), 0.0
        for p in glob.glob(pattern):
            for line in Path(p).read_text().splitlines():
                try:
                    self.total += row_cost(json.loads(line))
                except (json.JSONDecodeError, ValueError, TypeError):
                    pass
        self.start = self.total

    def add(self, usd: float) -> float:
        with self.lock:
            self.total += usd
            return self.total


def sampling_of(a: argparse.Namespace) -> dict:
    """The sampling sent: Qwen3 thinking defaults (kvt.reason.SAMPLING) unless overridden; --no-top-k drops top_k
    (providers without it, e.g. Gemini)."""
    smp = {"temperature": a.temperature if a.temperature is not None else SAMPLING["temperature"],
           "top_p": a.top_p if a.top_p is not None else SAMPLING["top_p"]}
    if not a.no_top_k:
        smp["top_k"] = SAMPLING["top_k"]
    return smp


def request_body(a: argparse.Namespace, text: str, max_tokens: int, item_id: str, sample: int) -> dict:
    if a.mode == "visible":
        text = text + G.VISIBLE_INSTRUCTION
    body = {"model": a.model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            **sampling_of(a), "include_reasoning": True, "usage": {"include": True}}
    if a.reasoning_enabled:
        body["reasoning"] = {"enabled": True}
    if a.reasoning_effort:
        body["reasoning"] = {"effort": a.reasoning_effort}
    if a.provider:
        body["provider"] = {"order": a.provider.split(","), "allow_fallbacks": False, "require_parameters": True}
    if a.seed:
        body["seed"] = int(hashlib.sha256(f"{item_id}\0{sample}".encode()).hexdigest()[:8], 16) % (2 ** 31)
    return body


def call(sess: requests.Session, key: str, body: dict, a: argparse.Namespace) -> dict:
    """One sample with retries (backoff + jitter). Returns the row fields from the response body (or an error)."""
    last = None
    for attempt in range(a.max_attempts):
        t0 = time.time()
        try:
            resp = sess.post(URL, json=body, timeout=(30, a.read_timeout),
                             headers={"Authorization": f"Bearer {key}", "X-Title": "kvt-1015-bigqwen"})
            status = resp.status_code
            try:
                d = resp.json()
            except ValueError:
                d = {"error": {"message": resp.text[:300]}}
            if status == 200 and d.get("choices") and not d.get("error"):
                ch = d["choices"][0]
                msg = ch.get("message") or {}
                if ch.get("error"):
                    last = f"choice error: {err_text(ch['error'])}"
                else:
                    det = msg.get("reasoning_details") or []
                    return {"finish_reason": ch.get("finish_reason"), "native_finish_reason": ch.get("native_finish_reason"),
                            "reasoning": msg.get("reasoning"), "content": msg.get("content"),
                            "reasoning_detail_types": sorted({str(x.get("type")) for x in det if isinstance(x, dict)}),
                            "provider": d.get("provider"), "model": d.get("model"), "gen_id": d.get("id"),
                            "usage": d.get("usage"), "latency_s": round(time.time() - t0, 1), "attempts": attempt + 1}
            else:
                last = f"HTTP {status}: {err_text(d.get('error'))}"
                if status not in RETRY_STATUS and status != 200:
                    return {"error": last, "attempts": attempt + 1}
        except requests.RequestException as e:  # message holds the URL, never the headers
            last = f"{type(e).__name__}: {str(e)[:200]}"
        print(f"[or] retry {attempt + 1}/{a.max_attempts}: {last}", flush=True)
        time.sleep(min(300, a.backoff * 2 ** attempt) * (0.5 + random.random()))
    return {"error": last, "attempts": a.max_attempts}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=G.BENCHES)
    ap.add_argument("--model", required=True)
    ap.add_argument("--provider", default=None, help="comma list, pinned (no fallbacks)")
    ap.add_argument("--out", required=True, help="LOCAL raw jsonl (append-only)")
    ap.add_argument("--ledger", required=True, help="glob of every raw file that counts toward --cap")
    ap.add_argument("--cap", type=float, default=200.0)
    ap.add_argument("--est-cost", type=float, default=0.05, help="USD per in-flight request reserved against --cap")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N train items (smoke)")
    ap.add_argument("--phase", choices=("auto", "first", "extra"), default="auto")
    ap.add_argument("--max-tokens-factor", type=float, default=1.0,
                    help="API max_tokens = factor * student budget + 16 (teacher tokeniser differs from Qwen3's)")
    ap.add_argument("--seed", action="store_true", help="send a per-(item, sample) seed (only if the provider takes it)")
    ap.add_argument("--reasoning-enabled", action="store_true", help="also send reasoning: {enabled: true}")
    ap.add_argument("--price-in", type=float, required=True, help="USD per prompt token (fallback when usage.cost is absent)")
    ap.add_argument("--price-out", type=float, required=True, help="USD per completion token (fallback)")
    ap.add_argument("--mode", choices=("field", "visible"), default="field",
                    help="field = the API's reasoning field is the <think> text; visible = kvt.gold_traces VISIBLE mode")
    ap.add_argument("--reasoning-effort", default=None, help="OpenRouter reasoning.effort (e.g. minimal)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--no-top-k", action="store_true")
    ap.add_argument("--max-tokens-extra", type=int, default=0, help="added to the API max_tokens (hidden thinking)")
    ap.add_argument("--max-attempts", type=int, default=6)
    ap.add_argument("--backoff", type=float, default=5.0)
    ap.add_argument("--read-timeout", type=float, default=1800.0)
    a = ap.parse_args(argv)

    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY not set")
    from kvt.registry import load_tokenizer
    from kvt.taskdata import task_items

    tok = load_tokenizer("1.7B")
    items = task_items(a.bench, "train")[: a.limit]
    by_id = {it.id: it for it in items}
    rb = G.bench_of(a.bench)
    n_prompt = {it.id: len(G.prompt_ids(tok, it)) for it in items}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(a.ledger, a.cap)
    wlock = threading.Lock()
    sess = requests.Session()
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=max(8, a.concurrency)))
    print(f"[or] {a.bench}: {len(items)} items, model {a.model}, provider {a.provider}, ledger start "
          f"${ledger.start:.2f} / cap ${a.cap:.0f}", flush=True)

    def write(row: dict) -> None:
        with wlock, out.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def todo_for(samples: range, only: set[str] | None = None) -> list[tuple[str, int]]:
        have = G.read_raw([out])
        return [(i, s) for i in by_id if only is None or i in only for s in samples
                if not (s in have.get(i, {}) and not have[i][s].get("error"))]

    def run(todo: list[tuple[str, int]], label: str) -> bool:
        print(f"[or] {a.bench} {label}: {len(todo)} requests", flush=True)
        pending, it_todo, stopped = set(), iter(todo), False
        stats = {"done": 0, "err": 0}
        with ThreadPoolExecutor(a.concurrency) as ex:
            def submit() -> bool:
                nonlocal stopped
                if stopped:
                    return False
                if ledger.total + (len(pending) + 1) * a.est_cost > a.cap:
                    stopped = True
                    print(f"[or] COST CAP: ${ledger.total:.2f} + in-flight reserve > ${a.cap:.0f}; no new requests",
                          flush=True)
                    return False
                nxt = next(it_todo, None)
                if nxt is None:
                    return False
                i, s = nxt
                mt = int(a.max_tokens_factor * G.budget(n_prompt[i])) + 16 + a.max_tokens_extra
                body = request_body(a, G.user_text(by_id[i]), mt, i, s)
                fut = ex.submit(call, sess, key, body, a)
                fut.meta = (i, s, mt, time.time())
                pending.add(fut)
                return True

            while len(pending) < a.concurrency and submit():
                pass
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    pending.discard(fut)
                    i, s, mt, t0 = fut.meta
                    res = fut.result()
                    row = {"id": i, "sample": s, "bench": a.bench, "model_requested": a.model,
                           "provider_requested": a.provider, "sampling": sampling_of(a), "max_tokens": mt,
                           "mode": a.mode, "reasoning_effort": a.reasoning_effort,
                           "student_prompt_tokens": n_prompt[i], "student_budget": G.budget(n_prompt[i]),
                           "t": time.strftime("%Y-%m-%d %H:%M:%S"), **res}
                    u = res.get("usage") or {}
                    if u.get("cost") is None:
                        row["cost_est"] = (a.price_in * float(u.get("prompt_tokens") or 0)
                                           + a.price_out * float(u.get("completion_tokens") or 0))
                    write(row)
                    cost = row_cost(row)
                    tot = ledger.add(cost)
                    stats["done"] += 1
                    if res.get("error"):
                        stats["err"] += 1
                        print(f"[or] ERR {i}#{s}: {res['error']}", flush=True)
                    else:
                        c = G.judge(tok, by_id[i], row, n_prompt[i], rb)
                        print(f"[or] {stats['done']}/{len(todo)} {i[:40]}#{s} {res.get('provider')} "
                              f"{res.get('finish_reason')} out {u.get('completion_tokens')} student {c['gen_tokens']}/"
                              f"{c['budget']} pred {c['pred']} gold {by_id[i].answer} ok {c['keeper_ok']} "
                              f"{res.get('latency_s')}s ${cost:.4f} total ${tot:.2f}", flush=True)
                    while len(pending) < a.concurrency and submit():
                        pass
        print(f"[or] {a.bench} {label}: {stats['done']} done, {stats['err']} errors, total ${ledger.total:.2f}",
              flush=True)
        return not stopped and stats["err"] == 0

    ok = True
    if a.phase in ("auto", "first"):
        ok = run(todo_for(range(G.FIRST_SAMPLES)), "phase 1 (samples 0-1)") and ok
    if a.phase in ("auto", "extra") and ok:
        raw = G.read_raw([out])
        need = set()
        for i, it in by_id.items():
            samples = raw.get(i, {})
            if not all(s in samples and not samples[s].get("error") for s in range(G.FIRST_SAMPLES)):
                continue  # phase 1 incomplete for this item (errors): re-run first
            cands = [G.judge(tok, it, samples[s], n_prompt[i], rb) for s in range(G.FIRST_SAMPLES)]
            if G.needs_extra(cands):
                need.add(i)
        ok = run(todo_for(range(G.FIRST_SAMPLES, G.FIRST_SAMPLES + G.EXTRA_SAMPLES), need),
                 f"phase 2 (samples 2-3, {len(need)} items without a keeper)") and ok
    print(f"[or] {a.bench}: {'COMPLETE' if ok else 'INCOMPLETE (re-run to resume)'}; ledger ${ledger.total:.2f}",
          flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
