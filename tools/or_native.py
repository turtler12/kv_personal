"""Native arms and stage-2 policy answers of the GLM-5 pair (1018: glm4.7-flash -> glm5.3) served by OpenRouter.

User decision (2026-10-18): text that needs no model internals comes from the API -- the native generations of both
models and the receiver's own answers to the generic self-study prompts (the map's stage-2 data); only the stage-1
capture, the stage-2 fit, the mapped arm and prefill timing run on the pod.

``native``: kvt.reason native arms through the API, written where / how kvt.reason writes them, so tools/reason_ci.py
(discover), tools/plot_1013_p1.py, tools/receiver_sweep_table.py, kvt.gen_deveval score read them unchanged:
  * file = kvt.reason.native_results_path(bench, <model>, settings), settings = kvt.reason's native key (bench, version,
    sampling, seed 0, max_new, chat family, native "full", model) + ``api`` = {service, model, provider, reasoning}
    (no ``batch``: the API decides). First pass at ``--retry-oob-from`` (4096), then ONLY the out-of-budget items again at
    min(max_new, CONTEXT_CAP - prompt tokens) into the retry file (settings retry_of_max_new / context_cap) -- the
    kvt.reason --retry-oob-from 4096 --max-new 8192 protocol of the thinking benches. The budget is the API's
    ``max_tokens`` (reasoning + answer tokens, the provider's count).
  * the user turn = kvt.reason's content (context + blank line + question); the provider applies the model's chat template
    (DEVIATION from the HF arms: provider kernels / template application; declared in the settings via ``api``).
    Rows record the local prompt token count of kvt.reason's prompt (GLM5: the receiver markup; Flash: its own template)
    and the provider's prompt_tokens.
  * row text = reasoning + "</think>" + answer (+ nothing for a length stop inside the answer), i.e. what an HF arm
    generates after the prompt's "<think>": kvt.reason.final_part / think_answer read it. A length stop inside the
    reasoning keeps the reasoning only (no </think>: no answer). finished = finish_reason "stop".
  * sampling = kvt.reason SAMPLING (t 0.6, top-p 0.95, top-k 20; the HF arms' settings), seed = item_seed % 2^31.
    Reasoning effort "high" for every call (user decision; the GLM5 receiver markup's effort line).

``policy``: GLM-5.3's own answers to the 1,380 generic self-study prompts (sup1k: continuation 1,024), written as
the stage-2 contract file the map builder's fit reads (env KVT_GLM5_POLICY; default /root/kvt/policy/glm5.3_cap1024.json):
{decode, chat_family "glm5_high", cont_len 1024, source "openrouter:<model>@<provider>", sampling (as sent), corpus,
rows: {corpus row id "0".."1379": turn ids}} + <file>.manifest.json. Prompt = kvt.reasoning_corpus.selfstudy_prompt_ids
(GLM5 High markup); the turn starts right after the tail "<|assistant|><think>": ids of reasoning + "</think>" + answer,
then <|user|> when the reply finished; cap 1,022 (a capped turn has no stop id). ALL rows thinking-on (GLM-5.3 has no
thinking-off mode; user decision 2026-10-18 -- the one recipe deviation). Raw replies: one json per row id in --raw-dir
(resumable).

Probe (2026-10-18): GLM-5.3 on Z.AI (z-ai/fp8): effort high < default (max) reasoning length; reasoning cannot be
disabled ("Reasoning is mandatory"). GLM-4.7-Flash (Venice fp8, the only up endpoint): the effort field has no effect
(its own default thinking); reasoning can be disabled (unused).

The key is read from $OPENROUTER_API_KEY or /root/.openrouter_key and never printed, logged or written.

    python tools/or_native.py probe --model glm5.3
    python tools/or_native.py native --model glm5.3 --bench zebralogic --examples 200 --workers 24
    python tools/or_native.py policy --raw-dir /root/kvt/or_policy/glm5.3 --workers 24 [--limit N]
    python tools/or_native.py policy-package --raw-dir /root/kvt/or_policy/glm5.3 [--out /root/kvt/policy/glm5.3_cap1024.json]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
ENDPOINTS = "https://openrouter.ai/api/v1/models/{}/endpoints"
KEY_FILE = "/root/.openrouter_key"
SAMPLER = "openrouter-v1"  # the rows' sampler tag (kvt.reason rows: "continuous-v1")
REASONING = {"effort": "high"}
# registry name -> OpenRouter model, the chat format of its kvt.reason prompt (GLM5 receiver markup / Flash's own
# template, as kvt.reason --native-chat glm4_flash), default provider endpoint tag (pinned, no fallbacks)
MODELS = {
    "glm5.3": {"or": "z-ai/glm-5.3", "chat": "glm5_high", "provider": "z-ai/fp8"},
    "glm4.7-flash": {"or": "z-ai/glm-4.7-flash", "chat": "glm4_flash", "provider": "venice/fp8"},
}
# OpenRouter limits a NEW account to 20 requests / minute per model on SOME endpoints (HTTP 429 "new-account-rpm/
# z-ai/glm-5.3-20260816", limit_source "openrouter_new_account"; measured 2026-10-18 with 30-call bursts while the Z.AI
# stream was at its limit: z-ai, akashml, atlas-cloud, parasail fp8 -> 429; sail-research, novita, siliconflow, baidu
# fp8 -> 30/30 OK, i.e. not limited). Requests to a LIMITED endpoint have their STARTS spaced 60 / rpm s apart across
# every process of this machine (fcntl lock on a local file per model); other endpoints are not throttled.
LIMITED_ENDPOINTS = {"z-ai/glm-5.3": {"z-ai/fp8", "z-ai", "akashml/fp8", "atlas-cloud/fp8", "parasail/fp8"}}
LIMITED_RPM = 18
RATE_DIR = Path(os.environ.get("KVT_OR_RATE_DIR", "/tmp/kvt-or-rate"))
FIRST_MAX_NEW, MAX_NEW = 4096, 8192


def read_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key and Path(KEY_FILE).exists():
        key = Path(KEY_FILE).read_text().strip()
    if not key:
        raise SystemExit(f"no OpenRouter key ($OPENROUTER_API_KEY unset and {KEY_FILE} missing)")
    return key


def post(key: str, body: dict, timeout: int = 1800) -> dict:
    req = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:  # the error body says why (rate limit, provider down, ...); never the key
        return {"error": {"message": f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"}}


def request_body(model: str, content: str, *, max_tokens: int, sampling: dict, seed: int, provider: str | None,
                 reasoning: dict | None = None) -> dict:
    b: dict[str, Any] = {"model": MODELS[model]["or"], "messages": [{"role": "user", "content": content}],
                         "max_tokens": int(max_tokens), "temperature": sampling["temperature"],
                         "top_p": sampling["top_p"], "seed": int(seed) % (2**31 - 1),
                         "reasoning": dict(REASONING if reasoning is None else reasoning), "usage": {"include": True}}
    if "top_k" in sampling:
        b["top_k"] = sampling["top_k"]
    if provider:
        b["provider"] = {"order": [provider], "allow_fallbacks": False}
    return b


def rate_wait(or_model: str, rpm: float) -> None:
    """Block until this process may START a request to ``or_model`` (shared spacing 60 / rpm s; see RATE_DIR)."""
    if not rpm:
        return
    import fcntl

    RATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(RATE_DIR / (or_model.replace("/", "_") + ".next"), "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        txt = f.read().strip()
        now = time.time()
        start = max(now, float(txt) if txt else 0.0)
        f.seek(0)
        f.truncate()
        f.write(f"{start + 60.0 / rpm:.3f}")
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)
    if start > now:
        time.sleep(start - now)


def ask(key: str, body: dict, attempts: int = 8) -> dict:
    """One reply: {content, reasoning, finish_reason, usage, model, provider, attempts} or {"error": ...}. Accepted:
    finish "length", or finish "stop" with a non-empty answer (an empty answer is re-asked, then accepted)."""
    info: dict[str, Any] = {}
    endpoint = ((body.get("provider") or {}).get("order") or [None])[0]
    limited = endpoint is None or endpoint in LIMITED_ENDPOINTS.get(str(body.get("model")), ())
    rpm = float(os.environ.get("KVT_OR_RPM", LIMITED_RPM)) if limited and body.get("model") in LIMITED_ENDPOINTS else 0
    for a in range(attempts):
        try:
            rate_wait(str(body.get("model")), rpm)
            resp = post(key, body)
            ch = (resp.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            err = (resp.get("error") or ch.get("error") or {})
            info = {"content": msg.get("content") or "", "reasoning": msg.get("reasoning") or "",
                    "finish_reason": ch.get("finish_reason") or ch.get("native_finish_reason"),
                    "usage": resp.get("usage"), "model": resp.get("model"), "provider": resp.get("provider"),
                    "attempts": a + 1, "error": err.get("message") if isinstance(err, dict) else str(err)}
            fin = info["finish_reason"]
            if not info["error"] and (fin == "length" or (fin == "stop" and (info["content"].strip()
                                                                             or a >= 2))):
                return info
            info["error"] = info["error"] or f"finish {fin!r}, answer {len(info['content'])} chars"
        except Exception as e:  # noqa: BLE001  (timeouts / transient errors: back off and retry)
            info = {"error": f"{type(e).__name__}: {str(e)[:200]}", "attempts": a + 1}
        time.sleep(min(90.0, 2.0 ** a) * (1 + 0.25 * random.random()))
    return info


def reply_text(info: dict, close: str = "</think>") -> str:
    """What an HF arm would have generated after the prompt's "<think>": reasoning + close + answer; a length stop
    inside the reasoning (no answer yet) = the reasoning only (thinking never closed)."""
    reasoning, content = info.get("reasoning") or "", info.get("content") or ""
    if info.get("finish_reason") == "length" and not content:
        return reasoning
    return reasoning + close + content


# ------------------------------------------------------------------------------------------------- tokenizer
class Tok:
    """tokenizers.Tokenizer with the slice of the HF tokenizer API kvt.reason / kvt.chat use (encode without
    specials, decode, convert_tokens_to_ids, get_vocab); no transformers version dependence."""

    def __init__(self, path: str | Path):
        from tokenizers import Tokenizer

        self.t = Tokenizer.from_file(str(path))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.t.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.t.decode(ids, skip_special_tokens=skip_special_tokens)

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self.t.token_to_id(token)

    def get_vocab(self) -> dict[str, int]:
        return self.t.get_vocab()


def tokenizer_path(model: str) -> Path:
    """tokenizer.json of the pinned registry snapshot (both models: the identical GLM-5 tokenizer file)."""
    if os.environ.get("KVT_OR_TOKENIZER"):
        return Path(os.environ["KVT_OR_TOKENIZER"])
    from kvt.registry import resolve

    pin = resolve(model)
    root = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    return root / f"models--{pin.model_id.replace('/', '--')}" / "snapshots" / pin.revision / "tokenizer.json"


# ------------------------------------------------------------------------------------------------- native arms
def user_content(item: Any) -> str:
    """The user turn kvt.reason builds (kvt.reason._build_ids, with context): context + blank line + question."""
    ctx = item.context.strip() + "\n\n" if item.question.strip() else item.context
    return ctx + item.question.strip()


def arm_keys(bench: str, model: str, provider: str, retry_from: int, max_new: int) -> tuple[dict, dict]:
    """(first-pass key, retry key) of the native arm -- kvt.reason.run's settings for arm B (+ ``api``)."""
    from kvt import reason as R

    b = R.REASON_BENCHES[bench]
    s: dict[str, Any] = {"bench": bench, "arm": "B", "version": R.REASON_VERSION, "sampling": R.SAMPLING, "seed": 0,
                         "max_new": max_new, "chat": MODELS[model]["chat"]}
    if not b.thinking:
        s["thinking"], s["sampling"] = False, R.SAMPLING_NOTHINK
    api = {"service": "openrouter", "model": MODELS[model]["or"], "provider": provider, "reasoning": REASONING}
    first = {**R.native_settings({**s, "max_new": retry_from}, model=model), "api": api}
    retry = {**R.native_settings({**s, "retry_of_max_new": retry_from, "context_cap": R.CONTEXT_CAP}, model=model),
             "api": api}
    return first, retry


def make_row(bench: Any, item: Any, info: dict, *, fmt: Any, tok: Any, prompt_tokens: int, context_tokens: int,
             budget: int | None = None) -> dict:
    """One kvt.reason result row (same fields / outcome rules) from an API reply."""
    from kvt import reason as R

    text = reply_text(info, fmt.think_close or "</think>")
    fin = info.get("finish_reason") == "stop"
    pred = bench.extract(R.final_part(text, fmt)) if fin else None
    usage = info.get("usage") or {}
    gen = int(usage.get("completion_tokens") or len(tok.encode(text)))
    rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    closed = fmt.think_close is not None and fmt.think_close in text
    row = {"id": item.id, "arm": "B", "pred": pred, "gold": item.answer, "correct": bool(fin and bench.check(pred, item)),
           "finished": fin,
           "score": float(bench.score(R.final_part(text, fmt), item)) if bench.score is not None else None,
           "looped": (not fin) and R.is_looping(tok.encode(text)), "gen_tokens": gen, "think_closed": closed,
           "think_tokens": int(rt) if rt is not None else len(tok.encode(info.get("reasoning") or "")),
           "prompt_tokens": prompt_tokens, "context_tokens": context_tokens, "text": text, "sampler": SAMPLER,
           "api": {"provider": info.get("provider"), "model": info.get("model"), "finish_reason":
                   info.get("finish_reason"), "usage": usage, "reasoning_chars": len(info.get("reasoning") or ""),
                   "attempts": info.get("attempts")}}
    if budget is not None:
        row["max_new"] = budget
    row["outcome"] = R.outcome(row)
    row["correct"] = row["outcome"] == "correct"
    return row


def _run_pass(key: str, model: str, bench_name: str, todo: list, path: Path, header: dict, *, budget_of, salt: str,
              provider: str, workers: int, fmt: Any, tok: Any, retry_rows: bool) -> None:
    from kvt import reason as R

    bench = R.REASON_BENCHES[bench_name]
    print(f"[or] {bench_name} {model}: {len(todo)} to run -> {path}", flush=True)
    if not todo:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps(header) + "\n")
    lock = threading.Lock()
    cost = [0.0, 0]

    def one(it: Any, ids: list[int], split: int) -> None:
        budget = budget_of(ids)
        body = request_body(model, user_content(it), max_tokens=budget, sampling=header["settings"]["sampling"],
                            seed=R.item_seed(0, it.id, salt), provider=provider)
        info = ask(key, body)
        if info.get("finish_reason") not in ("stop", "length"):
            print(f"[or] {it.id}: no reply ({info.get('error')}); left for a resume", flush=True)
            return
        row = make_row(bench, it, info, fmt=fmt, tok=tok, prompt_tokens=len(ids), context_tokens=split,
                       budget=budget if retry_rows else None)
        with lock:
            with path.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            cost[0] += float((info.get("usage") or {}).get("cost") or 0.0)
            cost[1] += 1
            if cost[1] % 25 == 0:
                print(f"[or] {bench_name} {model}: {cost[1]}/{len(todo)} rows, ${cost[0]:.2f}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(one, *t) for t in todo]):
            fut.result()
    print(f"[or] {bench_name} {model}: pass done, {cost[1]} rows, ${cost[0]:.2f}", flush=True)


def cmd_native(a: argparse.Namespace) -> int:
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401  (registers the benches)
    from kvt.chat import FORMATS

    model, provider = a.model, a.provider or MODELS[a.model]["provider"]
    bench = R.REASON_BENCHES[a.bench]
    fmt = FORMATS[MODELS[model]["chat"]]
    tok = Tok(tokenizer_path(model))
    items = bench.load()[: a.examples]
    first_key, retry_key = arm_keys(a.bench, model, provider, a.retry_oob_from, a.max_new)
    first_path = R.native_results_path(a.bench, model, first_key)
    retry_path = R.native_results_path(a.bench, model, retry_key)
    prompts = {it.id: R._build_ids(tok, it, with_context=True, thinking=bench.thinking, chat=fmt) for it in items}
    key = read_key()
    common = dict(provider=provider, workers=a.workers, fmt=fmt, tok=tok)
    have = R.read_results(first_path)
    _run_pass(key, model, a.bench, [(it, *prompts[it.id]) for it in items if it.id not in have], first_path,
              {"settings": first_key, "batch": None, "sampler": SAMPLER}, budget_of=lambda ids: a.retry_oob_from,
              salt="", retry_rows=False, **common)
    by_id = {it.id: it for it in items}
    first = R.read_results(first_path, bench, by_id)
    have = R.read_results(retry_path)
    todo = [(it, *prompts[it.id]) for it in items
            if first.get(it.id, {}).get("outcome") == "out_of_budget" and it.id not in have]
    _run_pass(key, model, a.bench, todo, retry_path, {"settings": retry_key, "batch": None, "sampler": SAMPLER},
              budget_of=lambda ids: min(a.max_new, R.CONTEXT_CAP - len(ids)),
              salt=f"retry_of_max_new={a.retry_oob_from}", retry_rows=True, **common)
    first = {i: r for i, r in R.read_results(first_path, bench, by_id).items() if i in by_id}
    retry = R.read_results(retry_path, bench, by_id)
    R._print_rows(bench, a.bench, f"{model}@openrouter", list(first.values()), f" [first pass, max_new {a.retry_oob_from}]")
    merged = R.merge_retry(first, retry)
    R._print_rows(bench, a.bench, f"{model}@openrouter", list(merged.values()), f" [after retry, max_new {a.max_new}]")
    spent = sum(float(((r.get("api") or {}).get("usage") or {}).get("cost") or 0.0)
                for r in [*first.values(), *retry.values()])
    print(f"[or] {a.bench} {model}: files {first_path} / {retry_path}; total ${spent:.2f}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------- policy answers
CORPUS, N_ROWS = "generic-selfstudy", 1380


def policy_inputs(tok: Any) -> dict:
    """The stage-2 prompts (kvt.reasoning_corpus.selfstudy_prompt_ids: the corpus rows re-wrapped in the GLM5 High
    markup), keyed by corpus row id, each with its user content (asserted to re-encode to the prompt), the thinking-on
    tail "<|assistant|><think>", the cap (1,024 - len(tail)) and the GLM5 stop ids."""
    from kvt.chat import for_tokenizer, rewrap_qwen_prompt
    from kvt.reasoning_corpus import selfstudy_prompt_ids, selfstudy_rows

    fmt = for_tokenizer(tok)
    if fmt.family != "glm5_high":
        raise SystemExit(f"policy: the GLM5 High receiver markup is required, the tokenizer gives {fmt.family}")
    prompts, _tail = selfstudy_prompt_ids(CORPUS, N_ROWS, tok, max_prefix=None)
    rows = selfstudy_rows(CORPUS, N_ROWS, None)
    contents = []
    for i, row in enumerate(rows):
        c = rewrap_qwen_prompt(row["prefix"], fmt)[len(fmt.head):]
        if tok.encode(fmt.head + c, add_special_tokens=False) != prompts[i]:
            raise SystemExit(f"policy: row {i}: the user content does not re-encode to the stage-2 prompt")
        contents.append(c)
    tail = tok.encode(fmt.assistant_open(True), add_special_tokens=False)
    return {"fmt": fmt, "prompts": prompts, "contents": contents, "tail": tail, "cap": CONT_LEN - len(tail),
            "stop_ids": {int(t) for t in fmt.stop_ids(tok)}}


CONT_LEN = 1024  # the sup1k continuation (tail + turn)


def turn_ids(tok: Any, info: dict, *, cap: int, stop_ids: set[int], end_id: int, close: str = "</think>"
             ) -> list[int]:
    """The policy turn after "<|assistant|><think>": encode(reasoning + close + answer) + ``end_id`` when the reply
    finished, cut at the first stop id it contains (kept) and at ``cap`` tokens (a capped turn has no stop id)."""
    ids = tok.encode(reply_text(info, close), add_special_tokens=False)
    if info.get("finish_reason") == "stop":
        ids = ids + [end_id]
    for j, t in enumerate(ids):
        if t in stop_ids:
            ids = ids[: j + 1]
            break
    ids = ids[:cap]
    return ids or [end_id]


def _load_tok_hf(model: str) -> Any:
    from kvt.registry import load_tokenizer

    return load_tokenizer(model)


def policy_sampling(cap: int, provider: str) -> dict:
    """The request fields every policy row is sent with (= the contract's ``sampling``; seed per row; ``provider`` =
    the pinned endpoint(s), one per row: the manifest's row_provider)."""
    from kvt.reason import SAMPLING

    return {**SAMPLING, "max_tokens": cap, "reasoning": REASONING, "seed": "kvt.reason.item_seed(0, str(row id)) % "
            "(2**31 - 1)", "provider": {"order": provider.split(","), "allow_fallbacks": False,
                                        "note": "one endpoint per row (manifest row_provider)"}}


def cmd_policy(a: argparse.Namespace) -> int:
    from kvt.reason import SAMPLING, item_seed

    tok = _load_tok_hf(a.model)
    pi = policy_inputs(tok)
    raw = Path(a.raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    if a.clear_claims:  # claims left by a killed process (only when no other policy process is running)
        for c in raw.glob("*.claim"):
            c.unlink()
    ids = list(range(a.limit or N_ROWS))
    if a.rows:  # re-ask these rows (e.g. budget-cut replies that re-tokenise SHORTER than the cap: no stop id, not
        # capped -- an invalid turn); the old replies are kept under _superseded/
        ids = [int(x) for x in a.rows.split(",")]
        old = raw / "_superseded"
        old.mkdir(exist_ok=True)
        for i in ids:
            if (raw / f"{i}.json").exists():
                (raw / f"{i}.json").replace(old / f"{i}.{int(time.time())}.json")
    todo = [i for i in ids if not (raw / f"{i}.json").exists()]
    provider = a.provider or MODELS[a.model]["provider"]
    print(f"[or-policy] {a.model}: {len(ids)} rows ({len(todo)} to ask), cap {pi['cap']} (all thinking-on, effort "
          f"high), provider {provider} -> {raw}", flush=True)
    key = read_key()
    lock = threading.Lock()
    tot = [0.0, 0]

    def one(i: int) -> None:
        # several processes (one per provider) may share --raw-dir: a row is CLAIMED (O_EXCL file) before it is asked
        claim = raw / f"{i}.claim"
        if (raw / f"{i}.json").exists():
            return
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return
        body = request_body(a.model, pi["contents"][i], max_tokens=a.max_tokens or pi["cap"], sampling=SAMPLING,
                            seed=item_seed(0, str(i)), provider=provider)
        info = ask(key, body)
        if info.get("finish_reason") not in ("stop", "length"):
            print(f"[or-policy] row {i}: no reply ({info.get('error')}); left for a resume", flush=True)
            claim.unlink(missing_ok=True)
            return
        rec = {"row": i, "request": {k: v for k, v in body.items() if k != "messages"}, **info}
        tmp = raw / f"{i}.json.tmp"
        tmp.write_text(json.dumps(rec, ensure_ascii=False))
        tmp.replace(raw / f"{i}.json")
        claim.unlink(missing_ok=True)
        with lock:
            tot[0] += float((info.get("usage") or {}).get("cost") or 0.0)
            tot[1] += 1
            if tot[1] % 100 == 0:
                print(f"[or-policy] {tot[1]}/{len(todo)} rows, ${tot[0]:.2f}", flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for fut in as_completed([ex.submit(one, i) for i in todo]):
            fut.result()
    print(f"[or-policy] done: {tot[1]} new rows, ${tot[0]:.2f}; {sum((raw / f'{i}.json').exists() for i in ids)}"
          f"/{len(ids)} present", flush=True)
    return 0


def cmd_policy_package(a: argparse.Namespace) -> int:
    """The stage-2 contract file (KVT_GLM5_POLICY): {decode, chat_family, cont_len, source, sampling, corpus,
    rows: {row id: turn ids}} + a sidecar manifest <out>.manifest.json."""
    import hashlib

    from kvt.distill import natural_policy_stats
    from kvt.reason import is_looping

    tok = _load_tok_hf(a.model)
    pi = policy_inputs(tok)
    fmt, cap, stop = pi["fmt"], pi["cap"], pi["stop_ids"]
    raw = Path(a.raw_dir)
    missing = [i for i in range(N_ROWS) if not (raw / f"{i}.json").exists()]
    if missing:
        raise SystemExit(f"policy-package: {len(missing)} rows without a reply (e.g. {missing[:5]})")
    end_id = tok.convert_tokens_to_ids("<|user|>")  # GLM ends an assistant turn with the next role token
    assert end_id in stop, (end_id, stop)
    recs = [json.loads((raw / f"{i}.json").read_text()) for i in range(N_ROWS)]
    conts = [turn_ids(tok, rec, cap=cap, stop_ids=stop, end_id=end_id, close=fmt.think_close) for rec in recs]
    providers = sorted({str(rec.get("provider")) for rec in recs})
    row_tag = [((rec["request"].get("provider") or {}).get("order") or ["?"])[0] for rec in recs]
    tags = sorted(set(row_tag))
    provider_tag = ",".join(tags)
    out = Path(a.out)
    record = {"decode": a.model, "chat_family": fmt.family, "cont_len": CONT_LEN,
              "source": f"openrouter:{MODELS[a.model]['or']}@{provider_tag}",
              "sampling": policy_sampling(cap, provider_tag), "corpus": CORPUS,
              "rows": {str(i): c for i, c in enumerate(conts)}}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    tmp.replace(out)
    short = [i for i, c in enumerate(conts) if len(c) < cap and c[-1] not in stop]
    if short:  # the API cut the reply at its budget, but it re-tokenises shorter than the cap: re-ask with more budget
        raise SystemExit(f"policy-package: {len(short)} budget-cut turns shorter than the cap {cap} without a stop id; "
                         f"re-ask: policy --rows {','.join(map(str, short))} --max-tokens {cap + 64}")
    st = natural_policy_stats(conts, cap, stop)
    usage = [rec.get("usage") or {} for rec in recs]
    fin = [rec.get("finish_reason") for rec in recs]
    man = {"file": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "decode": a.model,
           "or_model": MODELS[a.model]["or"], "provider_tag": provider_tag, "provider_names": providers,
           "rows_per_provider": {t: row_tag.count(t) for t in tags},
           "rows_api_budget": {str(i): rec["request"]["max_tokens"] for i, rec in enumerate(recs)
                               if rec["request"]["max_tokens"] != cap},
           "row_provider": {str(i): f"{t} ({rec.get('provider')})" for i, (t, rec) in enumerate(zip(row_tag, recs))},
           "served_models": sorted({str(rec.get("model")) for rec in recs}), "chat_family": fmt.family,
           "cont_len": CONT_LEN, "tail_ids": pi["tail"], "cap": cap, "stop_ids": sorted(stop), "end_id": end_id,
           "thinking": "ALL rows thinking-on, reasoning effort high (GLM-5.3 has no thinking-off mode; user decision "
                       "2026-10-18; the corpus' per-row thinking flags are NOT used)",
           "turn_layout": "tokenizer ids of reasoning + '</think>' + answer, then <|user|> when the reply finished; "
                          "cut at the cap (no stop id); re-tokenised from the API text",
           "finish_reason": {k: fin.count(k) for k in sorted(set(map(str, fin)))},
           "length_stats": st, "loops": sum(map(is_looping, conts)),
           "no_close_rows": sum(1 for rec in recs if rec.get("finish_reason") == "length" and not rec.get("content")),
           "usage_total": {k: sum(int(u.get(k) or 0) for u in usage) for k in ("prompt_tokens", "completion_tokens")},
           "reasoning_tokens_total": sum(int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                                         for u in usage),
           "cost_usd": round(sum(float(u.get("cost") or 0.0) for u in usage), 4),
           "raw_dir": str(raw), "tokenizer": "kvt.registry.load_tokenizer(" + repr(a.model) + ")"}
    Path(str(out) + ".manifest.json").write_text(json.dumps(man, indent=1))
    print(f"[or-policy] {out}: {st['n']} turns, stopped {st['stopped']}, capped {st['capped']}, p50 {st['len_p50']} "
          f"p90 {st['len_p90']}, loops {man['loops']}, ${man['cost_usd']:.2f}, sha256 {man['sha256'][:12]}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------- probe
PROBE_PROMPT = ("Five people stand in a line. Ann is left of Bob, Cal is right of Dee, Bob is left of Dee, and Eve is "
                "at the right end. Who is in the middle? Think it through, then answer with the name only.")


def cmd_probe(a: argparse.Namespace) -> int:
    from kvt.reason import SAMPLING

    with urllib.request.urlopen(ENDPOINTS.format(MODELS[a.model]["or"]), timeout=60) as r:
        eps = json.loads(r.read())["data"]["endpoints"]
    for e in eps:
        print(f"  endpoint {e.get('tag')}: quant {e.get('quantization')} status {e.get('status')} uptime "
              f"{e.get('uptime_last_30m')} in ${float(e['pricing']['prompt']) * 1e6:.3f}/M out "
              f"${float(e['pricing']['completion']) * 1e6:.3f}/M", flush=True)
    key = read_key()
    provider = a.provider or MODELS[a.model]["provider"]
    variants = {"default": None, "effort_high": {"effort": "high"}, "effort_low": {"effort": "low"},
                "disabled": {"enabled": False}}
    for name, rsn in variants.items():
        body = request_body(a.model, PROBE_PROMPT, max_tokens=4096, sampling=SAMPLING, seed=1, provider=provider,
                            reasoning=rsn if rsn is not None else {})
        if rsn is None:
            body.pop("reasoning")
        t0 = time.time()
        info = ask(key, body, attempts=3)
        u = info.get("usage") or {}
        print(f"  [{name}] provider {info.get('provider')} finish {info.get('finish_reason')} {time.time() - t0:.1f}s "
              f"completion {u.get('completion_tokens')} reasoning_tokens "
              f"{(u.get('completion_tokens_details') or {}).get('reasoning_tokens')} reasoning chars "
              f"{len(info.get('reasoning') or '')} answer {(info.get('content') or '')[:60]!r} cost {u.get('cost')} "
              f"err {info.get('error')}", flush=True)
    n = a.concurrency
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n) as ex:
        outs = list(ex.map(lambda s: ask(key, request_body(a.model, PROBE_PROMPT, max_tokens=2048, sampling=SAMPLING,
                                                            seed=s, provider=provider), attempts=3), range(n)))
    wall = time.time() - t0
    toks = sum(int((o.get("usage") or {}).get("completion_tokens") or 0) for o in outs)
    print(f"  [concurrency {n}] {sum(o.get('finish_reason') in ('stop', 'length') for o in outs)}/{n} ok in "
          f"{wall:.1f}s: {toks} completion tokens, {toks / max(wall, 1e-9):.0f} tok/s aggregate, cost "
          f"${sum(float((o.get('usage') or {}).get('cost') or 0) for o in outs):.4f}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--provider", default=None)
    p.add_argument("--concurrency", type=int, default=16)
    p = sub.add_parser("native")
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--bench", required=True)
    p.add_argument("--examples", type=int, required=True)
    p.add_argument("--retry-oob-from", type=int, default=FIRST_MAX_NEW)
    p.add_argument("--max-new", type=int, default=MAX_NEW)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--provider", default=None)
    for name in ("policy", "policy-package"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="glm5.3", choices=["glm5.3"])
        p.add_argument("--raw-dir", required=True)
        if name == "policy":
            p.add_argument("--workers", type=int, default=24)
            p.add_argument("--limit", type=int, default=None, help="smoke: the first N corpus rows")
            p.add_argument("--provider", default=None)
            p.add_argument("--clear-claims", action="store_true", help="drop stale row claims (no other process)")
            p.add_argument("--rows", default=None, help="comma-separated row ids to re-ask (old replies -> _superseded)")
            p.add_argument("--max-tokens", type=int, default=None, help="API budget (default: the cap); the turn is "
                           "still cut at the cap")
        else:
            p.add_argument("--out", default="/root/kvt/policy/glm5.3_cap1024.json")
    a = ap.parse_args(argv)
    return {"probe": cmd_probe, "native": cmd_native, "policy": cmd_policy,
            "policy-package": cmd_policy_package}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
