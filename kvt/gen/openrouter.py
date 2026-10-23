"""Pinned OpenRouter generation (port of the old ``tools/or_native.py``): native / qonly arms and answer sets of a
model served by a named endpoint of ``configs/openrouter.toml``.

Pinning. Every request names the endpoint's provider (``provider.order = [<tag>]``, the probed endpoint tag such as
``z-ai/fp8``), ``allow_fallbacks = false`` and ``quantizations = [<quantization>]``. Before the first request the
live ``/models/<slug>/endpoints`` record is probed and must list that provider at that quantization
(:func:`probe_endpoint`, :class:`EndpointPinError` otherwise). Each reply's served dated slug and provider are compared
with the pin (``served_pin``: set by the caller from the first stored row of the set, else taken from the first reply
of the run): a different one raises :class:`ServedDrift` and the run stops (the row is not kept). Each request's
thinking mode goes through ``kvt.models.thinking.resolve_thinking`` (model rule + ``endpoint.thinking_modes``) before
anything is paid. A reply served in the wrong mode is drift too (DECISIONS #23): ``served["reasoning"]`` (``field`` =
the reasoning field, ``inline`` = a close marker inside the content, ``none``) must be ``field`` for a thinking-on
request on an endpoint whose ``reasoning_returned`` is ``full`` / ``summary`` and ``none`` otherwise. Legacy endpoints
(``OpenRouterEndpoint.legacy``) only name migrated rows and are refused here.

Requests. The request's ``messages`` (one user message; a chat row's prior turns + its new user turn); ``max_tokens`` = ``max_new`` (the provider counts reasoning
+ answer tokens); the request's sampling (``keys.plain``: no-op ``min_p`` / ``presence_penalty`` left out; greedy =
temperature 0); ``seed`` = ``req.seed % (2**31 - 1)`` (sent, but sampling is provider-side: recorded, not
reproducible); ``reasoning`` = ``{**endpoint.reasoning, "effort": effort}`` (no ``effort`` key when it is None) when
thinking, ``{"enabled": false}`` when not; ``usage.include``. ``strict_prompt_ids`` requests (answer sets) first check
that the messages re-encode to ``prompt_ids`` (one message: head + content in one piece, then the assistant-open tail;
several: ``kvt.models.chat.conversation_ids``).

Replies. Accepted: finish ``length``, or ``stop`` with a non-empty answer (an empty answer is re-asked, then accepted
from attempt ``GlobalsConfig.reask.empty_accept_from``). Transient failures back off ``min(90, 2**a) * (1 + U(0, 0.25))`` s for up to
:data:`ATTEMPTS` attempts; a 429 also pushes the shared limiter (``kvt/gen/ratelimit.py``) out by its retry-after;
configuration errors (400/401/402/403/404) fail at once. Requests run on ``endpoint.workers`` threads, every start
spaced by the cross-process limiter at ``endpoint.rpm``; results reach ``sink`` on the calling thread. A failed row is
an ``error`` result (never stored as done; a rerun resumes it).

The turn. The reply is turned back into what local generation would have produced after the prompt's assistant-open
tail (``ChatFormat.join_turn``; a length stop inside the reasoning leaves the block open) and re-tokenised with the receiver tokenizer; a finished turn gets the format's end token (``ChatFormat.stop[0]``,
GLM ``<|user|>``), the ids are cut at the first stop id (kept) and at ``max_new`` (a cut turn is ``length``).
``prompt_tokens`` = the provider's count, ``prompt_tokens_local`` = ``len(prompt_ids)`` (compared and recorded, never
asserted: critic #23); ``gen_tokens`` = the provider's completion count; ``reasoning`` / ``content`` keep the two reply
texts. Raw replies (paid) are written atomically per
row when ``raw_path`` is set and reused instead of re-asking on a rerun with the same request.

The API key comes from ``$OPENROUTER_API_KEY`` or ``~/.openrouter_key`` and is never printed, logged or written.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kvt.config.keys import plain
from kvt.config.schema import BackendId, ModelSpec, OpenRouterEndpoint, ReaskConfig, Sampling, SpeedConfig
from kvt.gen.base import Finish, GenRequest, GenResult
from kvt.gen.ratelimit import RateLimiter
from kvt.models import chat
from kvt.models.thinking import resolve_thinking
from kvt.store.atomic import write_json_atomic

if TYPE_CHECKING:
    import httpx
    from transformers import PreTrainedTokenizerBase

__all__ = ["ATTEMPTS", "SAMPLER", "EndpointPinError", "OpenRouterClient", "OpenRouterGenerator", "Reply",
           "ServedDrift", "check_served", "probe_endpoint", "read_key", "request_seed"]

log = logging.getLogger(__name__)

API = "https://openrouter.ai/api/v1"
CHAT_URL = f"{API}/chat/completions"
ENDPOINTS_URL = API + "/models/{slug}/endpoints"
KEY_ENV = "OPENROUTER_API_KEY"
KEY_FILE = "~/.openrouter_key"
SAMPLER = "openrouter-v1"            # the rows' sampler tag (local rows: kvt.engine.base.SAMPLER)
ATTEMPTS = 8
FATAL_HTTP = frozenset({400, 401, 402, 403, 404})
DRIFT_KEYS = ("slug", "provider", "quantization")
SEED_MOD = 2**31 - 1


class ServedDrift(RuntimeError):
    """A row was served by a different dated slug / provider / quantization than the pinned one, or in the wrong
    thinking mode."""


class EndpointPinError(RuntimeError):
    """The live endpoint list does not offer the pinned provider at the pinned quantization."""


def read_key() -> str:
    """The OpenRouter API key (never printed)."""
    key = os.environ.get(KEY_ENV, "").strip()
    path = Path(KEY_FILE).expanduser()
    if not key and path.exists():
        key = path.read_text().strip()
    if not key:
        raise RuntimeError(f"no OpenRouter key (${KEY_ENV} unset and {KEY_FILE} missing)")
    return key


def request_seed(seed: int) -> int:
    """The seed sent to the provider for an item stream seed (SCHEMAS.md section 3)."""
    return int(seed) % SEED_MOD


def _http_client() -> httpx.Client:
    import httpx

    return httpx.Client(timeout=httpx.Timeout(1800.0, connect=30.0))


# ------------------------------------------------------------------------------------------------- probe
def _tag_provider(tag: str) -> str:
    return tag.split("/", 1)[0].lower()


def probe_endpoint(endpoint: OpenRouterEndpoint, *, client: httpx.Client | None = None) -> Mapping[str, str]:
    """The live endpoint record of the pin (``tag``, ``provider`` (display name), ``quantization``,
    ``context_length``, ``status``): the endpoint of ``endpoint.slug`` whose tag names ``endpoint.provider`` at
    ``endpoint.quantization``. Raises :class:`EndpointPinError` when there is none."""
    own = client is None
    http = client or _http_client()
    try:
        resp = http.get(ENDPOINTS_URL.format(slug=endpoint.slug))
        resp.raise_for_status()
        eps = (resp.json().get("data") or {}).get("endpoints") or []
    finally:
        if own:
            http.close()
    offered = [(str(e.get("tag") or e.get("provider_name") or "?"), str(e.get("quantization"))) for e in eps]
    for e in eps:
        tag = str(e.get("tag") or "")
        if _tag_provider(tag) == endpoint.provider.lower() and \
                str(e.get("quantization") or "").lower() == endpoint.quantization.lower():
            return {"tag": tag, "provider": str(e.get("provider_name") or ""), "quantization": endpoint.quantization,
                    "context_length": str(e.get("context_length") or ""), "status": str(e.get("status") or "")}
    raise EndpointPinError(f"{endpoint.name}: {endpoint.slug} offers no {endpoint.provider} endpoint at "
                           f"{endpoint.quantization} (offered: {offered})")


# ------------------------------------------------------------------------------------------------- client
@dataclass(frozen=True)
class Reply:
    """One accepted (or failed) chat completion: ``finish`` ``stop`` | ``length`` (None on failure), ``model`` = the
    served dated slug, ``provider`` = the serving provider's name, ``raw`` = the whole response JSON."""

    content: str = ""
    reasoning: str = ""
    finish: str | None = None
    usage: Mapping[str, Any] = field(default_factory=dict)
    model: str = ""
    provider: str = ""
    attempts: int = 0
    error: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, resp: Mapping[str, Any], attempts: int) -> Reply:
        choices = resp.get("choices") or [{}]
        ch = choices[0] if isinstance(choices[0], Mapping) else {}
        msg = ch.get("message") or {}
        err = resp.get("error") or ch.get("error") or None
        message = (err.get("message") or json.dumps(err)) if isinstance(err, Mapping) else (str(err) if err else None)
        return cls(content=str(msg.get("content") or ""), reasoning=str(msg.get("reasoning") or ""),
                   finish=ch.get("finish_reason") or ch.get("native_finish_reason"), usage=resp.get("usage") or {},
                   model=str(resp.get("model") or ""), provider=str(resp.get("provider") or ""), attempts=attempts,
                   error=message, raw=dict(resp))


def _retry_after(headers: Mapping[str, str], attempt: int) -> float:
    try:
        return max(0.0, float(headers.get("retry-after", "")))
    except ValueError:
        return min(90.0, 2.0 ** attempt)


class OpenRouterClient:
    """HTTP side of one pinned endpoint: the probe, request bodies and :meth:`ask` with retries, backoff and the shared
    rate limiter. Also usable by scorers (the QMSum judge) that need no tokenizer or model spec."""

    def __init__(self, endpoint: OpenRouterEndpoint, *, client: httpx.Client | None = None,
                 api_key: str | None = None, lock_dir: Path | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.endpoint = endpoint
        self._own = client is None
        self.http = client or _http_client()
        self._key = api_key
        self.limiter = RateLimiter(endpoint.name, endpoint.rpm, lock_dir)
        self._sleep = sleep
        self.pin: Mapping[str, str] | None = None   # the probed endpoint record

    def probe(self) -> Mapping[str, str]:
        self.pin = probe_endpoint(self.endpoint, client=self.http)
        return self.pin

    @property
    def provider_tag(self) -> str:
        return self.pin["tag"] if self.pin else self.endpoint.provider

    def body(self, messages: Iterable[Mapping[str, str]], *, max_tokens: int, sampling: Sampling | None, seed: int,
             thinking: bool) -> dict[str, Any]:
        ep = self.endpoint
        effort = {} if ep.effort is None else {"effort": ep.effort}
        b: dict[str, Any] = {"model": ep.slug, "messages": [dict(m) for m in messages],
                             "max_tokens": int(max_tokens), "seed": request_seed(seed),
                             "reasoning": {**ep.reasoning, **effort} if thinking else {"enabled": False},
                             "usage": {"include": True},
                             "provider": {"order": [self.provider_tag], "allow_fallbacks": False,
                                          "quantizations": [self.endpoint.quantization]}}
        if sampling is None:
            b["temperature"] = 0.0
        else:
            b.update(plain(sampling))   # temperature, top_p, top_k (+ min_p, presence_penalty when set)
        return b

    def _post(self, body: Mapping[str, Any]) -> tuple[int, Mapping[str, str], Mapping[str, Any]]:
        if self._key is None:
            self._key = read_key()
        resp = self.http.post(CHAT_URL, json=body, headers={"Authorization": f"Bearer {self._key}"})
        try:
            data = resp.json()
        except ValueError:
            data = {"error": {"message": f"HTTP {resp.status_code}: {resp.text[:300]}"}}
        if resp.status_code != 200 and not data.get("error"):
            data = {**data, "error": {"message": f"HTTP {resp.status_code}"}}
        return resp.status_code, resp.headers, data

    def ask(self, body: Mapping[str, Any], *, attempts: int = ATTEMPTS, empty_accept_from: int | None = None) -> Reply:
        """One accepted reply, or the last failure (``error`` set) after ``attempts`` tries. A finished reply with an
        empty answer is accepted from attempt ``empty_accept_from`` (``GlobalsConfig.reask``; None = never: the
        judge, whose retries are its own rule)."""
        reply = Reply(error="not asked")
        for a in range(attempts):
            try:
                self.limiter.wait()
                status, headers, data = self._post(body)
                reply = Reply.parse(data, a + 1)
                if status == 429:
                    self.limiter.backoff(_retry_after(headers, a))
                elif status in FATAL_HTTP:
                    return reply
                empty_ok = empty_accept_from is not None and a + 1 >= empty_accept_from
                if reply.error is None and (reply.finish == "length" or
                                            (reply.finish == "stop" and (reply.content.strip() or empty_ok))):
                    return reply
                if reply.error is None:
                    reply = replace(reply, error=f"finish {reply.finish!r}, answer {len(reply.content)} chars")
            except Exception as e:  # noqa: BLE001  (timeouts / transport errors: back off and retry)
                reply = Reply(error=f"{type(e).__name__}: {str(e)[:200]}", attempts=a + 1)
            if a + 1 < attempts:
                self._sleep(min(90.0, 2.0 ** a) * (1 + 0.25 * random.random()))
        return reply

    def close(self) -> None:
        if self._own:
            self.http.close()


# ------------------------------------------------------------------------------------------------- drift
def check_served(pin: Mapping[str, str] | None, served: Mapping[str, str]) -> None:
    """Raise :class:`ServedDrift` when ``served`` differs from ``pin`` on slug / provider / quantization."""
    if pin is None:
        return
    diff = {k: (pin.get(k), served.get(k)) for k in DRIFT_KEYS if pin.get(k) != served.get(k)}
    if diff:
        raise ServedDrift(f"served endpoint drifted from the pin: {diff}")


# ------------------------------------------------------------------------------------------------- generator
class OpenRouterGenerator:
    """Generator on a pinned OpenRouter endpoint (module doc). ``reask`` = the globals re-ask rule (empty answers);
    ``served_pin`` = the pin of rows already stored for this set (first row's ``served``); ``raw_path(rid)`` = where a
    row's raw reply is kept (None: not kept);
    ``client`` / ``api_key`` / ``tok`` / ``lock_dir`` default to a live httpx client, :func:`read_key`, the pinned
    receiver tokenizer and ``kvt.paths.ratelimit_dir()``."""

    backend: BackendId

    def __init__(self, spec: ModelSpec, endpoint: OpenRouterEndpoint, *, speed: SpeedConfig, reask: ReaskConfig,
                 client: httpx.Client | None = None, api_key: str | None = None,
                 tok: PreTrainedTokenizerBase | None = None, lock_dir: Path | None = None,
                 raw_path: Callable[[str], Path] | None = None, served_pin: Mapping[str, str] | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if endpoint.legacy:
            raise ValueError(f"endpoint {endpoint.name} is legacy (read-only): it names migrated rows and never "
                             f"generates")
        if endpoint.model != spec.name:
            raise ValueError(f"endpoint {endpoint.name} serves {endpoint.model!r}, not model {spec.name!r}")
        del speed   # no speed knob applies: concurrency is endpoint.workers, spacing endpoint.rpm
        self.spec, self.endpoint, self.reask = spec, endpoint, reask
        self.backend = BackendId(kind="openrouter", endpoint=endpoint)
        self.client = OpenRouterClient(endpoint, client=client, api_key=api_key, lock_dir=lock_dir, sleep=sleep)
        if tok is None:
            from kvt.models.registry import load_tokenizer

            tok = load_tokenizer(spec)
        self.tok = tok
        self.fmt = chat.for_spec(spec, tok)
        self._end_id = chat.token_ids(tok, self.fmt.stop[:1], f"chat {self.fmt.name} end")[0]
        self.raw_path = raw_path
        self.reasoning_skipped = 0           # thinking-on replies with 0 reasoning tokens, kept (:meth:`_served`)
        self.served_pin: Mapping[str, str] | None = dict(served_pin) if served_pin else None
        self._probed = False

    # -- requests ---------------------------------------------------------------------------------------------------
    def _content(self, req: GenRequest) -> list[Mapping[str, str]]:
        if not req.messages:
            raise ValueError(f"{req.row_id}: an OpenRouter request needs its chat messages")
        resolve_thinking(req.thinking, self.spec, self.backend, None)   # refused before anything is paid
        msgs = [dict(m) for m in req.messages]
        if req.strict_prompt_ids:
            if msgs[-1].get("role") != "user":
                raise ValueError(f"{req.row_id}: strict prompt ids need a final user message")
            if len(msgs) == 1:
                ids = chat.user_ids(self.fmt, self.tok, msgs[0]["content"], thinking=req.thinking) \
                    + chat.tail_ids(self.fmt, self.tok, req.thinking)
            else:     # real prior turns + a new user turn (kvt.models.chat.conversation_ids)
                history = [chat.Message.of(m) for m in msgs[:-1]]
                ids, _split = chat.conversation_ids(self.fmt, self.tok, history, str(msgs[-1]["content"]),
                                                    thinking=req.thinking)
            if tuple(ids) != tuple(req.prompt_ids):
                raise ValueError(f"{req.row_id}: the chat messages do not re-encode to the prompt ids")
        return msgs

    def _raw_reply(self, req: GenRequest, body: Mapping[str, Any]) -> Reply | None:
        """A stored raw reply of exactly this request (else None; a stale one is moved under ``_superseded/``)."""
        if self.raw_path is None:
            return None
        path = self.raw_path(req.row_id)
        if not path.exists():
            return None
        rec = json.loads(path.read_text())
        if rec.get("request") == _request_record(body):
            return Reply.parse(rec["reply"], int(rec.get("attempts", 1)))
        old = path.parent / "_superseded" / f"{path.stem}.{int(time.time())}.json"
        old.parent.mkdir(parents=True, exist_ok=True)
        path.replace(old)
        return None

    def _ask(self, req: GenRequest) -> Reply:
        body = self.client.body(self._content(req), max_tokens=req.max_new, sampling=req.sampling, seed=req.seed,
                                thinking=req.thinking)
        stored = self._raw_reply(req, body)
        if stored is not None:
            return stored
        reply = self.client.ask(body, empty_accept_from=self.reask.empty_accept_from)
        if reply.finish in ("stop", "length") and self.raw_path is not None:
            write_json_atomic(self.raw_path(req.row_id), {"rid": req.row_id, "request": _request_record(body),
                                                          "reply": dict(reply.raw), "attempts": reply.attempts},
                              indent=None)
        return reply

    # -- results ----------------------------------------------------------------------------------------------------
    def _served(self, reply: Reply, req: GenRequest) -> dict[str, str]:
        """The row's provenance; raises :class:`ServedDrift` when its reasoning mode is not the requested one. A
        thinking-on request whose reply reports ZERO reasoning tokens is the model choosing not to think (GLM-5.x
        thinks adaptively even at effort high): kept as an empty reasoning block (``reasoning_skipped``), not a drift;
        re-asking until it thinks would bias the set."""
        inline = self.fmt.think_stats(chat.encode(self.tok, reply.content))[0]
        mode = "field" if reply.reasoning else ("inline" if inline else "none")
        want = "field" if req.thinking and self.endpoint.reasoning_returned != "none" else "none"
        details = reply.usage.get("completion_tokens_details") or {}
        if mode == "none" and want == "field" and details.get("reasoning_tokens") == 0:
            self.reasoning_skipped += 1
            log.info("%s: the model answered without reasoning (0 reasoning tokens): kept, empty reasoning block "
                     "(%d so far)", req.row_id, self.reasoning_skipped)
            mode = "field"
        if mode != want:
            raise ServedDrift(f"{req.row_id}: thinking-{'on' if req.thinking else 'off'} request served with reasoning "
                              f"{mode!r}, expected {want!r} ({self.endpoint.name})")
        return {"slug": reply.model, "provider": reply.provider, "quantization": self.endpoint.quantization,
                "reasoning": mode}

    def _result(self, req: GenRequest, reply: Reply) -> GenResult:
        if reply.finish not in ("stop", "length"):
            return GenResult(row_id=req.row_id, ids=(), text="", finish="error", prompt_tokens=0,
                             prompt_tokens_local=len(req.prompt_ids), gen_tokens=0, served={},
                             error=reply.error or f"finish {reply.finish!r}")
        served = self._served(reply, req)
        want = (self.client.pin or {}).get("provider")
        if want and reply.provider and _norm(reply.provider) != _norm(want):
            raise ServedDrift(f"{req.row_id}: served by {reply.provider!r}, the pinned endpoint is {want!r}")
        if self.served_pin is None:
            self.served_pin = {k: served[k] for k in DRIFT_KEYS}
        check_served(self.served_pin, served)
        text = self.fmt.join_turn(reply.reasoning, reply.content, thinking=req.thinking,
                                  closed=not (reply.finish == "length" and not reply.content))
        ids = chat.encode(self.tok, text)
        finish: Finish = "stop" if reply.finish == "stop" else "length"
        if finish == "stop":
            ids.append(self._end_id)
        for j, t in enumerate(ids):
            if t in req.stop_ids:
                ids = ids[: j + 1]
                break
        if len(ids) > req.max_new:
            ids, finish = ids[: req.max_new], "length"
        usage = reply.usage or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        if prompt_tokens and prompt_tokens != len(req.prompt_ids):
            log.debug("%s: provider prompt tokens %d, local %d", req.row_id, prompt_tokens, len(req.prompt_ids))
        return GenResult(row_id=req.row_id, ids=tuple(ids), text=text, finish=finish, prompt_tokens=prompt_tokens,
                         prompt_tokens_local=len(req.prompt_ids),
                         gen_tokens=int(usage.get("completion_tokens") or len(ids)), served=served,
                         reasoning=reply.reasoning, content=reply.content)

    # -- the Generator protocol -------------------------------------------------------------------------------------
    def run(self, reqs: Iterable[GenRequest], sink: Callable[[GenResult], Iterable[GenRequest] | None], *,
            done: frozenset[str]) -> None:
        """Ask every request (and every follow-up ``sink`` returns, an out-of-budget retry) on the worker pool."""
        todo = [r for r in reqs if r.row_id not in done]
        if not todo:
            return
        for r in todo:
            self._content(r)   # message / strict-prompt checks before any paid call
        if not self._probed:
            self.client.probe()
            self._probed = True
        with ThreadPoolExecutor(max_workers=self.endpoint.workers) as pool:
            futures = {pool.submit(self._ask, r): r for r in todo}
            try:
                while futures:
                    finished, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        more = [m for m in sink(self._result(futures.pop(fut), fut.result())) or ()
                                if m.row_id not in done]
                        for m in more:
                            self._content(m)
                            futures[pool.submit(self._ask, m)] = m
            except BaseException:
                for f in futures:
                    f.cancel()
                raise

    def close(self) -> None:
        self.client.close()


def _norm(name: str) -> str:
    """A provider display name compared loosely ("Z.AI" == "z-ai"): lower-case letters and digits only."""
    return "".join(c for c in name.lower() if c.isalnum())


def _request_record(body: Mapping[str, Any]) -> dict[str, Any]:
    """The request fields a raw reply is matched on (everything but the messages, which the row id implies)."""
    return json.loads(json.dumps({k: v for k, v in body.items() if k != "messages"}, sort_keys=True))
