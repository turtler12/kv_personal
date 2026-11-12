#!/usr/bin/env python3
"""Checkpointed OpenAI-compatible runner for the expanded ten-eval API campaign.

This intentionally uses the repository's frozen loaders, prompt templates and pure-Python
answer extraction. It does not run paid QMSum judging or the BigCodeBench execution harness.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from kvt.config.load import load_evals, load_globals
from kvt.evals.base import BenchItem
from kvt.evals.benches import bench
from kvt.evals.benches.core import RENDERED
from kvt.scoring.docmath import docmath_correct
from kvt.scoring.gsminf import official_answer

TASK_SPECS: dict[str, str] = {
    "hellaswag": "hellaswag@off",
    "piqa": "piqa@off",
    "contractnli": "contractnli@on",
    "bamboo": "bamboo@on",
    "longhealth": "longhealth@on",
    "qmsum": "qmsum@off",
    "bcb": "bcb@off",
    "gsminf": "gsminf@on",
    "longreason": "longreason@on",
    "docmath": "docmath@on",
    "arc_chat": "arc_chat@off",
    "cowtext": "cowtext@off",
    "humaneval": "humaneval@off",
    "mbpp": "mbpp@off",
    "ruler_vt": "ruler_vt@off",
    "locomo": "locomo@off",
    "math500": "math500@off",
}
DEFAULT_TASKS = ("hellaswag", "piqa", "contractnli", "bamboo", "longhealth", "qmsum", "bcb", "gsminf",
                 "longreason", "docmath")
PILOT_TASKS = ("arc_chat", "contractnli", "bamboo", "longhealth", "qmsum", "cowtext", "humaneval", "mbpp",
               "bcb", "math500")
EXTERNAL_SCORERS = {"qmsum": "qmsum_judge", "bcb": "bcb harness", "cowtext": "cowtext_judge",
                    "humaneval": "humaneval execution", "mbpp": "mbpp execution", "ruler_vt": "ruler scorer",
                    "locomo": "locomo scorer", "math500": "math500 verifier"}
INCOMPATIBLE = {"hellaswag": "canonical metric requires option logprobs",
                "piqa": "canonical metric requires option logprobs"}
LETTER_TASKS = {"arc_chat", "contractnli", "bamboo", "longhealth", "longreason"}


@dataclass(frozen=True)
class ApiConfig:
    base_url: str
    endpoint: str
    model: str
    api_key: str | None
    timeout: float = 300.0
    retries: int = 3
    reasoning_enabled: bool | None = None
    provider: str | None = None

    @property
    def url(self) -> str:
        return self.base_url.rstrip("/") + "/" + self.endpoint.strip("/")


def parse_assignments(values: Sequence[str], *, value_type: type = int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw in values:
        key, sep, value = raw.partition("=")
        if not sep or key not in TASK_SPECS:
            raise ValueError(f"expected TASK=VALUE with TASK in {', '.join(DEFAULT_TASKS)}: {raw!r}")
        out[key] = value_type(value)
    return out


def selected_tasks(raw: str, task_set: str = "requested") -> list[str]:
    configured = DEFAULT_TASKS if task_set == "requested" else PILOT_TASKS
    tasks = configured if raw == "all" else tuple(x.strip() for x in raw.split(",") if x.strip())
    unknown = sorted(set(tasks) - set(TASK_SPECS))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}; configured: {list(DEFAULT_TASKS)}")
    # Preserve configured campaign order, independent of caller spelling/order.
    wanted = set(tasks)
    return [task for task in configured if task in wanted]


def load_task(task: str) -> tuple[Any, list[BenchItem]]:
    registry, rules = load_evals(), load_globals()
    spec = registry.evals[TASK_SPECS[task]]
    items = list(bench(spec.bench).items("eval", prompt=spec.prompt, rules=rules))
    if spec.order == "round_robin":
        by_doc: dict[str, list[BenchItem]] = {}
        for item in items:
            by_doc.setdefault(item.context, []).append(item)
        depth = max((len(group) for group in by_doc.values()), default=0)
        items = [group[index] for index in range(depth) for group in by_doc.values() if index < len(group)]
    return spec, items


def _option_list(prompt: Any, options: Sequence[str]) -> str:
    return "".join(prompt.option_line.format(letter=letter, option=option)
                   for letter, option in zip(prompt.letters, options, strict=False))


def _chat_messages(spec: Any, item: BenchItem) -> list[dict[str, str]]:
    if item.meta.get(RENDERED) == "chat":
        question = item.question
    else:
        body = item.question + (_option_list(spec.prompt, item.options) if item.options else "")
        question = body.strip() if spec.prompt.strip_before_instruction else body
        question = (question + spec.prompt.chat_instruction).strip()
    if item.history:
        return [*(m.as_api() for m in item.history), {"role": "user", "content": question}]
    context = item.context.strip()
    first = context + spec.prompt.chat_joiner if question else context
    return [{"role": "user", "content": first + question}]


def messages_for(spec: Any, item: BenchItem) -> list[dict[str, str]]:
    if spec.mode != "choice":
        return _chat_messages(spec, item)
    # HellaSwag and PIQA are configured for local option-NLL. A chat API cannot expose
    # portable sequence NLL, so use the same frozen prompt/options with explicit letter output.
    body = item.question + _option_list(spec.prompt, item.options)
    body += '\n\nAnswer with only the letter of the correct option, in the form "Answer: X".'
    return [{"role": "user", "content": item.context + body}]


def call_chat(config: ApiConfig, messages: Sequence[Mapping[str, str]], *, max_tokens: int,
              temperature: float = 0.0) -> dict[str, Any]:
    payload = {"model": config.model, "messages": list(messages), "temperature": temperature,
               "max_tokens": max_tokens, "stream": False}
    if config.reasoning_enabled is not None:
        payload["reasoning"] = {"enabled": config.reasoning_enabled}
    if config.provider:
        payload["provider"] = {"order": [config.provider], "allow_fallbacks": False}
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    data = json.dumps(payload).encode()
    last: Exception | None = None
    for attempt in range(config.retries + 1):
        try:
            req = urllib.request.Request(config.url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=config.timeout) as response:
                result = json.loads(response.read())
            text = result["choices"][0]["message"].get("content")
            if not isinstance(text, str):
                raise ValueError("API response has no text content")
            return {"text": text, "finish_reason": result["choices"][0].get("finish_reason"),
                    "usage": result.get("usage", {}), "response_id": result.get("id"),
                    "prefill": result.get("prefill"), "provider": result.get("provider")}
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, ValueError) as exc:
            last = exc
            if attempt == config.retries:
                break
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"chat request failed after {config.retries + 1} attempts: {last}") from last


def _letter(text: str, pattern: str | None = None) -> str | None:
    if pattern:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    matches = re.findall(r"(?:answer(?:\s+is)?\s*[:=]?\s*|^|\n)\**\s*\(?([A-J])\)?\b", text,
                         flags=re.IGNORECASE)
    return matches[-1].upper() if matches else None


def score_text(task: str, spec: Any, item: BenchItem, text: str) -> dict[str, Any]:
    if task in EXTERNAL_SCORERS:
        return {"score": None, "correct": None, "pred": None,
                "status": f"pending_external:{EXTERNAL_SCORERS[task]}"}
    if task == "gsminf":
        pred = official_answer(text)
        correct = pred is not None and pred == int(item.gold)
    elif task == "docmath":
        pred, correct = docmath_correct(text, float(item.gold))
    else:
        pred = _letter(text, getattr(spec.prompt, "answer_pattern", None))
        correct = pred is not None and pred == str(item.gold)
    return {"score": float(correct), "correct": bool(correct), "pred": pred,
            "status": "scored" if pred is not None else "unparseable"}


def wilson_upper(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 1.0
    p = successes / total
    den = 1 + z * z / total
    centre = p + z * z / (2 * total)
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
    return min(1.0, (centre + radius) / den)


def read_checkpoint(path: Path) -> tuple[dict[tuple[str, str, str, str], dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    if path.exists():
        for line_no, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                rows.append(row)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid checkpoint JSON") from exc
    keyed = {(r["task"], r["item_id"], r["variant"], r["model"]): r for r in rows if r.get("type") == "result"}
    return keyed, rows


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def summarize(task: str, rows: Iterable[Mapping[str, Any]], *, target: int, stopped: bool,
              reason: str | None = None) -> dict[str, Any]:
    selected = [r for r in rows if r.get("type") == "result" and r.get("task") == task]
    scored = [r for r in selected if r.get("score") is not None]
    correct = sum(bool(r.get("correct")) for r in scored)
    errors = sum(r.get("status") == "error" for r in selected)
    blocked = sum(r.get("status") == "blocked_context" for r in selected)
    return {"type": "summary", "task": task, "target": target, "completed": len(selected),
            "scored": len(scored), "correct": correct,
            "accuracy": correct / len(scored) if scored else None, "errors": errors, "blocked_context": blocked,
            "early_stopped": stopped, "early_stop_reason": reason,
            "unsupported_scorer": EXTERNAL_SCORERS.get(task)}


def run(args: argparse.Namespace, *, caller=call_chat) -> list[dict[str, Any]]:
    tasks = selected_tasks(args.tasks, args.task_set)
    budgets = parse_assignments(args.budget)
    counts = parse_assignments(args.eval_n)
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    config = ApiConfig(args.base_url, args.endpoint, args.model, api_key, args.timeout, args.retries,
                       getattr(args, "reasoning_enabled", None), getattr(args, "provider", None))
    checkpoint = Path(args.checkpoint)
    have, all_rows = read_checkpoint(checkpoint) if args.resume else ({}, [])
    summaries: list[dict[str, Any]] = []

    for task in tasks:
        spec, items = load_task(task)
        target = min(counts.get(task, args.n), len(items))
        pilot = min(args.pilot_n, target)
        requested_budget = budgets.get(task, spec.budget_first or args.default_budget)
        budget = min(requested_budget, args.max_completion_tokens)
        stopped, stop_reason = False, None
        task_rows = [r for r in all_rows if r.get("type") == "result" and r.get("task") == task and
                     r.get("variant") == args.variant and r.get("model") == args.model]
        processed = len(task_rows)

        for item in items[:target]:
            key = (task, item.id, args.variant, args.model)
            if key in have:
                continue
            base = {"type": "result", "task": task, "eval_id": TASK_SPECS[task], "item_id": item.id,
                    "variant": args.variant, "model": args.model, "base_url": args.base_url,
                    "endpoint": args.endpoint, "max_tokens": budget, "requested_max_tokens": requested_budget,
                    "budget_constrained": budget < requested_budget, "gold": item.gold, "stage": args.stage,
                    "answer_first": bool(getattr(args, "answer_first", False))}
            try:
                messages = messages_for(spec, item)
                if getattr(args, "answer_first", False) and task in LETTER_TASKS:
                    messages[-1]["content"] += (
                        '\n\nIMPORTANT: Put the final choice on the first line as "Answer: X". '
                        "Any explanation must come after that first line."
                    )
                prompt_chars = sum(len(str(message["content"])) for message in messages)
                estimated_tokens = math.ceil(prompt_chars / args.chars_per_token) + budget
                if task in INCOMPATIBLE:
                    row = {**base, "text": None, "score": None, "correct": None, "pred": None,
                           "status": "blocked_incompatible", "error": None, "prompt_chars": prompt_chars,
                           "estimated_total_tokens": estimated_tokens, "blocker": INCOMPATIBLE[task]}
                elif estimated_tokens > args.max_context_tokens:
                    row = {**base, "text": None, "score": None, "correct": None, "pred": None,
                           "status": "blocked_context", "error": None, "prompt_chars": prompt_chars,
                           "estimated_total_tokens": estimated_tokens,
                           "blocker": f"estimated prompt+completion {estimated_tokens} > endpoint context {args.max_context_tokens}"}
                else:
                    response = caller(config, messages, max_tokens=budget, temperature=args.temperature)
                    row = {**base, **response, **score_text(task, spec, item, response["text"]), "error": None,
                           "prompt_chars": prompt_chars, "estimated_total_tokens": estimated_tokens}
            except Exception as exc:  # checkpoint failures too, so resume does not silently repeat them
                row = {**base, "text": None, "score": None, "correct": None, "pred": None,
                       "status": "error", "error": f"{type(exc).__name__}: {exc}"}
            append_jsonl(checkpoint, row)
            all_rows.append(row)
            have[key] = row
            task_rows.append(row)
            processed += 1

            if processed >= pilot and pilot > 0 and args.early_stop_threshold is not None and task not in EXTERNAL_SCORERS:
                scored = [r for r in task_rows if r.get("score") is not None]
                if len(scored) >= pilot:
                    upper = wilson_upper(sum(bool(r["correct"]) for r in scored), len(scored))
                    if upper < args.early_stop_threshold:
                        stopped, stop_reason = True, f"pilot Wilson upper {upper:.4f} < {args.early_stop_threshold:.4f}"
                        break
        summary = summarize(task, task_rows, target=target, stopped=stopped, reason=stop_reason)
        append_jsonl(checkpoint, {**summary, "variant": args.variant, "model": args.model})
        summaries.append(summary)
        print(json.dumps(summary, sort_keys=True))
    return summaries


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", default="all", help="comma-separated logical tasks, or all")
    p.add_argument("--task-set", choices=("requested", "pilot"), default="requested",
                   help="all = original requested ten, or the 32k/1024-compatible pilot ten")
    p.add_argument("--stage", choices=("P0", "P1", "P2"), default="P0", help="campaign stage provenance")
    p.add_argument("--n", type=int, default=100, help="default items per eval")
    p.add_argument("--eval-n", action="append", default=[], metavar="TASK=N", help="per-eval item count override")
    p.add_argument("--pilot-n", type=int, default=10)
    p.add_argument("--early-stop-threshold", type=float, default=None,
                   help="stop after pilot when 95%% Wilson accuracy upper bound is below this value")
    p.add_argument("--budget", action="append", default=[], metavar="TASK=TOKENS", help="per-eval max token override")
    p.add_argument("--default-budget", type=int, default=1024)
    p.add_argument("--max-completion-tokens", type=int, default=1024,
                   help="hard endpoint completion cap; larger configured/per-eval budgets are constrained")
    p.add_argument("--max-context-tokens", type=int, default=32768)
    p.add_argument("--chars-per-token", type=float, default=4.0,
                   help="conservative preflight estimate for endpoints without tokenization")
    p.add_argument("--variant", choices=("mapped", "native"), required=True,
                   help="provenance label for the model endpoint being measured")
    p.add_argument("--model", default="qwen3.8-27b-prefill", help="model name sent to the API")
    p.add_argument("--base-url", default="http://127.0.0.1:24110/v1")
    p.add_argument("--endpoint", default="chat/completions")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--reasoning-enabled", action=argparse.BooleanOptionalAction, default=None,
                   help="set OpenRouter reasoning.enabled; use --no-reasoning-enabled for matched Qwen thinking-off")
    p.add_argument("--provider", default=None,
                   help="pin one OpenRouter provider and disable fallbacks, for example DeepInfra")
    p.add_argument("--answer-first", action="store_true",
                   help="letter-task variant that requires Answer: X on the first line before explanation")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--checkpoint", required=True, help="append-only result and summary JSONL")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.n < 0 or args.pilot_n < 0:
        parser.error("--n and --pilot-n must be non-negative")
    if args.early_stop_threshold is not None and not 0 <= args.early_stop_threshold <= 1:
        parser.error("--early-stop-threshold must be in [0,1]")
    try:
        run(args)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
