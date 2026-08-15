"""Blind, resumable local-GPU judge for retained KV-transfer rollouts."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "kv-transfer-offline-rollout-judge/v1"
CORPUS_SCHEMA = "kv-transfer-offline-rollout-corpus/v1"
_COMPARISONS = ("mapped", "direct")
_JSON_OBJECT = re.compile(r"\{[^{}]*\}", re.DOTALL)


def load_corpus(path: Path) -> dict[str, Any]:
    """Load and minimally validate a retained rollout corpus."""

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        corpus = json.load(handle)
    if corpus.get("schema_version") != CORPUS_SCHEMA:
        raise ValueError(f"unsupported corpus schema: {corpus.get('schema_version')!r}")
    cases = corpus.get("cases")
    if not isinstance(cases, list) or len(cases) != corpus.get("case_count"):
        raise ValueError("corpus case_count does not match cases")
    for index, case in enumerate(cases):
        outputs = case.get("outputs", {})
        if case.get("index") != index or not all(
            name in outputs for name in ("oracle", *_COMPARISONS)
        ):
            raise ValueError(f"invalid corpus case at index {index}")
    return corpus


def blinded_assignment(index: int, candidate: str) -> tuple[str, str]:
    """Alternate candidate order deterministically to control position bias."""

    if (index + _COMPARISONS.index(candidate)) % 2 == 0:
        return candidate, "oracle"
    return "oracle", candidate


def build_prompt(case: dict[str, Any], candidate: str) -> tuple[str, dict[str, str]]:
    """Build one blind pairwise quality prompt and return its label mapping."""

    first, second = blinded_assignment(int(case["index"]), candidate)
    outputs = case["outputs"]
    context = str(case["prompt_text"])[-7000:]
    prompt = (
        "Judge which continuation better follows the supplied context. Evaluate only contextual "
        "relevance, coherence, fluency, and absence of degenerate repetition. Do not reward exact "
        "wording or assume either answer is a reference.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"CONTINUATION A:\n{outputs[first]['text']}\n\n"
        f"CONTINUATION B:\n{outputs[second]['text']}\n\n"
        "Return exactly one JSON object with this schema and no other text: "
        '{"winner":"A|B|tie","a_quality":1,"b_quality":1,"reason":"at most 12 words"}. '
        "Quality scores must be integers from 1 through 5."
    )
    return prompt, {"A": first, "B": second}


def parse_judgment(text: str) -> dict[str, Any]:
    """Extract and validate the judge's compact JSON response."""

    matches = list(_JSON_OBJECT.finditer(text))
    if not matches:
        raise ValueError("judge response contains no JSON object")
    payload = json.loads(matches[-1].group(0))
    winner = str(payload.get("winner", "")).strip()
    if winner.lower() == "tie":
        winner = "tie"
    elif winner.upper() in {"A", "B"}:
        winner = winner.upper()
    else:
        raise ValueError(f"invalid winner: {winner!r}")
    scores = {}
    for key in ("a_quality", "b_quality"):
        value = int(payload[key])
        if value not in range(1, 6):
            raise ValueError(f"{key} is outside 1..5")
        scores[key] = value
    return {
        "winner": winner,
        **scores,
        "reason": str(payload.get("reason", "")).strip()[:240],
    }


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate completed blind comparisons by candidate arm."""

    summary: dict[str, Any] = {}
    for candidate in _COMPARISONS:
        arm = [record for record in records if record["candidate"] == candidate]
        parsed = [record for record in arm if record.get("judgment")]
        wins = {candidate: 0, "oracle": 0, "tie": 0}
        candidate_scores: list[int] = []
        oracle_scores: list[int] = []
        for record in parsed:
            judgment = record["judgment"]
            mapping = record["label_mapping"]
            winner = judgment["winner"]
            wins["tie" if winner == "tie" else mapping[winner]] += 1
            score_by_variant = {
                mapping["A"]: judgment["a_quality"],
                mapping["B"]: judgment["b_quality"],
            }
            candidate_scores.append(score_by_variant[candidate])
            oracle_scores.append(score_by_variant["oracle"])
        count = len(parsed)
        summary[candidate] = {
            "attempted": len(arm),
            "parsed": count,
            "parse_failures": len(arm) - count,
            "wins": wins,
            "candidate_preference_rate_excluding_ties": (
                wins[candidate] / (wins[candidate] + wins["oracle"])
                if wins[candidate] + wins["oracle"]
                else None
            ),
            "candidate_mean_quality": _mean(candidate_scores),
            "oracle_mean_quality": _mean(oracle_scores),
        }
    return summary


def resolve_device(requested: str, torch: Any) -> tuple[str, Any]:
    """Resolve a pinned judge device and the corresponding inference dtype."""

    normalized = requested.strip().lower()
    if normalized not in {"auto", "cuda", "mps"}:
        raise ValueError(f"unsupported judge device: {requested!r}")
    if normalized in {"auto", "cuda"} and torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    if normalized in {"auto", "mps"} and torch.backends.mps.is_available():
        return "mps", torch.float16
    raise RuntimeError(f"requested judge device {requested!r} is unavailable")


def run(
    *,
    corpus_path: Path,
    model_path: Path,
    output_path: Path,
    max_new_tokens: int = 64,
    device: str = "auto",
) -> dict[str, Any]:
    """Run or resume all blind comparisons on a local CUDA or Apple GPU."""

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved_device, dtype = resolve_device(device, torch)
    corpus = load_corpus(corpus_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model: Any = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        local_files_only=True,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.to(resolved_device)
    model.eval()

    payload = _resume_payload(output_path, corpus, model_path, resolved_device)
    completed = {(row["case_index"], row["candidate"]) for row in payload["records"]}
    total = len(corpus["cases"]) * len(_COMPARISONS)
    with torch.inference_mode():
        for case in corpus["cases"]:
            for candidate in _COMPARISONS:
                key = (int(case["index"]), candidate)
                if key in completed:
                    continue
                prompt, mapping = build_prompt(case, candidate)
                messages = [
                    {
                        "role": "system",
                        "content": "You are a concise, impartial evaluator. Follow the requested JSON format.",
                    },
                    {"role": "user", "content": prompt},
                ]
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                inputs = tokenizer(rendered, return_tensors="pt").to(resolved_device)
                started = time.perf_counter()
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
                elapsed = time.perf_counter() - started
                response_ids = generated[0, inputs["input_ids"].shape[1] :]
                raw = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
                try:
                    judgment = parse_judgment(raw)
                    error = None
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    judgment = None
                    error = str(exc)
                payload["records"].append(
                    {
                        "case_index": key[0],
                        "sample_id": case["sample_id"],
                        "candidate": candidate,
                        "label_mapping": mapping,
                        "judgment": judgment,
                        "raw_response": raw,
                        "parse_error": error,
                        "elapsed_seconds": elapsed,
                        "input_tokens": int(inputs["input_ids"].shape[1]),
                        "output_tokens": int(response_ids.shape[0]),
                    }
                )
                payload["completed_comparisons"] = len(payload["records"])
                payload["summary"] = aggregate(payload["records"])
                _atomic_write(output_path, payload)
                print(
                    json.dumps(
                        {
                            "completed": len(payload["records"]),
                            "total": total,
                            "case": key[0],
                            "candidate": candidate,
                            "parsed": judgment is not None,
                            "elapsed_seconds": round(elapsed, 3),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
                del inputs, generated, response_ids
    payload["status"] = "complete"
    payload["summary"] = aggregate(payload["records"])
    _atomic_write(output_path, payload)
    return payload


def _resume_payload(
    output: Path, corpus: dict[str, Any], model_path: Path, device: str
) -> dict[str, Any]:
    if output.exists():
        payload = json.loads(output.read_text(encoding="utf-8"))
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("existing output has an unsupported schema")
        if payload.get("source_progress_sha256") != corpus.get(
            "source_progress_sha256"
        ):
            raise ValueError("existing output belongs to a different rollout corpus")
        if payload.get("device") != device:
            raise ValueError("existing output belongs to a different judge device")
        return payload
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "in_progress",
        "source_progress_sha256": corpus["source_progress_sha256"],
        "source_run": corpus["source_run"],
        "case_count": corpus["case_count"],
        "comparison_count": corpus["case_count"] * len(_COMPARISONS),
        "judge_model_path": str(model_path),
        "device": device,
        "records": [],
        "completed_comparisons": 0,
        "summary": {},
    }


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _mean(values: list[int]) -> float | None:
    return sum(values) / len(values) if values else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cuda", "mps"), default="auto")
    args = parser.parse_args(argv)
    result = run(
        corpus_path=args.corpus,
        model_path=args.model,
        output_path=args.output,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
    )
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
