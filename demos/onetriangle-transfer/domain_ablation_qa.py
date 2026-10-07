#!/usr/bin/env python3
"""Target-authored grounded-QA diagnostic for mapper domain ablations.

This is deliberately a diagnostic, not an independent benchmark or human
validation.  A frozen Qwen3-32B authors short extractive questions from held-out
prefixes.  Admission checks only that the proposed answer is a short, unique,
exact quote; it never filters on any model's ability to answer the question.
The evaluator then runs source-native, mapped, and target-native decoding with
the same frozen prefix and query suffix, plus no-context and wrong-cache
controls.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Iterable, Mapping, Sequence


DEMO = Path(__file__).resolve().parent
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

SOURCE_ID = "Qwen/Qwen3-8B"
SOURCE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TARGET_ID = "Qwen/Qwen3-32B"
TARGET_REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
DIAGNOSTIC_LABEL = (
    "target-authored extractive QA diagnostic; not an independent benchmark "
    "or human validation"
)
QUERY_TEMPLATE = (
    "Question: {question}\n"
    "Answer using only an exact quote from the context. Give only the answer span."
)
PLAIN_SUFFIX_VERSION = "raw-prefix-plain-qa-v1"
AUTHORING_VERSION = "domain-ablation-extractive-qa-v1"
ARMS = ("source_native", "mapped", "target_native")


def sha256_json(value: Any) -> str:
    wire = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(wire.encode()).hexdigest()


def token_sha256(ids: Sequence[int]) -> str:
    return sha256_json([int(item) for item in ids])


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must contain an object")
            rows.append(value)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    destination = Path(path)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), sort_keys=True) + "\n")
    temporary.replace(destination)


def render_query(question: str) -> str:
    compact = " ".join(question.split())
    if not compact:
        raise ValueError("question must be non-empty")
    return QUERY_TEMPLATE.format(question=compact)


def decode_suffix_ids(tokenizer: Any, query: str) -> tuple[list[int], int]:
    """Append a plain-text QA suffix to the raw-text manifest prefix."""

    suffix = tokenizer.encode(f"\n\n{query}\nAnswer:", add_special_tokens=False)
    query_tokens = len(tokenizer.encode(query, add_special_tokens=False))
    return list(suffix), query_tokens


def tokenizer_vocab_sha256(tokenizer: Any) -> str:
    vocabulary = tokenizer.get_vocab()
    if not isinstance(vocabulary, dict) or not vocabulary:
        raise ValueError("tokenizer must expose a nonempty vocabulary")
    return sha256_json(sorted((str(token), int(index)) for token, index in vocabulary.items()))


def tokenizer_provenance(tokenizer: Any) -> dict[str, str]:
    return {
        "model_id": SOURCE_ID,
        "revision": SOURCE_REVISION,
        "vocab_sha256": tokenizer_vocab_sha256(tokenizer),
    }


def authoring_prompt(context: str) -> str:
    return (
        "Create one grounded extractive question from the context below. Return "
        "exactly one JSON object with string fields question and answer. The answer "
        "must be a unique verbatim quote of 2 to 12 tokens from the context. The "
        "question must require the context, must not contain the answer, and must "
        "have no plausible second answer. Do not explain.\n\nCONTEXT:\n"
        + context
    )


def parse_authored_candidate(text: str) -> dict[str, str]:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("question"), str) and isinstance(value.get("answer"), str):
            return {"question": value["question"], "answer": value["answer"]}
    raise ValueError("target generation did not contain a question/answer JSON object")


def validate_manifest_row(row: Mapping[str, Any]) -> dict[str, Any]:
    required = ("id", "domain", "split", "group_id", "prefix_token_ids", "source_sha256")
    missing = [name for name in required if name not in row]
    if missing:
        raise ValueError(f"manifest row missing fields: {missing}")
    prefix = row["prefix_token_ids"]
    if not isinstance(prefix, list) or not prefix or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in prefix):
        raise ValueError("prefix_token_ids must be a non-empty list of token IDs")
    result = dict(row)
    result["id"] = str(row["id"])
    result["domain"] = str(row["domain"])
    result["split"] = str(row["split"])
    result["group_id"] = str(row["group_id"])
    result["prefix_token_ids"] = list(prefix)
    return result


def admit_candidate(
    manifest: Mapping[str, Any],
    authored_text: str,
    tokenizer: Any,
    *,
    generation: Mapping[str, Any],
    tokenizer_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply outcome-independent syntactic grounding checks and freeze a fixture."""

    row = validate_manifest_row(manifest)
    parsed = parse_authored_candidate(authored_text)
    question = " ".join(parsed["question"].split())
    answer = " ".join(parsed["answer"].split())
    if len(question) < 8 or not answer:
        raise ValueError("candidate question/answer is too short")
    context = tokenizer.decode(row["prefix_token_ids"], skip_special_tokens=False)
    if context.count(answer) != 1:
        raise ValueError("answer must be a unique exact character quote")
    if answer.casefold() in question.casefold():
        raise ValueError("question must not contain its answer")
    answer_ids = list(tokenizer.encode(answer, add_special_tokens=False))
    if not 2 <= len(answer_ids) <= 12:
        raise ValueError("answer must contain 2 to 12 tokenizer tokens")
    support_start = context.index(answer)
    query = render_query(question)
    suffix_ids, query_tokens = decode_suffix_ids(tokenizer, query)
    provenance = dict(generation)
    forbidden = {key.casefold() for key in _all_keys(provenance)} & {
        "mapper", "mapper_path", "mapper_checkpoint", "checkpoint"
    }
    if forbidden:
        raise ValueError(f"candidate provenance references mapper state: {sorted(forbidden)}")
    expected = (TARGET_ID, TARGET_REVISION)
    observed = (provenance.get("model_id"), provenance.get("revision"))
    if observed != expected:
        raise ValueError(f"candidate must be authored by pinned target {expected}, got {observed}")
    expected_tokenizer = tokenizer_provenance(tokenizer)
    if dict(tokenizer_identity) != expected_tokenizer:
        raise ValueError("fixture tokenizer identity/revision/vocabulary is not pinned")
    authored_tokenizer = (
        provenance.get("tokenizer_model_id"),
        provenance.get("tokenizer_revision"),
        provenance.get("tokenizer_vocab_sha256"),
    )
    if authored_tokenizer != (TARGET_ID, TARGET_REVISION, expected_tokenizer["vocab_sha256"]):
        raise ValueError("candidate authoring tokenizer identity/revision/vocabulary mismatch")
    fixture_id = sha256_json(
        {"manifest_id": row["id"], "question": question, "answer": answer}
    )[:24]
    return {
        "fixture_id": fixture_id,
        "manifest_id": row["id"],
        "domain": row["domain"],
        "split": row["split"],
        "group_id": row["group_id"],
        "source_sha256": row["source_sha256"],
        "prefix_token_ids": row["prefix_token_ids"],
        "prefix_token_sha256": token_sha256(row["prefix_token_ids"]),
        "question": question,
        "answer": answer,
        "answer_token_ids": answer_ids,
        "support_char_start": support_start,
        "support_char_end": support_start + len(answer),
        "query": query,
        "query_tokens": query_tokens,
        "query_suffix_token_ids": suffix_ids,
        "query_suffix_token_sha256": token_sha256(suffix_ids),
        "query_suffix_format": PLAIN_SUFFIX_VERSION,
        "tokenizer_provenance": expected_tokenizer,
        "authoring_generation": authored_text,
        "generation_provenance": provenance,
        "diagnostic_label": DIAGNOSTIC_LABEL,
    }


def _all_keys(value: Any) -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield str(key)
            yield from _all_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _all_keys(child)


def build_fixtures(
    manifests: Sequence[Mapping[str, Any]],
    authored: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    tokenizer_identity: Mapping[str, Any],
    allow_test: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_id = {str(row["id"]): row for row in manifests}
    accepted, rejected = [], []
    seen = set()
    for candidate in authored:
        manifest_id = str(candidate.get("manifest_id", ""))
        if manifest_id not in by_id:
            rejected.append({"manifest_id": manifest_id, "reason": "unknown manifest id"})
            continue
        manifest = by_id[manifest_id]
        if manifest.get("split") == "test" and not allow_test:
            raise ValueError("test fixtures are sealed; pass --unseal-test only for final evaluation")
        try:
            fixture = admit_candidate(
                manifest,
                str(candidate.get("generation", "")),
                tokenizer,
                generation=candidate.get("provenance", {}),
                tokenizer_identity=tokenizer_identity,
            )
            identity = (fixture["manifest_id"], fixture["question"])
            if identity in seen:
                raise ValueError("duplicate fixture")
            seen.add(identity)
            accepted.append(fixture)
        except (TypeError, ValueError) as error:
            rejected.append({"manifest_id": manifest_id, "reason": str(error)})
    return accepted, rejected


def normalize_answer(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def score_prediction(prediction: str, answer: str) -> dict[str, Any]:
    predicted = normalize_answer(prediction)
    gold = normalize_answer(answer)
    exact = predicted == gold and bool(gold)
    if not predicted or not gold:
        f1 = float(predicted == gold)
    else:
        common = defaultdict(int)
        for token in gold:
            common[token] += 1
        overlap = 0
        for token in predicted:
            if common[token]:
                overlap += 1
                common[token] -= 1
        precision = overlap / len(predicted)
        recall = overlap / len(gold)
        f1 = 0.0 if not overlap else 2 * precision * recall / (precision + recall)
    return {"normalized_exact": exact, "token_f1": f1}


def validate_fixtures_for_runtime(
    fixtures: Sequence[Mapping[str, Any]], tokenizer: Any
) -> None:
    """Recompute every frozen token field before any model forward is allowed."""

    expected_tokenizer = tokenizer_provenance(tokenizer)
    for fixture in fixtures:
        if fixture.get("tokenizer_provenance") != expected_tokenizer:
            raise AssertionError("fixture tokenizer identity/revision/vocabulary mismatch")
        prefix = fixture.get("prefix_token_ids")
        if not isinstance(prefix, list) or token_sha256(prefix) != fixture.get("prefix_token_sha256"):
            raise AssertionError("fixture prefix token IDs/hash mismatch")
        query = render_query(str(fixture.get("question", "")))
        if fixture.get("query") != query:
            raise AssertionError("fixture query renderer mismatch")
        suffix, query_tokens = decode_suffix_ids(tokenizer, query)
        if fixture.get("query_suffix_format") != PLAIN_SUFFIX_VERSION:
            raise AssertionError("fixture does not use the raw-prefix plain QA suffix")
        if suffix != fixture.get("query_suffix_token_ids"):
            raise AssertionError("fixture query suffix token IDs differ from runtime tokenization")
        if token_sha256(suffix) != fixture.get("query_suffix_token_sha256"):
            raise AssertionError("fixture query suffix token hash mismatch")
        if query_tokens != fixture.get("query_tokens"):
            raise AssertionError("fixture query token count mismatch")
        answer_ids = tokenizer.encode(str(fixture.get("answer", "")), add_special_tokens=False)
        if list(answer_ids) != fixture.get("answer_token_ids"):
            raise AssertionError("fixture answer token IDs differ from runtime tokenization")


def validate_runtime_row(row: Mapping[str, Any], fixture: Mapping[str, Any]) -> None:
    if row.get("prefix_token_sha256") != fixture["prefix_token_sha256"]:
        raise AssertionError("runtime prefix token hash differs from fixture")
    if row.get("query_suffix_token_sha256") != fixture["query_suffix_token_sha256"]:
        raise AssertionError("runtime query suffix hash differs from fixture")
    if row.get("condition") == "base" and row.get("arm") in {"source_native", "target_native"}:
        if row.get("native_prefix_forward_lengths") != [len(fixture["prefix_token_ids"])]:
            raise AssertionError("native prefix forward audit differs from fixture")
    if row.get("arm") == "mapped":
        if row.get("target_prefill_tokens") != 0:
            raise AssertionError("mapped arm performed a target prefix forward")
        lengths = row.get("target_forward_lengths") or []
        if not lengths or lengths[0] != len(fixture["query_suffix_token_ids"]):
            raise AssertionError("mapped first target forward was not the frozen query suffix")
        if row.get("captured_prefix_tokens") != len(fixture["prefix_token_ids"]):
            raise AssertionError("mapped source capture boundary differs from fixture prefix")
        mapper = row.get("mapper") or {}
        if not mapper.get("sha256") or not isinstance(mapper.get("metadata"), dict):
            raise AssertionError("mapped row lacks mapper checkpoint evidence")
        metadata = mapper["metadata"]
        identity = (
            metadata.get("source_model_id"),
            metadata.get("source_revision"),
            metadata.get("target_model_id"),
            metadata.get("target_revision"),
        )
        expected = (SOURCE_ID, SOURCE_REVISION, TARGET_ID, TARGET_REVISION)
        if identity != expected:
            raise AssertionError("mapper checkpoint model identity differs from evaluation")
        if metadata.get("test_accessed") is not False:
            raise AssertionError("mapper checkpoint does not prove test_accessed=false")


def summarize_results(
    fixtures: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    fixture_by_id = {item["fixture_id"]: item for item in fixtures}
    observed = set()
    scored = []
    for raw in rows:
        fixture = fixture_by_id.get(raw.get("fixture_id"))
        if fixture is None:
            raise ValueError(f"unknown fixture id {raw.get('fixture_id')!r}")
        validate_runtime_row(raw, fixture)
        identity = (raw["fixture_id"], raw["arm"], raw["condition"])
        if identity in observed:
            raise ValueError(f"duplicate runtime row {identity}")
        observed.add(identity)
        scored.append(
            {
                **dict(raw),
                "domain": fixture["domain"],
                "score": score_prediction(str(raw.get("prediction", "")), fixture["answer"]),
            }
        )
    expected_base = {
        (fixture["fixture_id"], arm, "base")
        for fixture in fixtures
        for arm in ARMS
    }
    expected_controls = {
        (fixture["fixture_id"], "target_native", "no_context")
        for fixture in fixtures
    } | {
        (fixture["fixture_id"], "mapped", "wrong_cache")
        for fixture in fixtures
    }
    missing = (expected_base | expected_controls) - observed
    if missing:
        raise AssertionError(f"missing required QA rows: {sorted(missing)}")
    for row in scored:
        if row["condition"] != "wrong_cache":
            continue
        wrong = fixture_by_id.get(row.get("wrong_cache_fixture_id"))
        current = fixture_by_id[row["fixture_id"]]
        if (
            wrong is None
            or wrong["fixture_id"] == current["fixture_id"]
            or wrong["group_id"] == current["group_id"]
            or len(wrong["prefix_token_ids"]) != len(current["prefix_token_ids"])
        ):
            raise AssertionError("wrong-cache control does not use an available disjoint equal-length fixture")
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        grouped[(row["domain"], row["arm"], row["condition"])].append(row)
    metrics = []
    for (domain, arm, condition), items in sorted(grouped.items()):
        metrics.append(
            {
                "domain": domain,
                "arm": arm,
                "condition": condition,
                "questions": len(items),
                "normalized_exact": statistics.mean(item["score"]["normalized_exact"] for item in items),
                "token_f1": statistics.mean(item["score"]["token_f1"] for item in items),
            }
        )
    by_identity = {
        (row["fixture_id"], row["arm"], row["condition"]): row
        for row in scored
    }
    secondary_ids = set()
    native_incorrect = 0
    not_context_dependent = 0
    for fixture in fixtures:
        fixture_id = fixture["fixture_id"]
        native = by_identity[(fixture_id, "target_native", "base")]["score"]
        no_context = by_identity[(fixture_id, "target_native", "no_context")]["score"]
        if not native["normalized_exact"]:
            native_incorrect += 1
        elif no_context["normalized_exact"]:
            not_context_dependent += 1
        else:
            secondary_ids.add(fixture_id)

    def base_metrics(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        buckets: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
        for item in items:
            if item["condition"] == "base":
                buckets[(item["domain"], item["arm"])].append(item)
        return [
            {
                "domain": domain,
                "arm": arm,
                "questions": len(values),
                "normalized_exact": statistics.mean(value["score"]["normalized_exact"] for value in values),
                "token_f1": statistics.mean(value["score"]["token_f1"] for value in values),
            }
            for (domain, arm), values in sorted(buckets.items())
        ]

    return {
        "schema": "onetriangle.domain-ablation-qa-results.v1",
        "diagnostic_label": DIAGNOSTIC_LABEL,
        "fixtures": len(fixtures),
        "rows": scored,
        "metrics": metrics,
        "primary": {
            "selection": "all syntactically grounded admitted fixtures",
            "fixtures": len(fixtures),
            "metrics": base_metrics(scored),
        },
        "secondary": {
            "selection": "target-native exact with context and not exact without context",
            "fixtures": len(secondary_ids),
            "excluded_total": len(fixtures) - len(secondary_ids),
            "excluded_native_incorrect": native_incorrect,
            "excluded_not_context_dependent": not_context_dependent,
            "metrics": base_metrics([row for row in scored if row["fixture_id"] in secondary_ids]),
        },
        "controls": {
            "target_no_context_complete": True,
            "wrong_cache_complete": True,
            "changed_fact_implemented": False,
        },
        "notes": [
            "Candidate admission uses syntactic grounding only and does not select on answer success.",
            "No-context and wrong-cache rows are controls; base rows are the primary three-arm comparison.",
            "Changed-fact controls are not implemented in this version.",
        ],
    }


def _model_input_device(model: Any) -> Any:
    return model.get_input_embeddings().weight.device


def _eos_ids(model: Any) -> set[int]:
    value = model.generation_config.eos_token_id
    if value is None:
        value = model.config.eos_token_id
    return {int(item) for item in value} if isinstance(value, (list, tuple)) else {int(value)}


def _decode_from_cache(
    model: Any,
    tokenizer: Any,
    suffix_ids: Sequence[int],
    *,
    past_key_values: Any = None,
    max_new_tokens: int,
) -> tuple[str, list[int], list[int]]:
    import torch

    input_device = _model_input_device(model)
    generated: list[int] = []
    forwarded: list[int] = []

    def observe(_module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        forwarded.append(int(ids.shape[-1]))

    hook = model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        with torch.inference_mode():
            output = model(
                input_ids=torch.tensor([list(suffix_ids)], dtype=torch.long, device=input_device),
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            token = int(output.logits[0, -1].argmax())
            generated.append(token)
            cache = output.past_key_values
            eos = _eos_ids(model)
            while len(generated) < max_new_tokens and token not in eos:
                output = model(
                    input_ids=torch.tensor([[token]], dtype=torch.long, device=input_device),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                token = int(output.logits[0, -1].argmax())
                generated.append(token)
                cache = output.past_key_values
    finally:
        hook.remove()
    visible = generated[:-1] if generated and generated[-1] in _eos_ids(model) else generated
    return tokenizer.decode(visible, skip_special_tokens=True), generated, forwarded


def _native_cache(model: Any, prefix_ids: Sequence[int]) -> tuple[Any, list[int]]:
    import torch

    forwarded: list[int] = []

    def observe(_module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        forwarded.append(int(ids.shape[-1]))

    hook = model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        with torch.inference_mode():
            cache = model(
                input_ids=torch.tensor([list(prefix_ids)], dtype=torch.long, device=_model_input_device(model)),
                use_cache=True,
                logits_to_keep=1,
            ).past_key_values
    finally:
        hook.remove()
    if forwarded != [len(prefix_ids)]:
        raise AssertionError(f"native prefix forward audit failed: {forwarded}")
    return cache, forwarded


def _map_with_target_audit(mapper: Any, target: Any, source_cache: Any) -> Any:
    forwarded: dict[str, list[int]] = {"target": [], "target.model": []}

    def observer(name: str):
        def observe(_module, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            forwarded[name].append(-1 if ids is None else int(ids.shape[-1]))

        return observe

    hooks = [
        target.register_forward_pre_hook(observer("target"), with_kwargs=True),
        target.model.register_forward_pre_hook(observer("target.model"), with_kwargs=True),
    ]
    try:
        mapped = mapper.map(source_cache)
    finally:
        for hook in hooks:
            hook.remove()
    if any(forwarded.values()):
        raise AssertionError(f"mapper performed forbidden target forwards: {forwarded}")
    return mapped


def evaluate_fixtures(
    fixtures: Sequence[Mapping[str, Any]],
    source: Any,
    target: Any,
    tokenizer: Any,
    mapper: Any,
    *,
    max_new_tokens: int = 32,
) -> list[dict[str, Any]]:
    """Run actual native/mapped generations; callers own model placement."""

    validate_fixtures_for_runtime(fixtures, tokenizer)
    from engine import _dynamic_cache

    rows = []
    alternatives_by_id = {
        fixture["fixture_id"]: [
            item
            for item in fixtures
            if len(item["prefix_token_ids"]) == len(fixture["prefix_token_ids"])
            and item["fixture_id"] != fixture["fixture_id"]
            and item["group_id"] != fixture["group_id"]
        ]
        for fixture in fixtures
    }
    unavailable = sorted(fixture_id for fixture_id, alternatives in alternatives_by_id.items() if not alternatives)
    if unavailable:
        raise ValueError(f"wrong-cache controls require a disjoint equal-length fixture: {unavailable}")
    for index, fixture in enumerate(fixtures):
        prefix = fixture["prefix_token_ids"]
        suffix = fixture["query_suffix_token_ids"]
        source_cache, source_prefix_forwards = _native_cache(source, prefix)
        target_cache, target_prefix_forwards = _native_cache(target, prefix)
        mapped_pairs = _map_with_target_audit(mapper, target, source_cache)
        arms = {
            "source_native": (source, source_cache),
            "mapped": (target, _dynamic_cache(mapped_pairs)),
            "target_native": (target, target_cache),
        }
        for arm, (model, cache) in arms.items():
            prediction, generated, forwards = _decode_from_cache(
                model, tokenizer, suffix, past_key_values=cache, max_new_tokens=max_new_tokens
            )
            prefix_forwards = source_prefix_forwards if arm == "source_native" else target_prefix_forwards if arm == "target_native" else []
            rows.append(_runtime_row(fixture, arm, "base", prediction, generated, forwards, mapper if arm == "mapped" else None, prefix_forwards))
        for arm, model in (("source_native", source), ("target_native", target)):
            prediction, generated, forwards = _decode_from_cache(
                model, tokenizer, suffix, max_new_tokens=max_new_tokens
            )
            rows.append(_runtime_row(fixture, arm, "no_context", prediction, generated, forwards, None, []))
        alternatives = alternatives_by_id[fixture["fixture_id"]]
        wrong = alternatives[index % len(alternatives)]
        wrong_source, wrong_prefix_forwards = _native_cache(source, wrong["prefix_token_ids"])
        wrong_pairs = _map_with_target_audit(mapper, target, wrong_source)
        prediction, generated, forwards = _decode_from_cache(
            target, tokenizer, suffix, past_key_values=_dynamic_cache(wrong_pairs), max_new_tokens=max_new_tokens
        )
        row = _runtime_row(fixture, "mapped", "wrong_cache", prediction, generated, forwards, mapper, wrong_prefix_forwards)
        row["wrong_cache_fixture_id"] = wrong["fixture_id"]
        rows.append(row)
    return rows


def _runtime_row(
    fixture: Mapping[str, Any],
    arm: str,
    condition: str,
    prediction: str,
    generated: Sequence[int],
    forwards: Sequence[int],
    mapper: Any | None,
    native_prefix_forwards: Sequence[int],
) -> dict[str, Any]:
    mapped = arm == "mapped" and condition == "base"
    return {
        "fixture_id": fixture["fixture_id"],
        "arm": arm,
        "condition": condition,
        "prediction": prediction,
        "generation_token_ids": list(generated),
        "prefix_token_sha256": fixture["prefix_token_sha256"],
        "query_suffix_token_sha256": fixture["query_suffix_token_sha256"],
        "captured_prefix_tokens": len(fixture["prefix_token_ids"]),
        "target_prefill_tokens": 0 if mapped else (len(fixture["prefix_token_ids"]) if arm == "target_native" and condition == "base" else 0),
        "target_forward_lengths": list(forwards) if arm in {"mapped", "target_native"} else [],
        "native_prefix_forward_lengths": list(native_prefix_forwards),
        "mapper": ({"sha256": mapper.digest, "metadata": dict(mapper.metadata)} if mapper is not None else None),
    }


def _load_models(args: argparse.Namespace) -> tuple[Any, Any, Any, Any]:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from learned_mapper import LoadedMapper
    from train_mapper import _target_device_map

    source_path = snapshot_download(SOURCE_ID, revision=SOURCE_REVISION, cache_dir=args.model_cache, local_files_only=True)
    target_path = snapshot_download(TARGET_ID, revision=TARGET_REVISION, cache_dir=args.model_cache, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(source_path, local_files_only=True)
    target_tokenizer = AutoTokenizer.from_pretrained(target_path, local_files_only=True)
    if tokenizer.get_vocab() != target_tokenizer.get_vocab():
        raise ValueError("pinned source and target tokenizer vocabularies differ")
    source = AutoModelForCausalLM.from_pretrained(source_path, torch_dtype=torch.bfloat16, device_map={"": args.source_device}, local_files_only=True).eval()
    target_config = AutoConfig.from_pretrained(target_path, local_files_only=True)
    target = AutoModelForCausalLM.from_pretrained(
        target_path,
        torch_dtype=torch.bfloat16,
        device_map=_target_device_map(
            int(target_config.num_hidden_layers), ("cuda:0", "cuda:1"), args.target_split_layer
        ),
        local_files_only=True,
    ).eval()
    mapper = LoadedMapper(
        args.mapper,
        source,
        target,
        device=args.mapper_device,
        source_identity=(SOURCE_ID, SOURCE_REVISION),
        target_identity=(TARGET_ID, TARGET_REVISION),
    )
    return source, target, tokenizer, mapper


def generate_candidates(args: argparse.Namespace) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from train_mapper import _target_device_map

    rows = [validate_manifest_row(row) for row in read_jsonl(args.manifest)]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(rows, key=lambda item: (item["domain"], item["id"])):
        if row["split"] == args.split:
            grouped[row["domain"]].append(row)
    selected = [
        row
        for domain in sorted(grouped)
        for row in grouped[domain][: args.per_domain]
    ]
    if args.split == "test" and not args.unseal_test:
        raise ValueError("test split is sealed; pass --unseal-test only for final evaluation")
    snapshot = snapshot_download(TARGET_ID, revision=TARGET_REVISION, cache_dir=args.model_cache, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        torch_dtype=torch.bfloat16,
        device_map=_target_device_map(
            int(config.num_hidden_layers), ("cuda:0", "cuda:1"), args.target_split_layer
        ),
        local_files_only=True,
    ).eval()
    output = []
    for row in selected:
        context = tokenizer.decode(row["prefix_token_ids"], skip_special_tokens=False)
        prompt = authoring_prompt(context)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        started = time.time()
        with torch.inference_mode():
            generation = model.generate(
                torch.tensor([prompt_ids], dtype=torch.long, device=_model_input_device(model)),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )[0, len(prompt_ids) :].tolist()
        output.append(
            {
                "manifest_id": row["id"],
                "generation": tokenizer.decode(generation, skip_special_tokens=True),
                "provenance": {
                    "method": "native_target_greedy_authoring",
                    "authoring_version": AUTHORING_VERSION,
                    "model_id": TARGET_ID,
                    "revision": TARGET_REVISION,
                    "tokenizer_model_id": TARGET_ID,
                    "tokenizer_revision": TARGET_REVISION,
                    "tokenizer_vocab_sha256": tokenizer_vocab_sha256(tokenizer),
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "prefix_token_sha256": token_sha256(row["prefix_token_ids"]),
                    "do_sample": False,
                    "max_new_tokens": args.max_new_tokens,
                    "generated_at_unix": started,
                },
            }
        )
        write_jsonl(args.output, output)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="author candidates with pinned native target")
    generate.add_argument("--manifest", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--model-cache", required=True)
    generate.add_argument("--target-split-layer", type=int, default=32)
    generate.add_argument("--split", choices=("dev", "test"), default="dev")
    generate.add_argument("--unseal-test", action="store_true")
    generate.add_argument("--max-new-tokens", type=int, default=192)
    generate.add_argument("--per-domain", type=int, default=8)
    prepare = commands.add_parser("prepare", help="freeze syntactically grounded fixtures")
    prepare.add_argument("--manifest", required=True)
    prepare.add_argument("--candidates", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--rejections", required=True)
    prepare.add_argument("--tokenizer", required=True)
    prepare.add_argument("--unseal-test", action="store_true")
    evaluate = commands.add_parser("evaluate", help="run three-arm GPU QA evaluation")
    evaluate.add_argument("--fixtures", required=True)
    evaluate.add_argument("--mapper", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--model-cache", required=True)
    evaluate.add_argument("--source-device", default="cuda:0")
    evaluate.add_argument("--target-split-layer", type=int, default=32)
    evaluate.add_argument("--mapper-device", default="cuda:0")
    evaluate.add_argument("--max-new-tokens", type=int, default=32)
    evaluate.add_argument("--unseal-test", action="store_true")
    summarize = commands.add_parser("summarize", help="validate and summarize runtime rows")
    summarize.add_argument("--fixtures", required=True)
    summarize.add_argument("--rows", required=True)
    summarize.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "generate":
        generate_candidates(args)
    elif args.command == "prepare":
        from transformers import AutoTokenizer

        if SOURCE_REVISION not in Path(args.tokenizer).expanduser().resolve().parts:
            raise ValueError("--tokenizer must be the pinned Qwen3-8B snapshot")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        tokenizer_identity = tokenizer_provenance(tokenizer)
        fixtures, rejected = build_fixtures(
            read_jsonl(args.manifest), read_jsonl(args.candidates), tokenizer,
            tokenizer_identity=tokenizer_identity, allow_test=args.unseal_test
        )
        write_jsonl(args.output, fixtures)
        write_jsonl(args.rejections, rejected)
    elif args.command == "evaluate":
        fixtures = read_jsonl(args.fixtures)
        if any(item.get("split") == "test" for item in fixtures) and not args.unseal_test:
            raise ValueError("test split is sealed; pass --unseal-test only for final evaluation")
        source, target, tokenizer, mapper = _load_models(args)
        write_jsonl(
            args.output,
            evaluate_fixtures(fixtures, source, target, tokenizer, mapper, max_new_tokens=args.max_new_tokens),
        )
    else:
        result = summarize_results(read_jsonl(args.fixtures), read_jsonl(args.rows))
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
