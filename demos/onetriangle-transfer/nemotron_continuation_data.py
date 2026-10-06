"""Freeze a bounded natural-continuation cohort from pinned Nemotron JSONL."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import re
from typing import Any, Iterable


REVISION = "df5d0311e86d1471d413f3aec4fdee338e6de51c"
NAMESPACE = "onetriangle-nemotron-continuation-20261005-v1"
SOURCES = {
    "reasoning_off": {
        "bytes": 5_950_367_329,
        "sha256": "1be27a012f6064bbefc47fc111e33ad87d8f98f0f5a055f496b81dd15dba1e81",
    },
    "reasoning_on": {
        "bytes": 10_059_294_013,
        "sha256": "b0c09df222dafe1fdcec988e374993d03034e6ef0bcc9b08f44f153951f3943c",
    },
}
TOKENIZER_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TOKENIZER_VOCAB_SHA256 = "6e949d8fec10c504f4207a43cdeac7d7961f7fd9894d256f14a8153bb5479b63"
CHAT_TEMPLATE_SHA256 = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def token_sha256(ids: list[int]) -> str:
    return sha256_bytes(json.dumps(ids, separators=(",", ":")).encode())


def rank(label: str, uuid: str) -> str:
    return sha256_bytes("\0".join((NAMESPACE, label, uuid)).encode())


def validate_source(path: Path, mode: str) -> dict[str, Any]:
    expected = SOURCES[mode]
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            size += len(chunk)
            digest.update(chunk)
    observed = digest.hexdigest()
    if size != expected["bytes"] or observed != expected["sha256"]:
        raise AssertionError(f"pinned Nemotron {mode} source changed")
    return {"path": str(path), "bytes": size, "sha256": observed}


def validate_record(record: Any, mode: str) -> list[str]:
    reasons = []
    if not isinstance(record, dict):
        return ["record_not_object"]
    uuid = record.get("uuid")
    if not isinstance(uuid, str) or not uuid:
        reasons.append("invalid_uuid")
    if record.get("reasoning") != mode.removeprefix("reasoning_"):
        reasons.append("reasoning_mode_mismatch")
    if record.get("license") != "cc-by-4.0":
        reasons.append("license_mismatch")
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 5:
        reasons.append("not_genuine_multiturn")
        return sorted(set(reasons))
    roles = [message.get("role") if isinstance(message, dict) else None for message in messages]
    if roles[0] != "system" or roles[-2:] != ["user", "assistant"]:
        reasons.append("invalid_terminal_roles")
    if roles[1:] != ["user" if index % 2 == 0 else "assistant" for index in range(len(roles) - 1)]:
        reasons.append("nonalternating_roles")
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            reasons.append("invalid_message_content")
            break
    if isinstance(messages[-2], dict) and not str(messages[-2].get("content", "")).strip():
        reasons.append("empty_terminal_query")
    final = messages[-1] if isinstance(messages[-1], dict) else {}
    if not str(final.get("content", "")).strip():
        reasons.append("empty_final_content")
    reasoning = final.get("reasoning_content")
    if mode == "reasoning_on" and (not isinstance(reasoning, str) or not reasoning.strip()):
        reasons.append("empty_final_reasoning")
    if mode == "reasoning_off" and isinstance(reasoning, str) and reasoning.strip():
        reasons.append("unexpected_final_reasoning")
    return sorted(set(reasons))


def bounded_pool(records: Iterable[dict[str, Any]], mode: str, size: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if size <= 0:
        raise ValueError("candidate pool size must be positive")
    heap: list[tuple[int, str, dict[str, Any]]] = []
    counts = Counter()
    seen_uuids: set[str] = set()
    for record in records:
        counts["records"] += 1
        reasons = validate_record(record, mode)
        if reasons:
            for reason in reasons:
                counts[f"rejected_{reason}"] += 1
            continue
        counts["structurally_eligible"] += 1
        uuid = record["uuid"]
        if uuid in seen_uuids:
            counts["rejected_duplicate_uuid"] += 1
            continue
        seen_uuids.add(uuid)
        value = rank("candidate", f"{mode}\0{uuid}")
        entry = (-int(value, 16), uuid, record)
        if len(heap) < size:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    pool = [item[2] for item in sorted(heap, key=lambda item: (-item[0], item[1]))]
    counts["candidate_pool"] = len(pool)
    return pool, dict(counts)


def _normalize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def overlap_index(questions: Iterable[str], ngram: int = 13) -> dict[str, set[Any]]:
    exact: set[str] = set()
    spans: set[tuple[str, ...]] = set()
    for question in questions:
        tokens = _normalize(question)
        exact.add(" ".join(tokens))
        spans.update(tuple(tokens[index : index + ngram]) for index in range(len(tokens) - ngram + 1))
    return {"exact": exact, "ngrams": spans}


def overlap_reason(query: str, index: dict[str, set[Any]], ngram: int = 13) -> str | None:
    tokens = _normalize(query)
    if " ".join(tokens) in index["exact"]:
        return "eval_exact_query_overlap"
    if any(tuple(tokens[start : start + ngram]) in index["ngrams"] for start in range(len(tokens) - ngram + 1)):
        return "eval_13gram_query_overlap"
    return None


def render_record(record: dict[str, Any], mode: str, tokenizer: Any) -> dict[str, Any]:
    messages = record["messages"]
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    ).rstrip("\n")
    terminal_wire = f"<|im_start|>user\n{messages[-2]['content']}<|im_end|>\n"
    terminal_start = full_text.rfind(terminal_wire + "<|im_start|>assistant\n")
    if terminal_start < 0:
        raise AssertionError("Qwen terminal user/assistant boundary changed")
    assistant_start = terminal_start + len(terminal_wire)
    if not full_text.startswith("<|im_start|>assistant\n", assistant_start):
        raise AssertionError("Qwen terminal assistant boundary changed")
    header = "<think>\n" if mode == "reasoning_on" else "<think>\n\n</think>\n\n"
    continuation_start = assistant_start + len("<|im_start|>assistant\n")
    if not full_text.startswith(header, continuation_start):
        raise AssertionError("Qwen reasoning-mode assistant header changed")
    continuation_start += len(header)
    prefix_text = full_text[:terminal_start]
    prompt_text = full_text[:continuation_start]
    tail = full_text[len(prefix_text) :]
    if tail.count("<think>") != 1 or tail.count("</think>") != 1:
        raise AssertionError("Qwen thinking header was duplicated or omitted")

    def encode(value: str) -> list[int]:
        return list(tokenizer.encode(value, add_special_tokens=False))

    prefix_ids = encode(prefix_text)
    prompt_ids = encode(prompt_text)
    full_ids = encode(full_text)
    if prompt_ids[: len(prefix_ids)] != prefix_ids or full_ids[: len(prompt_ids)] != prompt_ids:
        raise AssertionError("tokenized Qwen chat boundaries are not prefix aligned")
    suffix_ids = prompt_ids[len(prefix_ids) :]
    continuation_ids = full_ids[len(prompt_ids) :]
    query_ids = encode(messages[-2]["content"])
    if not suffix_ids or not continuation_ids or prefix_ids + suffix_ids != prompt_ids:
        raise AssertionError("Qwen prefix and private-query suffix are not an exact prompt partition")
    eos = int(tokenizer.eos_token_id)
    if continuation_ids.count(eos) != 1 or continuation_ids[-1] != eos:
        raise AssertionError("assistant continuation must end in exactly one EOS token")
    return {
        "prefix_token_ids": prefix_ids,
        "prefix_tokens": len(prefix_ids),
        "prefix_token_sha256": token_sha256(prefix_ids),
        "suffix_token_ids": suffix_ids,
        "suffix_tokens": len(suffix_ids),
        "suffix_token_sha256": token_sha256(suffix_ids),
        "private_query_token_ids": query_ids,
        "private_query_tokens": len(query_ids),
        "private_query_token_sha256": token_sha256(query_ids),
        "continuation_token_ids": continuation_ids,
        "continuation_tokens": len(continuation_ids),
        "continuation_token_sha256": token_sha256(continuation_ids),
        "full_session_tokens": len(full_ids),
        "boundary": "Qwen chat template; prior history prefix differs from document-cache rendering",
    }


def admit_pool(
    records: list[dict[str, Any]],
    mode: str,
    tokenizer: Any,
    overlaps: dict[str, set[Any]],
    *,
    min_prefix: int,
    max_prefix: int,
    min_continuation: int,
    max_continuation: int,
    max_session: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    admitted, audit = [], []
    for record in records:
        uuid = record["uuid"]
        reasons = []
        for message in record["messages"]:
            for field in ("content", "reasoning_content"):
                value = message.get(field)
                if isinstance(value, str) and (
                    overlap := overlap_reason(value, overlaps)
                ):
                    reasons.append(f"any_message_{overlap}")
        try:
            rendered = render_record(record, mode, tokenizer)
        except (AssertionError, TypeError, ValueError):
            audit.append(
                {
                    "uuid": uuid,
                    "mode": mode,
                    "candidate_rank": rank("candidate", f"{mode}\0{uuid}"),
                    "selection_rank": rank("selection", f"{mode}\0{uuid}"),
                    "reasons": sorted(set([*reasons, "render_contract_failure"])),
                    "eligible": False,
                }
            )
            continue
        if not min_prefix <= rendered["prefix_tokens"] <= max_prefix:
            reasons.append("prefix_out_of_range")
        if not min_continuation <= rendered["continuation_tokens"] <= max_continuation:
            reasons.append("continuation_out_of_range")
        if rendered["full_session_tokens"] > max_session:
            reasons.append("session_exceeds_cap")
        prefix_bin = min((rendered["prefix_tokens"] - min_prefix) * 3 // (max_prefix - min_prefix + 1), 2)
        continuation_bin = min((rendered["continuation_tokens"] - min_continuation) * 3 // (max_continuation - min_continuation + 1), 2)
        entry = {
            "uuid": uuid,
            "mode": mode,
            "candidate_rank": rank("candidate", f"{mode}\0{uuid}"),
            "selection_rank": rank("selection", f"{mode}\0{uuid}"),
            "prefix_tokens": rendered["prefix_tokens"],
            "continuation_tokens": rendered["continuation_tokens"],
            "full_session_tokens": rendered["full_session_tokens"],
            "stratum": f"p{prefix_bin}-c{continuation_bin}",
            "reasons": sorted(set(reasons)),
            "eligible": not reasons,
        }
        audit.append(entry)
        if not reasons:
            admitted.append({**entry, **rendered})
    return admitted, audit


def select_balanced(admitted: list[dict[str, Any]], train: int, dev: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in admitted:
        groups[(item["mode"], item["stratum"])].append(item)
    for values in groups.values():
        values.sort(key=lambda item: item["selection_rank"])

    def take(count_per_mode: int) -> list[dict[str, Any]]:
        selected = []
        for mode in ("reasoning_off", "reasoning_on"):
            keys = sorted(key for key in groups if key[0] == mode)
            while sum(item["mode"] == mode for item in selected) < count_per_mode:
                progressed = False
                for key in keys:
                    if groups[key] and sum(item["mode"] == mode for item in selected) < count_per_mode:
                        selected.append(groups[key].pop(0))
                        progressed = True
                if not progressed:
                    raise ValueError(f"insufficient eligible {mode} records for fixed split")
        return selected

    dev_rows = take(dev // 2)
    train_rows = take(train // 2)
    return train_rows, dev_rows


def file_metadata(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {"path": str(path), "bytes": len(payload), "sha256": sha256_bytes(payload)}


def load_eval_questions(
    musique_dev: Path, qasper_validation: Path
) -> tuple[list[str], dict[str, Any]]:
    questions = []
    with musique_dev.open() as handle:
        for line in handle:
            row = json.loads(line)
            questions.append(row["question"])
    import pyarrow.parquet as pq

    for row in pq.read_table(qasper_validation, columns=["qas"]).to_pylist():
        questions.extend(row["qas"]["question"])
    return questions, {
        "musique_dev": file_metadata(musique_dev),
        "qasper_validation": file_metadata(qasper_validation),
        "question_count": len(questions),
        "sealed_test_accessed": False,
    }


def load_eval_overlap_json(
    path: Path, expected_sha256: str
) -> tuple[list[str], dict[str, Any]]:
    metadata = file_metadata(path)
    if metadata["sha256"] != expected_sha256:
        raise AssertionError("normalized evaluation-overlap input changed")
    document = json.loads(path.read_text())
    if document.get("schema") != "onetriangle.public-eval-overlap.v1":
        raise AssertionError("evaluation-overlap input schema changed")
    questions = document.get("questions_normalized")
    if not isinstance(questions, list) or not questions or not all(
        isinstance(question, str) and question for question in questions
    ):
        raise AssertionError("evaluation-overlap normalized questions are invalid")
    return questions, {
        "normalized_input": metadata,
        "embedded_sources": document.get("sources"),
        "question_count": len(questions),
        "sealed_test_accessed": False,
    }


def validate_selection(document: dict[str, Any]) -> None:
    if document.get("schema") != "onetriangle.nemotron-continuation-selection.v1" or document.get("status") != "frozen-before-training":
        raise AssertionError("Nemotron continuation selection is not frozen v1")
    provenance = document.get("provenance", {})
    if provenance.get("revision") != REVISION or provenance.get("tokenizer_revision") != TOKENIZER_REVISION:
        raise AssertionError("Nemotron source/tokenizer revision changed")
    if provenance.get("tokenizer_vocab_sha256") != TOKENIZER_VOCAB_SHA256:
        raise AssertionError("Nemotron tokenizer vocabulary changed")
    if provenance.get("chat_template_sha256") != CHAT_TEMPLATE_SHA256:
        raise AssertionError("Nemotron chat template pin changed")
    for mode, expected in SOURCES.items():
        observed = provenance.get("source", {}).get(mode, {})
        if observed.get("bytes") != expected["bytes"] or observed.get("sha256") != expected["sha256"]:
            raise AssertionError(f"Nemotron {mode} source pin changed")
    policy = document["policy"]
    train, dev = document["train"], document["dev"]
    if len(train) != policy["train_records"] or len(dev) != policy["dev_records"]:
        raise AssertionError("Nemotron frozen split counts changed")
    uuids = [item["uuid"] for item in [*train, *dev]]
    if len(uuids) != len(set(uuids)):
        raise AssertionError("Nemotron frozen train/dev records overlap")
    for name, rows in (("train", train), ("dev", dev)):
        if Counter(item["mode"] for item in rows) != Counter(
            {"reasoning_off": len(rows) // 2, "reasoning_on": len(rows) // 2}
        ):
            raise AssertionError(f"Nemotron {name} reasoning-mode balance changed")
    for item in [*train, *dev]:
        for name in ("prefix", "suffix", "private_query", "continuation"):
            ids = item[f"{name}_token_ids"]
            if item[f"{name}_tokens"] != len(ids) or item[f"{name}_token_sha256"] != token_sha256(ids):
                raise AssertionError(f"Nemotron {name} token record changed")
        if not policy["min_prefix_tokens"] <= item["prefix_tokens"] <= policy["max_prefix_tokens"]:
            raise AssertionError("Nemotron selected prefix violates frozen cap")
        if not policy["min_continuation_tokens"] <= item["continuation_tokens"] <= policy["max_continuation_tokens"]:
            raise AssertionError("Nemotron selected continuation violates frozen cap")
        if item["full_session_tokens"] > policy["max_session_tokens"]:
            raise AssertionError("Nemotron selected session violates frozen cap")
    frozen = {key: value for key, value in document.items() if key != "selection_semantic_sha256"}
    if document.get("selection_semantic_sha256") != sha256_bytes(canonical_json(frozen).encode()):
        raise AssertionError("Nemotron selection semantic digest changed")


def validate_receipt(
    selection_path: str | Path, receipt_path: str | Path
) -> dict[str, Any]:
    selection_path, receipt_path = Path(selection_path), Path(receipt_path)
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("schema") != "onetriangle.nemotron-continuation-receipt.v1" or receipt.get("status") != "frozen-before-training":
        raise AssertionError("Nemotron continuation receipt is not frozen v1")
    expected_selection = receipt.get("selection", {})
    observed_selection = file_metadata(selection_path)
    if any(
        expected_selection.get(key) != observed_selection.get(key)
        for key in ("bytes", "sha256")
    ):
        raise AssertionError("Nemotron receipt selection pin changed")
    expected_code = file_metadata(Path(__file__))
    if receipt.get("code", {}).get("preparer_sha256") != expected_code["sha256"]:
        raise AssertionError("Nemotron preparer differs from frozen receipt")
    return receipt


def load_selection(
    path: str | Path, receipt_path: str | Path | None = None
) -> dict[str, Any]:
    document = json.loads(Path(path).read_text())
    validate_selection(document)
    if receipt_path is not None:
        validate_receipt(path, receipt_path)
    return document


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reasoning-on", required=True)
    parser.add_argument("--reasoning-off", required=True)
    parser.add_argument("--musique-dev")
    parser.add_argument("--qasper-validation")
    parser.add_argument("--eval-overlap-json")
    parser.add_argument("--eval-overlap-sha256")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--candidate-pool-per-mode", type=int, default=4096)
    parser.add_argument("--train-records", type=int, default=128)
    parser.add_argument("--dev-records", type=int, default=32)
    parser.add_argument("--min-prefix-tokens", type=int, default=256)
    parser.add_argument("--max-prefix-tokens", type=int, default=4096)
    parser.add_argument("--min-continuation-tokens", type=int, default=64)
    parser.add_argument("--max-continuation-tokens", type=int, default=1024)
    parser.add_argument("--max-session-tokens", type=int, default=6144)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.train_records % 2 or args.dev_records % 2:
        raise ValueError("train and dev counts must be even for on/off balance")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    vocab_hash = sha256_bytes(canonical_json(sorted(tokenizer.get_vocab().items())).encode())
    if vocab_hash != TOKENIZER_VOCAB_SHA256:
        raise AssertionError("pinned Qwen tokenizer vocabulary changed")
    template_hash = sha256_bytes(tokenizer.chat_template.encode())
    if template_hash != CHAT_TEMPLATE_SHA256:
        raise AssertionError("pinned Qwen chat template changed")
    source_metadata, pools, census = {}, [], {}
    for mode, path_value in (("reasoning_off", args.reasoning_off), ("reasoning_on", args.reasoning_on)):
        path = Path(path_value)
        source_metadata[mode] = validate_source(path, mode)
        with path.open() as handle:
            records = (json.loads(line) for line in handle if line.strip())
            pool, counts = bounded_pool(records, mode, args.candidate_pool_per_mode)
        pools.extend((mode, record) for record in pool)
        census[mode] = counts
    if args.eval_overlap_json or args.eval_overlap_sha256:
        if (
            not args.eval_overlap_json
            or not args.eval_overlap_sha256
            or args.musique_dev
            or args.qasper_validation
        ):
            raise ValueError(
                "use either pinned normalized overlap input or both raw public eval inputs"
            )
        eval_questions, eval_sources = load_eval_overlap_json(
            Path(args.eval_overlap_json), args.eval_overlap_sha256
        )
    else:
        if not args.musique_dev or not args.qasper_validation:
            raise ValueError(
                "raw overlap mode requires --musique-dev and --qasper-validation"
            )
        eval_questions, eval_sources = load_eval_questions(
            Path(args.musique_dev), Path(args.qasper_validation)
        )
    overlaps = overlap_index(eval_questions)
    admitted, admission = [], []
    for mode in ("reasoning_off", "reasoning_on"):
        mode_records = [record for item_mode, record in pools if item_mode == mode]
        accepted, audit = admit_pool(
            mode_records,
            mode,
            tokenizer,
            overlaps,
            min_prefix=args.min_prefix_tokens,
            max_prefix=args.max_prefix_tokens,
            min_continuation=args.min_continuation_tokens,
            max_continuation=args.max_continuation_tokens,
            max_session=args.max_session_tokens,
        )
        admitted.extend(accepted)
        admission.extend(audit)
    train, dev = select_balanced(admitted, args.train_records, args.dev_records)
    selected = {item["uuid"] for item in [*train, *dev]}
    if len(selected) != args.train_records + args.dev_records:
        raise AssertionError("Nemotron train/dev UUIDs overlap")
    policy = {
        "candidate_pool_per_mode": args.candidate_pool_per_mode,
        "candidate_pool_rank": "sha256(namespace NUL candidate NUL mode NUL uuid)",
        "selection_rank": "sha256(namespace NUL selection NUL mode NUL uuid)",
        "train_records": args.train_records,
        "dev_records": args.dev_records,
        "min_prefix_tokens": args.min_prefix_tokens,
        "max_prefix_tokens": args.max_prefix_tokens,
        "min_continuation_tokens": args.min_continuation_tokens,
        "max_continuation_tokens": args.max_continuation_tokens,
        "max_session_tokens": args.max_session_tokens,
        "truncation": False,
        "eval_overlap": "heuristic screen over every message content/reasoning field: exclude exact normalized public-eval text or any shared normalized 13-token span; this is not a contamination-free claim",
    }
    document = {
        "status": "frozen-before-training",
        "schema": "onetriangle.nemotron-continuation-selection.v1",
        "provenance": {
            "dataset": "nvidia/Nemotron-SFT-Instruction-Following-Chat-v2",
            "revision": REVISION,
            "source": source_metadata,
            "tokenizer_revision": TOKENIZER_REVISION,
            "tokenizer_vocab_sha256": vocab_hash,
            "chat_template_sha256": template_hash,
            "eos_token_id": int(tokenizer.eos_token_id),
            "generated_dialogues_disclosed": True,
            "eval_outcomes_accessed": False,
            "sealed_test_accessed": False,
            "overlap_sources": eval_sources,
        },
        "policy": policy,
        "stream_census": census,
        "admission": admission,
        "train": train,
        "dev": dev,
    }
    document["selection_semantic_sha256"] = sha256_bytes(canonical_json(document).encode())
    validate_selection(document)
    output = Path(args.output)
    receipt_path = Path(args.receipt)
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or receipt_path.exists():
        raise ValueError("refusing to overwrite Nemotron selection or receipt")
    output.write_text(json.dumps(document, indent=2) + "\n")
    test_path = Path(__file__).with_name("tests") / "test_nemotron_continuation_data.py"
    receipt = {
        "status": "frozen-before-training",
        "schema": "onetriangle.nemotron-continuation-receipt.v1",
        "selection": file_metadata(output),
        "selection_semantic_sha256": document["selection_semantic_sha256"],
        "code": {
            "preparer_sha256": file_metadata(Path(__file__))["sha256"],
            "tests_sha256": file_metadata(test_path)["sha256"],
        },
        "train_records": len(train),
        "dev_records": len(dev),
        "model_outcomes_accessed": False,
        "gpu_calls": False,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
