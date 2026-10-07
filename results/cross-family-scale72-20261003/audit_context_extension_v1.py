"""Independent original-host CPU audit of fresh context-extension cases and rows.

Only public tokenizers are loaded. Private cases and exclusion inputs stay on the
original host; output consists of hashes, counts and the safe case projection.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path("/home/ubuntu/cross-family-scale72-20261003")
CAMPAIGN = "context-extension-v1"
SOURCE = "context-extension-src-v1"
SCHEMA = "scale72-context-extension-cpu-audit/v1"
LENGTHS = (8192, 16384, 32768)
CORE = ("native", "dense", "sparse")
CONTROLS = (
    "split_native",
    "wrong_source",
    "wrong_native",
    "source_zero",
    "target_zero",
    "no_context",
)
TRANSFER = {"dense", "sparse", "wrong_source", "source_zero", "target_zero"}
SOURCE_FILES = {
    "prepare_context_extension_v1.py",
    "evaluate_context_extension_v1.py",
    "supervise_context_extension_v1.py",
    "audit_context_extension_v1.py",
}
CHECKPOINT_SHA256 = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
DEVELOPMENT_PROVENANCE_SHA256 = (
    "8ec5f9d5211a8127bf3de3a1fd53386d458560cd2d8e5f6a22f53f83f62ae1af"
)
FACT = re.compile(r"The (\w+) box is (\w+)\.")
PROJECTION_FIELDS = {
    "case_id",
    "split",
    "bucket",
    "base_id_sha256",
    "original_identity_sha256",
    "wrong_identity_sha256",
    "original_answer_sha256",
    "wrong_answer_sha256",
    "suffix_sha256",
    "source_tokens",
    "target_prefix_tokens",
    "wrong_source_tokens",
    "wrong_target_prefix_tokens",
    "suffix_tokens",
    "empty_tokens",
    "unused_budget_tokens",
    "next_padding_unit_tokens",
    "filler_placement",
    "question_index",
    "source_token_hash",
    "target_token_hash",
    "wrong_source_token_hash",
    "wrong_target_token_hash",
}
INPUT_SHA256 = {
    "src-v10/deployment-manifest.json": "58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6",
    "public-model-manifest.json": "3afe5d99b403a36af77a8e0c7e5709091bc4543a9f30d329a2b38109020b20ea",
    "training-identity-registry-v1/registry.json": "b2b7cb031e4647e5e821153d5bb7a8895bfc690acc438c75d352cda6c02fcf62",
    "training-identity-registry-v1/DONE.json": "8be4c834cb8673314864dc25d866c0c4dfb070545639c28b2825ce2d158318bf",
    "expanded-facts-src-v1/deployment-manifest.json": "2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d",
    "expanded-facts-v1/config.json": "8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd",
    "expanded-facts-v1/prepare/DONE.json": "74b0b54341003c9663d697bbd6b5e2526aa9edf6b7baef784f49873557c89581",
    "expanded-facts-v1/prepare/independent-audit.json": "732dc13731405c1d97351c24e56ca963d6c430505f8f3c70be9ea4b526d26195",
    "expanded-facts-v1/prepare/schedule.json": "c48180ceb42ca0897108281f06419e07a8cdf5e8c2ed3902d31119faedaf8f6f",
    "expanded-facts-v1/train/DONE.json": "67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524",
    "expanded-facts-fresh-final-v1/audits-v1/final-cpu-audit.json": "5f2ad433d05cadc13b12e245eb9f4987ce1c503c45300719d1260e25d9901a5e",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def text_sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    path.chmod(0o444)


def normalized(value: str) -> str:
    require(isinstance(value, str), "answer must be text")
    return value.casefold().strip().strip(". !\n")


def finite(value: Any, *, positive: bool = False) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def identity(prefix: str) -> str:
    facts = sorted(FACT.findall(prefix))
    require(
        len(facts) == 8 and len({name for name, _ in facts}) == 8,
        "eight distinct records required",
    )
    return text_sha(json.dumps(facts))


def encoded(tokenizer: Any, value: str) -> list[int]:
    ids = tokenizer.encode(value, add_special_tokens=False)
    require(
        isinstance(ids, list) and all(type(item) is int and item >= 0 for item in ids),
        "tokenizer IDs invalid",
    )
    return ids


def validate_projection(projection: list[dict[str, Any]], *, split: str) -> None:
    count = 64 if split == "measured" else 1
    require(
        split in ("smoke", "measured") and len(projection) == count * 3,
        "projection count differs",
    )
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for item in projection:
        require(
            set(item) == PROJECTION_FIELDS and item["split"] == split,
            "projection schema differs",
        )
        require(
            isinstance(item["case_id"], str) and item["case_id"] not in seen,
            "duplicate/invalid case ID",
        )
        seen.add(item["case_id"])
        for key in PROJECTION_FIELDS - {"case_id", "split"}:
            value = item[key]
            if key.endswith("_sha256") or key.endswith("_hash"):
                require(
                    isinstance(value, str)
                    and re.fullmatch("[0-9a-f]{64}", value) is not None,
                    "projection digest differs",
                )
            else:
                require(type(value) is int and value >= 0, "projection integer differs")
        require(
            item["bucket"] in LENGTHS and item["filler_placement"] in (0, 1, 2),
            "budget/placement differs",
        )
        require(
            0 < item["source_tokens"] == item["wrong_source_tokens"] <= 131072,
            "source counterfactual geometry differs",
        )
        require(
            0 < item["target_prefix_tokens"] == item["wrong_target_prefix_tokens"],
            "target counterfactual geometry differs",
        )
        used = item["target_prefix_tokens"] + item["suffix_tokens"] + 8
        require(
            item["suffix_tokens"] > 0
            and used <= item["bucket"] <= 32768
            and item["unused_budget_tokens"] == item["bucket"] - used
            and 0 <= item["unused_budget_tokens"] < item["next_padding_unit_tokens"]
            and 0 < item["empty_tokens"] + 8 <= item["bucket"],
            "total-token capacity/maximality differs",
        )
        require(
            item["original_identity_sha256"] != item["wrong_identity_sha256"]
            and item["original_answer_sha256"] != item["wrong_answer_sha256"],
            "counterfactual unchanged",
        )
        groups[item["base_id_sha256"]].append(item)
    require(
        len(groups) == count
        and [item["bucket"] for item in projection]
        == [bucket for bucket in LENGTHS for _ in range(count)],
        "base cardinality or case order differs",
    )
    stable = (
        "original_identity_sha256",
        "wrong_identity_sha256",
        "original_answer_sha256",
        "wrong_answer_sha256",
        "suffix_sha256",
        "filler_placement",
        "question_index",
        "suffix_tokens",
        "empty_tokens",
    )
    for group in groups.values():
        require(
            [item["bucket"] for item in group] == list(LENGTHS)
            and all(len({item[key] for item in group}) == 1 for key in stable),
            "shared fact/query geometry differs",
        )
    require(
        len(
            {
                item[key]
                for item in projection
                for key in ("original_identity_sha256", "wrong_identity_sha256")
            }
        )
        == count * 2,
        "fresh factual identity cardinality differs",
    )
    for bucket in LENGTHS:
        require(
            Counter(
                item["question_index"]
                for item in projection
                if item["bucket"] == bucket
            )
            == Counter(index % 8 for index in range(count)),
            "question slot balance differs",
        )
        require(
            Counter(
                item["filler_placement"]
                for item in projection
                if item["bucket"] == bucket
            )
            == Counter(index % 3 for index in range(count)),
            "filler placement balance differs",
        )


def check_rows(
    rows: list[dict[str, Any]],
    projection: list[dict[str, Any]],
    *,
    split: str,
    eos_ids: list[int],
    vocab_size: int,
    tokenizer: Any | None = None,
) -> dict[tuple[str, int, str], dict[str, Any]]:
    """Independently check the exact ordered product and all arm-specific traces."""
    validate_projection(projection, split=split)
    require(
        eos_ids == sorted(set(eos_ids))
        and bool(eos_ids)
        and all(type(x) is int and 0 <= x < vocab_size for x in eos_ids),
        "public EOS IDs differ",
    )
    expected = []
    for index, case in enumerate(projection):
        for repeat in range(3):
            offset = (index + repeat) % 3
            expected.extend(
                (case, repeat, arm, order)
                for order, arm in enumerate(CORE[offset:] + CORE[:offset])
            )
        expected.extend((case, 0, arm, 3 + index) for index, arm in enumerate(CONTROLS))
    require(len(rows) == len(expected), "incomplete row product")
    indexed = {}
    for row, (case, repeat, arm, order) in zip(rows, expected, strict=True):
        key = (case["case_id"], repeat, arm)
        require(
            (row.get("case"), row.get("repeat"), row.get("arm"), row.get("order_index"))
            == (*key, order)
            and type(row.get("repeat")) is int
            and type(row.get("order_index")) is int
            and key not in indexed,
            "row product identity/order differs",
        )
        indexed[key] = row
        require(
            row.get("checkpoint_sha256") == CHECKPOINT_SHA256
            and row.get("experiment_schema_version")
            == "cross-family-sparse-alignment-experiment/v1"
            and row.get("experiment_stage") == f"context_extension_{split}"
            and row.get("selection") is None
            and type(row.get("bucket")) is int
            and row["bucket"] == case["bucket"],
            "row lineage differs",
        )
        require(
            row.get("evaluator_arm")
            == ("mapped" if arm in ("dense", "sparse") else arm),
            "evaluator arm differs",
        )
        for label, field in (
            ("gold", "original_answer_sha256"),
            ("counterfactual_gold", "wrong_answer_sha256"),
        ):
            require(
                isinstance(row.get(label), str) and text_sha(row[label]) == case[field],
                "row label differs from tokenized case",
            )
        require(
            normalized(row["gold"]) != normalized(row["counterfactual_gold"])
            and row.get("counterfactual_answer_changed") is True
            and row.get("unchanged_counterfactual_allowed") is False,
            "changed-answer contract differs",
        )
        core = arm in CORE
        require(
            row.get("measurement")
            == (
                "outer_boundary_cold_source_first_logit"
                if core
                else "quality_control_instrumented"
            )
            and row.get("timing_mode")
            == ("end_to_end_noninstrumented" if core else "instrumented_breakdown")
            and (
                row.get("stage_ms") is None
                if core
                else isinstance(row.get("stage_ms"), dict)
            ),
            "timing boundary differs",
        )
        require(
            row.get("finite_logits") is True
            and finite(row.get("total_first_logit_ms"), positive=True)
            and finite(row.get("decode_ms"))
            and finite(row.get("gold_first_token_nll")),
            "nonfinite timings/logits",
        )
        ids = row.get("generated_ids")
        terminated = row.get("terminated")
        require(
            isinstance(ids, list)
            and all(
                type(x) is int and 0 <= x < vocab_size and x not in eos_ids for x in ids
            )
            and type(terminated) is bool
            and (len(ids) < 8 if terminated else len(ids) == 8)
            and row.get("generated_tokens") == ids,
            "generated IDs/EOS differ",
        )
        assert isinstance(ids, list)
        terminal = row.get("terminal_token_id")
        require(
            row.get("eos_token_ids") == eos_ids
            and (
                (type(terminal) is int and terminal in eos_ids)
                if terminated
                else terminal is None
            )
            and row.get("generated_ids_with_terminal")
            == ids + ([terminal] if terminated else [])
            and row.get("terminal_token_hook_bookkeeping_included_in_timing") is True
            and row.get("terminal_token_argmax_outside_timing") is True,
            "terminal token trace differs",
        )
        require(isinstance(row.get("answer"), str), "generated answer is not text")
        if tokenizer is not None:
            require(
                tokenizer.decode(ids, skip_special_tokens=True).strip()
                == row["answer"],
                "generated IDs do not decode exactly",
            )
        for flag, label in (
            ("correct", "gold"),
            ("counterfactual_correct", "counterfactual_gold"),
        ):
            require(
                row.get(flag)
                is (terminated and normalized(row["answer"]) == normalized(row[label])),
                "correctness differs",
            )
        for field in (
            "source_tokens",
            "target_prefix_tokens",
            "suffix_tokens",
            "prefix_cache_tokens",
            "target_input_tokens",
            "first_result_cache_tokens",
            "final_cache_tokens",
        ):
            require(
                type(row.get(field)) is int and row[field] >= 0,
                "row token geometry integer differs",
            )
        source = case["source_tokens"] if arm in TRANSFER else 0
        target, suffix = case["target_prefix_tokens"], case["suffix_tokens"]
        require(
            row["source_tokens"] == source
            and row["target_prefix_tokens"] == target
            and row["suffix_tokens"] == suffix,
            "row token lengths differ from independent tokenizer",
        )
        if arm in TRANSFER:
            initial, cached, input_tokens, prefilled = [suffix], target, suffix, False
        elif arm == "split_native":
            initial, cached, input_tokens, prefilled = (
                [target, suffix],
                target,
                suffix,
                True,
            )
        elif arm == "no_context":
            initial, cached, input_tokens, prefilled = (
                [case["empty_tokens"]],
                0,
                case["empty_tokens"],
                False,
            )
        else:
            initial, cached, input_tokens, prefilled = (
                [target + suffix],
                0,
                target + suffix,
                True,
            )
        trace = row.get("target_forward_lengths")
        require(isinstance(trace, list), "target trace must be list")
        assert isinstance(trace, list)
        decode_steps = len(ids) if terminated else len(ids) - 1
        require(
            trace == initial + [1] * decode_steps
            and all(type(x) is int for x in trace)
            and row["prefix_cache_tokens"] == cached
            and row["target_input_tokens"] == input_tokens
            and row.get("target_context_prefilled") is prefilled
            and row["first_result_cache_tokens"] == cached + input_tokens
            and row["final_cache_tokens"] == cached + input_tokens + decode_steps
            and row["final_cache_tokens"] <= case["bucket"],
            "arm-specific cache/forward trace differs",
        )
    return indexed


def sequence_sha256(rows: list[dict[str, Any]]) -> str:
    keys = (
        "case",
        "bucket",
        "arm",
        "repeat",
        "generated_ids",
        "answer",
        "terminated",
        "terminal_token_id",
        "correct",
        "counterfactual_correct",
        "target_forward_lengths",
        "first_result_cache_tokens",
        "final_cache_tokens",
    )
    return hash_json([{key: row[key] for key in keys} for row in rows])


def audit_exclusions(
    registry: list[str],
    schedule: list[dict[str, Any]],
    old_final_projection: list[dict[str, Any]],
) -> list[str]:
    require(
        len(registry) == 1428
        and registry == sorted(set(registry))
        and all(re.fullmatch("[0-9a-f]{64}", item) for item in registry),
        "exclusion registry differs",
    )
    require(
        len(schedule) == 512
        and all(type(row.get("update")) is int for row in schedule)
        and [row["update"] for row in schedule] == list(range(1, 513)),
        "training schedule differs",
    )
    groups = [set(), set()]
    for index, row in enumerate(schedule):
        case = row["case"]
        pair = {identity(case["prefix"]), identity(case["wrong_prefix"])}
        require(
            len(pair) == 2
            and pair == {case["original_identity"], case["wrong_identity"]}
            and not pair & (groups[0] | groups[1]),
            "training identities differ",
        )
        groups[index >= 128].update(pair)
    known = set(registry)
    require(
        len(groups[0]) == 256
        and len(groups[1]) == 768
        and groups[0] <= known
        and not groups[1] & known,
        "retained/added training exclusions differ",
    )
    final_ids = {
        item[key]
        for item in old_final_projection
        for key in ("original_identity_sha256", "wrong_identity_sha256")
    }
    require(
        len(old_final_projection) == 256
        and len(final_ids) == 128
        and final_ids <= known
        and not final_ids & (groups[0] | groups[1]),
        "previous final coverage differs",
    )
    result = sorted(known | groups[0] | groups[1])
    require(len(result) == 2196, "exclusion union count differs")
    return result


def independent_question(base: dict[str, Any], slot: int) -> dict[str, Any]:
    matches = list(FACT.finditer(base["prefix"]))
    require(len(matches) == 8, "eight facts required for question assignment")
    names = [match.group(1) for match in matches]
    colors = [match.group(2) for match in matches]
    other = next(index for index, color in enumerate(colors) if color != colors[slot])
    swapped = list(colors)
    swapped[slot], swapped[other] = swapped[other], swapped[slot]
    pieces, end = [], 0
    for match, color in zip(matches, swapped, strict=True):
        pieces.extend(
            (
                base["prefix"][end : match.start()],
                f"The {match.group(1)} box is {color}.",
            )
        )
        end = match.end()
    wrong = "".join(pieces) + base["prefix"][end:]
    replacements = {}
    for field in ("suffix", "empty"):
        replacements[field], count = re.subn(
            r"What color is the \w+ box\?",
            f"What color is the {names[slot]} box?",
            base[field],
        )
        require(count == 1, "query replacement differs")
    return {
        **base,
        **replacements,
        "wrong_prefix": wrong,
        "answer": colors[slot],
        "wrong_answer": swapped[slot],
        "original_identity": identity(base["prefix"]),
        "wrong_identity": identity(wrong),
        "question_index": slot,
    }


def audit_cases(
    cases_by_split: dict[str, list[dict[str, Any]]],
    source_tokenizer: Any,
    target_tokenizer: Any,
    data: Any,
    exclusions: list[str],
    eos_ids: list[int],
) -> list[dict[str, Any]]:
    """Regenerate only the frozen short-base draw; independently inspect padding."""
    short = data.generate_splits(
        source_tokenizer,
        target_tokenizer,
        seed=202610067,
        train_count=0,
        dev_count=0,
        test_count=64,
        warmup_count=1,
        buckets=(128,),
        excluded_identities=exclusions,
    )
    require(
        {key: len(value) for key, value in short.items()}
        == {"train": 0, "dev": 0, "test": 64, "warmup": 1},
        "deterministic short-base counts differ",
    )
    all_projection = []
    used = set(exclusions)
    base_sets = []
    for split, key, expected_count in (
        ("smoke", "warmup", 1),
        ("measured", "test", 64),
    ):
        cases = cases_by_split[split]
        bases = [
            independent_question(base, index % 8)
            for index, base in enumerate(short[key])
        ]
        require(len(cases) == 3 * expected_count, "private case count differs")
        for base in bases:
            pair = {identity(base["prefix"]), identity(base["wrong_prefix"])}
            require(
                len(pair) == 2 and not pair & used, "fresh identity exclusion overlap"
            )
            used.update(pair)
        base_sets.append({text_sha(base["base_id"]) for base in bases})
        projection = []
        for index, case in enumerate(cases):
            base, bucket = (
                bases[index % expected_count],
                LENGTHS[index // expected_count],
            )
            placement = index % expected_count % 3
            filler = case.get("added_filler_count")
            require(type(filler) is int and filler >= 0, "padding count invalid")
            assert isinstance(filler, int)
            expected_prefix = data.add_filler(base["prefix"], filler, placement)
            expected_wrong = data.add_filler(base["wrong_prefix"], filler, placement)
            require(
                case["id"] == f"{base['base_id']}-context-extension-t{bucket}"
                and case["base_id"] == base["base_id"]
                and case["prefix"] == expected_prefix
                and case["wrong_prefix"] == expected_wrong
                and case["bucket"] == bucket
                and all(
                    case[field] == base[field]
                    for field in ("suffix", "empty", "answer", "wrong_answer")
                )
                and case.get("generation_seed") == 202610067
                and case.get("preparation_split") == split
                and case.get("max_new_tokens") == 8
                and case.get("total_token_budget") == bucket
                and case.get("context_extrapolation_beyond_trained_8k")
                is (bucket > 8192),
                "deterministic base/padding arrangement differs",
            )
            source = encoded(source_tokenizer, case["prefix"])
            wrong_source = encoded(source_tokenizer, case["wrong_prefix"])
            target = encoded(target_tokenizer, case["prefix"])
            wrong_target = encoded(target_tokenizer, case["wrong_prefix"])
            suffix, empty = (
                encoded(target_tokenizer, case["suffix"]),
                encoded(target_tokenizer, case["empty"]),
            )
            answer, wrong_answer = (
                encoded(target_tokenizer, case["answer"]),
                encoded(target_tokenizer, case["wrong_answer"]),
            )
            require(
                target + suffix
                == encoded(target_tokenizer, case["prefix"] + case["suffix"])
                and wrong_target + suffix
                == encoded(target_tokenizer, case["wrong_prefix"] + case["suffix"])
                and suffix + answer
                == encoded(target_tokenizer, case["suffix"] + case["answer"])
                and suffix + wrong_answer
                == encoded(target_tokenizer, case["suffix"] + case["wrong_answer"])
                and len(answer) == len(wrong_answer) == 1
                and answer != wrong_answer
                and not set(answer + wrong_answer) & set(eos_ids),
                "token boundary/answer supervision differs",
            )
            question = re.findall(r"What color is the (\w+) box\?", case["suffix"])
            require(
                len(question) == 1
                and dict(FACT.findall(case["prefix"]))[question[0]] == case["answer"]
                and dict(FACT.findall(case["wrong_prefix"]))[question[0]]
                == case["wrong_answer"],
                "fact/question labels differ",
            )
            original_id, wrong_id = (
                identity(case["prefix"]),
                identity(case["wrong_prefix"]),
            )
            require(
                original_id == base["original_identity"] == case["original_identity"]
                and wrong_id == base["wrong_identity"] == case["wrong_identity"],
                "factual identity metadata differs",
            )
            next_count = len(
                encoded(
                    target_tokenizer,
                    data.add_filler(base["prefix"], filler + 1, placement),
                )
            )
            item = {
                "case_id": case["id"],
                "split": split,
                "bucket": bucket,
                "base_id_sha256": text_sha(base["base_id"]),
                "original_identity_sha256": original_id,
                "wrong_identity_sha256": wrong_id,
                "original_answer_sha256": text_sha(case["answer"]),
                "wrong_answer_sha256": text_sha(case["wrong_answer"]),
                "suffix_sha256": text_sha(case["suffix"]),
                "source_tokens": len(source),
                "target_prefix_tokens": len(target),
                "wrong_source_tokens": len(wrong_source),
                "wrong_target_prefix_tokens": len(wrong_target),
                "suffix_tokens": len(suffix),
                "empty_tokens": len(empty),
                "unused_budget_tokens": bucket - len(target) - len(suffix) - 8,
                "next_padding_unit_tokens": next_count - len(target),
                "filler_placement": placement,
                "question_index": index % expected_count % 8,
                "source_token_hash": text_sha(json.dumps(source)),
                "target_token_hash": text_sha(json.dumps(target)),
                "wrong_source_token_hash": text_sha(json.dumps(wrong_source)),
                "wrong_target_token_hash": text_sha(json.dumps(wrong_target)),
            }
            stored = {
                key: value
                for key, value in item.items()
                if key
                not in {
                    "case_id",
                    "split",
                    "base_id_sha256",
                    "original_identity_sha256",
                    "wrong_identity_sha256",
                    "original_answer_sha256",
                    "wrong_answer_sha256",
                    "suffix_sha256",
                }
            }
            require(
                all(
                    key in case
                    and type(case[key]) is type(value)
                    and case[key] == value
                    for key, value in stored.items()
                ),
                "stored token metadata differs",
            )
            projection.append(item)
        validate_projection(projection, split=split)
        all_projection.extend(projection)
    require(
        not base_sets[0] & base_sets[1] and len(used) == 2196 + 130,
        "smoke/measurement identity overlap",
    )
    return all_projection


def source_binding(root: Path) -> dict[str, Any]:
    source = root / SOURCE
    path = source / "deployment-manifest.json"
    expected = os.environ.get("CONTEXT_EXTENSION_MANIFEST_SHA256")
    require(
        isinstance(expected, str)
        and re.fullmatch("[0-9a-f]{64}", expected) is not None
        and sha(path) == expected,
        "source manifest pin unresolved or changed",
    )
    manifest = read(path)
    require(
        manifest.get("version") == SOURCE
        and set(manifest.get("files", {})) == SOURCE_FILES
        and {path.name for path in source.iterdir()}
        == SOURCE_FILES | {"deployment-manifest.json"},
        "source inventory differs",
    )
    for name, wanted in manifest["files"].items():
        path = source / name
        require(
            path.resolve() == path and sha(path) == wanted, "source bytes/origin differ"
        )
    require(
        Path(__file__).resolve() == source / "audit_context_extension_v1.py",
        "auditor origin differs",
    )
    return {
        "source_version": SOURCE,
        "source_manifest_sha256": expected,
        "auditor_sha256": manifest["files"]["audit_context_extension_v1.py"],
    }


def load_preparer(root: Path) -> Any:
    # Source binding is verified before this loader is called. Loading is reused;
    # generation, exclusions, geometry and row verification below are independent.
    path = root / SOURCE / "prepare_context_extension_v1.py"
    spec = importlib.util.spec_from_file_location(
        "context_extension_preparation_loading_only", path
    )
    require(
        spec is not None and spec.loader is not None,
        "cannot load pinned tokenizer admission",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(
        Path(module.__file__ or "").resolve() == path and module.INPUT_SHA256 == INPUT_SHA256,
        "preparation loader origin/input pins differ",
    )
    return module


def verify_stage(
    root: Path, split: str, preparation: dict[str, Any], source_hash: str
) -> dict[str, Any]:
    output = root / CAMPAIGN
    directory = output / split
    done, provenance = (
        read(directory / "DONE.json"),
        read(directory / "provenance.json"),
    )
    artifacts = {
        key: sha(directory / name)
        for key, name in {
            "rows": "rows.jsonl",
            "summary": "summary.json",
            "protocol_gates": "protocol-gates.json",
            "provenance": "provenance.json",
            "warmup": "warmup-8k.json",
        }.items()
    }
    receipt = read(output / f"{split}-exit.json")
    require(
        done.get("schema_version") == "scale72-context-extension-stage/v1"
        and done.get("status") == "complete"
        and done.get("stage") == f"context_extension_{split}"
        and done.get("protocol_passed") is True
        and done.get("checkpoint_sha256") == CHECKPOINT_SHA256
        and type(done.get("raw_rows")) is int
        and done.get("raw_rows") == (45 if split == "smoke" else 2880)
        and type(done.get("cases")) is int
        and done.get("cases") == (3 if split == "smoke" else 192)
        and done.get("artifact_sha256") == artifacts
        and type(receipt.get("exit_code")) is int
        and receipt["exit_code"] == 0
        and receipt.get("stage") == split
        and receipt.get("done_sha256") == sha(directory / "DONE.json"),
        "GPU stage terminal binding differs",
    )
    expected_preparation = {
        "prepare_done_sha256": sha(output / "prepare/DONE.json"),
        "generation_audit_sha256": sha(output / "prepare/generation-audit.json"),
        "prepared_case_sha256": preparation["files"][f"{split}-cases.json"],
        "preparation_source_manifest_sha256": source_hash,
    }
    require(
        provenance.get("preparation") == expected_preparation
        and provenance.get("selected_step") == 512
        and provenance.get("selected_checkpoint_sha256") == CHECKPOINT_SHA256
        and provenance.get("fresh_source_prefill") is True
        and provenance.get("cold_metadata") is True
        and provenance.get("native_receiver_h100s") == 3
        and provenance.get("transfer_total_h100s") == 4
        and provenance.get("latency_endpoint") == "first-logit"
        and provenance.get("old_final_cases_read") is False,
        "runtime provenance differs",
    )
    require(provenance.get("context_runtime") == {
        "source_max_position_embeddings": 131072, "target_max_position_embeddings": 32768,
        "target_rope_scaling": None, "source_attention_implementation": "sdpa",
        "target_attention_implementation": "sdpa"}, "configured context runtime differs")
    require(provenance.get("optimized_runtime_policy") == {
        name: {"precision": "bf16_folded", "cache_builder": "batched", "layer_chunk_size": 8,
               "alignment_mode": name} for name in ("dense", "sparse")}, "optimized runtime policy differs")
    development_path = root / "expanded-facts-evaluation-v1/provenance.json"
    require(
        sha(development_path) == DEVELOPMENT_PROVENANCE_SHA256,
        "accepted development runtime provenance differs",
    )
    development = read(development_path)
    placement = development["placement"]
    for item in placement["cuda_devices"]:
        item.pop("free_bytes", None)
    require(
        provenance.get("placement") == placement
        and provenance.get("numerical_policy") == development["numerical_policy"]
        and provenance.get("model_dtype")
        == {"source": "bfloat16", "target": "bfloat16"},
        "placement/numerical policy differs from accepted development",
    )
    return {
        "DONE": sha(directory / "DONE.json"),
        "exit": sha(output / f"{split}-exit.json"),
        **artifacts,
    }


def audit(root: Path, output: Path) -> dict[str, Any]:
    sys.dont_write_bytecode = True
    # Canonical paths and CPU visibility are checked before importing any helpers.
    require(
        root == ROOT
        and root.resolve() == root
        and output == root / CAMPAIGN / "audit"
        and output.resolve() == output,
        "original-host audit paths required",
    )
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "CPU-only CUDA visibility required",
    )
    source = source_binding(root)
    preparer = load_preparer(root)
    fd = preparer.verify_host(root)
    require(not output.exists(), "CPU audit already attempted")
    campaign = root / CAMPAIGN
    require(
        not any(
            (campaign / stage / "FAILED.json").exists()
            for stage in ("prepare", "smoke", "measured")
        )
        and not (campaign / "FAILED.json").exists(),
        "failed campaign cannot be audited",
    )
    prepared = read(campaign / "prepare/DONE.json")
    generation = read(campaign / "prepare/generation-audit.json")
    expected_files = {
        "smoke-cases.json",
        "measured-cases.json",
        "generation-audit.json",
    }
    require(
        prepared.get("status") == "complete"
        and prepared.get("validation_passed") is True
        and prepared.get("source_manifest_sha256") == source["source_manifest_sha256"]
        and set(prepared.get("files", {})) == expected_files
        and all(
            sha(campaign / "prepare" / name) == value
            for name, value in prepared["files"].items()
        ),
        "preparation terminal/hash binding differs",
    )
    inputs = {name: sha(root / name) for name in INPUT_SHA256}
    require(inputs == INPUT_SHA256, "historical exclusion/tokenizer inputs changed")
    checkpoint = root / "expanded-facts-v1/train/checkpoints/step-00512.pt"
    require(sha(checkpoint) == CHECKPOINT_SHA256, "selected checkpoint bytes differ")
    stage_hashes = {
        stage: verify_stage(root, stage, prepared, source["source_manifest_sha256"])
        for stage in ("smoke", "measured")
    }
    output.mkdir()
    reservation = {
        "schema_version": SCHEMA,
        "status": "reserved",
        "campaign": CAMPAIGN,
        "started_at": time.time(),
        "lock_inode": os.fstat(fd).st_ino,
        "cpu_only": True,
        "source": source,
        "stage_sha256": stage_hashes,
        "input_sha256": inputs,
        "prepare_done_sha256": sha(campaign / "prepare/DONE.json"),
    }
    write_new(output / "RESERVED.json", reservation)
    try:
        config = read(root / "expanded-facts-v1/config.json")
        source_tokenizer, target_tokenizer, bindings = preparer.load_tokenizers(
            root, config
        )
        target_path = Path(config["target"])
        generation_config = read(target_path / "generation_config.json")
        raw_eos = generation_config["eos_token_id"]
        eos_ids = sorted(set(raw_eos if isinstance(raw_eos, list) else [raw_eos]))
        vocab_size = read(target_path / "config.json")["vocab_size"]
        exclusions = audit_exclusions(
            read(root / "training-identity-registry-v1/registry.json"),
            read(root / "expanded-facts-v1/prepare/schedule.json"),
            read(root / "expanded-facts-fresh-final-v1/audits-v1/final-cpu-audit.json")[
                "case_projection"
            ],
        )
        cases = {
            stage: read(campaign / f"prepare/{stage}-cases.json")
            for stage in ("smoke", "measured")
        }
        projection = audit_cases(
            cases,
            source_tokenizer,
            target_tokenizer,
            preparer.production(root),
            exclusions,
            eos_ids,
        )
        require(
            generation.get("case_projection") == projection
            and generation.get("case_projection_sha256") == hash_json(projection)
            and generation.get("exclusions", {}).get("excluded_identities_sha256")
            == hash_json(exclusions)
            and generation.get("tokenizer_bindings") == bindings,
            "producer preparation claims differ from independent reconstruction",
        )
        row_proofs = {}
        for split in ("smoke", "measured"):
            raw = jsonl(campaign / split / "rows.jsonl")
            subset = [item for item in projection if item["split"] == split]
            check_rows(
                raw,
                subset,
                split=split,
                eos_ids=eos_ids,
                vocab_size=vocab_size,
                tokenizer=target_tokenizer,
            )
            row_proofs[split] = {
                "rows": len(raw),
                "cases": len(subset),
                "rows_sha256": sha(campaign / split / "rows.jsonl"),
                "decoded_sequence_sha256": sequence_sha256(raw),
                "exact_decode": True,
                "correctness_recomputed": True,
                "terminal_eos_exact": True,
                "all_arm_cache_geometry_verified": True,
            }
        import torch

        require(not torch.cuda.is_initialized(), "CUDA initialized during CPU audit")
        require(
            preparer.verify_host(root) == fd
            and source_binding(root) == source
            and {name: sha(root / name) for name in inputs} == inputs
            and {
                stage: verify_stage(
                    root, stage, prepared, source["source_manifest_sha256"]
                )
                for stage in ("smoke", "measured")
            }
            == stage_hashes,
            "inputs changed during CPU audit",
        )
        require(sha(campaign / "prepare/DONE.json") == reservation["prepare_done_sha256"]
                and all(sha(campaign / "prepare" / name) == value for name, value in prepared["files"].items())
                and sha(checkpoint) == CHECKPOINT_SHA256, "prepared data/checkpoint changed during CPU audit")
        require(
            all(
                sha(Path(model["path"]) / filename) == value
                for model in bindings.values()
                for filename, value in model["files_sha256"].items()
            ),
            "tokenizer bytes changed during audit",
        )
        proof = {
            "schema_version": SCHEMA,
            "status": "complete",
            "validation_passed": True,
            "campaign": CAMPAIGN,
            "source": source,
            "reservation_sha256": sha(output / "RESERVED.json"),
            "prepare_done_sha256": reservation["prepare_done_sha256"],
            "generation_audit_sha256": sha(campaign / "prepare/generation-audit.json"),
            "prepared_files_sha256": prepared["files"],
            "input_sha256": inputs,
            "stage_sha256": stage_hashes,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "selected_checkpoint_rehashed_in_place": True,
            "config_sha256": INPUT_SHA256["expanded-facts-v1/config.json"],
            "train_done_sha256": INPUT_SHA256["expanded-facts-v1/train/DONE.json"],
            "tokenizer_bindings": bindings,
            "eos_token_ids": eos_ids,
            "vocab_size": vocab_size,
            "case_projection": projection,
            "case_projection_sha256": hash_json(projection),
            "excluded_identities": len(exclusions),
            "excluded_identities_sha256": hash_json(exclusions),
            "fresh_factual_identities": 130,
            "fresh_exclusion_overlap": 0,
            "smoke_measurement_overlap": 0,
            "deterministic_base_generation_recomputed": True,
            "padding_maximality_recomputed": True,
            "token_boundaries_recomputed": True,
            "same_facts_query_placement_across_lengths": True,
            "rows_checked": 2925,
            "row_proofs": row_proofs,
            "cpu_only": True,
            "cuda_initialized": False,
            "checkpoint_payloads_loaded": False,
            "model_parameters_loaded": False,
            "private_cases_exported": False,
            "private_token_arrays_exported": False,
            "old_final_data_bytes_read": False,
            "private_training_schedule_read_for_exclusion": True,
            "finished_at": time.time(),
        }
        write_new(output / "CPU-proof.json", proof)
        done = {
            "schema_version": SCHEMA,
            "status": "complete",
            "validation_passed": True,
            "proof_sha256": sha(output / "CPU-proof.json"),
            "reservation_sha256": proof["reservation_sha256"],
            "source": source,
            "finished_at": proof["finished_at"],
            "cpu_only": True,
            "cuda_initialized": False,
        }
        write_new(output / "DONE.json", done)
        return proof
    except Exception as error:
        write_new(
            output / "FAILED.json",
            {
                "schema_version": SCHEMA,
                "status": "failed",
                "reservation_sha256": sha(output / "RESERVED.json"),
                "finished_at": time.time(),
                "error_type": type(error).__name__,
                "error_sha256": text_sha(str(error)),
                "source": source,
            },
        )
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root.resolve(), args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
