from __future__ import annotations

# pyright: reportMissingImports=false

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast


SCRIPT = Path(__file__).with_name("prepare_calibration.py")
SPEC = importlib.util.spec_from_file_location("functional_span_prepare_calibration", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CAL = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CAL
SPEC.loader.exec_module(CAL)


VALUES = ("amber", "azure", "coral", "ivory", "lilac", "olive", "peach", "umber")


def tokenizer_fixture(path: Path) -> PreTrainedTokenizerFast:
    vocab = {"[UNK]": 0, "[EOS]": 1}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    )
    tokenizer.chat_template = (
        "{% for message in messages %}<|{{ message['role'] }}|>\\n"
        "{{ message['content'] }}\\n{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>\\n{% endif %}"
    )
    tokenizer.save_pretrained(path)
    return tokenizer


def exact_case(category: str, number: int = 0) -> dict:
    records = []
    for index, value in enumerate(VALUES):
        record: dict[str, Any] = {"key": f"K{number}{index}", "value": value}
        if category == "relation":
            record["link"] = f"L{number}{index}"
        if category == "comparison":
            record.update(score=100 + 7 * index, candidate=True)
        records.append(record)
    if category == "lookup":
        document = "\n".join(f"{r['key']} = {r['value']}." for r in records)
        question = f"What value is assigned to {records[5]['key']}?"
        instruction = "Read the assignments. Answer with exactly one lowercase value."
    elif category == "prose":
        document = " ".join(
            f"The archive entry named {r['key']} carries the {r['value']} seal." for r in records
        )
        question = f"What is the color of the seal carried by archive entry {records[5]['key']}?"
        instruction = "Use only the archive description. Answer with exactly one lowercase color name."
    elif category == "relation":
        document = "\n".join(
            f"{r['key']} points to {r['link']}. {r['link']} has value {r['value']}." for r in records
        )
        question = f"Following the link from {records[5]['key']}, what value is found?"
        instruction = "Follow the stated links. Answer with exactly one lowercase value."
    else:
        document = "\n".join(
            f"{r['key']} is a candidate record with label {r['value']} and score {r['score']:03d}."
            for r in records
        )
        question = "Among the eight candidate records, what color label has the highest numerical score?"
        instruction = "Compare only candidate scores. Answer with exactly one lowercase color name."
    question = CAL._answer_request(question)
    return {
        "id": f"case-{category}-{number}",
        "category": category,
        "instruction": instruction,
        "document": document,
        "question": question,
        "answer": "umber" if category == "comparison" else "olive",
        "counterfactual_document": document,
        "counterfactual_answer": "amber",
        "records": records,
        "record_count": 8,
    }


def natural_case(number: int) -> dict:
    return {
        "id": f"natural-{number}",
        "category": "natural",
        "document": "article prefix words " * 12,
        "continuation": " continuation words" * 90,
        "document_sha256": f"doc-{number}",
        "article_sha256": f"article-{number}",
        "split": "dev",
    }


def test_exact_probes_exclude_sealed_question_key_answer_and_comparison_winner(tmp_path):
    tokenizer = tokenizer_fixture(tmp_path / "tokenizer")
    for category in ("lookup", "prose", "relation", "comparison"):
        case = exact_case(category)
        sealed = CAL.render_case(tokenizer, case)
        probes = CAL.exact_probe_specs(tokenizer, case, sealed)
        assert len(probes) == 7
        assert all(probe["probe_text"] != case["question"] for probe in probes)
        assert all(probe["expected_answer"] != case["answer"] for probe in probes)
        assert all(probe["suffix_ids"] for probe in probes)
        if category != "comparison":
            original_key = next(r["key"] for r in case["records"] if r["key"] in case["question"])
            assert all(original_key not in probe["probe_text"] for probe in probes)
        else:
            winner = max(case["records"], key=lambda record: record["score"])
            maximum_probes = [probe for probe in probes if probe["probe_kind"] == "maximum_nonwinner_partition"]
            assert len(maximum_probes) == 2
            assert all(winner["key"] not in probe["probe_text"] for probe in maximum_probes)


def test_natural_probes_are_case_independent_fixed_literals(tmp_path):
    tokenizer = tokenizer_fixture(tmp_path / "tokenizer")
    probes = CAL.natural_probe_specs(tokenizer)
    assert [probe["probe_text"] for probe in probes] == list(CAL.NATURAL_PROBE_TEXTS)
    assert all(probe["suffix_ids"] for probe in probes)
    assert "case" not in CAL.natural_probe_specs.__code__.co_varnames
    assert "continuation" not in CAL.natural_probe_specs.__code__.co_names


def _write_capture(root: Path, cases: list[dict], tokenizer: PreTrainedTokenizerFast) -> None:
    tensors = root / "tensors"
    tensors.mkdir(parents=True)
    rows = []
    for case in cases:
        rendered = CAL.render_natural(tokenizer, case) if "continuation" in case else CAL.render_case(tokenizer, case)
        case_sha = CAL.digest(case)
        relative = f"tensors/{case_sha}.pt"
        tensor_path = root / relative
        torch.save({"content": torch.zeros(1, len(rendered["prefix_ids"]), 2)}, tensor_path)
        rows.append(
            {
                "case_id": case["id"],
                "case_sha256": case_sha,
                "file": relative,
                "tensor_sha256": CAL.file_digest(tensor_path),
                "geometry": rendered["geometry"],
                "prefix_tokens": len(rendered["prefix_ids"]),
            }
        )
    (root / "index.json").write_text(json.dumps(rows))
    (root / "config.json").write_text("{}")
    (root / "DONE.json").write_text('{"finished":12}')


def test_build_manifest_is_safe_whitelisted_and_bound(tmp_path):
    tokenizer_path = tmp_path / "tokenizer"
    tokenizer = tokenizer_fixture(tokenizer_path)
    exact = [exact_case(category, number) for category in ("comparison", "lookup", "prose", "relation") for number in range(2)]
    natural = [natural_case(number) for number in range(4)]
    exact_path, natural_path = tmp_path / "exact.json", tmp_path / "natural.json"
    exact_path.write_text(json.dumps(exact))
    natural_path.write_text(json.dumps(natural))
    source_files = {
        "dev_exact": {"path": str(exact_path), "sha256": CAL.file_digest(exact_path)},
        "dev_natural": {"path": str(natural_path), "sha256": CAL.file_digest(natural_path)},
    }
    selected = exact + natural
    selection = {
        "schema": "mesh-layer-oracle-selection/v1",
        "quality_certified": False,
        "oracle_target_prefill_used": True,
        "selection_rule": "fixture",
        "source_files": source_files,
        "cases": [
            {"id": case["id"], "category": "natural" if "continuation" in case else case["category"],
             "case_sha256": CAL.digest(case)} for case in selected
        ],
    }
    selection["selection_sha256"] = CAL.digest(
        {key: selection[key] for key in ("source_files", "cases", "selection_rule")}
    )
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save({"schema": "mesh-directed-adapter/v2", "step": 4608}, checkpoint_path)
    model_manifest_path = tmp_path / "manifest.json"
    model_manifest_path.write_text(json.dumps({"models": {"phi3": {
        "path": str(tokenizer_path), "identity": "phi@revision",
        "artifact_manifest": {"manifest_sha256": "a" * 64},
    }}}))
    hypothesis_path = tmp_path / "hypothesis.json"
    hypothesis_path.write_text("{}")
    source_capture, target_capture = tmp_path / "source", tmp_path / "target"
    _write_capture(source_capture, selected, tokenizer)
    _write_capture(target_capture, selected, tokenizer)

    manifest = CAL.build_manifest(
        selection_path=selection_path, exact_path=exact_path, natural_path=natural_path,
        manifest_path=model_manifest_path, checkpoint_path=checkpoint_path,
        source_capture=source_capture, target_capture=target_capture,
        hypothesis_path=hypothesis_path, expected_checkpoint_sha256=None,
        expected_selection_sha256=None,
    )
    CAL.validate_safe_manifest(manifest)
    assert len(manifest["cases"]) == 12
    for safe, original in zip(manifest["cases"], selected, strict=True):
        serialized = json.dumps(safe, sort_keys=True)
        if "continuation" in original:
            assert original["continuation"] not in serialized
            sealed_ids = CAL.render_natural(tokenizer, original)["continuation_ids"]
            assert all(probe["suffix_ids"] != sealed_ids for probe in safe["probes"])
            assert len(safe["probes"]) == 3
        else:
            assert original["question"] not in serialized
            assert original["answer"] not in serialized
            assert safe["category"] == original["category"]
            assert len(safe["probes"]) == 7
        assert safe["captures"]["target"]["geometry"] == safe["prefix_geometry"]

    tampered = copy.deepcopy(manifest)
    tampered["cases"][0]["original_question"] = exact[0]["question"]
    with pytest.raises(ValueError, match="whitelisted"):
        CAL.validate_safe_manifest(tampered)
    tampered = copy.deepcopy(manifest)
    tampered["cases"][-1]["probes"][0]["continuation_ids"] = [7]
    with pytest.raises(ValueError, match="whitelisted"):
        CAL.validate_safe_manifest(tampered)
