import hashlib
import json
import math
from types import SimpleNamespace

import pytest

from scripts.inkling_day1_documents import FAMILIES
from scripts.inkling_ridge_fit import digest
from scripts.inkling_selection import boundary_score, selection_cases, selection_report


def write_docs(path, families):
    rows = []
    for i, family in enumerate(["train", *families]):
        ids = [i, i + 1, i + 2, i + 3]
        prompt = f"selection fixture {i}"
        rows.append({"id": str(i), "family": family, "split": "train" if i == 0 else "select",
                     "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                     "input_ids": ids, "input_ids_sha256": digest(ids), "tokenizer": "fixture@abc"})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_selection_uses_only_external_token_and_actual_logprob(tmp_path):
    path = tmp_path / "docs.jsonl"
    write_docs(path, FAMILIES)
    cases = selection_cases(path, length=4)
    assert len(cases) == 6
    assert cases[0]["prompt_ids"] == [1, 2, 3] and cases[0]["target_token_id"] == 4
    assert cases[0]["prefix_length"] == 2
    first = [boundary_score(c, {c["target_token_id"]: SimpleNamespace(logprob=-2.0)}) for c in cases]
    second = [dict(row, nll=3.5) for row in first]
    result = selection_report(cases, first, second[::-1])
    assert result["mapped_minus_small_nats"] == 1.5
    for invalid in (second[:-1], second[:-1] + second[:1], [dict(second[0], prefix_length=1), *second[1:]]):
        with pytest.raises(ValueError):
            selection_report(cases, first, invalid)
    case = cases[0]
    for invalid_probs in ({}, {4: SimpleNamespace(logprob=math.nan)}, {4: SimpleNamespace(logprob=0.4)}):
        with pytest.raises(ValueError):
            boundary_score(case, invalid_probs)


def test_requires_each_family(tmp_path):
    path = tmp_path / "docs.jsonl"
    write_docs(path, FAMILIES[:-1])
    with pytest.raises(ValueError, match="one held-out"):
        selection_cases(path, length=4)
