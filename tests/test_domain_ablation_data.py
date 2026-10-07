from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


MODULE_PATH = Path(__file__).parents[1] / "demos" / "onetriangle-transfer" / "domain_ablation_data.py"
SPEC = importlib.util.spec_from_file_location("domain_ablation_data", MODULE_PATH)
assert SPEC and SPEC.loader
data = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = data
SPEC.loader.exec_module(data)


class WordTokenizer:
    def __init__(self) -> None:
        self.word_to_id: dict[str, int] = {}
        self.id_to_word: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        output = []
        for word in text.split():
            if word not in self.word_to_id:
                identity = len(self.word_to_id) + 1
                self.word_to_id[word] = identity
                self.id_to_word[identity] = word
            output.append(self.word_to_id[word])
        return output

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        assert not skip_special_tokens
        return " ".join(self.id_to_word[value] for value in ids)


def document(domain: str, group: str, salt: str) -> object:
    words = [f"{salt}_{index}" for index in range(5000)]
    text = " ".join(words)
    return data.Document(domain, f"source-{domain}", group, text, data.sha256_text(text), f"{group}.txt")


def groups_for_each_split(seed: int) -> dict[str, list[str]]:
    output = {split: [] for split in data.SPLITS}
    index = 0
    while any(len(groups) < 2 for groups in output.values()):
        group = f"group-{index}"
        split = data.assign_split(group, seed=seed)
        if len(output[split]) < 2:
            output[split].append(group)
        index += 1
    return output


def test_select_rows_has_exact_schema_lengths_and_no_group_leakage() -> None:
    tokenizer = WordTokenizer()
    seed = 20261006
    groups = groups_for_each_split(seed)
    documents = [
        document("D", group, f"{split}-{ordinal}")
        for split, split_groups in groups.items()
        for ordinal, group in enumerate(split_groups)
    ]
    selected, _, _ = data.select_rows(
        documents,
        tokenizer,
        counts={"train": 2, "dev": 2, "test": 2},
        seed=seed,
        exclusion=data.GlobalExclusion(max_hamming=-1, max_shingle_overlap=1.1),
    )
    manifests = {"D": selected}
    data.validate_manifests(manifests)
    assert {len(row["prefix_token_ids"]) for rows in selected.values() for row in rows} == {1024, 2048}
    assert all(len(row["continuation_token_ids"]) == 128 for rows in selected.values() for row in rows)
    assert all(tuple(row) == data.SCHEMA_FIELDS for rows in selected.values() for row in rows)
    group_splits = {(row["group_id"], row["split"]) for rows in selected.values() for row in rows}
    assert len({group for group, _ in group_splits}) == len(group_splits)


def test_global_exclusion_rejects_exact_near_and_shingle_duplicates() -> None:
    exclusion = data.GlobalExclusion()
    original = " ".join(f"word{index}" for index in range(300))
    assert exclusion.admit(original)
    assert not exclusion.admit(original)
    assert not exclusion.admit(original + " one-extra-token")
    copied = "different introduction " + " ".join(original.split()[20:250]) + " different ending"
    assert not exclusion.admit(copied)
    assert exclusion.admit(" ".join(f"unrelated{index}" for index in range(300)))


def test_split_is_stable_and_mixed_arm_is_token_balanced() -> None:
    assert data.assign_split("same-group", seed=7) == data.assign_split("same-group", seed=7)
    row_id = 0
    base = {}
    for domain in ("G", "D", "C"):
        rows = []
        for length in (1024, 2048, 1024, 2048):
            row_id += 1
            rows.append(
                {
                    "id": str(row_id),
                    "domain": domain,
                    "split": "train",
                    "group_id": f"{domain}-{row_id}",
                    "prefix_token_ids": [row_id] * length,
                    "continuation_token_ids": [row_id] * 128,
                    "source_sha256": f"{row_id:064d}",
                }
            )
        base[domain] = {"train": rows}
    mixed = data.build_mixed_train(base, target_prefix_tokens=9216, target_rows=6, seed=9)
    token_counts = {domain: 0 for domain in ("G", "D", "C")}
    for row in mixed:
        token_counts[row["group_id"].split(":", 1)[0]] += len(row["prefix_token_ids"])
        assert row["domain"] == "M"
    assert token_counts == {"G": 3072, "D": 3072, "C": 3072}
    assert len(mixed) == 6


def test_validate_rejects_group_cross_split() -> None:
    row = {
        "id": "a",
        "domain": "G",
        "split": "train",
        "group_id": "leak",
        "prefix_token_ids": [1] * 1024,
        "continuation_token_ids": [2] * 128,
        "source_sha256": "0" * 64,
    }
    leaked = dict(row, id="b", split="test")
    with pytest.raises(ValueError, match="group leakage"):
        data.validate_manifests({"G": {"train": [row], "test": [leaked]}})


def test_wikitext_title_pattern_matches_stripped_articles_not_subheads() -> None:
    assert data.WIKITEXT_ARTICLE_TITLE_RE.match("= Valkyria Chronicles III =")
    assert data.WIKITEXT_ARTICLE_TITLE_RE.match(" = Valkyria Chronicles III = ".strip())
    assert not data.WIKITEXT_ARTICLE_TITLE_RE.match("= = Gameplay = =")
