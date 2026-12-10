import copy
from types import SimpleNamespace

import pytest

from kvt.data.base import PromptRow
from kvt.models.chat import Message
from scripts.inkling_full_answer_data import cap_prompt, interleave, render_row, split_groups


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(c) for c in text], offsets=[(i, i + 1) for i in range(len(text))])


TEMPLATE = "{% for m in messages %}<h>{{ m.content }}</h>{% endfor %}"


def dataset():
    rows = []
    for family in ("code", "dialogue"):
        for group in range(10):
            for version in range(2):
                rows.append(dict(uid=f"{family}/{group}/{version}", family=family,
                                 source_group=f"{family}/{group}"))
    return rows


def test_all_versions_of_source_stay_together_and_pilot_is_train_prefix():
    rows = dataset()
    result = split_groups(rows, train_count=32, heldout_count=8, pilot_count=6)
    train = [r for r in result if r["split"] == "train"]
    heldout = [r for r in result if r["split"] == "heldout"]
    assert len(train) == 32 and len(heldout) == 8
    assert {r["source_group"] for r in train}.isdisjoint(r["source_group"] for r in heldout)
    assert [r["uid"] for r in result if r["pilot"]] == [r["uid"] for r in train[:6]]
    assert [r["family"] for r in heldout] == ["code", "dialogue"] * 4
    assert result == split_groups(dataset(), train_count=32, heldout_count=8, pilot_count=6)


def test_split_refuses_to_pad_short_training_set():
    with pytest.raises(ValueError, match="insufficient transfer-bearing"):
        split_groups(dataset(), train_count=40, heldout_count=8, pilot_count=6)


def test_group_quota_cannot_split_one_source_to_fill_heldout():
    with pytest.raises(ValueError, match="cannot reserve"):
        split_groups(dataset(), train_count=32, heldout_count=6, pilot_count=6)


def test_round_robin_keeps_per_family_source_order():
    rows = dataset()
    before = copy.deepcopy(rows)
    ordered = interleave(rows)
    assert rows == before
    assert [r["uid"] for r in ordered if r["family"] == "code"] == [
        r["uid"] for r in before if r["family"] == "code"
    ]


def test_capped_context_keeps_question_and_exact_native_suffix():
    row = PromptRow("code/x#0", "a" * 2400 + "\n\n", "question", False, "code")
    tokenizer = CharacterTokenizer()
    item, excluded = render_row(row, {r: tokenizer for r in ("mini", "small")},
                               {r: TEMPLATE for r in ("mini", "small")}, cap=1600)
    assert excluded is None
    assert item["prompt_tokens"] <= 1600
    assert item["messages"][-1]["content"].endswith("question")
    assert item["trim"]["removed_context_characters"] > 0
    assert item["context_end"] - item["prefix_length"] == 1024
    assert item["native_suffix_ids"] == item["input_ids"][item["prefix_length"]:]
    assert item["compact_prefix_ids"] == [item["input_ids"][i] for i in item["compact_positions"]]
    assert max(item["compact_positions"]) < item["prefix_length"]


def test_history_cap_removes_whole_exchanges_and_preserves_final_question():
    history = tuple(Message(role, content) for role, content in (
        ("user", "a" * 100), ("assistant", "b" * 100),
        ("user", "c" * 100), ("assistant", "d" * 100),
    ))
    row = PromptRow("multichat/x#0", "", "question", False, "multichat", history)
    messages, _, encoded, _, trim = cap_prompt(row, CharacterTokenizer(), TEMPLATE, 250)
    assert trim["removed_history_turns"] == 2
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[-1]["content"] == "question"
    assert len(encoded.ids) <= 250


def test_native_tail_only_example_is_not_counted_as_transfer_training():
    row = PromptRow("web/x#0", "a" * 1070, "question", False, "web")
    tokenizer = CharacterTokenizer()
    item, excluded = render_row(row, {r: tokenizer for r in ("mini", "small")},
                               {r: TEMPLATE for r in ("mini", "small")})
    assert item is None
    assert excluded["reason"] == "native_tail_covers_context"


def test_identical_rendered_prompts_cannot_cross_split_despite_distinct_source_ids():
    rows = dataset()
    for row in rows:
        row["input_ids_sha256"] = "same-prompt"
    with pytest.raises(ValueError, match="rendered prompt leakage"):
        split_groups(rows, train_count=32, heldout_count=8, pilot_count=6)
