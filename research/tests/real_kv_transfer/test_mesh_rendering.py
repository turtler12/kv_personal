"""Tests for native rendering and named-semantic alignment."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
import torch

from router.research.real_kv_transfer.mesh_rendering import (
    POSITION_FEATURE_SCHEMA,
    POSITION_FEATURE_WIDTH,
    alignment_matrix,
    alignment_plan,
    render_case,
    render_natural,
)


CASE = {
    "id": "case-1",
    "category": "lookup",
    "instruction": "Use the record and answer briefly.",
    "document": "The cedar box is purple.",
    "question": "What color is the cedar box?",
    "answer": "purple",
    "counterfactual_document": "The cedar box is orange.",
    "counterfactual_answer": "orange",
}


class NativeTokenizer:
    def __init__(self, style: str, *, keep_spaces: bool = True) -> None:
        self.style = style
        self.keep_spaces = keep_spaces

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        thinking: bool,
    ) -> str:
        assert not tokenize and not enable_thinking and not thinking
        if self.style == "angle":
            rendered = "".join(
                f"<{item['role']}>{item['content']}</{item['role']}>\n"
                for item in messages
            )
            return rendered + ("<assistant>" if add_generation_prompt else "")
        rendered = "".join(
            f"[{item['role'].upper()}]\n{item['content']}\n[/]\n" for item in messages
        )
        return rendered + ("[ASSISTANT]\n" if add_generation_prompt else "")

    def _pieces(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        offsets = [
            (index, index + 1)
            for index, character in enumerate(text)
            if self.keep_spaces or not character.isspace()
        ]
        return [100 + (ord(text[start]) % 89) for start, _ in offsets], offsets

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return self._pieces(text)[0]

    def __call__(
        self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> dict[str, Any]:
        assert not add_special_tokens and return_offsets_mapping
        ids, offsets = self._pieces(text)
        return {"input_ids": ids, "offset_mapping": offsets}


def test_native_rendering_is_concatenative_and_geometry_contains_no_payload() -> None:
    rendered = render_case(NativeTokenizer("angle"), CASE)
    assert rendered["prefix_ids"] + rendered["suffix_ids"] == NativeTokenizer(
        "angle"
    ).encode(rendered["prefix"] + rendered["suffix"], add_special_tokens=False)
    assert "Ready." in rendered["prefix"]
    assert CASE["question"] in rendered["suffix"]
    assert CASE["document"] not in rendered["empty"]

    encoded_geometry = json.dumps(rendered["geometry"], sort_keys=True)
    for forbidden in (
        CASE["instruction"],
        CASE["document"],
        CASE["answer"],
        CASE["counterfactual_answer"],
        "input_ids",
    ):
        assert forbidden not in encoded_geometry
    assert [region["name"] for region in rendered["geometry"]["regions"]] == [
        "wrapper_before_instruction",
        "instruction",
        "wrapper_instruction_document",
        "document",
        "wrapper_document_acknowledgement",
        "acknowledgement",
        "wrapper_after_acknowledgement",
    ]


def test_counterfactual_rendering_changes_only_declared_document_payload() -> None:
    factual = render_case(NativeTokenizer("square"), CASE)
    counterfactual = render_case(NativeTokenizer("square"), CASE, counterfactual=True)
    assert CASE["document"] in factual["prefix"]
    assert CASE["counterfactual_document"] in counterfactual["prefix"]
    assert factual["suffix"] == counterfactual["suffix"]
    assert factual["empty"] == counterfactual["empty"]


def test_inference_rendering_requires_no_gold_or_case_metadata() -> None:
    label_free = {
        "instruction": CASE["instruction"],
        "document": CASE["document"],
        "question": CASE["question"],
    }
    rendered = render_case(NativeTokenizer("angle"), label_free)
    assert CASE["document"] in rendered["prefix"]
    assert CASE["question"] in rendered["suffix"]
    with pytest.raises(ValueError, match="counterfactual_document"):
        render_case(NativeTokenizer("angle"), label_free, counterfactual=True)


def test_alignment_uses_semantic_offsets_across_native_wrapper_styles_and_gaps() -> None:
    source = render_case(NativeTokenizer("angle", keep_spaces=False), CASE)["geometry"]
    target = render_case(NativeTokenizer("square", keep_spaces=True), CASE)["geometry"]
    matrix = alignment_matrix(source, target)
    assert matrix.shape == (target["token_count"], source["token_count"])
    torch.testing.assert_close(matrix.sum(1), torch.ones(target["token_count"]))
    assert torch.isfinite(matrix).all()

    source_document = next(region for region in source["regions"] if region["name"] == "document")
    target_document = next(region for region in target["regions"] if region["name"] == "document")
    source_tokens = {piece["token"] for piece in source_document["token_pieces"]}
    for piece in target_document["token_pieces"]:
        assert matrix[piece["token"], list(source_tokens)].sum().item() == pytest.approx(1.0)


def _straddling_geometry(*, split: bool) -> dict[str, Any]:
    regions = [
        {
            "name": "instruction",
            "kind": "semantic",
            "char_start": 0,
            "char_end": 4,
            "token_pieces": (
                [{"token": 0, "start": 0, "end": 4}]
                if split
                else [{"token": 0, "start": 0, "end": 3}, {"token": 1, "start": 3, "end": 4}]
            ),
            "added_points": [],
        },
        {
            "name": "wrapper_after_acknowledgement",
            "kind": "wrapper",
            "char_start": 4,
            "char_end": 6,
            "token_pieces": (
                [{"token": 0, "start": 0, "end": 1}, {"token": 1, "start": 1, "end": 2}]
                if split
                else [{"token": 1, "start": 0, "end": 2}]
            ),
            "added_points": [],
        },
    ]
    return {
        "schema_version": "mesh-render-geometry/v1",
        "character_count": 6,
        "token_count": 2,
        "region_count": 2,
        "regions": regions,
    }


def test_alignment_accumulates_tokens_straddling_named_boundaries() -> None:
    source = _straddling_geometry(split=False)
    target = _straddling_geometry(split=True)
    matrix = alignment_matrix(source, target)
    torch.testing.assert_close(matrix.sum(1), torch.ones(2))
    assert matrix[0, 0] > 0
    assert matrix[0, 1] > 0


def test_added_tokens_align_by_named_anchor_with_different_counts() -> None:
    source = render_case(NativeTokenizer("angle"), CASE)["geometry"]
    target = copy.deepcopy(source)
    wrapper = next(
        region for region in source["regions"] if region["name"] == "wrapper_before_instruction"
    )
    target_wrapper = next(
        region for region in target["regions"] if region["name"] == "wrapper_before_instruction"
    )
    source_token = source["token_count"]
    wrapper["added_points"] = [
        {"token": source_token, "anchor": 0.0, "group_position": 0.5, "group_count": 1}
    ]
    source["token_count"] += 1
    target_token = target["token_count"]
    target_wrapper["added_points"] = [
        {"token": target_token, "anchor": 0.0, "group_position": 0.25, "group_count": 2},
        {"token": target_token + 1, "anchor": 0.0, "group_position": 0.75, "group_count": 2},
    ]
    target["token_count"] += 2

    matrix = alignment_matrix(source, target)
    assert matrix[target_token, source_token] == 1
    assert matrix[target_token + 1, source_token] == 1
    torch.testing.assert_close(matrix.sum(1), torch.ones(target["token_count"]))


def test_render_rejects_nonconcatenative_tokenization() -> None:
    class BrokenTokenizer(NativeTokenizer):
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            values = super().encode(text, add_special_tokens=add_special_tokens)
            crosses_boundary = CASE["document"] in text and CASE["question"] in text
            return values + ([999] if crosses_boundary else [])

    with pytest.raises(ValueError, match="crosses the frozen prefix/suffix boundary"):
        render_case(BrokenTokenizer("angle"), CASE)


def test_native_terminal_marker_and_role_boundary_merge_are_repaired() -> None:
    class BoundaryTokenizer(NativeTokenizer):
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
            enable_thinking: bool,
            thinking: bool,
        ) -> str:
            rendered = super().apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                thinking=thinking,
            )
            if not add_generation_prompt and messages[-1]["role"] == "assistant":
                rendered += "<|endoftext|>"
            return rendered

        def _pieces(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
            ids, offsets = super()._pieces(text)
            marker = "\n<user>"
            starts = []
            cursor = 0
            while (start := text.find(marker, cursor)) >= 0:
                starts.append(start)
                cursor = start + len(marker)
            if not starts:
                return ids, offsets
            # Mimic a BPE token spanning the final prefix newline and next role.
            kept = [
                (value, span)
                for value, span in zip(ids, offsets, strict=True)
                if not any(start <= span[0] < start + 2 for start in starts)
            ]
            kept.extend((777, (start, start + 2)) for start in starts)
            kept.sort(key=lambda item: item[1])
            return [item[0] for item in kept], [item[1] for item in kept]

    tokenizer = BoundaryTokenizer("angle")
    rendered = render_case(tokenizer, CASE)
    assert rendered["prefix"].endswith("Ready.</assistant>")
    assert rendered["suffix"].startswith("\n<user>")
    assert rendered["prefix_ids"] + rendered["suffix_ids"] == tokenizer.encode(
        rendered["prefix"] + rendered["suffix"], add_special_tokens=False
    )


def test_natural_rendering_preserves_article_and_exact_scored_token_count() -> None:
    tokenizer = NativeTokenizer("angle")
    continuation = "continuation " * 90
    case = {"document": "A frozen article prefix.", "continuation": continuation}
    rendered = render_natural(tokenizer, case, scored_tokens=64)
    full_ids = tokenizer.encode(rendered["full_text"], add_special_tokens=False)

    assert rendered["full_text"] == case["document"] + " " + continuation
    assert rendered["requested_continuation"] == continuation
    assert len(rendered["continuation_ids"]) == 65
    assert rendered["decoder_seed_id"] == rendered["continuation_ids"][0]
    assert rendered["decoder_seed_ids"] == rendered["continuation_ids"][:1]
    assert rendered["target_ids"] == rendered["continuation_ids"][1:]
    assert len(rendered["target_ids"]) == 64
    assert rendered["scored_tokens"] == 64
    assert rendered["prefix_tokens"] == len(rendered["prefix_ids"])
    assert full_ids[: rendered["prefix_tokens"] + 65] == (
        rendered["prefix_ids"] + rendered["continuation_ids"]
    )
    assert len(rendered["prefix_sha256"]) == 64
    assert len(rendered["continuation_sha256"]) == 64
    assert [region["name"] for region in rendered["geometry"]["regions"]] == ["document"]
    assert rendered["geometry"]["token_count"] == rendered["prefix_tokens"]


def test_natural_rendering_moves_split_left_for_boundary_merge() -> None:
    class MergeTokenizer(NativeTokenizer):
        def _pieces(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
            ids, offsets = super()._pieces(text)
            marker = ". continuation"
            start = text.find(marker)
            if start < 0:
                return ids, offsets
            kept = [
                (value, span)
                for value, span in zip(ids, offsets, strict=True)
                if not start <= span[0] < start + 2
            ]
            kept.append((888, (start, start + 2)))
            kept.sort(key=lambda item: item[1])
            return [value for value, _ in kept], [span for _, span in kept]

    tokenizer = MergeTokenizer("angle")
    document = "Frozen prefix."
    continuation = "continuation " * 80
    rendered = render_natural(
        tokenizer,
        {"document": document, "continuation": continuation},
        scored_tokens=64,
    )
    assert rendered["split_character"] < len(document)
    assert rendered["full_text"] == document + " " + continuation
    assert rendered["continuation_text"].endswith(continuation)
    assert tokenizer.encode(rendered["full_text"], add_special_tokens=False)[:
        rendered["prefix_tokens"] + 65
    ] == rendered["prefix_ids"] + rendered["continuation_ids"]


def test_natural_continuation_uses_native_full_text_tokenization() -> None:
    class BeginningSensitiveTokenizer(NativeTokenizer):
        def _pieces(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
            ids, offsets = super()._pieces(text)
            if ids:
                ids[0] += 1_000
            return ids, offsets

    tokenizer = BeginningSensitiveTokenizer("angle")
    rendered = render_natural(
        tokenizer,
        {"document": "Frozen prefix.", "continuation": "continuation " * 80},
    )
    full_ids = tokenizer.encode(rendered["full_text"], add_special_tokens=False)
    independently_encoded = tokenizer.encode(
        rendered["continuation_text"], add_special_tokens=False
    )
    assert rendered["prefix_ids"] + rendered["continuation_ids"] == full_ids[:
        rendered["prefix_tokens"] + 65
    ]
    assert rendered["continuation_ids"][0] != independently_encoded[0]


def test_natural_rendering_rejects_short_continuation_and_needs_no_labels() -> None:
    tokenizer = NativeTokenizer("square")
    with pytest.raises(ValueError, match="at least 65"):
        render_natural(
            tokenizer,
            {"document": "Label-free prefix", "continuation": "too short"},
        )


def _single_region_geometry(spans: list[tuple[int, int]]) -> dict[str, Any]:
    length = max(end for _, end in spans)
    return {
        "schema_version": "mesh-render-geometry/v1",
        "character_count": length,
        "token_count": len(spans),
        "region_count": 1,
        "regions": [
            {
                "name": "document",
                "kind": "semantic",
                "char_start": 0,
                "char_end": length,
                "token_pieces": [
                    {"token": token, "start": start, "end": end}
                    for token, (start, end) in enumerate(spans)
                ],
                "added_points": [],
            }
        ],
    }


def test_sparse_alignment_plan_reconstructs_reference_matrix() -> None:
    source = render_case(NativeTokenizer("angle", keep_spaces=False), CASE)["geometry"]
    target = render_case(NativeTokenizer("square", keep_spaces=True), CASE)["geometry"]
    plan = alignment_plan(source, target)
    dense = alignment_matrix(source, target)

    assert POSITION_FEATURE_SCHEMA == "mesh-alignment-geometry/v1"
    assert POSITION_FEATURE_WIDTH == 8
    assert plan.target_tokens == dense.shape[0]
    assert plan.source_tokens == dense.shape[1]
    assert plan.target_index.dtype == torch.long
    assert plan.source_index.dtype == torch.long
    assert plan.weight.dtype == torch.float32
    assert plan.edge_geometry.shape == (plan.weight.numel(), 8)
    assert torch.isfinite(plan.edge_geometry).all()
    assert ((0 <= plan.edge_geometry) & (plan.edge_geometry <= 1)).all()
    torch.testing.assert_close(plan.to_dense(), dense, rtol=0, atol=0)
    torch.testing.assert_close(plan.to("cpu").to_dense(), dense, rtol=0, atol=0)


def test_target_collision_position_breaks_duplicated_alignment_rows() -> None:
    source = _single_region_geometry([(0, 4)])
    target = _single_region_geometry([(0, 2), (2, 4)])
    plan = alignment_plan(source, target)

    assert plan.target_index.tolist() == [0, 1]
    assert plan.source_index.tolist() == [0, 0]
    torch.testing.assert_close(plan.to_dense(), torch.ones(2, 1))
    torch.testing.assert_close(plan.edge_geometry[:, 0], torch.tensor([0.25, 0.75]))
    torch.testing.assert_close(plan.edge_geometry[:, 6], torch.tensor([0.25, 0.75]))
    torch.testing.assert_close(plan.edge_geometry[:, 7], torch.tensor([0.5, 0.5]))
    assert not torch.equal(plan.edge_geometry[0], plan.edge_geometry[1])


def test_source_group_position_preserves_merge_order() -> None:
    source = _single_region_geometry([(0, 2), (2, 4)])
    target = _single_region_geometry([(0, 4)])
    plan = alignment_plan(source, target)

    assert plan.target_index.tolist() == [0, 0]
    assert plan.source_index.tolist() == [0, 1]
    torch.testing.assert_close(plan.weight, torch.tensor([0.5, 0.5]))
    torch.testing.assert_close(plan.edge_geometry[:, 2], torch.tensor([0.25, 0.75]))
    torch.testing.assert_close(plan.edge_geometry[:, 7], torch.tensor([0.25, 0.75]))


def test_sparse_features_support_added_token_with_unmatched_empty_wrapper() -> None:
    source = {
        "schema_version": "mesh-render-geometry/v1",
        "character_count": 4,
        "token_count": 1,
        "region_count": 2,
        "regions": [
            {
                "name": "document",
                "kind": "semantic",
                "char_start": 0,
                "char_end": 4,
                "token_pieces": [{"token": 0, "start": 0, "end": 4}],
                "added_points": [],
            },
            {
                "name": "wrapper_after_acknowledgement",
                "kind": "wrapper",
                "char_start": 4,
                "char_end": 4,
                "token_pieces": [],
                "added_points": [],
            },
        ],
    }
    target = copy.deepcopy(source)
    target["token_count"] = 2
    target["regions"][1]["added_points"] = [
        {"token": 1, "anchor": 0.75, "group_position": 0.5, "group_count": 1}
    ]

    plan = alignment_plan(source, target)
    torch.testing.assert_close(plan.to_dense(), alignment_matrix(source, target))
    assert torch.isfinite(plan.edge_geometry).all()
    added_edge = int(torch.nonzero(plan.target_index == 1).item())
    assert plan.source_index[added_edge].item() == 0
    assert plan.edge_geometry[added_edge, 6].item() == pytest.approx(0.5)
