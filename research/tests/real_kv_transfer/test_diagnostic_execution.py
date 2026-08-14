from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from router.research.real_kv_transfer import diagnostic_execution as de


class TinyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        assert add_special_tokens is False
        return list(range(len(text.replace("\n", ""))))


def test_load_diagnostic_validation_chunks_start_after_offset_and_hashes():
    rows = [{"text": "abcdefghij"}, {"text": "klmnopqrst"}, {"text": "uvwxyz0123"}]

    def loader(**kwargs):
        assert kwargs["path"] == "wiki"
        assert kwargs["name"] == "raw"
        assert kwargs["split"] == "validation"
        assert kwargs["revision"] == "rev"
        return rows

    chunks = de.load_diagnostic_validation_chunks(
        tokenizer=TinyTokenizer(),
        dataset_loader=loader,
        dataset_id="wiki",
        name="raw",
        split="validation",
        revision="rev",
        text_key="text",
        chunk_length=4,
        count=2,
        chunk_offset=1,
    )

    assert [chunk.token_offset for chunk in chunks] == [8, 12]
    assert chunks[0].tokens == (8, 9, 10, 11)
    assert chunks[0].token_sha256 == de.token_hash(chunks[0].tokens)
    assert chunks[0].to_sample()["split"] == de.DIAGNOSTIC_SPLIT
    assert chunks[0].to_sample()["token_hash"] == chunks[0].token_sha256


def test_oracle_forced_decode_feeds_oracle_greedy_token_to_both_caches(monkeypatch):
    monkeypatch.setattr(de, "create_dynamic_cache", lambda cache: cache)
    monkeypatch.setattr(de, "_clone_legacy", lambda cache: cache)
    monkeypatch.setattr(de, "to_legacy_cache", lambda cache: cache)

    calls = []

    class FakeModel:
        def __call__(self, *, input_ids, past_key_values, cache_position, position_ids, use_cache):
            calls.append((int(input_ids.item()), past_key_values[0], int(cache_position.item())))
            token = int(input_ids.item())
            logits = torch.tensor([[[0.0, float(token + 1), float(token + 2)]]])
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    cache = ((torch.zeros(1, 1, 5, 1), torch.zeros(1, 1, 5, 1)),)
    oracle_logits = torch.tensor([[0.0, 10.0, 1.0]])
    candidate_logits = torch.tensor([[4.0, 0.0, 1.0]])

    ref, cand, forced = de.oracle_forced_decode_logits(
        FakeModel(), oracle_logits, cache, candidate_logits, cache, steps=2
    )

    assert forced == [1, 2]
    assert [call[0] for call in calls] == [1, 1, 2, 2]
    assert [call[2] for call in calls] == [5, 5, 6, 6]
    assert ref.shape == cand.shape == (1, 2, 3)
    assert torch.equal(ref[:, 0, :], oracle_logits)
    assert torch.equal(cand[:, 0, :], candidate_logits)


def test_diagnostic_replay_evaluator_loads_mappers_once_and_reports_real_metrics(monkeypatch):
    loaded = []

    def mapper_loader(path: Path, *, device: str):
        loaded.append((path, device))
        return {"path": str(path)}

    class Variants(SimpleNamespace):
        pass

    def boundary_fn(source_model, target_model, mapper, prompt_tokens, *, source_rope, target_rope):
        assert mapper["path"].endswith("mapper-k2.safetensors")
        assert prompt_tokens.tolist() == [[10, 11, 12]]
        return Variants(
            logits={
                "oracle": torch.tensor([[0.0, 2.0, 0.0]]),
                "mapped": torch.tensor([[0.0, 1.0, 2.0]]),
            },
            caches={"oracle": "oracle-cache", "mapped": "mapped-cache"},
            attentions={"oracle": ["ao"], "mapped": ["am"]},
        )

    def score_fn(model, logits, cache, continuation):
        assert continuation.tolist() == [[13, 14, 15]]
        return 1.0 if cache == "mapped-cache" else 0.5

    def rollout_fn(model, logits, cache, *, tokens):
        return [1, 2, 3][:tokens] if cache == "oracle-cache" else [1, 9, 3][:tokens]

    def forced_fn(model, oracle_logits, oracle_cache, mapped_logits, mapped_cache, *, steps):
        assert steps == 3
        ref = torch.stack([oracle_logits, oracle_logits + 1, oracle_logits + 2], dim=-2)
        cand = torch.stack([mapped_logits, mapped_logits + 1, mapped_logits + 2], dim=-2)
        return ref, cand, [1, 1, 1]

    evaluator = de.DiagnosticReplayEvaluator(
        source_model=object(),
        target_model=object(),
        mapper_paths={1: Path("mapper-k1.safetensors"), 2: Path("mapper-k2.safetensors")},
        device="cpu",
        source_rope=object(),
        target_rope=object(),
        rollout_tokens=3,
        checkpoints=(1, 3),
        mapper_loader=mapper_loader,
        boundary_fn=boundary_fn,
        score_continuation_fn=score_fn,
        greedy_rollout_fn=rollout_fn,
        oracle_forced_fn=forced_fn,
        attention_cosine_fn=lambda ref, cand: [0.25, 0.75],
    )

    assert loaded == [(Path("mapper-k1.safetensors"), "cpu"), (Path("mapper-k2.safetensors"), "cpu")]
    metrics = evaluator(2, {"tokens": [10, 11, 12, 13, 14, 15]})
    payload = metrics.to_dict()

    assert payload["next_token_kl"] > 0
    assert payload["next_token_top1_agreement"] == 0.0
    assert payload["continuation_nll"] == 1.0
    assert payload["continuation_nll_ratio"] == 2.0
    assert payload["attention_cosine"] == 0.5
    assert payload["common_prefix_token_agreement"] == pytest.approx(1 / 3)
    assert payload["oracle_forced_tokens"] == [1, 1, 1]
    assert payload["oracle_forced"]["checkpoints"][3]["steps_evaluated"] == 3


def test_run_real_replay_uses_diagnostic_validation_split_and_run_replay(monkeypatch, tmp_path):
    captured = {}

    cfg = SimpleNamespace(
        transfer=SimpleNamespace(k_candidates=(2, 4)),
        data=SimpleNamespace(
            wikitext_prefix_length=2,
            wikitext_continuation_length=2,
            wikitext=SimpleNamespace(
                dataset_id="wiki", name="raw", split="validation", revision="rev", text_key="text"
            ),
        ),
        source=SimpleNamespace(),
        target=SimpleNamespace(),
    )

    class FakePipeline:
        def __init__(self, config, run_dir, *, enforce_acceptance_hardware):
            assert config is cfg
            assert enforce_acceptance_hardware is False

        def load_model(self, pin):
            return SimpleNamespace(model=object(), tokenizer=TinyTokenizer())

    def fake_chunks(**kwargs):
        assert kwargs["chunk_length"] == 4
        assert kwargs["chunk_offset"] == 7
        return [de.DiagnosticChunk(tokens=(1, 2, 3, 4), token_offset=32, token_sha256="h", exact_id="id")]

    class FakeEvaluator:
        def __init__(self, **kwargs):
            captured["evaluator_kwargs"] = kwargs

    def fake_run_replay(samples, candidate_ks, baseline_k, output_path, evaluator, *, split):
        captured.update(
            samples=samples,
            candidate_ks=tuple(candidate_ks),
            baseline_k=baseline_k,
            output_path=output_path,
            split=split,
            evaluator=evaluator,
        )
        return {"selection": {"selected_k": baseline_k}}

    monkeypatch.setattr(de, "load_config", lambda path: cfg)
    monkeypatch.setattr(de, "RealKvTransferPipeline", FakePipeline)
    monkeypatch.setattr(de, "load_diagnostic_validation_chunks", fake_chunks)
    monkeypatch.setattr(de, "_mapper_paths", lambda run_dir, ks: {int(k): Path(f"m{k}") for k in ks})
    monkeypatch.setattr(de, "DiagnosticReplayEvaluator", FakeEvaluator)
    monkeypatch.setattr(de, "run_replay", fake_run_replay)

    result = de.run_real_replay(
        config_path=tmp_path / "config.yaml",
        run_dir=tmp_path / "run",
        output=tmp_path / "out.json",
        count=1,
        chunk_offset=7,
        checkpoints=(2, 4),
        rollout_tokens=5,
        baseline_k=4,
    )

    assert result == {"selection": {"selected_k": 4}}
    assert captured["split"] == de.DIAGNOSTIC_SPLIT
    assert captured["candidate_ks"] == (2, 4)
    assert captured["baseline_k"] == 4
    assert captured["samples"][0]["token_offset"] == 32
    assert captured["evaluator_kwargs"]["rollout_tokens"] == 5
