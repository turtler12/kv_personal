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


def test_diagnostic_chunks_reject_final_split_and_skip_excluded_ids():
    rows = [{"text": "abcdefghijklmnopqrstuvwxyz0123456789"}]

    with pytest.raises(ValueError, match="test/final"):
        de.load_diagnostic_validation_chunks(
            tokenizer=TinyTokenizer(),
            dataset_loader=lambda **kwargs: rows,
            chunk_length=4,
            count=1,
            chunk_offset=0,
            split="test",
        )

    final_chunks = de.load_diagnostic_validation_chunks(
        tokenizer=TinyTokenizer(),
        dataset_loader=lambda **kwargs: rows,
        chunk_length=4,
        count=1,
        chunk_offset=0,
        split="test",
        allow_final_split=True,
    )
    assert final_chunks[0].source_dataset_split == "test"

    excluded_tokens = tuple(range(4, 8))
    chunks = de.load_diagnostic_validation_chunks(
        tokenizer=TinyTokenizer(),
        dataset_loader=lambda **kwargs: rows,
        chunk_length=4,
        count=2,
        chunk_offset=0,
        split="validation",
        excluded_ids={de.token_hash(excluded_tokens)},
    )

    assert [chunk.token_offset for chunk in chunks] == [8, 12]
    assert all(chunk.source_dataset_split == "validation" for chunk in chunks)


def test_load_excluded_sample_ids_reads_recursive_artifacts(tmp_path):
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    (tmp_path / "evaluation_sample_ids.json").write_text(
        '{"samples": [{"token_sha256": "hash-a", "exact_id": "id-a"}]}', encoding="utf-8"
    )
    (nested / "sample_ids.json").write_text(
        '{"other": [{"token_hash": "hash-b"}, "raw-id"]}', encoding="utf-8"
    )

    assert {"hash-a", "id-a", "hash-b", "raw-id"}.issubset(de.load_excluded_sample_ids(tmp_path))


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

    assert forced == [1]
    assert [call[0] for call in calls] == [1, 1]
    assert [call[2] for call in calls] == [5, 5]
    assert ref.shape == cand.shape == (1, 2, 3)
    assert torch.equal(ref[:, 0, :], oracle_logits)
    assert torch.equal(cand[:, 0, :], candidate_logits)
    with pytest.raises(ValueError, match="positive"):
        de.oracle_forced_decode_logits(FakeModel(), oracle_logits, cache, candidate_logits, cache, steps=0)


def test_diagnostic_replay_evaluator_loads_mappers_once_and_reports_real_metrics(monkeypatch):
    loaded = []

    def mapper_loader(path: Path, *, device: str):
        loaded.append((path, device))
        return {"path": str(path)}

    calls = {"prepare": 0, "map": 0}

    def prepare_fn(source_model, target_model, tokens):
        calls["prepare"] += 1
        assert len(tokens.tolist()[0]) == 6
        return de.PreparedSample(
            prompt_tokens=tokens[:, :3],
            continuation=tokens[:, 3:],
            source_cache="source-cache",
            oracle_logits=torch.tensor([[0.0, 2.0, 0.0]]),
            oracle_cache="oracle-cache",
            oracle_attentions=["ao"],
        )

    def mapped_variant_fn(target_model, mapper, prepared, *, source_rope, target_rope):
        calls["map"] += 1
        assert mapper["path"].endswith("mapper-k2.safetensors")
        assert prepared.prompt_tokens.shape[1] == 3
        return de.BoundaryVariants(
            logits={
                "oracle": prepared.oracle_logits,
                "mapped": torch.tensor([[0.0, 1.0, 2.0]]),
            },
            caches={"oracle": "oracle-cache", "mapped": "mapped-cache"},
            attentions={"oracle": ["ao"], "mapped": ["am"]},
        ), 0.123

    def score_fn(model, logits, cache, continuation):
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
        oracle_checkpoints=(1, 3),
        mapper_loader=mapper_loader,
        prepare_fn=prepare_fn,
        mapped_variant_fn=mapped_variant_fn,
        score_continuation_fn=score_fn,
        greedy_rollout_fn=rollout_fn,
        oracle_forced_fn=forced_fn,
        attention_cosine_fn=lambda ref, cand: [0.25, 0.75],
    )

    assert loaded == [(Path("mapper-k1.safetensors"), "cpu"), (Path("mapper-k2.safetensors"), "cpu")]
    sample = {"tokens": [10, 11, 12, 13, 14, 15], "token_hash": "same"}
    metrics = evaluator(2, sample)
    evaluator(2, sample)
    evaluator(2, {"tokens": [20, 21, 22, 23, 24, 25], "token_hash": "other"})
    payload = metrics.to_dict()

    assert payload["next_token_kl"] > 0
    assert payload["next_token_top1_agreement"] == 0.0
    assert payload["continuation_nll"] == 1.0
    assert payload["continuation_nll_ratio"] == 2.0
    assert payload["attention_cosine"] == 0.5
    assert payload["common_prefix_token_agreement"] == pytest.approx(1 / 3)
    assert payload["oracle_forced_tokens"] == [1, 1, 1]
    assert payload["oracle_forced"]["checkpoints"][3]["steps_evaluated"] == 3
    assert payload["mapping_time_s"] == 0.123
    assert calls == {"prepare": 2, "map": 3}
    assert evaluator._prepared_key == "other"


def test_diagnostic_replay_evaluator_reserved_zero_uses_direct_variant():
    calls = {"direct": 0, "mapped": 0, "prepare": 0}

    def prepare_fn(source_model, target_model, tokens):
        calls["prepare"] += 1
        return de.PreparedSample(
            prompt_tokens=tokens[:, :3],
            continuation=tokens[:, 3:],
            source_cache="source-cache",
            oracle_logits=torch.tensor([[0.0, 2.0, 0.0]]),
            oracle_cache="oracle-cache",
            oracle_attentions=[],
        )

    def direct_variant_fn(target_model, prepared, *, source_rope, target_rope):
        calls["direct"] += 1
        assert prepared.source_cache == "source-cache"
        return de.BoundaryVariants(
            logits={"oracle": prepared.oracle_logits, "mapped": torch.tensor([[0.0, 1.9, 0.0]])},
            caches={"oracle": "oracle-cache", "mapped": "direct-cache"},
            attentions={"oracle": [], "mapped": []},
        ), 0.0

    def mapped_variant_fn(target_model, mapper, prepared, *, source_rope, target_rope):
        calls["mapped"] += 1
        return de.BoundaryVariants(
            logits={"oracle": prepared.oracle_logits, "mapped": torch.tensor([[0.0, 1.0, 0.0]])},
            caches={"oracle": "oracle-cache", "mapped": "mapped-cache"},
            attentions={"oracle": [], "mapped": []},
        ), 0.0

    evaluator = de.DiagnosticReplayEvaluator(
        source_model=object(),
        target_model=object(),
        mapper_paths={4: Path("mapper-k4.safetensors")},
        device="cpu",
        source_rope=object(),
        target_rope=object(),
        oracle_checkpoints=(1,),
        mapper_loader=lambda path, *, device: {"path": path},
        prepare_fn=prepare_fn,
        mapped_variant_fn=mapped_variant_fn,
        direct_variant_fn=direct_variant_fn,
        score_continuation_fn=lambda model, logits, cache, continuation: 1.0,
        greedy_rollout_fn=lambda model, logits, cache, *, tokens: [1],
        oracle_forced_fn=lambda model, ol, oc, ml, mc, *, steps: (ol[:, None, :], ml[:, None, :], [1]),
        attention_cosine_fn=lambda ref, cand: [],
    )

    direct = evaluator(0, {"tokens": [1, 2, 3, 4], "token_hash": "h"}).to_dict()
    mapped = evaluator(4, {"tokens": [1, 2, 3, 4], "token_hash": "h"}).to_dict()

    assert direct["candidate_label"] == "direct"
    assert mapped["candidate_label"] == "mapped-k4"
    assert calls == {"direct": 1, "mapped": 1, "prepare": 1}


def test_strict_gate_summary_rules_and_labels():
    result = {
        "aggregate": {
            "candidates": [
                {"k": 0, "primary_mean": 0.20},
                {"k": 4, "primary_mean": 0.03},
            ]
        },
        "records": [{"k": 0, "metrics": {}}, {"k": 4, "metrics": {}}],
    }

    de._append_candidate_labels(result, 4)
    summary = de.strict_gate_summary(result, mapper_k=4)

    assert summary["passed"] is True
    assert summary["gap_recovery"] == pytest.approx(0.85)
    assert result["candidate_labels"] == {"0": "direct", "4": "mapped-k4"}
    assert result["aggregate"]["candidates"][0]["label"] == "direct"
    assert result["records"][1]["metrics"]["candidate_label"] == "mapped-k4"

    low_direct = {"aggregate": {"candidates": [{"k": 0, "primary_mean": 0.01}, {"k": 4, "primary_mean": 0.06}]}}
    assert de.strict_gate_summary(low_direct, mapper_k=4)["passed"] is False


def test_run_real_replay_uses_diagnostic_validation_split_and_run_replay(monkeypatch, tmp_path):
    captured = {}

    cfg = SimpleNamespace(
        transfer=SimpleNamespace(k_candidates=(2, 4)),
        data=SimpleNamespace(
            wikitext_prefix_length=2,
            wikitext_continuation_length=2,
            wikitext=SimpleNamespace(
                dataset_id="wiki", name="raw", split="final", revision="rev", text_key="text"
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
        assert kwargs["split"] == de.DEFAULT_DATASET_SPLIT
        assert kwargs["excluded_ids"] == {"already-used"}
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
    monkeypatch.setattr(de, "load_excluded_sample_ids", lambda run_dir: {"already-used"})
    monkeypatch.setattr(de, "_mapper_paths", lambda run_dir, ks: {int(k): Path(f"m{k}") for k in ks})
    monkeypatch.setattr(de, "DiagnosticReplayEvaluator", FakeEvaluator)
    monkeypatch.setattr(de, "run_replay", fake_run_replay)

    result = de.run_real_replay(
        config_path=tmp_path / "config.yaml",
        run_dir=tmp_path / "run",
        output=tmp_path / "out.json",
        count=1,
        chunk_offset=7,
        candidate_ks=(2, 4),
        oracle_checkpoints=(1, 3),
        rollout_tokens=5,
        baseline_k=4,
    )

    assert result["selection"] == {"selected_k": 4}
    assert captured["split"] == de.DIAGNOSTIC_SPLIT
    assert captured["candidate_ks"] == (2, 4)
    assert captured["baseline_k"] == 4
    assert captured["samples"][0]["token_offset"] == 32
    assert captured["evaluator_kwargs"]["rollout_tokens"] == 5
    assert captured["evaluator_kwargs"]["oracle_checkpoints"] == (1, 3)
    provenance = result["diagnostic_provenance"]
    assert provenance["dataset_id"] == "wiki"
    assert provenance["dataset_name"] == "raw"
    assert provenance["dataset_revision"] == "rev"
    assert provenance["source_dataset_split"] == de.DEFAULT_DATASET_SPLIT
    assert provenance["chunk_offset"] == 7
    assert provenance["count"] == 1
    assert provenance["samples"] == [
        {
            "exact_id": "id",
            "token_hash": "h",
            "token_sha256": "h",
            "token_offset": 32,
            "source_dataset_split": "validation",
        }
    ]
    persisted = (tmp_path / "out.json").read_text(encoding="utf-8")
    assert "diagnostic_provenance" in persisted


def test_run_real_replay_rejects_missing_mapper_before_model_loading(monkeypatch, tmp_path):
    cfg = SimpleNamespace(transfer=SimpleNamespace(k_candidates=(2,)))
    model_loading_started = False

    class UnexpectedPipeline:
        def __init__(self, *args, **kwargs):
            nonlocal model_loading_started
            model_loading_started = True

    monkeypatch.setattr(de, "load_config", lambda path: cfg)
    monkeypatch.setattr(de, "RealKvTransferPipeline", UnexpectedPipeline)

    with pytest.raises(FileNotFoundError, match="mapper-k2.safetensors"):
        de.run_real_replay(
            config_path=tmp_path / "config.yaml",
            run_dir=tmp_path / "run",
            output=tmp_path / "out.json",
            count=1,
            chunk_offset=0,
            candidate_ks=(2,),
            oracle_checkpoints=(1,),
        )

    assert model_loading_started is False
    assert not (tmp_path / "out.json").exists()


def test_run_strict_gate_uses_direct_and_mapper_with_kl32(monkeypatch, tmp_path):
    captured = {}

    def fake_run_real_replay(**kwargs):
        captured.update(kwargs)
        return {
            "aggregate": {
                "candidates": [
                    {"k": 0, "primary_mean": 0.3},
                    {"k": 8, "primary_mean": 0.03},
                ]
            },
            "records": [{"k": 0, "metrics": {}}, {"k": 8, "metrics": {}}],
        }

    monkeypatch.setattr(de, "run_real_replay", fake_run_real_replay)

    result = de.run_strict_gate(
        config_path=tmp_path / "config.yaml",
        run_dir=tmp_path / "run",
        output=tmp_path / "strict.json",
        count=2,
        chunk_offset=3,
        mapper_k=8,
    )

    assert captured["candidate_ks"] == (0, 8)
    assert captured["baseline_k"] == 0
    assert captured["oracle_checkpoints"] == (1, 8, 32)
    assert result["strict_gate"]["passed"] is True
    assert result["candidate_labels"] == {"0": "direct", "8": "mapped-k8"}
    assert "strict_gate" in (tmp_path / "strict.json").read_text(encoding="utf-8")
