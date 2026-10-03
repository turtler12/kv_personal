"""CPU orchestration tests with actual tensors/caches and synthetic forward outputs."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import runtime_cache
import runtime_stages as stages
import scorer
import test_scorer
import tokenizer_prepare


def digest(value: Any) -> str:
    return hashlib.sha256((json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()


class SyntheticPhi(torch.nn.Module):
    """Full cache geometry with cheap logits, without pretrained/model loading."""

    def forward(self, input_ids, *, use_cache, logits_to_keep, return_dict=True, past_key_values=None):
        assert use_cache and return_dict
        cache = runtime_cache.DynamicCache() if past_key_values is None else past_key_values
        value = input_ids.to(torch.float16).view(1, 1, -1, 1).expand(1, 32, -1, 96).contiguous()
        for layer in range(32):
            cache.update(value.clone(), value.clone(), layer)
        logits = torch.full((1, input_ids.shape[1], 32064), -10.0)
        for position, token in enumerate(input_ids[0].tolist()):
            logits[0, position, 32007 if token == 11 else 11] = 10.0
        return SimpleNamespace(logits=logits[:, -logits_to_keep:], past_key_values=cache)


class Runtime:
    def __init__(self, stage: str, plan: dict):
        self.device = torch.device("cpu")
        self.identity = scorer.SOURCE_IDENTITY if stage == "source" else scorer.TARGET_IDENTITY
        self.source_identity = scorer.SOURCE_IDENTITY
        self.model_artifacts_sha256 = "a" * 64
        self.process_artifact_id = f"synthetic-{stage}"
        self.process_artifact_sha256 = plan["plan_sha256"]
        self.checkpoint_sha256 = plan["bindings"]["checkpoint"]["sha256"]
        self.model = SyntheticPhi()
        self.tokenizer = "source"
        self.trace: list[dict] = []
        self.cleanup_callback = lambda: None

    def capture(self, rendered):
        ids = rendered["prefix_ids"]
        self.trace.append({"model_id": "qwen3", "cache_present": False,
                           "input_tokens": len(ids), "prefix_tokens_forwarded": len(ids),
                           "input_ids_sha256": digest([ids])})
        return torch.full((36, len(ids), 2048), float(ids[0]))


def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch.set_num_threads(1)
    protocol, selection, tokens = test_scorer.fixtures(per_category=1)
    case_id = str(selection["cases"][0]["id"])
    protocol, selection, tokens = stages._subset(protocol, selection, tokens, case_id)
    for variant in stages.VARIANTS:
        for side in ("source", "target"):
            geometry = tokens["cases"][0]["geometry"][variant][side]
            ids = [10 if variant == "original" else 14, 15, 16]
            geometry["prefix_ids"] = ids
            geometry["prefix_ids_sha256"] = scorer.token_ids_sha256(ids)
            geometry["semantic_coordinates_sha256"] = tokenizer_prepare.canonical_sha256({"variant": variant, "side": side})
            unsigned = {key: value for key, value in geometry.items() if key != "geometry_sha256"}
            geometry["geometry_sha256"] = tokenizer_prepare.canonical_sha256(unsigned)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"models": {"phi3": {"path": "unused-local-tokenizer"}}}))
    tokenization_path = tmp_path / "tokenization.json"
    tokenization_path.write_text(json.dumps(tokens))
    plan = {
        "plan_sha256": "b" * 64, "tokenization_path": str(tokenization_path),
        "config_path": str(config_path), "checkpoint_path": "unused-local-checkpoint",
        "device": "cpu", "budgets": {"disk_bytes": 30 << 30},
        "bindings": {"checkpoint": {"sha256": "c" * 64},
                     "runtime_measure.py": {"sha256": scorer.file_sha256(Path(stages.measurements.__file__))}},
    }
    runtimes = {stage: Runtime(stage, plan) for stage in ("source", "recipient")}
    monkeypatch.setattr(stages, "_new_runtime", lambda _plan, _core, _output, stage: runtimes[stage])
    monkeypatch.setattr(stages.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 << 30))

    def render(tokenizer, _case, *, counterfactual=False):
        variant = "counterfactual" if counterfactual else "original"
        side = "source" if tokenizer == "source" else "target"
        item = tokens["cases"][0]["geometry"][variant][side]
        return {"prefix_ids": item["prefix_ids"], "suffix_ids": item["question_suffix_ids"],
                "empty_ids": item["empty_ids"], "geometry": {"variant": variant, "side": side}}

    def map_content(_adapter, content, _alignment):
        # Deliberately retain a geometry-only bias after source zeroing.
        return content.mean().expand(32, 3, 6144).clone() + 1

    def content_to_cache(content, _model):
        cache = runtime_cache.DynamicCache()
        for layer in range(32):
            k, v = content[layer].chunk(2, dim=-1)
            cache.update(k.reshape(1, 3, 32, 96).transpose(1, 2).to(torch.float16),
                         v.reshape(1, 3, 32, 96).transpose(1, 2).to(torch.float16), layer)
        return cache

    core = {
        "mesh_campaign": SimpleNamespace(
            digest=digest,
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: "target"),
            load_adapter=lambda *_args, **_kwargs: (torch.nn.Identity(), {
                "schema": "mesh-directed-adapter/v2", "step": 4608, "quality_certified": False})),
        "mesh_rendering": SimpleNamespace(render_case=render, alignment_plan=lambda *_args, **_kwargs: None),
        "mesh_adapter": SimpleNamespace(map_content=map_content),
        "mesh_architectures": SimpleNamespace(content_to_cache=content_to_cache,
                                              cache_pairs=lambda cache: cache.to_legacy_cache()),
    }
    return plan, core, protocol, selection, tokens, runtimes


def write_source_completion(root: Path, plan: dict, result: dict, monkeypatch: pytest.MonkeyPatch):
    result = {**result, "driver": {"stage": "source", "pid": 999999, "plan_sha256": plan["plan_sha256"]}}
    exit_record = {"stage": "source", "pid": 999999, "exit_code": 0,
                   "output_path": str(root / "source"), "plan_sha256": plan["plan_sha256"]}
    stages._json(root / "source/result.json", result)
    stages._json(root / "stage-source-result.json", exit_record)
    stages._json(root / "source-DONE.json", {**exit_record, "result_sha256": digest(result)})

    def exited(_pid, _signal):
        raise ProcessLookupError("synthetic source has exited")

    monkeypatch.setattr(stages.os, "kill", exited)


def test_two_stage_cpu_tensor_handoff_runs_all_controls_and_preserves_evidence(tmp_path, monkeypatch):
    plan, core, protocol, selection, tokens, _ = fixture(tmp_path, monkeypatch)
    root = tmp_path / "run"
    source, recipient = root / "source", root / "recipient"
    source.mkdir(parents=True)
    recipient.mkdir()
    result = stages.run_source(source, plan, core, selection, tokens)
    assert result["capture_count"] == 2
    write_source_completion(root, plan, result, monkeypatch)
    report = stages.run_recipient(recipient, plan, core, protocol, selection, tokens)
    assert report["physical_rows"] == 12
    rows = [json.loads(line) for line in (recipient / "raw-rows.jsonl").read_text().splitlines()]
    scorer.validate_rows(protocol, selection, tokens, rows)
    assert {row["arm"] for row in rows} == set(scorer.PRIMARY_ARMS + scorer.AUXILIARY_ARMS)
    assert len({row["row_cache_artifact"]["artifact_id"] for row in rows if row["row_cache_artifact"]}) == 8
    assert not list((recipient / "temporary-case-spool").iterdir())
    assert len(list((recipient / "case-evidence").iterdir())) == 1
    assert len(list((source / "sources").glob("*/*.pt"))) == 2
    assert json.loads((recipient / "score.json").read_text())["quality_certified"] is False


@pytest.mark.parametrize("failure", ["source_alive", "result_drift", "nonzero_exit"])
def test_recipient_rejects_invalid_source_handoff_before_loading_phi(tmp_path, monkeypatch, failure):
    plan, core, protocol, selection, tokens, _ = fixture(tmp_path, monkeypatch)
    root = tmp_path / "run"
    (root / "source").mkdir(parents=True)
    recipient = root / "recipient"
    recipient.mkdir()
    write_source_completion(root, plan, {"manifest": "unused"}, monkeypatch)
    if failure == "source_alive":
        monkeypatch.setattr(stages.os, "kill", lambda *_: None)
    elif failure == "result_drift":
        stages._json(root / "source/result.json", {"drift": True})
    else:
        exit_record = json.loads((root / "stage-source-result.json").read_text())
        exit_record["exit_code"] = 1
        stages._json(root / "stage-source-result.json", exit_record)
    loaded = []
    monkeypatch.setattr(stages, "_new_runtime", lambda *_: loaded.append(True))
    with pytest.raises(ValueError, match="source"):
        stages.run_recipient(recipient, plan, core, protocol, selection, tokens)
    assert loaded == []


def test_render_and_source_forward_reject_changed_or_question_inputs(tmp_path, monkeypatch):
    plan, core, _protocol, selection, tokens, runtimes = fixture(tmp_path, monkeypatch)
    rendered = core["mesh_rendering"].render_case("source", selection["cases"][0])
    expected = tokens["cases"][0]["geometry"]["original"]["source"]
    stages.validate_rendering(rendered, expected)
    changed = copy.deepcopy(rendered)
    changed["prefix_ids"].append(20)
    with pytest.raises(ValueError, match="rendering drift"):
        stages.validate_rendering(changed, expected)
    runtime = runtimes["source"]
    original = runtime.capture

    def leaked(value):
        tensor = original(value)
        runtime.trace[-1]["input_tokens"] += 1
        return tensor

    monkeypatch.setattr(runtime, "capture", leaked)
    with pytest.raises(ValueError, match="frozen prefix"):
        stages._capture_source(runtime, rendered, expected, tmp_path / "never.pt", {}, core["mesh_campaign"])
    assert not (tmp_path / "never.pt").exists()


def test_mid_case_failure_preserves_spool_sidecars_and_prior_raw_rows(tmp_path, monkeypatch):
    plan, core, protocol, selection, tokens, _ = fixture(tmp_path, monkeypatch)
    root = tmp_path / "failed-run"
    source, recipient = root / "source", root / "recipient"
    source.mkdir(parents=True)
    recipient.mkdir()
    result = stages.run_source(source, plan, core, selection, tokens)
    write_source_completion(root, plan, result, monkeypatch)
    original = stages.measurements.measure_row
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected execution failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(stages.measurements, "measure_row", fail_second)
    with pytest.raises(RuntimeError, match="injected"):
        stages.run_recipient(recipient, plan, core, protocol, selection, tokens)
    spool = recipient / "temporary-case-spool" / str(selection["cases"][0]["id"])
    assert len(list(spool.glob("*.pt"))) == 4
    assert len(list(spool.glob("*.pt.json"))) == 4
    raw = (recipient / "raw-rows.jsonl").read_text().splitlines()
    assert len(raw) == 1 and json.loads(raw[0])["arm"] == "split_native"
    assert not (recipient / "score.json").exists()
    assert not list((recipient / "case-evidence").iterdir())
