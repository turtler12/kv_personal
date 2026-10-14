import math
import json
from types import SimpleNamespace

import pytest
import torch

from dense_kv_ablation import choice_metrics, mix_content, replay_delta, reference_rows
from dense_ladder.evaluate import FORCED_CHOICE_PROTOCOL
from dense_ladder.data import PROMPT_PROTOCOL
import dense_kv_ablation as diagnostic


def test_oracle_substitutions_select_exact_component_without_mutation():
    nk, nv, mk, mv = (torch.full((1, 2, 3, 4), float(i)) for i in range(4))
    native, mapped = ((nk, nv),), ((mk, mv),)
    key_only = mix_content(native, mapped, mapped_keys=True, mapped_values=False)
    value_only = mix_content(native, mapped, mapped_keys=False, mapped_values=True)
    assert key_only[0][0] is mk and key_only[0][1] is nv
    assert value_only[0][0] is nk and value_only[0][1] is mv
    assert torch.all(nk == 0) and torch.all(nv == 1)


def test_mixing_rejects_layer_or_geometry_mismatch():
    tensor = torch.zeros(1, 2, 3, 4)
    native = ((tensor, tensor),)
    with pytest.raises(ValueError, match="layer count"):
        mix_content(native, (), mapped_keys=True, mapped_values=False)
    with pytest.raises(ValueError, match="geometry"):
        mix_content(native, ((tensor[:, :, :2], tensor),), mapped_keys=True, mapped_values=False)


def test_choice_kl_ignores_common_answer_prefix_score():
    metrics = choice_metrics({"A": -1.0, "B": -2.0}, {"A": -11.0, "B": -12.0}, "A")
    assert metrics["choice_kl_from_native"] == pytest.approx(0, abs=1e-14)
    assert metrics["gold_choice_nll"] == pytest.approx(math.log1p(math.exp(-1)))
    assert choice_metrics({"A": 0, "B": -10}, {"A": -10, "B": 0}, "A")["choice_kl_from_native"] > 9
    with pytest.raises(ValueError, match="finite"):
        choice_metrics({"A": 0}, {"A": float("nan")}, "A")


def test_replay_checks_row_protocol_tokenization_and_reports_numeric_drift():
    result = dict(prediction="A", candidate_token_ids={"A": [1]},
                  candidate_token_counts={"A": 1}, candidate_logprobs={"A": -1.0})
    row = dict(id="q", task="arc_challenge", gold_answer="A")
    reference = dict(result, id="q", task="arc_challenge", gold="A",
                     metric_protocol=FORCED_CHOICE_PROTOCOL, prompt_protocol=PROMPT_PROTOCOL)
    assert replay_delta(result, reference, row) == dict(prediction_matches=True, max_absolute_logprob_delta=0)
    reference["candidate_logprobs"] = {"A": -1.125}
    assert replay_delta(result, reference, row)["max_absolute_logprob_delta"] == 0.125
    reference["metric_protocol"] = "wrong"
    with pytest.raises(ValueError, match="identity or protocol"):
        replay_delta(result, reference, row)


def test_preflight_hashes_string_cli_paths_without_loading_model(tmp_path, monkeypatch):
    pilot = tmp_path / "pilot"
    (pilot / "sample").mkdir(parents=True)
    (pilot / "sample/manifest.json").write_text('{}')
    (pilot / "sample/eval.jsonl").write_text('{}\n')
    models = tmp_path / "models.json"
    models.write_text(json.dumps({node.model_id: {"revision": node.revision}
                                 for node in diagnostic.NODES.values()}))
    monkeypatch.setattr(diagnostic, "read_rows", lambda _: [{"id": str(i)} for i in range(128)])
    monkeypatch.setattr(diagnostic, "_validate_rows", lambda rows: rows)
    monkeypatch.setattr(diagnostic, "validate_complete", lambda *a: {"artifacts_sha256": "test"})
    monkeypatch.setattr(diagnostic, "canonical_tokenizer", lambda _: object())
    monkeypatch.setattr(diagnostic, "TRAIN_EDGES", [])
    def fail_load(*args):
        pytest.fail("preflight must not load a model")
    monkeypatch.setattr(diagnostic, "load_model", fail_load)
    output = tmp_path / "output"
    diagnostic.run(SimpleNamespace(pilot=str(pilot), models=str(models), output=str(output),
                                   device="cpu", preflight_only=True))
    assert json.loads((output / "manifest.json").read_text())["examples_per_pair"] == 128
    assert json.loads((output / "status.json").read_text())["phase"] == "preflight-complete"


def test_reference_loader_filters_arms_before_enforcing_unique_ids(tmp_path):
    path = tmp_path / "evaluation.jsonl"
    rows = [dict(id="q1", mode=mode) for mode in ("native", "no_source")]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert reference_rows(path, "native") == {"q1": rows[0]}
    path.write_text(path.read_text() + json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="duplicate reference"):
        reference_rows(path, "native")


def test_full_four_arm_loop_with_real_reference_files(tmp_path, monkeypatch):
    pilot, output = tmp_path / "pilot", tmp_path / "run"
    for directory in ("sample", "evaluation", "adapters/H1.7-to-H0.6"):
        (pilot / directory).mkdir(parents=True)
    (pilot / "sample/manifest.json").write_text('{}')
    sample_sha = diagnostic.sha256(pilot / "sample/manifest.json")
    rows = [dict(id=str(i), task="arc_challenge", gold_answer="A",
                 question="q\nA. a\nB. b\nC. c\nD. d") for i in range(128)]
    (pilot / "sample/eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    checkpoint = pilot / "adapters/H1.7-to-H0.6/phase2-adapter.pt"
    checkpoint.write_bytes(b"test weights")
    checkpoint_sha = diagnostic.sha256(checkpoint)
    checkpoint.with_name("complete.json").write_text(json.dumps(dict(
        checkpoint_sha=checkpoint_sha, source="H1.7", target="H0.6")))
    def result(prediction):
        return dict(prediction=prediction,
            candidate_logprobs={"A": -1. if prediction == "A" else -2., "B": -2. if prediction == "A" else -1.},
            candidate_token_ids={"A": [1], "B": [2]}, candidate_token_counts={"A": 1, "B": 1})
    for filename, mode, prediction in (("H0.6-baselines", "native", "A"),
                                        ("H1.7-to-H0.6", "mapped_unaware", "B")):
        refs = [dict(result(prediction), id=r["id"], task=r["task"], gold="A", mode=mode,
            metric_protocol=FORCED_CHOICE_PROTOCOL, prompt_protocol=PROMPT_PROTOCOL,
            provenance=dict(checkpoint_sha=checkpoint_sha, sample_manifest_sha=sample_sha)) for r in rows]
        (pilot / "evaluation" / (filename + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in refs))
    models = tmp_path / "models.json"
    models.write_text(json.dumps({n.model_id: {"revision": n.revision} for n in diagnostic.NODES.values()}))
    monkeypatch.setattr(diagnostic, "SIZES", ("H0.6",))
    monkeypatch.setattr(diagnostic, "TRAIN_EDGES", [("H1.7", "H0.6")])
    monkeypatch.setattr(diagnostic, "validate_complete", lambda *a: {"artifacts_sha256": "test"})
    tokenizer = SimpleNamespace(get_vocab=lambda: {})
    monkeypatch.setattr(diagnostic, "canonical_tokenizer", lambda _: tokenizer)
    monkeypatch.setattr(diagnostic, "canonical_source_ids", lambda *a: [17])
    monkeypatch.setattr(diagnostic, "load_model", lambda *a: (object(), tokenizer))
    native = ((torch.zeros(1, 1, 1, 1), torch.ones(1, 1, 1, 1)),)
    monkeypatch.setattr(diagnostic, "CacheLoader", lambda *a: lambda row: dict(token_ids=[17], content=native))
    monkeypatch.setattr(diagnostic, "load_adapter_checkpoint", lambda *a, **kw:
        (lambda cache: tuple((k + 2, v + 3) for k, v in cache), {}))
    monkeypatch.setattr(diagnostic, "content_to_cache", lambda model, content: content)
    monkeypatch.setattr(diagnostic, "_score_arm", lambda model, tokenizer, row, cache, **kw:
        (result("A" if cache[0][1].item() == 1 else "B"), FORCED_CHOICE_PROTOCOL))
    diagnostic.run(SimpleNamespace(pilot=str(pilot), output=str(output), models=str(models),
                                   device="cpu", preflight_only=False))
    completed = [json.loads(line) for line in (output / "H1.7-to-H0.6.jsonl").read_text().splitlines()]
    assert len(completed) == 128
    for row in completed:
        assert [row["arms"][a]["correct"] for a in diagnostic.ARMS] == [True, False, True, False]
        assert all(r["prediction_matches"] and r["max_absolute_logprob_delta"] == 0
                   for r in row["replay"].values())
    assert json.loads((output / "complete.json").read_text())["pairs"] == 1
