import numpy as np
import json
import pytest

from report_dense_kv_ablation import bootstrap_indices, paired_interval
import report_dense_kv_ablation as reporting


def test_bootstrap_keeps_task_counts_and_question_pairing():
    tasks = np.array(["a", "a", "b", "b", "b"])
    indices = bootstrap_indices(tasks, iterations=200, seed=7)
    assert indices.shape == (200, 5)
    assert np.all(np.sum(tasks[indices] == "a", axis=1) == 2)
    assert np.array_equal(indices, bootstrap_indices(tasks, iterations=200, seed=7))
    assert paired_interval(np.ones(5), indices) == [100.0, 100.0]
    assert paired_interval(np.zeros(5), indices) == [0.0, 0.0]


def test_aggregate_bootstrap_clusters_repeated_questions_across_models():
    indices = bootstrap_indices(["task"] * 4, iterations=2000, seed=11)
    repeated = np.tile([1., 1., -1., -1.], (10, 1))
    assert paired_interval(repeated.mean(axis=0), indices) == paired_interval(repeated[0], indices)


def test_report_checks_artifacts_and_measures_known_value_harm(tmp_path, monkeypatch):
    artifacts = {}
    for source, target in reporting.TRAIN_EDGES:
        name = f"{source}-to-{target}"
        rows = []
        for index in range(128):
            arms = {}
            for arm, count in zip(reporting.ARMS, (128, 96, 128, 32)):
                prediction = "A" if index < count else "B"
                arms[arm] = dict(prediction=prediction, correct=prediction == "A",
                    candidate_logprobs={"A": -1., "B": -2.}, choice_kl_from_native=0., gold_choice_nll=1.)
            rows.append(dict(source=source, target=target, id=str(index), task=str(index % 4),
                gold="A", checkpoint_sha256="frozen", arms=arms,
                replay={arm: dict(prediction_matches=True, max_absolute_logprob_delta=0.)
                        for arm in ("native", "mapped")}))
        path = tmp_path / (name + ".jsonl")
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        artifacts[path.name] = reporting.digest(path)
        (tmp_path / (name + "-provenance.json")).write_text(json.dumps({"checkpoint_sha256": "frozen"}))
    (tmp_path / "complete.json").write_text(json.dumps(dict(pairs=10, examples_per_pair=128,
        artifacts_sha256=artifacts)))
    monkeypatch.setattr(reporting, "render", lambda *args: None)
    summary = reporting.report(tmp_path, tmp_path / "report")
    assert summary["value_minus_key_harm_pp"] == 75.
    assert summary["values_worse_directions"] == 10
    assert summary["arm_mean_accuracy_pct"] == dict(zip(reporting.ARMS, (100., 75., 100., 25.)))
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        reporting.load_verified(tmp_path)
