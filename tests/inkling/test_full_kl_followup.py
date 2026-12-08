import pytest
import torch

from scripts.inkling_full_kl_followup_audit import feasible as prior_feasible
from scripts.inkling_full_kl_guarded_policy import feasible, metrics, objective, qualified


def test_true_teacher_margin_and_nll_independent_of_kl():
    teacher = torch.tensor([[4.0, 1.0, -2.0], [0.0, 2.0, 1.0]])
    student = torch.tensor([[1.0, 2.0, -2.0], [0.0, 2.0, 1.0]])
    result = metrics(teacher, student, [0, 2])
    assert result["teacher_margin_shortfall"] == 1.0  # (1 - (-1)) / 2
    assert result["teacher_top1"] == [0, 1]
    assert result["student_top1"] == [1, 1]
    assert result["top1_disagreement"] == 0.5
    assert result["continuation_nll"] == pytest.approx(
        torch.nn.functional.cross_entropy(student, torch.tensor([0, 2])).item()
    )
    assert result["objective"] == objective(result)


def test_identity_zero_margin_but_real_continuation_nll():
    logits = torch.tensor([[4.0, 1.0, -2.0], [0.0, 2.0, 1.0]])
    result = metrics(logits, logits.clone(), [0, 2])
    assert result["teacher_margin_shortfall"] == result["mean_kl"] == 0
    assert result["continuation_nll"] > 0


def test_zero_kept_on_nll_or_top1_regression():
    baseline = dict(mean_kl=0.06, continuation_nll=0.7, top1_disagreement=0.05, teacher_margin_shortfall=0.02)
    better_kl = dict(baseline, mean_kl=0.05, continuation_nll=0.71)
    assert not feasible(better_kl, baseline)
    assert not qualified(baseline, better_kl)
    assert not prior_feasible(better_kl, baseline)
    assert feasible(baseline, baseline)
    assert not qualified(baseline, baseline)
    assert qualified(baseline, dict(baseline, mean_kl=0.05))
    assert not qualified(baseline, dict(baseline, mean_kl=0.05, teacher_margin_shortfall=0.03))


def test_fit_keeps_zero_when_every_checkpoint_has_nll_regression(tmp_path):
    from kvt_vllm import inkling_full_kl_guarded as runtime

    experiment = object.__new__(runtime.GuardedExperiment)
    experiment.root = tmp_path
    experiment.plan = {"declaration": {"split": {"fit": list(range(18)), "tune": list(range(18, 24))}}}
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter/index.json").write_text("{}")
    calls = []
    baseline = dict(mean_kl=0.06, continuation_nll=0.7, top1_disagreement=0.05, teacher_margin_shortfall=0.02)

    def evaluate(uids, theta, label):
        calls.append((uids, label))
        value = baseline if label == "guarded-tune0" else dict(baseline, mean_kl=0.05, continuation_nll=0.71)
        return dict(value, objective=objective(value))

    experiment.evaluate = evaluate
    experiment.training()
    import json

    locked = json.loads((tmp_path / "locked-coefficients.json").read_text())
    assert locked["selected_step"] == 0
    assert locked["coefficients"] == [0.0] * 16
    assert not json.loads((tmp_path / "tune-verdict.json").read_text())["passed"]
    assert sum(len(uids) for uids, _ in calls) == 240
    assert all(set(uids) <= set(range(24)) for uids, _ in calls)


def test_new_worker_and_original_have_same_forward_projection_geometry():
    import inspect

    from kvt_vllm.inkling_full_kl_guarded_worker import GuardedKLWorker
    from kvt_vllm.inkling_full_kl_worker import FullKLWorker

    assert inspect.getsource(FullKLWorker.inkling_full_kl_begin) == inspect.getsource(
        GuardedKLWorker.inkling_full_kl_begin
    )


def test_supervisor_targets_only_new_module_and_donor_revision():
    from scripts.inkling_full_kl_guarded_run import command

    config = {
        key: "/" + key
        for key in (
            "root",
            "code",
            "basis",
            "prior",
            "linked",
            "checkpoint",
            "models",
            "engine_config",
            "kernel_cache",
            "previous",
            "tribunal",
        )
    }
    config.update(image="pinned-image", small_revision="small-pin", mini_revision="mini-pin")
    donor = command(config, "fresh-donor", True)
    assert donor[donor.index("--entrypoint") + 1] == "python3"
    assert donor[donor.index("-m") + 1] == "kvt_vllm.inkling_full_kl_guarded"
    assert donor[donor.index("--revision") + 1] == "mini-pin"
    assert "/previous:/previous:ro" in donor
    cpu = command(config, "fresh-map", False)
    assert "--gpus" not in cpu
    assert "--runtime=runc" in cpu


def test_teacher_ties_follow_argmax_class_not_topk_tie_order():
    teacher = torch.ones(1, 8)
    student = torch.tensor([[0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    result = metrics(teacher, student, [0])
    assert result["teacher_top1"] == [0]
    assert result["teacher_margin_shortfall"] == 2.0
    assert result["top1_disagreement"] == 1.0


def test_pre_gpu_recovery_rejects_any_prior_fit_intent(tmp_path):
    from scripts.inkling_full_kl_guarded_run import predecessor_receipt

    (tmp_path / "fit-intent.json").write_text("{}")
    with pytest.raises(ValueError, match="predecessor model work"):
        predecessor_receipt({"predecessor": str(tmp_path)})
