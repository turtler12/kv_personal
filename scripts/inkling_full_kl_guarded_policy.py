"""One prespecified NLL/margin-constrained full-vector followup; no parameter sweep."""

from __future__ import annotations

from kvt_vllm.inkling_transfer import digest
from scripts.inkling_full_kl_policy import SETTINGS as PRIOR

SETTINGS = {
    **PRIOR,
    "format": "inkling-full-kl-guarded-v1",
    "objective": "KL(teacher||student) + continuation NLL + teacher-top1 margin shortfall; equal weights",
    "margin": "relu(min(native top1-minus-runnerup margin,1nat) - student teacher-top1-minus-best-other margin)",
    "selection": "include zero; require tune KL, NLL, teacher-top1 disagreement and margin loss all <= zero; lowest joint objective, ties earlier",
    "fresh_validation": "six previously unused source groups; fixed before fitting; single locked baseline/candidate comparison",
    "exposed_excluded": "original six never qualify or select this followup",
    "public_requests_if_qualified": 0,
    "teacher_requests": 6,
    "reused_teacher_documents": 24,
    "preflight_requests": 0,
    "preflight": "reuse physical prior strict geometry+zero proof, unchanged forward/restore; new scalar objective CPU tested",
    "fresh_donor_requests": 6,
    "fresh_head_requests_at_most": 6,
    "excluded_requests": 0,
    "fresh_tribunal_student_requests": 12,
    "qualification": {
        **PRIOR["qualification"],
        "no_margin_regression": True,
        "fresh_independent_documents": 6,
        "public_promotion_authorized": False,
    },
}
SETTINGS_SHA = digest(SETTINGS)
KEYS = ("mean_kl", "continuation_nll", "top1_disagreement", "teacher_margin_shortfall")


def metrics(teacher, student, targets):
    import torch

    from kvt_vllm.inkling_full_kl_worker import full_metrics

    result = full_metrics(teacher, student, targets)
    if teacher.shape[1] < 2:
        raise ValueError("at least two vocabulary entries required")
    native = teacher.float().topk(2, dim=-1)
    native_class = teacher.float().argmax(-1)
    native_margin = (native.values[:, 0] - native.values[:, 1]).clamp(max=1.0)
    actual = student.float()
    top = actual.topk(2, dim=-1)
    other = torch.where(top.indices[:, 0] == native_class, top.values[:, 1], top.values[:, 0])
    selected = actual.gather(1, native_class[:, None]).squeeze(1)
    shortfall = (native_margin - (selected - other)).clamp(min=0)
    result.update(
        teacher_margin_shortfall=float(shortfall.mean()),
        row_teacher_margin_shortfall=shortfall.tolist(),
        row_continuation_nll=(
            -actual.log_softmax(-1).gather(1, torch.as_tensor(targets, device=actual.device)[:, None])
        )
        .flatten()
        .tolist(),
        teacher_top1=native_class.tolist(),
        student_top1=actual.argmax(-1).tolist(),
    )
    result["objective"] = objective(result)
    return result


def objective(score):
    return score["mean_kl"] + score["continuation_nll"] + score["teacher_margin_shortfall"]


def feasible(score, zero):
    return all(score[key] <= zero[key] for key in KEYS)


def qualified(zero, score):
    return feasible(score, zero) and zero["mean_kl"] - score["mean_kl"] > max(1e-6, 0.01 * zero["mean_kl"])
