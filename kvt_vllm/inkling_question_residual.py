"""Question-conditioned affine residuals for genuine Mini-to-Small K/V maps.

The frozen ridge and source/receiver token selection remain inputs. This module
changes only the learned correction to the32 virtual global rows. For a fixed
question summary it is affine in the actual pooled Mini features.
"""

from __future__ import annotations

import torch
from torch import nn

FORMAT = "inkling-question-conditioned-affine-kv-v1"


class QuestionAffine(nn.Module):
    def __init__(self, features, question_features, outputs, *, rank=16):
        super().__init__()
        if min(features, question_features, outputs, rank) <= 0:
            raise ValueError("positive feature dimensions required")
        self.register_buffer("feature_mean", torch.zeros(features))
        self.register_buffer("feature_inv_std", torch.ones(features))
        self.register_buffer("question_mean", torch.zeros(question_features))
        self.register_buffer("question_inv_std", torch.ones(question_features))
        self.source = nn.Parameter(torch.randn(features, rank) * features**-0.5)
        self.question = nn.Parameter(torch.randn(question_features, rank) * question_features**-0.5)
        self.output = nn.Parameter(torch.zeros(rank, outputs))
        self.bias = nn.Parameter(torch.zeros(outputs))

    @torch.no_grad()
    def set_normalization(self, features, questions):
        """Use fit documents only; the caller owns and records the frozen split."""
        for name, value in [("feature", features), ("question", questions)]:
            value = value.float().flatten(0, -2)
            if value.shape[-1] != getattr(self, name + "_mean").numel() or not torch.isfinite(value).all():
                raise ValueError("normalization feature shape/nonfinite data")
            getattr(self, name + "_mean").copy_(value.mean(0))
            getattr(self, name + "_inv_std").copy_(value.var(0, unbiased=False).clamp_min(1e-4).rsqrt())

    def forward(self, features, questions, baseline):
        if features.ndim != 3 or questions.ndim != 2 or baseline.shape != (*features.shape[:2], self.output.shape[1]):
            raise ValueError("expected batch,slot,feature and batch,question arrays")
        if features.shape[-1] != self.source.shape[0] or questions.shape != (len(features), self.question.shape[0]):
            raise ValueError("source/question feature dimensions differ")
        q = ((questions.float() - self.question_mean) * self.question_inv_std) @ self.question
        x = ((features.float() - self.feature_mean) * self.feature_inv_std) @ self.source
        residual = (x * (1 + q.tanh())[:, None] + q[:, None]) @ self.output + self.bias
        return baseline.float() + residual

    def affine(self, questions):
        """Return delta W,b for parity audits or fused deployment; no source re-run."""
        q = ((questions.float() - self.question_mean) * self.question_inv_std) @ self.question
        weight = torch.einsum("fr,br,ro->bfo", self.feature_inv_std[:, None] * self.source, 1 + q.tanh(), self.output)
        bias = q @ self.output + self.bias - torch.einsum("f,bfo->bo", self.feature_mean, weight)
        return weight, bias


def question_summary(token_features, question_span, observed_tokens):
    start, stop = question_span
    if token_features.ndim != 2 or not 0 <= start < stop <= observed_tokens <= len(token_features):
        raise ValueError("question summary must contain only genuinely observed donor positions")
    return token_features[start:stop].float().mean(0)


def attention_readout_loss(student_q, virtual_k, virtual_v, evidence_k, evidence_v, bias, sinks, native_readout):
    """Differentiable local surrogate with actual student queries/evidence fixed.

    The target is the actual native kernel output at aligned original suffix tokens.
    It is not sampled-key reconstruction, answer accuracy, or full-model logit KL.
    """
    if virtual_k.shape != virtual_v.shape or evidence_k.shape != evidence_v.shape:
        raise ValueError("paired K/V geometries differ")
    key = torch.cat((virtual_k, evidence_k.detach()), dim=1).float()
    value = torch.cat((virtual_v, evidence_v.detach()), dim=1).float()
    q = student_q.detach().float()
    if q.shape != native_readout.shape or q.shape[0] != key.shape[0] or q.shape[2:] != key.shape[2:]:
        raise ValueError("aligned native/student query and KV-head geometry required")
    logits = torch.einsum("bqhd,bkhd->bhqk", q, key) * q.shape[-1] ** -0.5 + bias.detach()
    sink = sinks.detach().permute(0, 2, 1).unsqueeze(-1).float()
    prob = torch.cat((logits, sink), dim=-1).softmax(-1)[..., :-1]
    output = torch.einsum("bhqk,bkhd->bqhd", prob, value)
    error = (output - native_readout.detach().float()).square().flatten(1).mean(1)
    scale = native_readout.detach().float().square().flatten(1).mean(1).clamp_min(1e-5)
    return (error / scale).mean(), output
