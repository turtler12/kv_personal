"""Source-key RMS capture and restoration for the Qwen-to-Phi probe.

The complete experiment driver is added only after its prospective PLAN is
frozen.  These helpers define the model-facing boundary independently: capture
the exact input and output of every Qwen key RMSNorm, prove that the native
cache matches that output after RoPE removal, and restore only the discarded
per-token/head RMS magnitude while leaving values unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


class SourceRMSProbeError(RuntimeError):
    """The source-key capture or restoration contract changed."""


NRMSE_MAXIMUM = 0.002
MAXIMUM_ABSOLUTE_OVER_REFERENCE_RMS = 0.01
REFERENCE_RMS_FLOOR = 1e-8


@dataclass(slots=True)
class KeyNormCapture:
    """Transient tensors captured from one exact Qwen native prefix forward."""

    pre_key: Any
    post_key: Any
    gamma: Any
    epsilon: float


class KeyNormHooks:
    """Capture the Qwen per-head key RMSNorm boundary for one forward."""

    def __init__(
        self,
        torch: Any,
        *,
        layers: int = 36,
        kv_heads: int = 8,
        head_dim: int = 128,
    ) -> None:
        self.torch = torch
        self.layers = layers
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self._handles: list[Any] = []
        self._rows: dict[int, KeyNormCapture] = {}

    def install(self, model: Any) -> None:
        if self._handles or self._rows:
            raise SourceRMSProbeError("key-normalization hooks are not fresh")
        try:
            layers = tuple(model.model.layers)
        except (AttributeError, TypeError) as error:
            raise SourceRMSProbeError("Qwen decoder layer inventory is unavailable") from error
        if len(layers) != self.layers:
            raise SourceRMSProbeError("Qwen decoder layer count changed")

        for index, layer in enumerate(layers):
            try:
                normalization = layer.self_attn.k_norm
                weight = normalization.weight
                epsilon = float(normalization.variance_epsilon)
            except (AttributeError, TypeError, ValueError) as error:
                raise SourceRMSProbeError("Qwen key normalization contract changed") from error
            if tuple(weight.shape) != (self.head_dim,) or not math.isfinite(epsilon) or epsilon <= 0:
                raise SourceRMSProbeError("Qwen key normalization geometry changed")

            def capture(module: Any, args: tuple[Any, ...], output: Any, *, slot: int = index) -> None:
                if slot in self._rows or len(args) != 1:
                    raise SourceRMSProbeError("Qwen key normalization call count changed")
                pre = args[0]
                if (
                    not isinstance(pre, self.torch.Tensor)
                    or not isinstance(output, self.torch.Tensor)
                    or pre.shape != output.shape
                    or pre.ndim != 4
                    or int(pre.shape[0]) != 1
                    or tuple(pre.shape[2:]) != (self.kv_heads, self.head_dim)
                    or not bool(self.torch.isfinite(pre).all())
                    or not bool(self.torch.isfinite(output).all())
                ):
                    raise SourceRMSProbeError("Qwen key normalization tensor changed")
                self._rows[slot] = KeyNormCapture(
                    pre_key=pre[0].detach().cpu(),
                    post_key=output[0].detach().cpu(),
                    gamma=module.weight.detach().cpu(),
                    epsilon=float(module.variance_epsilon),
                )

            self._handles.append(normalization.register_forward_hook(capture))

    def finish(self) -> KeyNormCapture:
        self.close()
        if set(self._rows) != set(range(self.layers)):
            raise SourceRMSProbeError("Qwen key normalization capture is incomplete")
        ordered = [self._rows[index] for index in range(self.layers)]
        tokens = int(ordered[0].pre_key.shape[0])
        epsilon = ordered[0].epsilon
        if any(
            tuple(row.pre_key.shape) != (tokens, self.kv_heads, self.head_dim)
            or row.post_key.shape != row.pre_key.shape
            or tuple(row.gamma.shape) != (self.head_dim,)
            or row.epsilon != epsilon
            for row in ordered
        ):
            raise SourceRMSProbeError("Qwen key normalization capture geometry changed")
        return KeyNormCapture(
            pre_key=self.torch.stack([row.pre_key for row in ordered]),
            post_key=self.torch.stack([row.post_key for row in ordered]),
            gamma=self.torch.stack([row.gamma for row in ordered]),
            epsilon=epsilon,
        )

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def restore_source_rms(
    fresh_content: Any,
    saved_content: Any,
    captured: KeyNormCapture,
    torch: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """Restore Qwen key RMS magnitude and return treatment content plus proof.

    ``fresh_content`` and ``saved_content`` are de-RoPE packed content tensors
    ``[layers,tokens,K+V]``.  The key half is reshaped into native Qwen heads;
    its post-normalization values are multiplied by the captured RMS.  The
    value half is copied bit-for-bit.
    """

    if (
        not isinstance(fresh_content, torch.Tensor)
        or not isinstance(saved_content, torch.Tensor)
        or fresh_content.ndim != 3
        or fresh_content.shape != saved_content.shape
        or not bool(torch.isfinite(fresh_content).all())
        or not bool(torch.isfinite(saved_content).all())
    ):
        raise SourceRMSProbeError("source content geometry or finiteness changed")

    layers, tokens, width = map(int, fresh_content.shape)
    if (
        tuple(captured.pre_key.shape[:2]) != (layers, tokens)
        or captured.pre_key.shape != captured.post_key.shape
        or captured.pre_key.ndim != 4
        or int(captured.gamma.shape[0]) != layers
        or width != 2 * int(captured.pre_key.shape[2]) * int(captured.pre_key.shape[3])
    ):
        raise SourceRMSProbeError("captured key and packed source geometry differ")

    def errors(observed: Any, reference: Any, label: str) -> dict[str, Any]:
        if observed.shape != reference.shape or observed.ndim < 2:
            raise SourceRMSProbeError(f"{label} comparison geometry changed")
        delta = observed.float() - reference.float()
        axes = tuple(range(1, observed.ndim))
        reference_rms = reference.float().square().mean(dim=axes).sqrt().clamp_min(
            REFERENCE_RMS_FLOOR
        )
        nrmse = delta.square().mean(dim=axes).sqrt() / reference_rms
        maximum = delta.abs().reshape(observed.shape[0], -1).amax(dim=1) / reference_rms
        receipt = {
            "per_layer_nrmse": [float(value) for value in nrmse.tolist()],
            "per_layer_maximum_absolute_over_reference_rms": [
                float(value) for value in maximum.tolist()
            ],
            "maximum_nrmse": float(nrmse.max().item()),
            "maximum_absolute_over_reference_rms": float(maximum.max().item()),
        }
        if (
            receipt["maximum_nrmse"] > NRMSE_MAXIMUM
            or receipt["maximum_absolute_over_reference_rms"]
            > MAXIMUM_ABSOLUTE_OVER_REFERENCE_RMS
        ):
            raise SourceRMSProbeError(f"{label} exceeds the frozen reconstruction tolerances")
        return receipt

    key_width = width // 2
    heads, head_dim = map(int, captured.pre_key.shape[2:])
    fresh_key = fresh_content[..., :key_width].float().reshape(layers, tokens, heads, head_dim)
    saved_key = saved_content[..., :key_width].float().reshape(layers, tokens, heads, head_dim)
    parity = {
        "key": errors(fresh_key.cpu(), saved_key.cpu(), "fresh source K parity"),
        "value": errors(
            fresh_content[..., key_width:].cpu(),
            saved_content[..., key_width:].cpu(),
            "fresh source V parity",
        ),
    }
    post_key = errors(fresh_key.cpu(), captured.post_key, "de-RoPE post-key parity")

    pre = captured.pre_key.float()
    rms = torch.sqrt(pre.square().mean(dim=-1) + captured.epsilon)
    restored = saved_key.cpu() * rms.unsqueeze(-1)
    weighted_pre = pre * captured.gamma[:, None, None, :].float()
    restoration = errors(restored, weighted_pre, "source RMS restoration identity")

    treatment = saved_content.detach().clone()
    original_value = treatment[..., key_width:].clone()
    treatment[..., :key_width].copy_(
        restored.reshape(layers, tokens, key_width).to(treatment.device, treatment.dtype)
    )
    if not bool(torch.equal(treatment[..., key_width:], original_value)):
        raise AssertionError("source RMS restoration changed values")
    receipt = {
        "schema": "qwen-source-key-rms-restoration/v1",
        "layers": layers,
        "tokens": tokens,
        "kv_heads": heads,
        "head_dim": head_dim,
        "epsilon": captured.epsilon,
        "nrmse_maximum": NRMSE_MAXIMUM,
        "maximum_absolute_over_reference_rms": MAXIMUM_ABSOLUTE_OVER_REFERENCE_RMS,
        "reference_rms_floor": REFERENCE_RMS_FLOOR,
        "fresh_capture_parity": parity,
        "post_key_parity": post_key,
        "restoration_identity": restoration,
        "values_unchanged": True,
        "finite": bool(torch.isfinite(treatment).all()) and bool(torch.isfinite(rms).all()),
    }
    if receipt["finite"] is not True:
        raise SourceRMSProbeError("source RMS treatment is nonfinite")
    return treatment, rms, receipt


__all__ = [
    "KeyNormCapture",
    "KeyNormHooks",
    "MAXIMUM_ABSOLUTE_OVER_REFERENCE_RMS",
    "NRMSE_MAXIMUM",
    "REFERENCE_RMS_FLOOR",
    "SourceRMSProbeError",
    "restore_source_rms",
]
