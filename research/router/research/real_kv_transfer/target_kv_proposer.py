"""Gated target-KV conditioning for a frozen Qwen3-0.6B draft model.

Tensor contract (all tensors are batch first):

* ``draft_hidden``: ``[B, T, 1024]`` final draft hidden states.
* ``target_kv``: ``[B, L, 2, H_kv, S, D_h]`` inverse-RoPE keys (index 0)
  and values (index 1) from the selected, pinned target layers. ``H_kv*D_h``
  must equal ``target_kv_width`` (1024 for Qwen3-32B).
* ``kv_mask`` (optional): bool ``[B, S]``, true where target cache tokens exist.
* output: ``[B, T, 1024]``. At initialization it is bit-identical to
  ``draft_hidden`` because the residual gate is exactly zero.
* student/teacher logits for the objective: ``[B, K, V]`` with optional bool
  ``[B, K]`` block mask.

Only this adapter and its scalar gate are trainable. The draft and target models
remain frozen and can live on separate H100s during capture/training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

FORMAT_VERSION = 1


@dataclass(frozen=True, slots=True)
class TargetKVProposerConfig:
    """Geometry for the first-stage approximately 5M parameter adapter."""

    draft_hidden_size: int = 1024
    target_kv_width: int = 1024
    attention_size: int = 768
    num_attention_heads: int = 6
    selected_target_layers: tuple[int, ...] = (8, 16, 24, 32, 40, 48, 56, 63)
    gate_init: float = 0.0

    def __post_init__(self) -> None:
        if self.attention_size % self.num_attention_heads:
            raise ValueError("attention_size must be divisible by num_attention_heads")
        if not self.selected_target_layers:
            raise ValueError("at least one target layer must be selected")
        if min(self.draft_hidden_size, self.target_kv_width, self.attention_size) <= 0:
            raise ValueError("all widths must be positive")


class GatedTargetKVCrossAttention(nn.Module):
    """Fuse selected target layers and cross-attend from frozen draft features.

    Default trainable count is 4,723,729 parameters, intentionally near 5M.
    Layer logits start uniformly and the scalar tanh gate starts at zero.
    """

    def __init__(self, config: TargetKVProposerConfig = TargetKVProposerConfig()) -> None:
        super().__init__()
        self.config = config
        a, d, k = config.attention_size, config.draft_hidden_size, config.target_kv_width
        self.query_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.q_proj = nn.Linear(d, a, bias=False)
        # Both projections see fused K and V. This is the selected-target-KV
        # fusion adapter, rather than two independent cache projections.
        self.k_proj = nn.Linear(2 * k, a, bias=False)
        self.v_proj = nn.Linear(2 * k, a, bias=False)
        self.out_proj = nn.Linear(a, d, bias=False)
        self.layer_logits = nn.Parameter(torch.zeros(len(config.selected_target_layers)))
        self.gate = nn.Parameter(torch.tensor(float(config.gate_init)))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # Stable small random branch plus an exactly-zero residual gate. Unlike a
        # zero output projection, this gives the gate a gradient on step one.
        for module in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.layer_logits)

    @property
    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, draft_hidden: Tensor, target_kv: Tensor, kv_mask: Tensor | None = None) -> Tensor:
        self._validate(draft_hidden, target_kv, kv_mask)
        # [B,L,2,H,S,Dh] -> independently fused [B,H,S,Dh] key and value.
        weights = self.layer_logits.softmax(dim=0).to(dtype=target_kv.dtype)
        fused = torch.einsum("l,blqhsd->bqhsd", weights, target_kv)
        keys = fused[:, 0].transpose(1, 2).flatten(2)    # [B,S,H*Dh]
        values = fused[:, 1].transpose(1, 2).flatten(2)
        fused_kv = torch.cat((keys, values), dim=-1)
        b, t, _ = draft_hidden.shape
        s = keys.shape[1]
        heads = self.config.num_attention_heads
        head_dim = self.config.attention_size // heads
        q = self.q_proj(self.query_norm(draft_hidden)).view(b, t, heads, head_dim).transpose(1, 2)
        k = self.k_proj(fused_kv).view(b, s, heads, head_dim).transpose(1, 2)
        v = self.v_proj(fused_kv).view(b, s, heads, head_dim).transpose(1, 2)
        attention_mask = None
        if kv_mask is not None:
            attention_mask = kv_mask[:, None, None, :]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        delta = self.out_proj(attended.transpose(1, 2).reshape(b, t, -1))
        return draft_hidden + self.gate.tanh() * delta

    def _validate(self, hidden: Tensor, kv: Tensor, mask: Tensor | None) -> None:
        if hidden.ndim != 3 or hidden.shape[-1] != self.config.draft_hidden_size:
            raise ValueError(f"draft_hidden must be [B,T,{self.config.draft_hidden_size}]")
        if kv.ndim != 6 or kv.shape[2] != 2:
            raise ValueError("target_kv must be [B,L,2,H_kv,S,D_h]")
        if kv.shape[0] != hidden.shape[0] or kv.shape[1] != len(self.config.selected_target_layers):
            raise ValueError("target_kv batch/layer dimensions do not match the configured contract")
        if kv.shape[3] * kv.shape[5] != self.config.target_kv_width:
            raise ValueError("target_kv H_kv*D_h does not equal target_kv_width")
        if mask is not None and (mask.dtype != torch.bool or mask.shape != (kv.shape[0], kv.shape[4])):
            raise ValueError("kv_mask must be bool [B,S]")


def blockwise_teacher_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    *,
    block_mask: Tensor | None = None,
    temperature: float = 1.0,
    kl_weight: float = 1.0,
    top1_weight: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Teacher KL plus teacher-argmax CE over all valid tokens in a draft block."""
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 3:
        raise ValueError("student_logits and teacher_logits must have equal [B,K,V] shape")
    if temperature <= 0 or min(kl_weight, top1_weight) < 0:
        raise ValueError("temperature must be positive and loss weights non-negative")
    if block_mask is None:
        block_mask = torch.ones(student_logits.shape[:2], dtype=torch.bool, device=student_logits.device)
    if block_mask.dtype != torch.bool or block_mask.shape != student_logits.shape[:2]:
        raise ValueError("block_mask must be bool [B,K]")
    if not block_mask.any():
        raise ValueError("block_mask selects no tokens")
    t = temperature
    teacher_prob = F.softmax(teacher_logits.detach() / t, dim=-1)
    token_kl = F.kl_div(F.log_softmax(student_logits / t, dim=-1), teacher_prob, reduction="none").sum(-1) * t * t
    labels = teacher_logits.detach().argmax(-1)
    token_ce = F.cross_entropy(student_logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
    select = block_mask.to(student_logits.dtype)
    denom = select.sum()
    kl = (token_kl * select).sum() / denom
    top1 = (token_ce * select).sum() / denom
    agreement = ((student_logits.argmax(-1) == labels) & block_mask).sum().to(student_logits.dtype) / denom
    total = kl_weight * kl + top1_weight * top1
    return total, {"loss": total.detach(), "teacher_kl": kl.detach(), "top1_ce": top1.detach(), "top1_agreement": agreement.detach()}


def load_selected_target_kv(cache_dir: str | Path, selected_layers: Sequence[int], *, device: str = "cpu") -> Tensor:
    """Load inverse-RoPE pinned safetensors through the existing capture loader.

    Returns ``[1,L,2,H,S,Dh]`` and fails closed when layer geometry differs.
    """
    from .cache_capture import load_cache_safetensors

    layers = load_cache_safetensors(cache_dir, expected_layers=max(selected_layers) + 1, device=device)
    chosen = [torch.stack((layers[i].keys, layers[i].values), dim=1) for i in selected_layers]
    # Existing tensors are [B,H,S,Dh]. Stack selected layer after B.
    return torch.stack(chosen, dim=1)


def save_proposer_checkpoint(path: str | Path, model: GatedTargetKVCrossAttention, *, metadata: Mapping[str, Any]) -> None:
    """Save weights with enough immutable provenance to reject accidental reuse."""
    required = {"draft_model_id", "draft_revision", "target_model_id", "target_revision", "capture_manifest_hash", "data_manifest_hash"}
    missing = sorted(required - metadata.keys())
    if missing:
        raise ValueError(f"checkpoint metadata missing: {', '.join(missing)}")
    payload = {
        "format_version": FORMAT_VERSION,
        "adapter": "gated_target_kv_cross_attention",
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
        "metadata": dict(metadata),
        "environment": {"torch": torch.__version__, "python": platform.python_version()},
    }
    torch.save(payload, Path(path))


def load_proposer_checkpoint(path: str | Path, *, map_location: str = "cpu") -> tuple[GatedTargetKVCrossAttention, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported proposer checkpoint format")
    config_data = dict(payload["config"])
    config_data["selected_target_layers"] = tuple(config_data["selected_target_layers"])
    model = GatedTargetKVCrossAttention(TargetKVProposerConfig(**config_data))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model, dict(payload["metadata"])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_capture_manifest(path: Path) -> None:
    manifest = json.loads(path.read_text())
    spec = manifest.get("spec", manifest)
    if spec.get("rope_stripped") is not True:
        raise ValueError("capture manifest must record rope_stripped=true")


def _load_bundle(path: Path, device: torch.device) -> dict[str, Tensor]:
    raw = torch.load(path, map_location=device, weights_only=True)
    required = {"draft_hidden", "target_kv", "teacher_logits"}
    if not isinstance(raw, dict) or not required <= raw.keys():
        raise ValueError(f"bundle must contain {sorted(required)}")
    return {str(k): v for k, v in raw.items() if isinstance(v, Tensor)}


def cli(argv: Sequence[str] | None = None) -> int:
    """Small deterministic train/eval CLI for pinned tensor captures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval"))
    parser.add_argument("--bundle", type=Path, required=True, help="Pinned .pt with draft_hidden, target_kv, teacher_logits")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--assistant-model", default="Qwen/Qwen3-0.6B", help="Pinned HF ID or local path providing frozen lm_head")
    parser.add_argument("--assistant-revision", default="main")
    parser.add_argument("--target-model", default="Qwen/Qwen3-32B")
    parser.add_argument("--target-revision", default="main")
    parser.add_argument("--capture-manifest", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--selected-layers", default="8,16,24,32,40,48,56,63")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    bundle = _load_bundle(args.bundle, device)
    selected_layers = tuple(int(item) for item in args.selected_layers.split(","))
    _validate_capture_manifest(args.capture_manifest)
    if args.mode == "train":
        config = TargetKVProposerConfig(selected_target_layers=selected_layers)
        adapter = GatedTargetKVCrossAttention(config).to(device)
    else:
        adapter, _ = load_proposer_checkpoint(args.checkpoint, map_location=str(device))
        adapter.to(device)
    # A tiny bundled head permits offline CPU smoke tests. Real runs load the
    # pinned assistant's frozen tied head instead of copying it into artifacts.
    if "lm_head_weight" in bundle:
        lm_head = nn.Linear(bundle["lm_head_weight"].shape[1], bundle["lm_head_weight"].shape[0], bias=False, device=device, dtype=bundle["lm_head_weight"].dtype)
        lm_head.weight.data.copy_(bundle["lm_head_weight"])
    else:
        from transformers import AutoModelForCausalLM  # type: ignore
        draft = AutoModelForCausalLM.from_pretrained(args.assistant_model, revision=args.assistant_revision, torch_dtype=bundle["draft_hidden"].dtype).to(device)
        lm_head = draft.get_output_embeddings()
    lm_head.requires_grad_(False)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr)
    adapter.train(args.mode == "train")
    metrics: dict[str, Tensor] = {}
    iterations = args.steps if args.mode == "train" else 1
    for _ in range(iterations):
        logits = lm_head(adapter(bundle["draft_hidden"], bundle["target_kv"], bundle.get("kv_mask")))
        loss, metrics = blockwise_teacher_loss(logits, bundle["teacher_logits"], block_mask=bundle.get("block_mask"))
        if args.mode == "train":
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    if args.mode == "train":
        save_proposer_checkpoint(args.checkpoint, adapter, metadata={
            "draft_model_id": args.assistant_model, "draft_revision": args.assistant_revision,
            "target_model_id": args.target_model, "target_revision": args.target_revision,
            "capture_manifest_hash": _sha256(args.capture_manifest), "data_manifest_hash": _sha256(args.data_manifest),
            "bundle_sha256": _sha256(args.bundle), "objective": "blockwise_teacher_kl_plus_teacher_top1_ce",
            "selected_target_layers": list(selected_layers),
        })
    print(json.dumps({k: float(v.cpu()) for k, v in metrics.items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
