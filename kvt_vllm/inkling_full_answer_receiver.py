"""Native Transformers Inkling2 cache gradients and full-vocabulary answer KL.

This module uses the real frozen receiver forward. The packed vLLM checkpoint
needs a separately verified differentiable loader before it can be trained here.
The native HF bridge supports a multi-device model through per-layer state moves.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.inkling_state_bridge import _copy, export_state, logical_visits, restore_state


def forward_kl(student, teacher, *, row_chunk=32):
    """Mean KL(teacher || student), using every vocabulary coordinate in FP32."""
    if student.ndim != 2 or teacher.shape != student.shape or not len(student) or row_chunk < 1:
        raise ValueError("full answer KL requires matching nonempty [tokens, vocabulary] logits")
    if not torch.isfinite(student).all() or not torch.isfinite(teacher).all():
        raise ValueError("nonfinite teacher or student logits")
    loss = student.new_zeros((), dtype=torch.float32)
    for start in range(0, len(student), row_chunk):
        stop = min(start + row_chunk, len(student))
        native = teacher[start:stop].detach().to(student.device, torch.float32)
        native_logp = F.log_softmax(native, dim=-1)
        mapped_logp = F.log_softmax(student[start:stop].float(), dim=-1)
        loss = loss + (native_logp.exp() * (native_logp - mapped_logp)).sum()
    return loss / len(student)


class NativeAnswerReceiver:
    """Frozen native HF Inkling2 with differentiable replacement of global K/V."""

    def __init__(self, model, *, prefill_chunk_size=256):
        self.model = model.eval().requires_grad_(False)
        self.config = model.config.get_text_config()
        if self.config.model_type != "inkling2_text":
            raise ValueError("the target receiver must be native Inkling2 Small")
        self.visits = logical_visits(self.config)
        self.globals = tuple(i for i, _ in self.visits if self.config.layer_types[i] == "hybrid")
        self.layers = model.model.layers
        self.device = model.get_input_embeddings().weight.device
        if prefill_chunk_size < 1:
            raise ValueError("prefill chunk size must be positive")
        self.prefill_chunk_size = prefill_chunk_size
        if self.device.type == "meta":
            raise ValueError("receiver embeddings are not materialized")

    def capture(self, prefix_ids):
        if not prefix_ids:
            raise ValueError("a nonempty prefix is required")
        cache = None
        with torch.no_grad():
            for start in range(0, len(prefix_ids), self.prefill_chunk_size):
                ids = torch.tensor([prefix_ids[start:start + self.prefill_chunk_size]], device=self.device, dtype=torch.long)
                result = self.model.model(ids, cache=cache, use_cache=True)
                cache = result.cache
        return export_state(cache, self.config)

    def globals_from(self, snapshot, *, device):
        banks = []
        for visit in self.globals:
            state = snapshot["layers"][visit]["attributes"]
            banks.append(torch.stack([state[name][0].transpose(0, 1) for name in ("keys", "values")], dim=1))
        return torch.stack(banks).to(device)

    def restored(self, snapshot, global_kv=None):
        cache = restore_state(snapshot, self.config)
        for visit, layer in enumerate(cache.layers):
            device = next(self.layers[visit].parameters()).device
            if device.type == "meta":
                raise ValueError("receiver layers must be resident for cache-gradient training")
            layer.__dict__.update(_copy(vars(layer), device))
        if global_kv is not None:
            if global_kv.ndim != 5 or global_kv.shape[0] != len(self.globals) or global_kv.shape[2] != 2:
                raise ValueError("expected global K/V [global layer, tokens, 2, heads, width]")
            for bank, visit in enumerate(self.globals):
                layer = cache.layers[visit]
                for slot, name in enumerate(("keys", "values")):
                    expected = getattr(layer, name)
                    value = global_kv[bank, :, slot].transpose(0, 1).unsqueeze(0)
                    if value.shape != expected.shape:
                        raise ValueError("mapped global state geometry differs from native cache")
                    # Assignment and .to preserve the mapper autograd edge.
                    setattr(layer, name, value.to(device=expected.device, dtype=expected.dtype))
        return cache

    def logits(self, snapshot, suffix_ids, *, global_kv=None, logits_to_keep=0):
        if not suffix_ids:
            raise ValueError("the native suffix must contain at least one token")
        cache = self.restored(snapshot, global_kv)
        ids = torch.tensor([suffix_ids], device=self.device, dtype=torch.long)
        length = snapshot["prefix_length"]
        mask = torch.ones(1, length + len(suffix_ids), device=self.device, dtype=torch.long)
        positions = torch.arange(length, length + len(suffix_ids), device=self.device).unsqueeze(0)
        output = self.model(ids, cache=cache, attention_mask=mask, position_ids=positions, use_cache=True,
                            logits_to_keep=logits_to_keep)
        return output.logits[0]

    @torch.no_grad()
    def generate(self, snapshot, suffix_ids, *, global_kv=None, max_new_tokens=128, eos_token_ids=()):
        """Greedy native continuation; only initial global cache differs across routes."""
        if not suffix_ids or max_new_tokens < 1:
            raise ValueError("generation needs a suffix and positive answer budget")
        cache = self.restored(snapshot, global_kv)
        length, generated = snapshot["prefix_length"], []
        pending = list(suffix_ids)
        for _ in range(max_new_tokens):
            ids = torch.tensor([pending], device=self.device, dtype=torch.long)
            positions = torch.arange(length, length + len(pending), device=self.device).unsqueeze(0)
            mask = torch.ones(1, length + len(pending), device=self.device, dtype=torch.long)
            result = self.model(ids, cache=cache, attention_mask=mask, position_ids=positions,
                                use_cache=True, logits_to_keep=1)
            token = int(result.logits[0, -1].argmax())
            generated.append(token)
            if token in eos_token_ids:
                break
            cache, length, pending = result.cache, length + len(pending), [token]
        return generated

    @torch.no_grad()
    def parity_canary(self, prefix_ids, suffix_ids, *, max_direct_tokens=128, atol=0.05, rtol=0.01):
        """Bounded real-model split/direct check, including chunked prefill.

        This establishes same-model cache arithmetic only; release-checkpoint
        serving parity and downstream quality remain separate measured gates.
        """
        if not prefix_ids or not suffix_ids or len(prefix_ids) + len(suffix_ids) > max_direct_tokens:
            raise ValueError("native direct parity canary exceeds its bounded token budget")
        ids = torch.tensor([list(prefix_ids) + list(suffix_ids)], device=self.device, dtype=torch.long)
        direct = self.model(ids, use_cache=True, logits_to_keep=len(suffix_ids)).logits[0]
        chunk = self.prefill_chunk_size
        try:
            self.prefill_chunk_size = min(chunk, max(1, len(prefix_ids) // 2))
            split = self.logits(self.capture(prefix_ids), suffix_ids)
        finally:
            self.prefill_chunk_size = chunk
        torch.testing.assert_close(split, direct, atol=atol, rtol=rtol)
        return dict(tokens=len(prefix_ids) + len(suffix_ids), max_absolute_error=float((split.float() - direct.float()).abs().max()),
                    kl=float(forward_kl(split, direct)), argmax_agreement=float((split.argmax(-1) == direct.argmax(-1)).float().mean()))


def prepare_example(receiver, *, uid, original_prefix_ids, compact_prefix_ids, suffix_ids,
                    answer_start, answer_ids, features, head):
    """Capture native teacher logits and compact state using one frozen HF model.

    suffix_ids[answer_start] is the token that predicts answer_ids[0]. Following
    suffix rows are teacher-forced answer tokens. The feature capture must use
    only the original prefix and the frozen Mini projection.
    """
    if not 0 <= answer_start < len(suffix_ids) or len(suffix_ids) - answer_start != len(answer_ids):
        raise ValueError("answer span must cover the suffix's final predictive rows")
    if list(suffix_ids[answer_start + 1:]) != list(answer_ids[:-1]):
        raise ValueError("suffix must teacher-force the same native answer")
    if not 0 < head < len(compact_prefix_ids) or features.shape != (len(compact_prefix_ids), 128):
        raise ValueError("compact features and native opening do not match token positions")
    native = receiver.capture(original_prefix_ids)
    with torch.no_grad():
        teacher = receiver.logits(native, suffix_ids, logits_to_keep=len(answer_ids)).detach().cpu()
    compact = receiver.capture(compact_prefix_ids)
    return dict(uid=uid, prefix_snapshot=compact, features=features.detach().cpu(), head=head,
                suffix_ids=list(suffix_ids), answer_start=answer_start, answer_ids=list(answer_ids),
                teacher_logits=teacher, original_prefix_ids=list(original_prefix_ids),
                compact_prefix_ids=list(compact_prefix_ids))


def load_receiver(path, *, revision=None, device_map=None, devices=None, expert_storage="cpu", prefill_chunk_size=256):
    """Load native HF Small, retaining released packed experts when present."""
    from transformers import AutoConfig
    from transformers.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM

    config = AutoConfig.from_pretrained(path, revision=revision)
    if getattr(config, "quantization_config", None):
        from kvt_vllm.inkling_full_answer_packed import load_packed_receiver

        if not Path(path).is_dir():
            raise ValueError("packed training requires a locally pinned checkpoint directory")
        if devices is None:
            if device_map == "auto":
                devices = tuple(f"cuda:{i}" for i in range(torch.cuda.device_count()))
            elif device_map in (None, "cpu"):
                devices = ("cpu",)
            else:
                raise ValueError("packed receiver needs explicit devices or device_map=auto/cpu")
        if not devices:
            raise RuntimeError("no receiver devices are available")
        model = load_packed_receiver(path, devices=tuple(devices), expert_storage=expert_storage)
        return NativeAnswerReceiver(model, prefill_chunk_size=prefill_chunk_size)
    text = config.get_text_config()
    model = Inkling2ForCausalLM.from_pretrained(
        Path(path) if Path(path).exists() else path, revision=revision, config=text,
        dtype=torch.bfloat16, device_map=device_map, attn_implementation="eager",
    )
    return NativeAnswerReceiver(model, prefill_chunk_size=prefill_chunk_size)
