"""Autoregressive Qwen draft backend conditioned on an exact target KV mirror."""
from __future__ import annotations

from typing import Any, Sequence

from .cache_adapter import to_legacy_cache
from .modeling import QwenRotaryAdapter
from .qwen3_speculative_greedy_benchmark import DecodeState, HfGreedyBackend, ProposalBatch
from .target_kv_proposer import GatedTargetKVCrossAttention


def score_candidate_tokens(lm_head: Any, hidden: Any, token_ids: Any) -> Any:
    """Apply a tied linear LM head only to selected vocabulary rows."""
    weights = lm_head.weight.index_select(0, token_ids).to(hidden.dtype)
    logits = hidden[:, -1, :] @ weights.transpose(0, 1)
    bias = getattr(lm_head, "bias", None)
    if bias is not None:
        logits = logits + bias.index_select(0, token_ids).to(logits.dtype)
    return logits


def update_target_kv_mirror(
    cache: Any,
    *,
    selected_layers: Sequence[int],
    rope: Any,
    existing: Any | None,
    torch: Any,
    device: str,
    dtype: Any,
    window: int | None = None,
) -> Any:
    """Incrementally mirror selected exact-target KV in inverse-RoPE space.

    Returned geometry is ``[B,L,2,H,S,D]``. A shorter authoritative cache
    truncates the mirror, while newly committed positions alone are transferred.
    With a finite window, the latest positions are rebuilt because a rolling
    mirror cannot infer the absolute offset from tensor shape alone.
    """
    layers = to_legacy_cache(cache)
    if not selected_layers or max(selected_layers) >= len(layers):
        raise ValueError("selected target layer is outside the exact cache")
    target_length = int(layers[selected_layers[0]][0].shape[2])
    if window is not None:
        if window <= 0:
            raise ValueError("window must be positive when specified")
        start = max(0, target_length - window)
        positions = torch.arange(
            start, target_length, device=layers[selected_layers[0]][0].device, dtype=torch.long
        )
        selected = []
        for layer_index in selected_layers:
            keys, values = layers[layer_index]
            keys = rope.strip_keys(keys[:, :, start:target_length, :], positions, layer_index)
            keys = keys.to(device=device, dtype=dtype)
            values = values[:, :, start:target_length, :].to(device=device, dtype=dtype)
            selected.append(torch.stack((keys, values), dim=1))
        return torch.stack(selected, dim=1)
    mirrored_length = 0 if existing is None else int(existing.shape[4])
    if existing is not None and mirrored_length > target_length:
        existing = existing[:, :, :, :, :target_length, :]
        mirrored_length = target_length
    if mirrored_length == target_length:
        return existing

    positions = torch.arange(
        mirrored_length, target_length, device=layers[selected_layers[0]][0].device, dtype=torch.long
    )
    appended = []
    for layer_index in selected_layers:
        keys, values = layers[layer_index]
        keys = rope.strip_keys(keys[:, :, mirrored_length:target_length, :], positions, layer_index)
        keys = keys.to(device=device, dtype=dtype)
        values = values[:, :, mirrored_length:target_length, :].to(device=device, dtype=dtype)
        appended.append(torch.stack((keys, values), dim=1))
    delta = torch.stack(appended, dim=1)
    return delta if existing is None else torch.cat((existing, delta), dim=4)


class TargetKVConditionedHfBackend(HfGreedyBackend):
    """Use a trained adapter to replace the frozen draft model's next-token logits.

    The authoritative target cache is rebound before each proposal block by the
    speculative loop. Only selected newly committed KV positions cross devices.
    The draft model's own cache remains independent and is rolled back normally.
    """

    def __init__(
        self,
        model: Any,
        adapter: GatedTargetKVCrossAttention,
        target_model: Any,
        *,
        torch: Any,
        device: str,
    ) -> None:
        super().__init__(model, torch=torch, device=device)
        self.adapter = adapter.to(device=device, dtype=model.dtype).eval().requires_grad_(False)
        self.target_rope = QwenRotaryAdapter(target_model)
        self.selected_layers = tuple(adapter.config.selected_target_layers)
        self._target_cache: Any | None = None
        self._target_kv: Any | None = None
        self._target_kv_length: int | None = None
        self._latest_hidden: Any | None = None
        self._latest_native_logits: Any | None = None

    def bind_target_cache(self, cache: Any) -> None:
        if cache is not self._target_cache:
            self._target_cache = cache
            self._target_kv = None
            self._target_kv_length = None

    def _sync_target_kv(self) -> Any:
        if self._target_cache is None:
            raise RuntimeError("exact target cache must be bound before proposing")
        window = self.adapter.config.kv_window
        if window is not None:
            layers = to_legacy_cache(self._target_cache)
            target_length = int(layers[self.selected_layers[0]][0].shape[2])
            if self._target_kv is not None and target_length == self._target_kv_length:
                return self._target_kv
        self._target_kv = update_target_kv_mirror(
            self._target_cache,
            selected_layers=self.selected_layers,
            rope=self.target_rope,
            existing=self._target_kv,
            torch=self.torch,
            device=self.device,
            dtype=next(self.adapter.parameters()).dtype,
            window=window,
        )
        if window is not None:
            self._target_kv_length = target_length
        return self._target_kv

    def _adapted_token(self) -> int:
        if self._latest_hidden is None:
            raise RuntimeError("draft hidden state is unavailable")
        margin_threshold = self.adapter.config.inference_margin_threshold
        if margin_threshold is not None:
            if self._latest_native_logits is None:
                raise RuntimeError("native draft logits are unavailable")
            top = self._latest_native_logits[:, -1, :].topk(2, dim=-1)
            if float((top.values[0, 0] - top.values[0, 1]).item()) > margin_threshold:
                return int(top.indices[0, 0].item())
        target_kv = self._sync_target_kv()
        mask = self.torch.ones(
            (target_kv.shape[0], target_kv.shape[4]),
            device=self.device,
            dtype=self.torch.bool,
        )
        with self.torch.inference_mode():
            hidden = self.adapter(
                self._latest_hidden.to(next(self.adapter.parameters()).dtype), target_kv, mask
            )
            candidate_topk = self.adapter.config.inference_candidate_topk
            if candidate_topk is None:
                logits = self.model.get_output_embeddings()(hidden.to(self.model.dtype))[:, -1, :]
                selected = int(logits.argmax(dim=-1).item())
                native = int(self._latest_native_logits[:, -1, :].argmax(dim=-1).item())
                switch_margin = self.adapter.config.inference_switch_margin
                if selected != native and switch_margin is not None:
                    if float((logits[0, selected] - logits[0, native]).item()) < switch_margin:
                        return native
                return selected
            if self._latest_native_logits is None:
                raise RuntimeError("native draft logits are unavailable")
            candidate_ids = self._latest_native_logits[:, -1, :].topk(
                min(candidate_topk, self._latest_native_logits.shape[-1]), dim=-1
            ).indices[0]
            logits = score_candidate_tokens(
                self.model.get_output_embeddings(), hidden.to(self.model.dtype), candidate_ids
            )
            selected_index = int(logits.argmax(dim=-1).item())
            switch_margin = self.adapter.config.inference_switch_margin
            if selected_index != 0 and switch_margin is not None:
                if float((logits[0, selected_index] - logits[0, 0]).item()) < switch_margin:
                    selected_index = 0
        return int(candidate_ids[selected_index].item())

    def prefill(self, input_ids: Any) -> DecodeState:
        self._synchronize()
        with self.torch.inference_mode():
            output = self.model(
                input_ids=input_ids,
                use_cache=True,
                logits_to_keep=1,
                output_hidden_states=True,
                return_dict=True,
            )
        self._synchronize()
        self._latest_hidden = output.hidden_states[-1][:, -1:, :]
        self._latest_native_logits = output.logits[:, -1:, :]
        return DecodeState(
            cache=output.past_key_values,
            next_token=int(output.logits[:, -1, :].argmax(dim=-1).item()),
            length=int(input_ids.shape[-1]),
        )

    def advance(self, state: DecodeState, token: int) -> DecodeState:
        tensor = self.torch.tensor([[token]], device=self.device, dtype=self.torch.long)
        position = self.torch.tensor([state.length], device=self.device, dtype=self.torch.long)
        self._synchronize()
        with self.torch.inference_mode():
            output = self.model(
                input_ids=tensor,
                past_key_values=state.cache,
                cache_position=position,
                position_ids=position.unsqueeze(0),
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
        self._synchronize()
        self._latest_hidden = output.hidden_states[-1][:, -1:, :]
        self._latest_native_logits = output.logits[:, -1:, :]
        return DecodeState(
            output.past_key_values,
            int(output.logits[:, -1, :].argmax(dim=-1).item()),
            state.length + 1,
        )

    def propose(self, state: DecodeState, count: int) -> ProposalBatch:
        tokens: list[int] = []
        current = state
        for _ in range(count):
            token = self._adapted_token()
            tokens.append(token)
            current = self.advance(current, token)
        return ProposalBatch(tuple(tokens), current)
