import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
PROMPTS = [
    "Explain why the sky appears blue in one concise paragraph.",
    "Write a Python function that checks whether a string is a palindrome and explain its complexity.",
    "A farmer has 17 sheep and all but 9 run away. How many remain? Explain carefully.",
    ("This is background context about distributed systems, cache coherence, inference latency, and deterministic decoding. " * 128)
    + "Summarize the key tradeoffs in three sentences.",
]


def sync() -> None:
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)


def causal_mask(q_len: int, past_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    queries = torch.arange(past_len, past_len + q_len, device=device)[:, None]
    keys = torch.arange(past_len + q_len, device=device)[None, :]
    blocked = keys > queries
    mask = torch.zeros((q_len, past_len + q_len), device=device, dtype=dtype)
    mask.masked_fill_(blocked, torch.finfo(dtype).min)
    return mask[None, None]


def accepted_prefix(proposal: list[int], verifier: list[int]) -> int:
    """Return the longest proposal prefix matching authoritative target tokens."""
    if len(proposal) != len(verifier):
        raise ValueError("proposal and verifier token lists must have equal length")
    prefix = 0
    while prefix < len(proposal) and proposal[prefix] == verifier[prefix]:
        prefix += 1
    return prefix


class SplitSelfSpec:
    def __init__(self, draft, target, cut: int) -> None:
        self.draft = draft
        self.target = target
        self.cut = cut
        self.exit_layer = draft.model.layers[cut]
        draft.model.layers = nn.ModuleList(list(draft.model.layers[:cut]))
        draft.config.num_hidden_layers = cut
        draft.model.config.num_hidden_layers = cut
        self.target_layer = target.model.layers[cut]
        self.raw_hidden: torch.Tensor | None = None

        def capture_raw(_module, args):
            self.raw_hidden = args[0]

        self.hook = draft.model.norm.register_forward_pre_hook(capture_raw)

    def close(self) -> None:
        self.hook.remove()

    def draft_exit_logits(self, raw: torch.Tensor) -> torch.Tensor:
        hidden = raw + self.exit_layer.mlp(
            self.exit_layer.post_attention_layernorm(raw)
        )
        return self.draft.lm_head(self.draft.model.norm(hidden))

    def draft_step(self, token: int, cache: DynamicCache, position: int):
        ids = torch.tensor([[token]], device="cuda:0", dtype=torch.long)
        output = self.draft.model(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.tensor([position], device="cuda:0"),
            position_ids=torch.tensor([[position]], device="cuda:0"),
            return_dict=True,
        )
        assert self.raw_hidden is not None
        raw = self.raw_hidden
        logits = self.draft_exit_logits(raw)[:, -1]
        return raw, logits, output.past_key_values

    def upper_step(
        self,
        raw: torch.Tensor,
        cache: DynamicCache,
        past_len: int,
    ):
        raw = raw.to("cuda:1", non_blocking=True)
        q_len = raw.shape[1]
        positions = torch.arange(past_len, past_len + q_len, device="cuda:1")
        position_ids = positions.unsqueeze(0)
        embeddings = self.target.model.rotary_emb(raw, position_ids)
        hidden = self.target_layer(
            raw,
            attention_mask=causal_mask(q_len, past_len, raw.device, raw.dtype),
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            cache_position=positions,
            position_embeddings=embeddings,
        )
        logits = self.target.lm_head(self.target.model.norm(hidden))
        return logits, cache

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new: int,
        proposal_width: int,
        commit_bonus: bool,
    ):
        start = time.perf_counter()
        prompt0 = prompt_ids.to("cuda:0")
        draft_output = self.draft.model(
            input_ids=prompt0,
            attention_mask=torch.ones_like(prompt0),
            use_cache=True,
            output_hidden_states=False,
            return_dict=True,
        )
        assert self.raw_hidden is not None
        prompt_raw = self.raw_hidden
        draft_cache = draft_output.past_key_values
        draft_next = self.draft_exit_logits(prompt_raw)[:, -1]
        prompt_len = prompt_ids.shape[1]
        upper_cache = DynamicCache(config=self.target.config)
        upper_logits, upper_cache = self.upper_step(prompt_raw, upper_cache, 0)
        target_next = upper_logits[:, -1]
        sync()
        prefill_seconds = time.perf_counter() - start

        committed: list[int] = []
        proposed = accepted = verifier_calls = 0
        verified_ttft = None
        state_len = prompt_len
        while len(committed) < max_new:
            width = min(proposal_width, max_new - len(committed))
            proposal: list[int] = []
            raw_tokens: list[torch.Tensor] = []
            for _ in range(width):
                token = int(draft_next.argmax(-1).item())
                proposal.append(token)
                raw, draft_next, draft_cache = self.draft_step(
                    token, draft_cache, state_len + len(proposal) - 1
                )
                raw_tokens.append(raw)
            proposed += len(proposal)
            block_raw = torch.cat(raw_tokens, dim=1)
            block_logits, upper_cache = self.upper_step(block_raw, upper_cache, state_len)
            verifier_calls += 1
            verify = [int(target_next.argmax(-1).item())]
            if len(proposal) > 1:
                verify.extend(block_logits[:, :-1].argmax(-1)[0].tolist())
            prefix = accepted_prefix(proposal, verify)
            accepted += prefix
            if verified_ttft is None:
                sync()
                verified_ttft = time.perf_counter() - start
            if prefix < len(proposal):
                correction = verify[prefix]
                committed.extend(proposal[:prefix])
                committed.append(correction)
                keep = state_len + prefix
                draft_cache.crop(keep)
                upper_cache.crop(keep)
                raw, draft_next, draft_cache = self.draft_step(
                    correction, draft_cache, keep
                )
                correction_logits, upper_cache = self.upper_step(raw, upper_cache, keep)
                target_next = correction_logits[:, -1]
                state_len = keep + 1
            else:
                committed.extend(proposal)
                state_len += len(proposal)
                target_next = block_logits[:, -1]
                if commit_bonus and len(committed) < max_new:
                    bonus = int(target_next.argmax(-1).item())
                    committed.append(bonus)
                    raw, draft_next, draft_cache = self.draft_step(
                        bonus, draft_cache, state_len
                    )
                    bonus_logits, upper_cache = self.upper_step(raw, upper_cache, state_len)
                    target_next = bonus_logits[:, -1]
                    state_len += 1
        sync()
        total_seconds = time.perf_counter() - start
        return {
            "tokens": committed[:max_new],
            "prefill_seconds": prefill_seconds,
            "verified_ttft_seconds": verified_ttft,
            "total_seconds": total_seconds,
            "decode_tps": max_new / (total_seconds - prefill_seconds),
            "proposed": proposed,
            "accepted": accepted,
            "acceptance": accepted / proposed if proposed else 0.0,
            "verifier_calls": verifier_calls,
        }


def native_generate(model, prompt_ids: torch.Tensor, max_new: int):
    sync()
    start = time.perf_counter()
    with torch.inference_mode():
        prompt = prompt_ids.to("cuda:1")
        output = model.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            do_sample=False,
            max_new_tokens=max_new,
            min_new_tokens=max_new,
            use_cache=True,
            pad_token_id=model.config.eos_token_id,
        )
    sync()
    total = time.perf_counter() - start
    return output[0, -max_new:].tolist(), total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--max-new", type=int, default=32)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--commit-bonus", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    draft = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        local_files_only=True,
        device_map={"": "cuda:0"},
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval().requires_grad_(False)
    target = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        local_files_only=True,
        device_map={"": "cuda:1"},
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval().requires_grad_(False)
    engine = SplitSelfSpec(draft, target, 35)
    rows = []
    try:
        warm = tokenizer("Warm up.", return_tensors="pt").input_ids
        native_generate(target, warm, 2)
        engine.generate(warm, 2, 1, args.commit_bonus)
        for prompt_index, prompt in enumerate(PROMPTS):
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids
            native_tokens = None
            for repetition in range(args.repetitions):
                tokens, seconds = native_generate(target, ids, args.max_new)
                native_tokens = native_tokens or tokens
                rows.append({
                    "arm": "native_full_target",
                    "prompt_index": prompt_index,
                    "prompt_tokens": int(ids.shape[1]),
                    "repetition": repetition,
                    "tokens": tokens,
                    "total_seconds": seconds,
                    "exact_native": tokens == native_tokens,
                })
            for width in args.widths:
                for repetition in range(args.repetitions):
                    result = engine.generate(
                        ids, args.max_new, width, args.commit_bonus
                    )
                    rows.append({
                        "arm": "shared_trunk_mlp_exit_speculative",
                        "proposal_width": width,
                        "prompt_index": prompt_index,
                        "prompt_tokens": int(ids.shape[1]),
                        "repetition": repetition,
                        **result,
                        "exact_native": result["tokens"] == native_tokens,
                        "common_prefix": next(
                            (
                                i
                                for i, (left, right) in enumerate(zip(result["tokens"], native_tokens))
                                if left != right
                            ),
                            args.max_new,
                        ),
                    })
            print(
                "JCODE_PROGRESS "
                + json.dumps({"current": prompt_index + 1, "total": len(PROMPTS), "unit": "prompts"}),
                flush=True,
            )
    finally:
        engine.close()
    payload = {
        "format": "shared-trunk-mlp-exit-speculative-v1",
        "model": MODEL,
        "revision": REVISION,
        "cut_layers": 35,
        "draft_exit": "skip final attention; retain final MLP and norm/head",
        "widths": args.widths,
        "max_new_tokens": args.max_new,
        "repetitions": args.repetitions,
        "commit_bonus": args.commit_bonus,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "rows": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
