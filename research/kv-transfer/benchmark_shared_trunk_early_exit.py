import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from real_kv_transfer.qwen3_speculative_greedy_benchmark import HfGreedyBackend, run_native_greedy

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
PROMPTS = [
    "Explain why the sky appears blue in one concise paragraph.",
    "Write a Python function that checks whether a string is a palindrome and explain its complexity.",
    "A farmer has 17 sheep and all but 9 run away. How many remain? Explain carefully.",
    ("This is background context about distributed systems, cache coherence, inference latency, and deterministic decoding. " * 128)
    + "Summarize the key tradeoffs in three sentences.",
]
CUTS = [4, 8, 12, 16, 20, 24, 28, 30, 32, 34, 35]
OUT = Path("results/kv-transfer-speculative-20260830/mapping-recovery/shared-trunk-8b-early-exit-oracle.json")

torch.manual_seed(20260830)
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    revision=REVISION,
    local_files_only=True,
    device_map={"": "cuda:1"},
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
).eval()
backend = HfGreedyBackend(model, torch=torch, device="cuda:1")
rows = []
with torch.inference_mode():
    for prompt_index, prompt in enumerate(PROMPTS):
        prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to("cuda:1")
        native = run_native_greedy(target=backend, state=backend.prefill(prompt_ids), max_new_tokens=32)
        continuation = torch.tensor([list(native.token_ids[:-1])], device="cuda:1", dtype=torch.long)
        forced_ids = torch.cat((prompt_ids, continuation), dim=1)
        output = model(input_ids=forced_ids, use_cache=False, output_hidden_states=True, return_dict=True)
        start = prompt_ids.shape[1] - 1
        final_hidden = output.hidden_states[-1][:, start : start + 32, :]
        final_logits = model.lm_head(final_hidden)
        final_top = final_logits.argmax(dim=-1)
        native_expected = torch.tensor([list(native.token_ids)], device="cuda:1", dtype=torch.long)
        expected = final_top
        final_native_agreement = float((final_top == native_expected).float().mean().item())
        for cut in CUTS:
            hidden = output.hidden_states[cut][:, start : start + 32, :]
            logits = model.lm_head(model.model.norm(hidden))
            top = logits.argmax(dim=-1)
            agreement = float((top == expected).float().mean().item())
            common = next(
                (i for i, (a, b) in enumerate(zip(top[0].tolist(), final_top[0].tolist())) if a != b),
                32,
            )
            rows.append(
                {
                    "prompt_index": prompt_index,
                    "prompt_tokens": int(prompt_ids.shape[1]),
                    "cut_layers": cut,
                    "fraction_layers": cut / 36,
                    "final_vs_incremental_native_agreement": final_native_agreement,
                    "top1_agreement": agreement,
                    "common_prefix": common,
                    "exact_32": bool(torch.equal(top, expected)),
                }
            )
        del output, final_logits
        torch.cuda.empty_cache()
        print(f"JCODE_PROGRESS {json.dumps({'current': prompt_index + 1, 'total': len(PROMPTS), 'unit': 'prompts'})}", flush=True)
payload = {"format": "shared-trunk-early-exit-oracle-v1", "model": MODEL, "revision": REVISION, "cuts": CUTS, "rows": rows}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps({"output": str(OUT), "rows": len(rows)}))
