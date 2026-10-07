"""Frozen mapper development probe; choose a serving boundary, never train."""
# This standalone diagnostic imports the repository's hyphenated demo directory.
# ruff: noqa: E402
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demos/onetriangle-transfer"))
import torch
from decode import generate_from_output
from engine import (TransferEngine, _canonical_context_ids, _chat_prompt_ids, _decode_suffix_ids,
                    _eos_ids, _sampling_policy, _select_token,
                    _trace_forward_lengths, _synchronize_runtime)
from kv_transfer import prefill_prefix, map_prefix, dynamic_cache_from_pairs

out = ROOT / "runs/boundary-probe-v2.json"
if out.exists():
    raise SystemExit("evidence exists")
data = json.loads((ROOT / "results/onetriangle-qwen-studio-20261003/datasets-v4.json").read_text())
engine = TransferEngine()
engine.prepare_chat()
source, target = engine._runtimes["qwen3-8b"], engine._runtimes["qwen3-32b"]
tokenizer = target.tokenizer
mapper = engine._mapper("qwen3-8b", "qwen3-32b")
result = {"split": "dev", "documents": 4, "mapper_sha256": mapper.digest,
          "hypotheses": ["last_token", "completed_user", "context"], "rows": []}
for doc in data["splits"]["dev"][:4]:
    for qi, question in enumerate(doc["questions"]):
        messages = [{"role": "user", "content": doc["context"] + "\n\n" + question["query"]}]
        ids = _chat_prompt_ids(tokenizer, messages)
        user_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=False)
        context_ids = _canonical_context_ids(tokenizer, doc["context"])
        assert ids[:len(user_ids)] == user_ids
        suffix_ids, _ = _decode_suffix_ids(tokenizer, question["query"], thinking=False, close_thinking=True)
        context_wire = context_ids + suffix_ids
        row = {"id": doc["id"], "question": qi, "answer": question["answer"], "arms": {}}
        for name, prefix_len in (("last_token", len(ids)-1), ("completed_user", len(user_ids)), ("context", len(context_ids))):
            arm_ids = context_wire if name == "context" else ids
            started = time.perf_counter()
            with _trace_forward_lengths(target.model) as forwards:
                pairs = prefill_prefix(source, arm_ids[:prefix_len])
                mapped = map_prefix(mapper, pairs, target)
                del pairs
                assert not forwards
                device = target.model.get_input_embeddings().weight.device
                pos = torch.arange(prefix_len, len(arm_ids), device=device)
                with torch.inference_mode():
                    initial = target.model(
                        input_ids=torch.tensor([arm_ids[prefix_len:]], device=device),
                        past_key_values=dynamic_cache_from_pairs(mapped),
                        cache_position=pos, position_ids=pos.unsqueeze(0),
                        attention_mask=torch.ones((1, len(arm_ids)), dtype=torch.long, device=device),
                        use_cache=True, logits_to_keep=1)
                _synchronize_runtime(target)
                first_logits_ms = (time.perf_counter()-started)*1000
                decoded = generate_from_output(target, initial, prompt_length=len(arm_ids), max_tokens=32,
                    sampling=_sampling_policy(0,1,0,0), select_token=_select_token, eos_ids=_eos_ids(target))
                text = tokenizer.decode(list(decoded.visible_token_ids), skip_special_tokens=True)
                row["arms"][name] = {"prefix_tokens": prefix_len, "suffix_tokens": len(arm_ids)-prefix_len,
                    "canonical_chat_ids_identical": arm_ids == ids,
                    "text": text, "finish_reason": decoded.finish_reason, "token_ids": list(decoded.token_ids),
                    "correct": text.strip()==question["answer"] and decoded.finish_reason=="stop",
                    "first_logits_ms": first_logits_ms, "target_forward_lengths": list(forwards)}
                del initial, mapped, decoded
        result["rows"].append(row)
        out.write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps({"id":doc["id"], "question":qi, "correct":{k:v["correct"] for k,v in row["arms"].items()}}), flush=True)
result["summary"] = {name: sum(row["arms"][name]["correct"] for row in result["rows"]) for name in result["hypotheses"]}
out.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result["summary"]), flush=True)
