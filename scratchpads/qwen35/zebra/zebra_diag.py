"""Q35-ZEBRA: is Qwen3.5-0.8B's 0.00 on zebralogic (thinking on) the model or our setup?  CPU only (pod GPUs are full).

    python scratchpads/qwen35/zebra/zebra_diag.py diff                     # kvt ids vs apply_chat_template, token for token
    python scratchpads/qwen35/zebra/zebra_diag.py gen --arm kvt_on --k 10 --budget 2048 --out out.jsonl

Plain HF ``generate`` (no kvt engine) on kvt's exact prompt ids for the first k items of the screen6 zebralogic eval.
Presence penalty = vLLM / OpenAI semantics (subtract p from the logit of every token already in the GENERATED ids),
applied before temperature / top-k / top-p (HF merges custom processors ahead of its warpers). Rows stop early on
kvt's loop rule (globals [loop]: tail = one block of 4..256 tokens repeated 3x, checked every 256 new tokens).
"""

from __future__ import annotations

import argparse
import json
import re
import time

import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"

ARMS = {  # name: (thinking, temperature or None = greedy, top_p, top_k, presence_penalty)
    "kvt_on": (True, 0.6, 0.95, 20, 0.0),          # kvt globals [sampling].think (what screen6 ran)
    "card_on": (True, 1.0, 0.95, 20, 1.5),         # model card: thinking mode, text tasks
    "cardbench_on": (True, 0.6, 0.95, 20, 1.5),    # model card benchmark footnote (thinking, non-video)
    "pp_only_on": (True, 0.6, 0.95, 20, 1.5),      # alias kept for clarity in tables
    "greedy_on": (True, None, 1.0, 0, 0.0),
    "kvt_off": (False, 0.7, 0.8, 20, 0.0),         # kvt globals [sampling].nothink
    "card_off": (False, 1.0, 1.0, 20, 2.0),        # model card: non-thinking mode, text tasks (0.8B card)
}
EASY = ("A farmer has 17 sheep. All but 9 run away. Then he buys 5 more sheep and sells 3. How many sheep does he "
        "have now? Answer with the number, in the form \"Answer: N\".")


def kvt_prompts(k: int, thinking: bool | None = None):
    from kvt.config import load
    from kvt.evals.benches import bench
    from kvt.evals.benches.sources import filter_tokenizer
    from kvt.evals.protocol import build_prompt, eval_items
    from kvt.evals.run import wanted_items
    from kvt.models.registry import load_tokenizer

    evals, rules, models = load.load_evals(), load.load_globals(), load.load_models()
    spec = evals.evals["zebralogic"]
    if thinking is not None and thinking != spec.thinking:
        from dataclasses import replace
        spec = replace(spec, thinking=thinking)
    model = models["qwen3.5-0.8b"]
    tok = load_tokenizer(model)
    ftok = filter_tokenizer(rules) if bench(spec.bench).uses_filter else None
    items = wanted_items("zebralogic", eval_items(spec, bench(spec.bench), "eval", ftok, rules=rules), 100,
                         shard=None, n_shards=1)[:k]
    return spec, model, tok, rules, [(it, build_prompt(spec, it, model, tok, qonly=False)) for it in items]


def cmd_diff(a) -> None:
    for thinking in (True, False):
        spec, model, tok, rules, prompts = kvt_prompts(a.k, thinking)
        same = 0
        for it, p in prompts:
            tmpl = tok.apply_chat_template([{"role": "user", "content": p.user}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=thinking)
            t_ids = tok(tmpl, add_special_tokens=False)["input_ids"]
            k_ids = list(p.ids)
            if t_ids == k_ids:
                same += 1
                continue
            i = next((j for j, (x, y) in enumerate(zip(t_ids, k_ids)) if x != y), min(len(t_ids), len(k_ids)))
            print(f"DIFF think={thinking} {it.id}: kvt {len(k_ids)} vs template {len(t_ids)} tokens; first diff at {i}")
            print("  kvt     :", repr(tok.decode(k_ids[max(0, i - 8):i + 12])), k_ids[max(0, i - 8):i + 12])
            print("  template:", repr(tok.decode(t_ids[max(0, i - 8):i + 12])), t_ids[max(0, i - 8):i + 12])
            print("  kvt decode == template text:", tok.decode(k_ids) == tmpl)
        print(f"thinking={thinking}: {same}/{len(prompts)} prompts token-identical (kvt ids vs apply_chat_template)")
        it, p = prompts[0]
        print(f"--- example (thinking={thinking}) item {it.id} gold {it.gold} prompt_tokens {len(p.ids)}")
        print(tok.decode(list(p.ids)))
        print("---")
        lens = [len(p.ids) for _, p in prompts]
        print("prompt tokens:", lens)


class Presence:
    def __init__(self, pp: float, n_prompt: int) -> None:
        self.pp, self.n = pp, n_prompt

    def __call__(self, input_ids, scores):
        gen = input_ids[:, self.n:]
        if self.pp == 0 or gen.shape[1] == 0:
            return scores
        seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, gen, True)
        return scores - self.pp * seen.to(scores.dtype)


def is_looping(seq, min_p=4, max_p=256, rep=3) -> bool:
    n = len(seq)
    for p in range(min_p, min(max_p, n // rep) + 1):
        block = seq[n - p:]
        if all(seq[n - (r + 1) * p:n - r * p] == block for r in range(1, rep)):
            return True
    return False


class LoopStop:
    """kvt's rule: every 256 new tokens, a row whose tail loops is done (per-row bool, HF StoppingCriteria)."""

    def __init__(self, n_prompt: int, every: int = 256) -> None:
        self.n, self.every, self.looped = n_prompt, every, {}

    def __call__(self, input_ids, scores, **kw):
        g = input_ids.shape[1] - self.n
        out = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if g > 0 and g % self.every == 0:
            for b in range(input_ids.shape[0]):
                if b in self.looped:
                    out[b] = True
                    continue
                if is_looping(input_ids[b, self.n:].tolist()):
                    self.looped[b] = g
                    out[b] = True
        else:
            for b in self.looped:
                out[b] = True
        return out


def cmd_gen(a) -> None:
    from transformers import AutoModelForCausalLM, LogitsProcessorList, StoppingCriteriaList

    from kvt.models.chat import for_spec
    from kvt.scoring.common import Reply

    torch.set_num_threads(a.threads)
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq   # CPU: the CUDA-only conv1d / fla kernels -> torch path

    for name in (() if torch.cuda.is_available() else ("causal_conv1d_fn", "causal_conv1d_update",
                 "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")):
        fn = getattr(mq, name)
        setattr(mq, name, __import__("inspect").unwrap(fn))
    thinking, temp, top_p, top_k, pp = ARMS[a.arm]
    spec, model, tok, rules, prompts = kvt_prompts(100 if a.sizes else a.k, thinking)
    if a.sizes:   # the eval's items of these puzzle sizes (e.g. 3x4), among the screen's 100
        prompts = [(it, p) for it, p in prompts if any(f"test-{z}-" in it.id for z in a.sizes.split(","))][: a.k]
    if a.easy:
        tmpl = tok.apply_chat_template([{"role": "user", "content": a.easy_text or EASY}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=thinking)
        prompts = [(None, tok(tmpl, add_special_tokens=False)["input_ids"])] * a.k
    else:
        prompts = [(it, list(p.ids)) for it, p in prompts]
    fmt = for_spec(model, tok)
    reply = Reply(fmt=fmt, thinking=thinking, after_think=False, answer_pattern=spec.prompt.answer_pattern,
                  boxed_fallback=spec.prompt.boxed_fallback)
    m = AutoModelForCausalLM.from_pretrained(model.hf_id, revision=model.revision, dtype=torch.bfloat16 if a.bf16
                                             else torch.float32).eval().to(DEV)
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
    stop_ids = [tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")]
    rows = []
    for s in range(0, len(prompts), a.batch):
        chunk = prompts[s:s + a.batch]
        L = max(len(ids) for _, ids in chunk)
        inp = torch.tensor([[pad] * (L - len(ids)) + ids for _, ids in chunk]).to(DEV)
        att = torch.tensor([[0] * (L - len(ids)) + [1] * len(ids) for _, ids in chunk]).to(DEV)
        torch.manual_seed(a.seed + s)
        loops = LoopStop(L)
        kw = dict(do_sample=temp is not None, max_new_tokens=a.budget, eos_token_id=stop_ids, pad_token_id=pad,
                  logits_processor=LogitsProcessorList([Presence(pp, L)]),
                  stopping_criteria=StoppingCriteriaList([loops]))
        if temp is not None:
            kw.update(temperature=temp, top_p=top_p, top_k=top_k)
        else:
            kw.update(temperature=None, top_p=None, top_k=None)
        t0 = time.time()
        with torch.no_grad():
            out = m.generate(input_ids=inp, attention_mask=att, **kw)
        dt = time.time() - t0
        for b, (it, ids) in enumerate(chunk):
            gen = out[b, L:].tolist()
            # trim at the first stop id (rows that finished early are padded afterwards)
            if b in loops.looped:   # loop-stopped: HF pads the row afterwards (pad = a stop id), so cut first
                gen, finished = gen[: loops.looped[b]], False
            else:
                stop_at = next((i for i, t in enumerate(gen) if t in stop_ids), None)
                finished = stop_at is not None
                gen = gen[: stop_at + 1] if finished else gen
            text = tok.decode(gen, skip_special_tokens=False)
            closed, think_tok = fmt.think_stats(gen)
            looped = (not finished) and (b in loops.looped or is_looping(gen))
            cut = reply.cut(text, closed=closed) if finished else None
            pred = None if cut is None else reply.letter(cut)
            gold = None if it is None else it.gold
            if it is None:
                mm = re.findall(r"Answer:\s*\**\s*(\d+)", text.split("</think>")[-1])
                pred = mm[-1] if mm else None
                gold = a.easy_gold
            r = dict(arm=a.arm, id=None if it is None else it.id, gold=gold, pred=pred, correct=pred == gold,
                     finished=finished, looped=looped, think_closed=closed, think_tokens=think_tok, gen_tokens=len(gen),
                     prompt_tokens=len(ids), text=text)
            rows.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "text"}), flush=True)
        print(f"batch {s}: {dt:.0f}s", flush=True)
    n = len(rows)
    summ = dict(arm=a.arm, easy=a.easy, n=n, budget=a.budget, correct=sum(r["correct"] for r in rows),
                finished=sum(r["finished"] for r in rows), looped=sum(r["looped"] for r in rows),
                think_closed=sum(r["think_closed"] for r in rows),
                unfinished_not_looped=sum((not r["finished"]) and not r["looped"] for r in rows))
    print("SUMMARY " + json.dumps(summ), flush=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["diff", "gen"])
    ap.add_argument("--arm", default="kvt_on", choices=list(ARMS))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--easy", action="store_true")
    ap.add_argument("--sizes", default="")
    ap.add_argument("--easy-text", default="")
    ap.add_argument("--easy-gold", default="11")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--out", default="/tmp/zebra_out.jsonl")
    a = ap.parse_args()
    {"diff": cmd_diff, "gen": cmd_gen}[a.cmd](a)


if __name__ == "__main__":
    main()
