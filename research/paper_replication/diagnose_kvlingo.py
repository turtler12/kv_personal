"""Measure full/split native consistency on real BF16 checkpoints before fitting."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kvlingo as kv


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-model', required=True)
    parser.add_argument('--target-model', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--attention-backend', default='sdpa')
    args = parser.parse_args()
    source, target, tokenizer = kv._load_models(args)
    rows, _ = kv.load_jsonl(args.dataset)
    result = []
    for row in rows['eval']:
        prefix, continuation, lengths = kv.encode_example(
            tokenizer, row, prefix_cap=16384, continuation_cap=2048)
        suffix, labels = kv._suffix(prefix, continuation)
        _, native_cache = kv._prefix_capture(target, prefix[:-1])
        split = kv.suffix_logits(target, suffix, native_cache, cache_length=len(prefix)-1)
        device = next(target.parameters()).device
        all_ids = torch.cat((prefix, continuation[:-1]))[None].to(device)
        full = target(input_ids=all_ids, use_cache=True,
                      logits_to_keep=len(continuation)).logits
        result.append({
            'id': row.id, 'lengths': lengths,
            'full_to_split_kl': float(kv._full_vocab_kl(full, split)),
            'max_abs_logit_delta': float((full.float()-split.float()).abs().max()),
            'full_metrics': kv.continuation_metrics(full, full, labels),
            'split_metrics': kv.continuation_metrics(split, full, labels),
            'full_top_ids': full[0].argmax(-1).tolist(),
            'split_top_ids': split[0].argmax(-1).tolist(),
            'label_ids': labels.tolist(),
            'full_top_text': tokenizer.decode(full[0].argmax(-1)),
            'split_top_text': tokenizer.decode(split[0].argmax(-1)),
        })
    Path(args.output).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
