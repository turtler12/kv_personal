"""Freeze repo-native raw choice prompts, continuation IDs and exact prefix partitions."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer

from kvt.config.load import build
from kvt.config.schema import EvalSpec
from kvt.evals.protocol import _choice_prompt
from kvt_vllm.inkling_pilot import _job, freeze_plan
from kvt_vllm.inkling_transfer import atomic_write, digest
from scripts.inkling_quality import _item, freeze_manifest


class RawTokenizer:
    def __init__(self, path):
        self.tok = Tokenizer.from_file(str(path))
        self.tok.no_truncation()
        self.tok.no_padding()

    def encode(self, text, *, add_special_tokens=False):
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids


def prepare(directory, source, seed):
    inputs = json.loads((directory / "pools.json").read_text())
    (name,) = inputs["pools"]
    spec = build(EvalSpec, inputs["provenance"]["evals"][name]["spec"])
    if spec.mode != "choice":
        return
    pool = inputs["pools"][name]
    manifest = freeze_manifest(inputs["pools"], len(pool), seed, inputs["provenance"])
    tok = RawTokenizer(source / "tokenizers/mini/tokenizer.json")
    # Inkling's raw tokenizer adds no BOS or EOS. Protect the first real token
    # by computing its native state, preserving the exact original prompt.
    model = SimpleNamespace(name="inkling", seq_prefix=())
    config = json.loads((source / "fresh-panels-20261208/quality-config.json").read_text())
    jobs, options, boundaries = [], {}, []
    for row in manifest["items"]:
        item = _item(row)
        prompt = _choice_prompt(spec, item, model, tok, False)
        ids, continuations = list(prompt.ids), list(map(list, prompt.options))
        if not 2 <= prompt.context_len - 1 or len(ids) > 32768:
            raise ValueError(f"unsupported raw prompt length / boundary for {row['uid']}")
        boundary = dict(
            uid=row["uid"],
            eval_id=name,
            input_ids=ids,
            input_ids_sha256=digest(ids),
            prompt_tokens=len(ids),
            native_head_tokens=1,
            mapped_context_tokens=prompt.context_len - 1,
            native_suffix_tokens=len(ids) - prompt.context_len,
            prompt_sha256=digest(ids),
        )
        jobs.append(
            _job(row["uid"], boundary, dict(max_tokens=1, temperature=0.0, seed=seed), item_id=row["id"], messages=[])
        )
        boundaries.append(boundary)
        options[row["uid"]] = dict(
            format=spec.format, option_ids=continuations, gold_index=spec.prompt.letters.index(item.gold)
        )
    plan = freeze_plan(
        dict(kind="quality", items=jobs, quality=dict(config=config, manifest=manifest, ledger=dict(items=boundaries)))
    )
    atomic_write(directory / "options.json", options)
    atomic_write(directory / "plan.json", plan)
    print(name, len(jobs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("directories", type=Path, nargs="+")
    args = p.parse_args()
    for directory in args.directories:
        prepare(directory, args.source, args.seed)
