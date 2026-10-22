"""Pod: the real stage-1 selection of each canonical pair's current and legacy maps on the staged pins."""
from collections import Counter

from kvt.config.load import load_globals, load_model, load_pair
from kvt.data.corpora import stage1_docs
from kvt.models.registry import load_tokenizer

rules = load_globals()
for pair, maps in (("qwen3-1.7b__qwen3-8b", ["sup1k"]),
                   ("ministral-3b__mistral-128b", ["sup1k", "legacy_sup1k_nu16_bos"]),
                   ("glm4.7-flash__glm5.3", ["sup1k", "legacy_sup1k"])):
    p = load_pair(pair)
    src, rcv = load_model(p.source), load_model(p.receiver)
    tok = load_tokenizer(src, cache_dir="/root/hf-hub")
    for m in maps:
        cfg = p.maps[m].method.stage1.docs
        ds = stage1_docs(cfg, src, rcv, tok, rules.docs)
        print(pair, m, cfg.name, cfg.context_len, len(ds.train), len(ds.select), {len(d.ids) for d in ds.train},
              dict(Counter(d.family for d in ds.train)), dict(Counter(d.family for d in ds.select)), ds.sha[:16])
