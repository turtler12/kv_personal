"""CPU micro-benchmark of the round-3 iteration caches (not a pytest file; run on the pod):

    .venv/bin/python tests/perf_eq/iteration_r3_cpu_bench.py

* stage-2 examples at the canonical selfstudy shape (1380 examples, prompts of 100-7500 tokens, 1024-row
  continuations with a loss mask): the sha of the build (``kvt.data.examples.stage2_data``, a part of every build) vs
  writing and reading the hot cache file;
* the plan check's tokenizer fingerprint of Qwen3-1.7B: load + fingerprint vs the hot memo.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import time

import numpy as np
import torch

from kvt.data.base import Example
from kvt.data.examples import stage2_data


def _t(fn):  # noqa: ANN001, ANN202
    t0 = time.perf_counter()
    out = fn()
    return out, round(time.perf_counter() - t0, 3)


def main() -> None:
    from kvt.fit import _examples_npz, _read_examples

    g = torch.Generator().manual_seed(0)
    ex = []
    for i in range(1380):
        p = int(torch.randint(100, 7500, (1,), generator=g))
        ids = torch.randint(0, 150_000, (p + 1024,), generator=g).tolist()
        ex.append(Example(id=f"e{i}", prefix=tuple(ids[:p]), cont=tuple(ids[p:]), thinking=bool(i % 2), group=f"e{i}",
                          loss_rows=tuple(j >= 3 for j in range(1024))))
    out: dict[str, object] = {"examples": len(ex), "tokens": sum(len(e.prefix) + len(e.cont) for e in ex)}
    data, out["build_sha_s"] = _t(lambda: stage2_data("selfstudy", ex[:1280], ex[1280:], {"answers": "a"}, {"n": 1}))
    blob, out["cache_write_bytes_s"] = _t(lambda: _examples_npz(data))
    out["cache_mb"] = round(len(blob) / 2**20, 1)
    back, out["cache_read_s"] = _t(lambda: _read_examples(np.load(io.BytesIO(blob))))
    out["equal"] = back.train == data.train and back.heldout == data.heldout and back.sha == data.sha

    from kvt.config.load import load_models
    from kvt.models import registry
    from kvt.pipeline import dag

    os.environ["KVT_HOT"] = tempfile.mkdtemp(prefix="kvt-bench-")
    spec = load_models()["qwen3-1.7b"]
    _, out["fingerprint_load_and_hash_s"] = _t(lambda: dag.tokenizer_fingerprint(spec))
    _, out["fingerprint_memo_s"] = _t(lambda: dag.tokenizer_fingerprint(spec))
    _, out["fingerprint_direct_s"] = _t(
        lambda: registry.tokenizer_fingerprint(registry.load_tokenizer(spec, local_files_only=True)))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
