"""Write the tiny Mistral3ForConditionalGeneration checkpoint the golden test compares (run once, new venv):

    cd /home/xiaoqingsun004/kv_cache && .venv/bin/python tests/golden/A-gqa/make_ministral3.py

It is the ``mistral3`` contract fixture (``tests/fixtures/tiny_models.py``: ministral3 text model with yarn RoPE,
attention_scaling 1.416, Llama-4 query scaling beta 0.1 with original max 16, a 1-layer Pixtral tower, the 128B
checkpoint key layout), copied here so the golden does not move when the fixture recipe changes.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from tests.fixtures.tiny_models import build  # noqa: E402

if __name__ == "__main__":
    tmp = HERE / "_build"
    fx = build("mistral3", tmp)
    out = HERE / "ministral3"
    out.mkdir(exist_ok=True)
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(fx.path / name, out / name)
    shutil.rmtree(tmp)
    print(f"wrote {out}")
