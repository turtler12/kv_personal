"""Golden outputs of the OLD scorer helpers on fixture texts (run in a SEPARATE process, never next to the new kvt):

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/I-score/make_scoring_golden.py

Writes scoring.json next to this file: per fixture text the old kvt.reason.final_part / think_answer (Qwen3), the old
ZebraLogic / long-QA letter parse, gen_math500.last_boxed, gen_deveval.extract_body; qmsum_score.parse_support on
judge replies; and the old gen_bcb / gen_math500 env_hash of a fake venv (sorted dist-info names + worker sha)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/xiaoqingsun004/kvt_ref/tools")

import qmsum_score  # noqa: E402

from kvt import gen_bcb, gen_deveval, gen_math500, reason, reason_benches  # noqa: E402

OUT = Path(__file__).resolve().parent / "scoring.json"

TEXTS = [
    "<think>\nLet me see. Answer: A is tempting.\n</think>\n\nAnswer: B<|im_end|>",
    "<think>\nhmm\n</think>\n\nThe answer is \\boxed{\\text{C}}.<|im_end|>",
    "<think>\nnever closes... Answer: D",
    "Answer: **(e)** because<|im_end|>",
    "no letter here<|im_end|>",
    "<think>a</think>b</think>\n\nAnswer: c<|endoftext|>",
    "So $x = \\boxed{\\frac{1}{2}}$ and then \\boxed{0.5}.<|im_end|>",
    "Final: \\boxed 42\nmore",
    "\\fbox{x^2+1} end",
    "unbalanced \\boxed{1 + {2}",
    "```python\ndef add(a, b):\n    \"\"\"Add.\"\"\"\n    return a + b\n```\n<|im_end|>",
    "Here:\n```py\ndef add(a, b): return a + b\n```\nand a shorter\n```\nx = 1\n```",
    "```python\ndef add(a, b):\n    pass\n```",
    "    return a + b\n",
    "```python\ndef other(x):\n    return x\n```",
    "```python\ndef add(a, b)\n    return a +\n```",
    "",
    "<think>\nplan\n</think>\n\n```python\ndef add(a, b):\n    total = a + b\n    return total\n```<|im_end|>",
]
REPLIES = ["[1, 3]", "```json\n[2]\n```", "[]", "[1] and [2]", "[0, 1]", "none", "[1, true]", "Supported: [3, 1, 3]",
           None, "[4]"]
DISTS = ["numpy-1.21.2.dist-info", "pandas-1.3.5.dist-info", "bigcodebench-0.1.9.dist-info", "math_verify-0.8.0.dist-info",
         "antlr4_python3_runtime-4.13.2.dist-info", "zz_last-1.0.dist-info"]


def main() -> int:
    letter = reason_benches._letter(r"Answer:\s*\**\s*\(?([A-J])\b")
    texts = []
    for t in TEXTS:
        fp = reason.final_part(t)
        texts.append({"text": t, "final_part": fp, "think_answer": reason.think_answer(t), "letter": letter(fp),
                      "last_boxed": gen_math500.last_boxed(gen_math500.response_text(t)),
                      "extract_body": list(gen_deveval.extract_body(fp, "add"))})
    support = [{"reply": r, "n": 3, "parsed": qmsum_score.parse_support(r, 3)} for r in REPLIES]
    with tempfile.TemporaryDirectory() as d:
        venv = Path(d) / "venv"
        sp = venv / "lib" / "python3.10" / "site-packages"
        sp.mkdir(parents=True)
        for n in DISTS:
            (sp / n).mkdir()
        (venv / "bin").mkdir()
        py = str(venv / "bin" / "python")
        env = {"dists": DISTS, "math500": gen_math500.env_hash(py), "bcb": gen_bcb.env_hash(py)}
    OUT.write_text(json.dumps({"texts": texts, "support": support, "env_hash": env}, indent=1, ensure_ascii=False)
                   + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
