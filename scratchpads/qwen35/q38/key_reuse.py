"""Key reuse of the Qwen3.8 pipelines against configs/pipelines/qwen3.5-2b-ladder.toml (CPU; plans for 4 x H200):
every node the ladder shares with qwen3.5-2b-ladder-q38 (the 4B / 9B jobs, the 2B natives, weights, scorer envs) and
with qwen3.5-2b-q38 (the 2B natives) has the identical step key, output key and digest, so a runner on the ladder's
durable root finds them done.

    HF_HUB_OFFLINE=1 HF_HUB_CACHE=<cache with the pinned tokenizers> PYTHONPATH=. python scratchpads/qwen35/q38/key_reuse.py
"""

from __future__ import annotations

from pathlib import Path

import kvt
from kvt.models.placement import Gpus
from kvt.pipeline.dag import load_context, nodes

ROOT = Path(kvt.__file__).resolve().parents[1] / "configs" / "pipelines"


def dag(name: str) -> dict[str, tuple[str, str]]:
    d = nodes(load_context(ROOT / f"{name}.toml", gpus=Gpus.parse("4x141")))
    return {str(k): (n.spec.out, n.digest) for k, n in d.steps.items()}


ladder = dag("qwen3.5-2b-ladder")
bad = 0
for name in ("qwen3.5-2b-ladder-q38", "qwen3.5-2b-q38"):
    new = dag(name)
    common = sorted(set(ladder) & set(new))
    diff = [k for k in common if ladder[k] != new[k]]
    bad += len(diff)
    only_new = sorted(set(new) - set(ladder))
    print(f"== {name}: {len(new)} steps, {len(common)} shared with the ladder ({len(diff)} differ), {len(only_new)} new")
    for k in common:
        if k.startswith("native-qwen3.5-2b/") or (name.endswith("ladder-q38") and "qwen3.5-9b" in k):
            print(f"   same {k}  out {new[k][0]}  digest {new[k][1]}")
    for k in diff:
        print(f"   DIFFERS {k}: ladder {ladder[k]} vs {new[k]}")
    missing = sorted(k for k in ladder if ("qwen3.5-4b" in k or "qwen3.5-9b" in k or k.startswith("native-qwen3.5-2b/"))
                     and k not in new and name.endswith("ladder-q38") and not k.startswith("plot-"))
    print(f"   ladder 4B / 9B / 2B-native steps missing here: {missing}")
    bad += len(missing)
    print(f"   new steps: {[k for k in only_new if not k.startswith(('score-', 'eval-', 'native-qwen3.8'))]}")
print("ALL SHARED KEYS IDENTICAL" if bad == 0 else f"{bad} PROBLEMS")
