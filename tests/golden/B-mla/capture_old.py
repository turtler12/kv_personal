"""Golden capture for tests/models_mla (agent B-mla): runs the OLD GLM code (~/kvt_ref: kvt/glm5.py,
kvt/glm5_map.py, kvt/modeling.py) in a separate process on the tiny GLM fixtures and dumps reference values next to
this file. Never imported by the test suite. The old GLM code ran on transformers 5.x, so it runs in the NEW venv:

    # 1. build the tiny checkpoints with the new code (tests/fixtures/tiny_models.py)
    cd /home/xiaoqingsun004/kv_cache && .venv/bin/python -c "from pathlib import Path; from tests.fixtures.tiny_models \
        import build; [build(n, Path('/tmp/bmla/tiny')) for n in ('glm4_moe_lite', 'glm_moe_dsa', \
        'glm_moe_dsa_sparse')]"
    # 2. run the old code on them (cwd outside the repo: the old package is also named kvt)
    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kv_cache/.venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/B-mla/capture_old.py /tmp/bmla/tiny

Outputs ``old_glm5.json`` (per family: the weights hash, prompts, old ``glm5.generate`` greedy tokens with 2 slots
in bf16 and fp32, and a plain argmax loop over full forwards with its step logits) and ``old_glm5.safetensors``
(old ``glm5_map.cache_features`` of one prefill: RoPE-stripped key / latent / index per layer, and the old
``QwenRotaryAdapter.apply_keys`` re-rotation of those features cast to bf16, as ``glm5_map.map_cache`` writes them).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

OUT = Path(__file__).resolve().parent
FAMILIES = ("glm4_moe_lite", "glm_moe_dsa", "glm_moe_dsa_sparse")
LENGTHS, BUDGETS = (9, 23, 14, 6, 17), (12, 5, 9, 15, 7)
N_SPECIAL, VOCAB = 16, 97


def weights_hash(path: Path) -> str:
    sd = load_file(str(path / "model.safetensors"))
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def prompts() -> list[list[int]]:
    return [torch.randint(N_SPECIAL, VOCAB, (n,), generator=torch.Generator().manual_seed(100 + n)).tolist()
            for n in LENGTHS]


def old_generate(model, ps: list[list[int]]) -> list[list[int]]:
    from kvt.reason import GenJob

    from kvt import glm5

    got: dict[int, list[int]] = {}
    jobs = [GenJob(key=i, seed=i, length=len(p), budget=b, start=lambda p=p: glm5.prefill(model, p))
            for i, (p, b) in enumerate(zip(ps, BUDGETS, strict=True))]
    glm5.generate(model, jobs, slots=2, stop_ids=set(), greedy=True, stop_loops=False,
                  on_done=lambda job, toks, _f: got.__setitem__(job.key, list(toks)))
    return [got[i] for i in range(len(ps))]


def plain_loop(model, p: list[int], n: int) -> tuple[list[int], list[list[float]]]:
    toks, logits, cur = [], [], list(p)
    with torch.no_grad():
        for _ in range(n):
            row = model(input_ids=torch.tensor([cur])).logits[0, -1].float()
            toks.append(int(row.argmax()))
            logits.append(row.tolist())
            cur.append(toks[-1])
    return toks, logits


def main(root: Path) -> None:
    from kvt.modeling import QwenRotaryAdapter
    from transformers import AutoModelForCausalLM

    from kvt import glm5, glm5_map

    report: dict[str, object] = {"prompts": prompts(), "budgets": list(BUDGETS)}
    tensors: dict[str, torch.Tensor] = {}
    for name in FAMILIES:
        path = root / name
        fam: dict[str, object] = {"weights": weights_hash(path)}
        for dt_name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
            model = AutoModelForCausalLM.from_pretrained(str(path), dtype=dt, attn_implementation="sdpa").eval()
            fam[f"generate_{dt_name}"] = old_generate(model, report["prompts"])
            loops = [plain_loop(model, p, b) for p, b in zip(report["prompts"], BUDGETS, strict=True)]
            fam[f"loop_{dt_name}"] = [t for t, _ in loops]
            fam[f"loop_logits_{dt_name}"] = [lg for _, lg in loops]
            if dt_name == "bf16":
                ids = report["prompts"][1]
                _, rc = glm5.prefill(model, ids)
                feats = glm5_map.cache_features(model, rc, index=True)
                rope = QwenRotaryAdapter(model)
                pos = torch.arange(len(ids))
                for li in range(len(rc)):
                    tensors[f"{name}.L{li}.key"] = feats["key"][li]
                    tensors[f"{name}.L{li}.value"] = feats["value"][li]
                    k_rot = rope.apply_keys(feats["key"][li].float()[None, None], pos).to(torch.bfloat16)
                    tensors[f"{name}.L{li}.key_rot"] = k_rot[0, 0]
                    tensors[f"{name}.L{li}.latent_cache"] = rc[li][0][0, 0]
                    tensors[f"{name}.L{li}.rope_cache"] = rc[li][1][0, 0]
                    ic = feats["index"][li]
                    if ic is not None:
                        tensors[f"{name}.L{li}.index"] = ic
                        tensors[f"{name}.L{li}.index_rot"] = rope.apply_keys(
                            ic.float()[None, None], pos)[0, 0].to(torch.bfloat16)
                        tensors[f"{name}.L{li}.index_cache"] = rc.indexer[li][0]
        report[name] = fam
        print(name, {k: v for k, v in fam.items() if k.startswith("generate")}, flush=True)
    (OUT / "old_glm5.json").write_text(json.dumps(report))
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(OUT / "old_glm5.safetensors"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
