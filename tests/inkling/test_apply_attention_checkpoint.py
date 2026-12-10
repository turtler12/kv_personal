import copy
import json
from types import SimpleNamespace

import torch

from scripts import inkling_apply_attention_checkpoint as correction
from scripts.inkling_ridge_fit import file_digest


def test_sparse_key_correction_preserves_native_opening_and_other_states(tmp_path, monkeypatch):
    source, out, adapter = [tmp_path / name for name in ("source", "out", "adapter")]
    (source / "small").mkdir(parents=True)
    adapter.mkdir()
    ids = [1, 2, 3, 4, 5]
    identity = {"world": 8}
    plan = {
        "plan_sha256": "plan",
        "items": [{"uid": "one", "prefix_length": 5, "boundary": {"native_head_tokens": 2, "input_ids": ids}}],
    }
    old = {"adapter_sha256": "joint", "mapper_sha256": "mapped", "baseline_sha256": "ridge"}
    for path, value in [
        (source / "plan.json", plan),
        (source / "small/engine.json", {"identity": identity}),
        (
            source / "mapping.json",
            {
                "plan_sha256": "plan",
                "mapper_digest": "mapped",
                "items": {"one": {"artifact": "source", "translation": old}},
            },
        ),
    ]:
        path.write_text(json.dumps(value))
    weights = dict(
        gain=torch.zeros(8, 128), bias=torch.ones(8, 128), down=torch.zeros(8, 128, 1), up=torch.zeros(8, 1, 128)
    )
    torch.save(weights, adapter / "5.cached_k.pt")
    (adapter / "index.json").write_text(
        json.dumps(
            dict(
                complete=True,
                format="inkling-attention-distilled-v1",
                base_adapter="joint",
                weights={"5.cached_k": dict(path="5.cached_k.pt", sha256=file_digest(adapter / "5.cached_k.pt"))},
            )
        )
    )
    states = [
        {
            "kv_start": 0,
            "groups": {
                name: torch.zeros(5, 1, 128, dtype=torch.bfloat16) for name in ("cached_k", "cached_v", "raw_k")
            },
        }
        for _ in range(6)
    ]
    saved = []

    def bind(root, plan):
        root.mkdir()
        return root

    def save(root, artifact, snap, ident, prefix):
        saved.append(snap)
        return {"rank": len(saved) - 1}

    monkeypatch.setattr(correction, "bind_root", bind)
    monkeypatch.setattr(correction, "verify_ranks", lambda *a: [{"rank": r} for r in range(8)])
    monkeypatch.setattr(correction, "load_rank", lambda *a: {"states": copy.deepcopy(states)})
    monkeypatch.setattr(correction, "save_rank", save)
    correction.transform(SimpleNamespace(source=source, directory=out, adapter=adapter, device="cpu"))
    assert len(saved) == 8
    for snap in saved:
        for visit, state in enumerate(snap["states"]):
            for name, value in state["groups"].items():
                expected = torch.zeros_like(value)
                if visit == 5 and name == "cached_k":
                    expected[2:] = 1
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
