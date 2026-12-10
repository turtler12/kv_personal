import copy
import json

import pytest
import torch

from kvt_vllm.inkling_official_auxiliary import DiskArena, check_capture, recipe
from kvt_vllm.inkling_transfer import digest, file_digest


def test_composition_identity_pins_weights_depth_and_policy(tmp_path):
    base, aux = tmp_path / "base", tmp_path / "aux"
    base.mkdir()
    aux.mkdir()
    (base / "index.json").write_text(json.dumps(dict(complete=True, source_visit_limit=6, run={})))
    (aux / "w.pt").write_bytes(b"frozen-aux-weight")
    (aux / "index.json").write_text(
        json.dumps(
            dict(
                complete=True,
                source_visit_limit=6,
                exact_global_visit=5,
                selected=dict(path="w.pt", sha256=file_digest(aux / "w.pt")),
            )
        )
    )
    original = recipe(base, aux, capture_early=False, document_tail=64)
    assert original["auxiliary_anchor_visit"] == 5 and original["auxiliary_map_batch_rows"] == 512
    assert recipe(base, aux, capture_early=True, document_tail=64)["recipe_digest"] != original["recipe_digest"]
    assert recipe(base, aux, capture_early=False, document_tail=1024)["recipe_digest"] != original["recipe_digest"]
    assert (
        recipe(base, aux, capture_early=False, document_tail=64, base_map_batch_rows=4096)["recipe_digest"]
        != original["recipe_digest"]
    )
    (aux / "w.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="weight changed"):
        recipe(base, aux, capture_early=False, document_tail=64)


def test_auxiliary_trace_requires_all_positions_and_all_ranks():
    job = dict(prefix_length=10, boundary=dict(input_ids=list(range(12))))
    capture = dict(
        tokens=10,
        prompt_sha256=digest(list(range(10))),
        anchor_visit=11,
        capture_early=True,
        truncate=True,
        capture=True,
        ranks=[
            dict(
                rank=r,
                trace=[
                    dict(
                        start=0,
                        stop=6,
                        constructed_global_kv_visit=11,
                        complete_blocks=11,
                        final_global_attention_executed=False,
                    ),
                    dict(
                        start=6,
                        stop=10,
                        constructed_global_kv_visit=11,
                        complete_blocks=11,
                        final_global_attention_executed=False,
                    ),
                ],
            )
            for r in range(8)
        ],
    )
    check_capture(capture, job, 11, True)
    for mutate in [
        lambda x: x["ranks"].pop(),
        lambda x: x["ranks"][0]["trace"][1].update(start=7),
        lambda x: x["ranks"][4]["trace"][0].update(final_global_attention_executed=True),
        lambda x: x.update(anchor_visit=5),
    ]:
        changed = copy.deepcopy(capture)
        mutate(changed)
        with pytest.raises(ValueError):
            check_capture(changed, job, 11, True)


def test_disk_arena_exposes_the_actual_receiver_storage():
    value = torch.zeros(3, 1, 2, dtype=torch.bfloat16)
    envelope = dict(
        identity=dict(world=1),
        prefix_sha256="prefix",
        snapshot=dict(prefix_length=3, signature=[], states=[dict(groups=dict(cached_k=value))]),
    )
    arena = DiskArena([envelope], torch.ones(3, 2, 4), dict(world=1), [])
    arena.tensor("target/0/0/cached_k").fill_(5)
    assert bool((value == 5).all()) and arena.buffers["target/0"].data_ptr() == value.data_ptr()
    assert arena.tensor("embeddings").shape == (3, 2, 4)
    with pytest.raises(ValueError):
        arena.tensor("source/0/0/cached_k")
