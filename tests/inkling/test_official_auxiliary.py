import copy
import json

import pytest
import torch

from kvt_vllm.inkling_official_auxiliary import DiskArena, check_capture, recipe
from kvt_vllm.inkling_official_recipe import check_attention_receipt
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


def test_attention_identity_and_receipt_reject_stripped_or_changed_correction(tmp_path):
    base, aux = tmp_path / "base", tmp_path / "aux"
    base.mkdir()
    (aux / "attention").mkdir(parents=True)
    (base / "index.json").write_text(json.dumps(dict(complete=True, source_visit_limit=6, run={})))
    (aux / "w.pt").write_bytes(b"affine")
    (aux / "index.json").write_text(
        json.dumps(
            dict(
                complete=True,
                source_visit_limit=6,
                exact_global_visit=17,
                selected=dict(path="w.pt", sha256=file_digest(aux / "w.pt")),
            )
        )
    )
    (aux / "attention/weights.pt").write_bytes(b"attention")
    trained = dict(
        format="inkling-native-aux17-full-attention-v1",
        base_sha256=file_digest(aux / "index.json"),
        source_visit_limit=6,
        small_aux_anchor=17,
        causal=True,
        width=128,
        heads=4,
    )
    metadata = dict(recipe=trained, sha256=file_digest(aux / "attention/weights.pt"))
    affine = recipe(base, aux, capture_early=True, document_tail=64)
    (aux / "attention/complete.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="cannot be stripped"):
        recipe(base, aux, capture_early=True, document_tail=64)
    corrected = recipe(base, aux, capture_early=True, document_tail=64, attention=True)
    assert affine["recipe_digest"] != corrected["recipe_digest"]
    overlay = dict(
        attention_weights_sha256=metadata["sha256"],
        attention_format=trained["format"],
        attention_causal=True,
        attention_original_prefix_rows=123,
        attention_width=128,
        attention_heads=4,
    )
    check_attention_receipt(corrected, overlay, 123)
    for bad in [{}, {**overlay, "attention_original_prefix_rows": 122}, {**overlay, "attention_causal": False}]:
        with pytest.raises(ValueError, match="attention correction receipt"):
            check_attention_receipt(corrected, bad, 123)
    with pytest.raises(ValueError, match="unregistered"):
        check_attention_receipt(affine, overlay, 123)
    (aux / "attention/weights.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="attention weight changed"):
        recipe(base, aux, capture_early=True, document_tail=64, attention=True)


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
