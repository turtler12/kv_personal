"""CPU tensor/real fitter tests of packed native geometry; no GPU model claims."""

import copy
import json
import os
from pathlib import Path

import pytest
import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest, load_rank, verify_ranks
from kvt_vllm.inkling_worker import VERSION, InklingWorkerState, VisitBuffers, verify_source
from scripts import inkling_ridge_fit as ridge
from scripts.inkling_ridge_apply import ResidentRidge


def worker(rank, world, *, mini=False, empty=False):
    heads, hidden, dim = (2, 8, 2) if mini else (1, 12, 2)
    visits, tables = [], {}
    for visit in range(4):
        physical, repeat = (visit % 2, visit // 2) if mini else (visit, 0)
        suffix = f".pass{repeat}" if repeat else ""
        name = f"model.layers.{physical}"
        ranges = ((0, dim), (dim, dim), (2 * dim, hidden // heads), (2 * dim + hidden // heads, hidden // heads))
        kv = torch.full((5, heads, 4, 4), -9, dtype=torch.bfloat16)
        conv = torch.full((5, heads, 8, 32), -9, dtype=torch.bfloat16)
        kt, ct = torch.tensor([3, 1, 2]), torch.tensor([2, 3])
        if not empty:
            for pos in range(9):
                for si, state in enumerate(STATES):
                    width = hidden if state in STATES[4:] else heads * dim
                    value = (torch.arange(width) + pos + visit + si + (0 if state in STATES[4:] else rank * 10)).bfloat16()
                    if si < 2:
                        kv[kt[pos // 4], :, pos % 4, si * dim:(si + 1) * dim] = value.reshape(heads, dim)
                    else:
                        off, size = ranges[si - 2]
                        conv[ct[pos // 8], :, pos % 8, off:off + size] = value.reshape(heads, size)
        v = VisitBuffers(visit, physical, repeat, name + ".attn" + suffix, name + ".conv_state" + suffix,
                         kv, conv, dim, hidden, None if visit % 2 else 4, 4, ranges)
        visits.append(v)
        tables[v.attention_name], tables[v.convolution_name] = kt, ct
    return InklingWorkerState(visits, rank=rank, world=world), tables


def identity(role, world):
    return {"runtime": VERSION, "model": "fixture-" + role, "model_revision": digest(role)[:40],
            "config_sha256": digest(role + "-config"), "world": world, "precision": "torch.bfloat16"}


def envelope(role, world, length):
    result = []
    for rank in range(world):
        bridge, tables = worker(rank, world, mini=role == "mini")
        snapshot = bridge.export_request(tables, length, request_id=role + "-request")
        result.append({"identity": identity(role, world), "prefix_sha256": digest(list(range(length))), "snapshot": snapshot})
    return result


def save_ref(root, name, value):
    path = root / name
    torch.save(value, path)
    return {"path": name, "sha256": ridge.file_digest(path)}


@pytest.fixture(scope="module", params=[(2, 2), (1, 8)])
def trained(tmp_path_factory, request):
    source_world, target_world = request.param
    root = tmp_path_factory.mktemp("packed-ridge-fit")
    source = worker(0, source_world, mini=True)[0]._signature()
    target = worker(0, target_world)[0]._signature()
    provenance = {role: {"model": identity(role, world)["model"], "revision": identity(role, world)["model_revision"]}
                  for role, world in (("mini", source_world), ("small", target_world))}
    provenance.update(tokenizer={"id": "fixture", "revision": "pin"}, capture={"revision": "fixture", "precision": "bf16",
                      "settings": {"mini": {"runtime": identity("mini", source_world)},
                                   "small": {"runtime": identity("small", target_world)},
                                   "visits": {"mini": mapping._layout(source), "small": mapping._layout(target)}}})
    generator = torch.Generator().manual_seed(473)
    embeddings = torch.randn(40, 2, 8, generator=generator).bfloat16()
    embeddings[0, 1].zero_()
    shared = {"document_id": "training", "text_sha256": digest("training-text"),
              "mini_input_ids": torch.arange(40), "small_input_ids": torch.arange(40),
              "positions": torch.arange(40), "embeddings": embeddings}
    shared_ref = save_ref(root, "shared.pt", shared)
    manifest = {"format": ridge.FORMAT, "provenance": provenance,
                "documents": [{"id": "training", "split": "train", "text_sha256": shared["text_sha256"], "shared": shared_ref}],
                "maps": []}
    for visit in range(4):
        for state in STATES:
            neighbors = mapping.source_visits(mapping._layout(source), mapping._layout(target), visit)
            spec = {"id": f"{visit}.{state}", "target_visit": visit, "state": state, "source_visits": neighbors}
            dw = mapping._width(source[neighbors[0]], state) * (1 if state in STATES[4:] else source_world)
            tw = mapping._width(target[visit], state) * (1 if state in STATES[4:] else target_world)
            pair = {"document_id": "training", "map_id": spec["id"], "shared_sha256": shared_ref["sha256"],
                    **{k: spec[k] for k in ("state", "target_visit", "source_visits")},
                    "mini_positions": shared["positions"], "small_positions": shared["positions"],
                    "mini": torch.randn(40, 2, dw, generator=generator).bfloat16(),
                    "small": torch.randn(40, tw, generator=generator).bfloat16()}
            spec["shards"] = [{"document_id": "training", **save_ref(root, spec["id"] + ".pt", pair)}]
            manifest["maps"].append(spec)
    manifest["manifest_sha256"] = ridge.digest(manifest)
    path = root / "features.json"
    path.write_text(json.dumps(manifest))
    directory = root / "ridge"
    assert ridge.fit(path, directory, batch_rows=7)["complete"]
    return directory, provenance, target


def arguments(trained, length=9, head=0):
    directory, provenance, target = trained
    source_world = provenance["capture"]["settings"]["mini"]["runtime"]["world"]
    target_world = provenance["capture"]["settings"]["small"]["runtime"]["world"]
    sources = envelope("mini", source_world, length)
    values = torch.arange(length * 8).reshape(length, 8).bfloat16() / 10
    paired = torch.stack((values, torch.cat((torch.zeros_like(values[:1]), values[:-1]))), 1)
    return directory, sources, dict(provenance=provenance, source_input_ids=list(range(length)),
        target_input_ids=list(range(length)), embedding_bundle={"identity": identity("mini", source_world), "embeddings": paired,
            "info": {"token_hash": digest(list(range(length))), "stride": 1, "shape": list(paired.shape),
                     "sha256": mapping._tensor_digest(paired)}}, target_identity=identity("small", target_world),
        target_signature=target, head_input_ids=list(range(head)), heads=envelope("small", target_world, head) if head else None,
        batch_rows=2)


@pytest.mark.parametrize("length,head", [(1, 0), (3, 0), (4, 0), (9, 0), (9, 2), (9, 8)])
def test_actual_ridge_maps_retained_rows_tp_shards_and_native_head(trained, tmp_path, length, head):
    directory, sources, kwargs = arguments(trained, length, head)
    envelopes, receipt = mapping.translate(directory, sources, **kwargs)
    assert receipt["source_identity_sha256"] != receipt["target_identity_sha256"]
    assert receipt["source_input_ids_sha256"] == receipt["target_input_ids_sha256"] == digest(list(range(length)))
    assert receipt["native_head_tokens"] == head and receipt["target_native_context_tokens"] == 0
    assert receipt["translated_context_tokens"] == length - head
    for used in receipt["maps"]:
        visit, state = used["target_visit"], used["state"]
        begin, stop = used["retained_positions"]
        mapped = used["mapped_positions"][0]
        matrix = torch.load(directory / (used["id"] + ".pt"), weights_only=True)["W"]
        features = [mapping._slice(sources, src, state, mapped, stop, "cpu", replicate=state in STATES[4:])
                    for src in used["source_visits"]]
        features.append(kwargs["embedding_bundle"]["embeddings"][mapped:stop].flatten(1).float())
        expected = (torch.cat(features, 1) @ matrix).bfloat16()
        for rank, envelope_out in enumerate(envelopes):
            actual = envelope_out["snapshot"]["states"][visit]["groups"][state].flatten(1)
            width = actual.shape[1]
            prediction = expected if state in STATES[4:] else expected[:, rank * width:(rank + 1) * width]
            torch.testing.assert_close(actual[mapped - begin:], prediction, rtol=0, atol=0)
            if begin < head:
                native = mapping._slice([kwargs["heads"][rank]], visit, state, begin, head, "cpu", replicate=True).bfloat16()
                torch.testing.assert_close(actual[:head - begin], native, rtol=0, atol=0)
        if state in STATES[4:]:
            torch.testing.assert_close(envelopes[0]["snapshot"]["states"][visit]["groups"][state],
                                       envelopes[1]["snapshot"]["states"][visit]["groups"][state], rtol=0, atol=0)
    saved = mapping.save_translated(tmp_path, "mapped", envelopes)
    world = kwargs["target_identity"]["world"]
    assert len(saved["rank_receipts"]) == world and saved["rank_save_wall_seconds"] > 0
    receipts = verify_ranks(tmp_path, "mapped", kwargs["target_identity"], length, digest(list(range(length))), world)
    reloaded = mapping.read_envelopes(tmp_path, "mapped", kwargs["target_identity"], list(range(length)))
    assert [e["rank_receipt"]["sha256"] for e in reloaded] == [r["sha256"] for r in receipts]
    for rank, entry in enumerate(receipts):
        bridge, tables = worker(rank, world, empty=True)
        loaded = load_rank(tmp_path, "mapped", entry)
        bridge.restore_request(loaded, tables)
        exported = bridge.export_request(tables, length, request_id="receiver")
        for expected, actual in zip(loaded["states"], exported["states"], strict=True):
            assert (actual["kv_start"], actual["conv_start"]) == (expected["kv_start"], expected["conv_start"])
            for state in STATES:
                torch.testing.assert_close(actual["groups"][state], expected["groups"][state], rtol=0, atol=0)
    with pytest.raises(ValueError, match="provenance"):
        verify_ranks(tmp_path, "mapped", identity("mini", world), length, digest(list(range(length))), world)


@pytest.mark.parametrize("fault", ["source_ids", "target_ids", "rank", "replica", "position", "embedding_model",
                                  "embedding_digest", "embedding_zero", "embedding_previous", "capture_runtime",
                                  "target_model", "head_ids"])
def test_misalignment_and_provenance_fail_closed(trained, fault):
    directory, sources, kwargs = arguments(trained, head=2)
    kwargs = copy.deepcopy(kwargs)
    if fault == "source_ids":
        kwargs["source_input_ids"][0] += 1
    elif fault == "target_ids":
        kwargs["target_input_ids"][-1] += 1
    elif fault == "rank":
        sources.pop()
    elif fault == "replica":
        if len(sources) == 1:
            pytest.skip("one source rank has no duplicate hidden replica to corrupt")
        sources[1]["snapshot"]["states"][0]["groups"]["conv_attn"][0, 0] += 1
    elif fault == "position":
        sources[0]["snapshot"]["states"][0]["kv_start"] -= 1
    elif fault == "embedding_model":
        kwargs["embedding_bundle"]["identity"] = identity("small", 2)
    elif fault == "embedding_digest":
        kwargs["embedding_bundle"]["embeddings"][1, 0, 0] += 1
    elif fault == "embedding_zero":
        kwargs["embedding_bundle"]["embeddings"][0, 1, 0] = 1
    elif fault == "embedding_previous":
        kwargs["embedding_bundle"]["embeddings"][2, 1, 0] += 1
        kwargs["embedding_bundle"]["info"]["sha256"] = mapping._tensor_digest(kwargs["embedding_bundle"]["embeddings"])
    elif fault == "capture_runtime":
        kwargs["provenance"]["capture"]["settings"]["mini"]["runtime"]["runtime"] = "HF"
    elif fault == "target_model":
        kwargs["target_identity"]["model"] = "wrong-small"
    else:
        kwargs["heads"][0]["prefix_sha256"] = digest([5, 6])
    with pytest.raises(ValueError):
        mapping.translate(directory, sources, **kwargs)


def test_resident_mode_matches_reference_and_never_reads_maps(trained, monkeypatch):
    directory, sources, kwargs = arguments(trained)
    expected, _ = mapping.translate(directory, sources, **kwargs)
    with ResidentRidge(directory, kwargs["provenance"]) as resident:
        monkeypatch.setattr(mapping, "_load_map", lambda *_: pytest.fail("resident application read map"))
        monkeypatch.setattr(mapping, "_check_index", lambda *_: pytest.fail("resident application read index"))
        for _ in range(2):
            actual, receipt = mapping.translate(resident, sources, **kwargs)
            assert receipt["mode"] == "resident" and not receipt["weights_read_per_request"]
            for left, right in zip(expected, actual, strict=True):
                for state1, state2 in zip(left["snapshot"]["states"], right["snapshot"]["states"], strict=True):
                    for name in STATES:
                        torch.testing.assert_close(state1["groups"][name], state2["groups"][name], rtol=0, atol=0)
    with pytest.raises(ValueError, match="closed"):
        mapping.translate(resident, sources, **kwargs)


@pytest.mark.parametrize("field", ["window", "kernel_size"])
def test_insufficient_retained_donor_history_is_not_fabricated(trained, field):
    directory, sources, kwargs = arguments(trained)
    kwargs["target_signature"] = copy.deepcopy(kwargs["target_signature"])
    kwargs["target_signature"][0][field] = 6
    with pytest.raises(ValueError, match="history was evicted"):
        mapping.translate(directory, sources, **kwargs)


def test_query_suffix_does_not_enter_prefix_snapshot(trained):
    directory, sources, kwargs = arguments(trained, length=3)
    result, receipt = mapping.translate(directory, sources, **kwargs)
    for suffix in ([20], [21, 22, 23]):
        whole_request = kwargs["target_input_ids"] + suffix
        assert result[0]["prefix_sha256"] == digest(whole_request[:3])
        assert result[0]["prefix_sha256"] != digest(whole_request)
        assert result[0]["snapshot"]["prefix_length"] == receipt["prefix_length"] == 3


def test_pinned_worker_source_and_released_tp8_geometry():
    root = os.environ.get("INKLING_VLLM_SOURCE_ROOT")
    if not root:
        pytest.skip("pinned source tree is optional; no fabricated backend substitutes")
    verify_source(Path(root), VERSION)
    # One actual released Small rank: one128-wide KV head and FULL4608-wide
    # hidden streams. Geometry validation must not divide hidden width by TP8.
    ranges = ((0, 128), (128, 128), (256, 4608), (4864, 4608))
    visit = VisitBuffers(0, 0, 0, "model.layers.0.attn", "model.layers.0.conv_state",
                         torch.empty(2, 1, 16, 256, dtype=torch.bfloat16),
                         torch.empty(2, 1, 16, 9472, dtype=torch.bfloat16), 128, 4608, 1024, 4, ranges)
    bridge = InklingWorkerState([visit], rank=7, world=8)
    layout = bridge._signature()[0]
    assert mapping._width(layout, "conv_attn") == 4608
    assert mapping._width(layout, "conv_k") == 128
    assert mapping._start(layout, "cached_k", 32768) == 32768 - 1023
    assert mapping._start(layout, "conv_k", 32768) == 32768 - 3


def test_resident_bf16_features_match_frozen_weight_precision(trained):
    directory, sources, kwargs = arguments(trained, length=9, head=2)
    with ResidentRidge(directory, kwargs['provenance'], dtype=torch.bfloat16) as resident:
        envelopes, receipt = mapping.translate(resident, sources, **kwargs)
    assert receipt['weight_dtype'] == 'torch.bfloat16'
    for used in receipt['maps']:
        visit, state = used['target_visit'], used['state']
        start, stop = used['mapped_positions']
        begin = used['retained_positions'][0]
        weights = torch.load(directory / (used['id'] + '.pt'), weights_only=True)['W'].bfloat16()
        features = [mapping._slice(sources, source, state, start, stop, 'cpu', replicate=state in STATES[4:])
                    for source in used['source_visits']]
        features.append(kwargs['embedding_bundle']['embeddings'][start:stop].flatten(1).float())
        expected = torch.cat(features, dim=1).bfloat16() @ weights
        for rank, envelope_out in enumerate(envelopes):
            actual = envelope_out['snapshot']['states'][visit]['groups'][state].flatten(1)
            width = actual.shape[1]
            part = expected if state in STATES[4:] else expected[:, rank*width:(rank+1)*width]
            torch.testing.assert_close(actual[start-begin:], part, rtol=0, atol=0)
