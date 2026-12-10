from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kvt_vllm.inkling_embedding_table import NormalizedEmbeddingTable, audit_native_rows, capture_native_vocabulary
from kvt_vllm.inkling_transfer import digest, file_digest


class NativeEmbeddingFixture:
    def __init__(self):
        self.embed_tokens = SimpleNamespace(weight=torch.arange(36).reshape(9, 4).to(torch.bfloat16))
        self.calls = []

    def embed_input_ids(self, ids):
        self.calls.append(ids.tolist())
        x = self.embed_tokens.weight[ids].float()
        return (x / (x.square().mean(-1, keepdim=True)+1e-6).sqrt()).to(torch.bfloat16)


def table_fixture():
    native = NativeEmbeddingFixture()
    table = torch.empty(9, 4, dtype=torch.bfloat16)
    identity = dict(model_revision='frozen-mini', world=2)
    receipt = capture_native_vocabulary(native, table, rank=0, world=2, vocabulary_size=9,
        identity=identity, chunk_rows=4, source_sha256=file_digest(Path(__file__)))
    return native, NormalizedEmbeddingTable(table, receipt), receipt, identity


def test_vocabulary_covers_each_id_once_and_non_owner_participates_in_every_collective():
    native, table, receipt, identity = table_fixture()
    assert native.calls == [[0, 1, 2, 3], [4, 5, 6, 7], [8]]
    other = NativeEmbeddingFixture()
    other_receipt = capture_native_vocabulary(other, None, rank=1, world=2, vocabulary_size=9,
        identity=identity, chunk_rows=4, source_sha256=file_digest(Path(__file__)))
    assert other.calls == native.calls and other_receipt['chunks'] == receipt['chunks']
    assert receipt['table_bytes'] == table.table.numel()*2
    assert receipt['gpu_equivalence_claim'] is False
    assert receipt['transformer_executed'] is False


@pytest.mark.parametrize('start,stop', [(0, 1), (0, 7), (1, 2), (3, 6), (6, 7)])
def test_chunked_lookup_preserves_original_previous_token_at_every_boundary(start, stop):
    native, table, _, identity = table_fixture()
    ids = [3, 0, 8, 3, 4, 8, 1]
    bound = table.bind(ids, expected_identity=identity)
    full = native.embed_input_ids(torch.tensor(ids))
    reference = torch.stack((full, torch.cat((torch.zeros_like(full[:1]), full[:-1]))), dim=1)
    assert torch.equal(bound.rows(start, stop), reference[start:stop])
    assert bound.input_ids_sha256 == digest(ids)
    # This allocation scales with the requested batch, not full context length.
    assert bound.rows(start, stop).numel() == (stop-start)*2*full.shape[1]


def test_binding_rejects_another_native_model_and_invalid_ids_before_device_lookup():
    _, table, _, identity = table_fixture()
    with pytest.raises(ValueError, match='different native model'):
        table.bind([0], expected_identity={**identity, 'model_revision': 'other'})
    for ids in ([], [9], [-1], [True], [1.0]):
        with pytest.raises(ValueError, match='original token ID'):
            table.bind(ids, expected_identity=identity)


def test_capture_rejects_changed_native_implementation_and_wrong_owner():
    model = NativeEmbeddingFixture()
    with pytest.raises(ValueError, match='implementation changed'):
        capture_native_vocabulary(model, None, rank=1, world=2, vocabulary_size=9,
            identity={}, source_sha256='0'*64)
    with pytest.raises(ValueError, match='only rank zero'):
        capture_native_vocabulary(model, torch.empty(9, 4, dtype=torch.bfloat16), rank=1,
            world=2, vocabulary_size=9, identity={}, source_sha256=file_digest(Path(__file__)))


def test_binding_rejects_rebased_or_empty_ranges():
    _, table, _, identity = table_fixture()
    features = table.bind([2, 3], expected_identity=identity)
    for start, stop in ((-1, 1), (1, 1), (1, 3)):
        with pytest.raises(ValueError, match='original prompt'):
            features.rows(start, stop)


@pytest.mark.parametrize('chunk', [1, 4, 8])
def test_full_native_audit_checks_every_pair_including_partial_final_chunk(chunk):
    native, table, _, identity = table_fixture()
    ids = [0, 4, 1, 2, 2, 8, 3, 1, 0]
    result = audit_native_rows(native, table.bind(ids, expected_identity=identity), ids,
                               rank=0, chunk_rows=chunk)
    assert result['all_paired_rows_equal']
    assert result['compared_bytes'] == len(ids)*2*4*2
    assert result['chunks'][-1]['stop'] == len(ids)
    assert result['timing_claim'] is False


def test_native_audit_does_not_hide_a_corrupt_table_or_changed_prompt():
    native, table, _, identity = table_fixture()
    bound = table.bind([3, 2, 4], expected_identity=identity)
    with pytest.raises(ValueError, match='prompt differs'):
        audit_native_rows(native, bound, [2, 3, 4], rank=0)
    table.table[3, 0] += 1
    with pytest.raises(ValueError, match='differs from native paired'):
        audit_native_rows(native, bound, [3, 2, 4], rank=0)
