"""Bounded-memory Mini input features from a native normalized vocabulary.

The vocabulary is captured once from the pinned native embed_input_ids method.
All TP ranks must participate in that capture; only rank zero writes the table.
This helper does not establish GPU equivalence or alter the active serving path.
Before integration, compare every requested row with native paired features.
"""

import inspect
from dataclasses import dataclass
from pathlib import Path

import torch

from kvt_vllm.inkling_capture_embeddings import EMBEDDING_SOURCE_SHA256
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require


@torch.inference_mode()
def capture_native_vocabulary(model, destination, *, rank, world, vocabulary_size, identity,
                              chunk_rows=8192, source_sha256=EMBEDDING_SOURCE_SHA256):
    """Call the native TP lookup+normalization, without a transformer forward.

    The caller owns destination's lifetime and synchronizes before publication.
    Rank zero receives a BF16 [vocabulary_size, hidden_size] destination; every
    other rank receives None, but still enters every native TP collective.
    """
    _require(type(rank) is int and type(world) is int and 0 <= rank < world,
             'invalid vocabulary capture rank')
    _require(type(vocabulary_size) is int and vocabulary_size > 0
             and type(chunk_rows) is int and chunk_rows > 0, 'invalid vocabulary capture extent')
    actual_source = file_digest(Path(inspect.getfile(type(model).embed_input_ids)))
    _require(actual_source == source_sha256, 'native normalized embedding implementation changed')
    device = model.embed_tokens.weight.device
    if rank == 0:
        _require(destination is not None and destination.ndim == 2
                 and destination.shape[0] == vocabulary_size and destination.dtype == torch.bfloat16
                 and destination.device == device and destination.is_contiguous(),
                 'normalized vocabulary destination differs')
    else:
        _require(destination is None, 'only rank zero owns the normalized vocabulary')
    width, chunks = None, []
    for start in range(0, vocabulary_size, chunk_rows):
        stop = min(vocabulary_size, start+chunk_rows)
        ids = torch.arange(start, stop, dtype=torch.long, device=device)
        value = model.embed_input_ids(ids)
        _require(value.ndim == 2 and len(value) == stop-start and value.dtype == torch.bfloat16
                 and value.device == device, 'native normalized vocabulary output differs')
        width = value.shape[1] if width is None else width
        _require(value.shape[1] == width, 'native embedding width changed between chunks')
        if rank == 0:
            _require(destination.shape[1] == width, 'normalized vocabulary width differs')
            destination[start:stop].copy_(value)
        chunks.append(dict(start=start, stop=stop))
    return dict(format='inkling-native-normalized-vocabulary-v1', rank=rank, world=world,
                identity=identity, vocabulary_size=vocabulary_size, hidden_size=width,
                dtype=str(torch.bfloat16), embedding_source_sha256=actual_source, chunks=chunks,
                transformer_executed=False, table_bytes=vocabulary_size*width*2,
                gpu_equivalence_claim=False)


@dataclass(frozen=True)
class BoundEmbeddingFeatures:
    table: torch.Tensor
    input_ids: torch.Tensor
    input_ids_sha256: str
    source_identity_sha256: str

    @torch.inference_mode()
    def rows(self, start, stop):
        """Return original absolute-position t/t−1 features, with no rebasing."""
        _require(type(start) is int and type(stop) is int and 0 <= start < stop <= len(self.input_ids),
                 'paired embedding range lies outside the original prompt')
        result = torch.empty((stop-start, 2, self.table.shape[1]),
                             dtype=self.table.dtype, device=self.table.device)
        result[:, 0].copy_(self.table.index_select(0, self.input_ids[start:stop]))
        previous_start = max(start, 1)
        if previous_start < stop:
            result[previous_start-start:, 1].copy_(
                self.table.index_select(0, self.input_ids[previous_start-1:stop-1]))
        if start == 0:
            result[0, 1].zero_()
        return result


class NormalizedEmbeddingTable:
    """Bind a validated native feature table to original token IDs."""

    def __init__(self, table, capture):
        _require(capture['format'] == 'inkling-native-normalized-vocabulary-v1'
                 and capture['rank'] == 0 and table.dtype == torch.bfloat16
                 and table.is_contiguous()
                 and tuple(table.shape) == (capture['vocabulary_size'], capture['hidden_size']),
                 'normalized table does not match its capture receipt')
        self.table = table
        self.source_identity_sha256 = digest(capture['identity'])

    def bind(self, input_ids, *, expected_identity):
        _require(digest(expected_identity) == self.source_identity_sha256,
                 'normalized vocabulary belongs to a different native model')
        _require(isinstance(input_ids, list) and input_ids
                 and all(type(i) is int and 0 <= i < len(self.table) for i in input_ids),
                 'invalid original token ID for normalized vocabulary')
        return BoundEmbeddingFeatures(self.table,
            torch.tensor(input_ids, dtype=torch.long, device=self.table.device),
            digest(input_ids), self.source_identity_sha256)


@torch.inference_mode()
def audit_native_rows(model, features, input_ids, *, rank, chunk_rows=8192):
    """All TP ranks replay native lookups; rank zero checks all paired bytes.

    This audit is outside timing. A caller still has to establish the pinned
    model identity and call it on every TP rank, just like vocabulary capture.
    """
    _require(type(rank) is int and rank >= 0 and input_ids
             and type(chunk_rows) is int and chunk_rows > 0, 'invalid embedding audit request')
    if rank == 0:
        _require(features is not None and features.input_ids_sha256 == digest(input_ids),
                 'embedding audit prompt differs from bound features')
    else:
        _require(features is None, 'only rank zero compares normalized vocabulary rows')
    device = model.embed_tokens.weight.device
    ids = torch.tensor(input_ids, dtype=torch.long, device=device)
    previous, count, chunks = None, 0, []
    for start in range(0, len(ids), chunk_rows):
        value = model.embed_input_ids(ids[start:start+chunk_rows])
        if rank == 0:
            expected = torch.empty((len(value), 2, value.shape[1]), dtype=value.dtype, device=device)
            expected[:, 0].copy_(value)
            expected[1:, 1].copy_(value[:-1])
            if previous is None:
                expected[0, 1].zero_()
            else:
                expected[0, 1].copy_(previous)
            actual = features.rows(start, start+len(value)).to(device)
            _require(torch.equal(actual, expected), 'normalized vocabulary differs from native paired features')
            previous = value[-1].clone()
            count += expected.numel()*expected.element_size()
        chunks.append(dict(start=start, stop=start+len(value)))
    return dict(rank=rank, prefix_sha256=digest(input_ids), tokens=len(ids), chunks=chunks,
                compared_bytes=count, all_paired_rows_equal=True if rank == 0 else None,
                native_device=str(device), timing_claim=False)
