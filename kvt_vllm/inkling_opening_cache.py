"""Bounded exact-template cache; cold native computation is charged on first use."""

import shutil
import time
from collections import OrderedDict

import torch

from kvt_vllm.inkling_transfer import digest
from kvt_vllm.inkling_worker import _require


class OpeningCache:
    def __init__(self, client, directory, factory, *, namespace, capacity=8):
        _require(type(capacity) is int and capacity > 0, 'invalid opening cache capacity')
        self.client, self.directory, self.factory = client, directory, factory
        self.namespace, self.capacity, self.entries = namespace, capacity, OrderedDict()

    def get(self, ids, nonce):
        _require(len(ids) == 12, 'opening reuse currently supports the exact twelve-token chat opening')
        key = digest([self.client.metadata['identity'], self.client.metadata['implementation_sha256'], ids])
        began = time.perf_counter()
        warm = key in self.entries
        if warm:
            entry = self.entries.pop(key)
            _require(entry['ids'] == tuple(ids), 'opening token identity changed')
        else:
            artifact = digest([nonce, self.namespace, 'exact-opening', key])
            arena = self.factory(self.directory/'small'/artifact,
                                 self.client.metadata, self.client.metadata, ids)
            try:
                reply = self.client.call('/head-capture', dict(nonce=nonce, input_ids=ids, artifact=artifact))
                world = self.client.metadata['identity']['world']
                for rank in range(world):
                    arena.ready('source', rank)
                    arena.claim('target', rank)
                    source, target = arena.local_buffer(f'source/{rank}'), arena.local_buffer(f'target/{rank}')
                    _require(source.shape == target.shape and bool(torch.isfinite(source).all()),
                             'native opening packed state differs or is nonfinite')
                    target.copy_(source)
                    if target.is_cuda:
                        torch.cuda.synchronize(target.device)
                    arena.publish('target', rank, reply['request_id'])
                entry = dict(ids=tuple(ids), artifact=artifact, arena=arena, heads=arena.envelopes('source'),
                             first_request_nonce=nonce)
            except BaseException:
                arena.close()
                shutil.rmtree(arena.directory)
                raise
        self.entries[key] = entry
        while len(self.entries) > self.capacity:
            _, old = self.entries.popitem(last=False)
            old['arena'].close()
            shutil.rmtree(old['arena'].directory)
        receipt = dict(policy='exact-token-opening-cache-v1', namespace=self.namespace, key=key,
                       input_ids_sha256=digest(ids), tokens=len(ids), warm_hit=warm,
                       first_request_nonce=entry['first_request_nonce'],
                       operation_seconds=time.perf_counter()-began,
                       cold_fill_charged_to_first_request=True,
                       model_identity=self.client.metadata['identity'])
        return entry, receipt

    def close(self):
        for entry in self.entries.values():
            entry['arena'].close()
            shutil.rmtree(entry['arena'].directory)
        self.entries.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
