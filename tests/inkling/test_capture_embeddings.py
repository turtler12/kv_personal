import pytest
import torch

from kvt_vllm.inkling_capture_embeddings import write_pairs


@pytest.mark.parametrize('chunks', [[1], [7], [1,1,1], [8192,1], [8192,8192,1]])
def test_native_embedding_pairing_matches_second_pass_across_chunks(chunks):
    values = torch.arange(sum(chunks)*4, dtype=torch.float32).view(-1,4).to(torch.bfloat16)
    destination = torch.full((len(values),2,4), float('nan'), dtype=torch.bfloat16)
    start = 0
    for count in chunks:
        write_pairs(destination, values[start:start+count], start)
        start += count
    expected = torch.stack([values, torch.cat([torch.zeros_like(values[:1]),values[:-1]])], dim=1)
    assert torch.equal(destination.view(torch.uint8), expected.view(torch.uint8))


def test_invalid_embedding_extent_fails_before_writes():
    destination = torch.full((4,2,4), -1, dtype=torch.bfloat16)
    before = destination.clone()
    with pytest.raises(ValueError, match='extent'):
        write_pairs(destination, torch.zeros((2,4), dtype=torch.bfloat16), 3)
    assert torch.equal(destination, before)


def test_binding_reuses_verified_hook_and_publishes_once_per_request(monkeypatch, tmp_path):
    import contextlib
    import hashlib
    import inspect
    import sys
    from pathlib import Path
    from types import ModuleType, SimpleNamespace

    from kvt_vllm import inkling_capture_embeddings as module
    from kvt_vllm.inkling_transfer import digest

    distributed = ModuleType('vllm.distributed')
    distributed.get_tensor_model_parallel_rank = lambda: 0
    gpu_sync = ModuleType('vllm.utils.gpu_sync_debug')
    gpu_sync.gpu_sync_allowed = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, 'vllm.distributed', distributed)
    monkeypatch.setitem(sys.modules, 'vllm.utils.gpu_sync_debug', gpu_sync)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: None)
    arenas = []

    class Arena:
        def __init__(self, path):
            self.config = dict(length=3, prefix_sha256=digest([1,2,3]), generation=str(path))
            self.value = torch.full((3,2,4), float('nan'), dtype=torch.bfloat16)
            self.claims, self.published, self.closed = [], [], False
            arenas.append(self)

        def tensor(self, key):
            assert key == 'embeddings'
            return self.value

        def claim(self, role):
            self.claims.append(role)

        def publish(self, *args):
            self.published.append(args)

        def close(self):
            self.closed = True

    class Model:
        def embed_input_ids(self, ids):
            return ids[:,None].expand(-1,4).to(torch.bfloat16)

    model = Model()
    monkeypatch.setattr(module, 'EMBEDDING_SOURCE_SHA256', hashlib.sha256(Path(inspect.getfile(Model)).read_bytes()).hexdigest())
    monkeypatch.setattr(module, 'DeviceArena', Arena)
    worker = module.CaptureEmbeddingMixin()
    worker.model_runner = SimpleNamespace(get_model=lambda: SimpleNamespace(model=model))
    for artifact in ['a'*64, 'b'*64]:
        worker.inkling_bind_embedding_capture([1,2,3], str(tmp_path), artifact)
        model.embed_input_ids(torch.tensor([1,2]))
        model.embed_input_ids(torch.tensor([3]))
        result = worker.inkling_live_embeddings([1,2,3], str(tmp_path), artifact)
        assert result['second_embedding_pass'] is False and result['chunks'] == [dict(start=0,stop=2), dict(start=2,stop=3)]
        assert worker.embedding_capture is None and arenas[-1].closed
        assert arenas[-1].claims == ['embeddings'] and len(arenas[-1].published) == 1
        assert torch.equal(arenas[-1].value[:,1,0], torch.tensor([0,1,2], dtype=torch.bfloat16))
