import pytest

from kvt_vllm.inkling_terminal_cache import full_tail_start


@pytest.mark.parametrize('length,start', [(1,0),(8192,0),(8193,0),(16384,0),(16385,8192),
                                         (24576,8192),(32768,16384),(65535,49152)])
def test_final_two_scheduled_chunks_execute_in_full(length, start):
    assert full_tail_start(length, 8192) == start
    chunks = [(i,min(length,i+8192)) for i in range(0,length,8192)]
    full = [(a,b) for a,b in chunks if b > start]
    assert full == chunks[-2:]
    if start:
        assert sum(b-a for a,b in full) >= 8193


def test_tiny_chunk_cannot_claim_convolution_refill():
    with pytest.raises(ValueError):
        full_tail_start(100, 4)


def test_only_terminal_global_skips_after_cache_write_and_native_control_resets(monkeypatch):
    import hashlib
    import inspect
    from pathlib import Path
    from types import SimpleNamespace

    from kvt_vllm import inkling_terminal_cache as module

    class Attention:
        def __init__(self, local):
            self.is_local = local
            self.cache_writes = self.attention_calls = 0

        def _attention(self, positions, q, r, gate, sinks, k, v, kd, vd, tau, output, pass_idx=0):
            self.cache_writes += 1
            self._fa4_attention(SimpleNamespace(num_actual_tokens=len(positions)), None, None,
                                None, None, None, None, None, 0)

        def _fa4_attention(self, *args):
            self.attention_calls += 1

    class Inkling2LoopModel:
        aux_hidden_state_layers = []

        def __init__(self):
            self.layers = [SimpleNamespace(attn=Attention(i % 6 != 5)) for i in range(48)]

        def _run_layer(self, i, p, positions, inputs):
            self.layers[i].attn._attention(positions, *([None]*10), pass_idx=p)
            return inputs

        def forward(self, positions, inputs):
            for i in range(48):
                self._run_layer(i, 0, positions, inputs)
            return inputs

    sha = hashlib.sha256(Path(inspect.getfile(Inkling2LoopModel)).read_bytes()).hexdigest()
    monkeypatch.setattr(module.depth, 'MODEL_SHA256', sha)
    monkeypatch.setattr(module, 'ATTENTION_SHA256', sha)
    inner = Inkling2LoopModel()
    model = SimpleNamespace(model=inner, text_config=SimpleNamespace(layer_visit_ids=lambda i: [i]))
    worker = object.__new__(module.TerminalCacheWorker)
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    worker.inkling_terminal_plan(16385, 8192, True)
    worker.inkling_depth_mode(12)
    for n in (8192, 8192, 1):
        inner.forward(range(n), [0]*n)
    assert inner.layers[5].attn.attention_calls == 3
    assert inner.layers[11].attn.cache_writes == 3
    assert inner.layers[11].attn.attention_calls == 2
    assert [s['cache_only_final_attention'] for s in worker.depth_steps] == [True, False, False]
    assert all(s['visits'] == 12 for s in worker.depth_steps)
    worker.inkling_terminal_plan(10, 8192, False)
    worker.inkling_depth_mode(48)
    inner.forward(range(10), [0]*10)
    assert worker.depth_steps == [dict(tokens=10, visits=48, cache_only_final_attention=False,
                                      original_start=0, native_final_attention_queries=10)]
