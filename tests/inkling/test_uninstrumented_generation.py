from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_uninstrumented_generation as generation


class Fixture(generation.UninstrumentedGenerateMixin):
    role = 'small'
    maximum = 100
    metadata = {'deployment_sha256': 'pinned'}
    root = 'root'

    def __init__(self, events):
        self.clocks = {'fresh': {}}
        self.llm = SimpleNamespace(collective_rpc=lambda *a, **k: pytest.fail('unexpected diagnostic RPC'))
        self.verify_target = lambda *a: events.append('validate') or [{'rank': i} for i in range(8)]


@pytest.mark.parametrize('prefix', [0, 12])
def test_token_emitted_before_full_audit_without_diagnostic_rpcs(monkeypatch, prefix):
    events, generated = [], []
    service = Fixture(events)

    def native(llm, ids, options, transfer):
        generated.append((ids, options, transfer))
        events.append('generate')
        return SimpleNamespace(outputs=[SimpleNamespace(token_ids=[200001])])

    monkeypatch.setattr(generation.pilot, 'native_generate', native)
    monkeypatch.setattr(generation.pilot, 'loaded_request_id', lambda *a: 'request')
    monkeypatch.setattr(generation.pilot, 'verify_loaded',
                        lambda *a: events.append('audit') or [{'rank': i} for i in range(8)])
    monkeypatch.setattr(generation, 'engine_timing', lambda *a: {})
    body = dict(nonce='fresh', deployment_sha256='pinned', input_ids=list(range(30)))
    if prefix:
        body.update(artifact='native-state', prefix_length=prefix)
    reply = service.request('/generate', body, lambda event: events.append('emit'))
    assert generated[0][1] == dict(temperature=0, seed=42, max_tokens=1)
    assert reply['injected_tokens'] == prefix and reply['native_prompt_tokens'] == 30-prefix
    assert reply['diagnostic_clock_rpcs'] is False and not service.clocks
    assert events == (['validate', 'generate', 'emit', 'audit'] if prefix else ['generate', 'emit'])
    assert len(reply['load_receipts']) == (8 if prefix else 0)
