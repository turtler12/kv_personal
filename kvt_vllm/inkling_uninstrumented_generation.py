"""Ordinary first-token serving without per-request diagnostic clock RPCs.

Client wall-clock TTFT still includes validation, restored state, and sampling.
All native load receipts remain mandatory; only optional synchronized logits
instrumentation is absent. Explicit diagnostic profiling remains available.
"""

import time

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_compact_timing import engine_timing
from kvt_vllm.inkling_worker import _require


class UninstrumentedGenerateMixin:
    def request(self, route, body, emit):
        if route != '/generate':
            return super().request(route, body, emit)
        _require(self.role == 'small' and body['deployment_sha256'] == self.metadata['deployment_sha256'],
                 'uninstrumented generation deployment differs')
        nonce, ids = body['nonce'], body['input_ids']
        _require(nonce in self.clocks and isinstance(ids, list) and 1 < len(ids) < self.maximum
                 and all(type(v) is int and v >= 0 for v in ids), 'invalid generation request or clock')
        self.clocks.pop(nonce)
        start = time.perf_counter()
        artifact, prefix = body.get('artifact'), body.get('prefix_length', 0)
        ranks, transfer = [], None
        _require((artifact is None and prefix == 0)
                 or (artifact and type(prefix) is int and 0 < prefix < len(ids)), 'invalid restored prefix')
        if artifact:
            ranks = self.verify_target(artifact, prefix, ids)
            transfer = dict(inkling_action='load', inkling_artifact=artifact, inkling_prefix_length=prefix)
        validated = time.perf_counter()
        started_ns = time.time_ns()
        result = pilot.native_generate(self.llm, ids, dict(temperature=0, seed=42, max_tokens=1), transfer=transfer)
        tokens = list(result.outputs[0].token_ids)
        _require(len(tokens) == 1, 'one native output token required')
        emit(dict(event='token', token_ids=tokens, nonce=nonce))
        emitted = time.perf_counter()
        loaded = []
        if artifact:
            request_id = pilot.loaded_request_id(result, artifact, prefix, len(ids))
            loaded = pilot.verify_loaded(self.root, artifact, ranks,
                                         dict(boundary={'input_ids': ids}, prefix_length=prefix),
                                         request_id, started_ns)
        reply = dict(token_ids=tokens, load_receipts=loaded,
                     timing=engine_timing(result, emitted-validated),
                     prefill_timing=dict(prefill_to_logits_ms=None, basis='client-wall-TTFT',
                                         reason='optional synchronized logits diagnostics disabled'),
                     original_prompt_tokens=len(ids), injected_tokens=prefix, native_prompt_tokens=len(ids)-prefix,
                     server_phases_ms=dict(prefix_validation=(validated-start)*1000,
                                           native_generate_to_emit=(emitted-validated)*1000),
                     diagnostic_clock_rpcs=False)
        if getattr(self, 'profile_pending', False):
            reply['diagnostic_model_profile'] = self.llm.collective_rpc('inkling_speed_profile_end')
            self.profile_pending = False
        return reply
