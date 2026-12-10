"""Skip unconsumed final-layer attention on early chunks, then refill its conv tails.

The final two complete scheduled chunks run normally. No state or attention row
is selected by content. This optimization is valid only after byte-parity gates.
"""

import hashlib
import inspect
import json
import time
from pathlib import Path

from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm import inkling_fused_transfer as fused
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_early_donor import EndOfFeatures
from kvt_vllm.inkling_small_aux import SmallAuxMixin
from kvt_vllm.inkling_speed_profile import SpeedProfileMixin
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require

ATTENTION_SHA256 = 'e9ef75a3cb380982d6ab15f921e38d506caa11f389b1fd184d6439216ab73e12'
SCOPE = 'trained-depth-terminal-cache-refill-v1'


class FinalCacheWritten(Exception):
    pass


def full_tail_start(length, chunk):
    _require(type(length) is int and length > 0 and type(chunk) is int and chunk >= 16,
             'invalid chunk/prefix extent')
    return max(0, ((length + chunk - 1)//chunk - 2)*chunk)


class TerminalCacheWorker(SmallAuxMixin, SpeedProfileMixin, depth.DepthWorker):
    def inkling_terminal_plan(self, length, chunk, enabled):
        _require(type(enabled) is bool, 'explicit cache-only mode required')
        self.terminal_length, self.terminal_chunk = length, chunk
        self.terminal_enabled = enabled
        self.terminal_full_start = full_tail_start(length, chunk)
        self.terminal_seen = 0

    def inkling_depth_mode(self, requested):
        _require(requested in depth.DEPTHS, 'unsupported donor depth')
        model = self.model_runner.get_model()
        inner = model.model
        if not getattr(self, 'terminal_hook_installed', False):
            _require(type(inner).__name__ == 'Inkling2LoopModel' and not inner.aux_hidden_state_layers
                     and hashlib.sha256(Path(inspect.getfile(type(inner))).read_bytes()).hexdigest() == depth.MODEL_SHA256,
                     'unknown donor loop implementation')
            native_forward, native_visit = inner.forward, inner._run_layer
            for physical, layer in enumerate(inner.layers):
                att = layer.attn
                if att.is_local:
                    continue
                _require(hashlib.sha256(Path(inspect.getfile(type(att))).read_bytes()).hexdigest() == ATTENTION_SHA256,
                         'unknown final attention prologue')

                def install(att, physical):
                    original, kernel = att._attention, att._fa4_attention
                    current = {}

                    def before(positions, q, r, gate, sinks, k, v, kd, vd, tau, output, pass_idx=0):
                        current['logical'] = model.text_config.layer_visit_ids(physical)[pass_idx]
                        return original(positions, q, r, gate, sinks, k, v, kd, vd, tau, output, pass_idx)

                    def attention(md, cache, q, rel, out, lse, splits, scheduler, decodes):
                        if self.terminal_skip and current['logical'] == self.active_depth-1:
                            _require(decodes == 0 and md.num_actual_tokens == self.terminal_current_tokens,
                                     'cache-only exit requires one complete prefill chunk')
                            # Native attention_prologue already stored KV and conv K/V.
                            raise FinalCacheWritten()
                        return kernel(md, cache, q, rel, out, lse, splits, scheduler, decodes)

                    att._attention, att._fa4_attention = before, attention

                install(att, physical)

            def visit(i, p, *args, **kwargs):
                logical = model.text_config.layer_visit_ids(i)[p]
                _require(logical == len(self.depth_current_visits), 'donor visit order changed')
                try:
                    result = native_visit(i, p, *args, **kwargs)
                except FinalCacheWritten:
                    _require(logical == self.active_depth-1 and self.terminal_skip,
                             'cache-only exit escaped the final logical visit')
                    self.depth_current_visits.append(logical)
                    self.terminal_did_skip = True
                    raise EndOfFeatures() from None
                self.depth_current_visits.append(logical)
                if self.active_depth < 48 and logical == self.active_depth-1:
                    raise EndOfFeatures()
                return result

            def forward(positions, inputs_embeds):
                self.depth_current_visits, self.terminal_did_skip = [], False
                n = len(positions)
                _require(n == min(self.terminal_chunk, self.terminal_length-self.terminal_seen),
                         'unexpected chunk schedule; terminal-history proof does not apply')
                self.terminal_current_tokens = n
                self.terminal_skip = (self.terminal_enabled and self.active_depth < 48
                                      and self.terminal_seen+n <= self.terminal_full_start)
                try:
                    result = native_forward(positions, inputs_embeds)
                except EndOfFeatures:
                    result = inputs_embeds
                _require(self.depth_current_visits == list(range(self.active_depth)), 'wrong logical depth')
                _require(self.terminal_did_skip == self.terminal_skip, 'planned cache-only exit was not reached')
                self.depth_steps.append(dict(tokens=n, visits=self.active_depth,
                    cache_only_final_attention=self.terminal_did_skip, original_start=self.terminal_seen,
                    native_final_attention_queries=0 if self.terminal_did_skip else n))
                self.terminal_seen += n
                return result

            inner._run_layer, inner.forward = visit, forward
            self.terminal_hook_installed = True
        self.active_depth, self.depth_steps = requested, []


class Service(fused.Service):
    scope = SCOPE

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        settings['worker_extension_cls'] = 'kvt_vllm.inkling_terminal_cache.TerminalCacheWorker'

    def implementation_digest(self):
        return implementation_digest()

    def request(self, route, body, emit):
        if route in {'/profile-next', '/aux-floor'}:
            _require(self.role == 'small' and body['deployment_sha256'] == self.metadata['deployment_sha256'],
                     'diagnostic receiver identity differs')
            if route == '/profile-next':
                self.llm.collective_rpc('inkling_speed_profile_begin')
                self.profile_pending = True
                return dict(armed=True, diagnostic_only=True)
            from kvt_vllm import inkling_pilot as pilot

            ids = body['input_ids']
            _require(1 < len(ids) < self.maximum, 'auxiliary prompt extent invalid')
            anchor = body.get('anchor_visit', 5)
            _require(anchor in {5, 11}, 'unsupported native auxiliary anchor')
            self.llm.collective_rpc('inkling_aux_begin', args=(body['nonce'], len(ids), digest(ids), True, False, anchor))
            start = time.perf_counter()
            pilot.native_generate(self.llm, ids, dict(temperature=0, seed=42, max_tokens=1))
            seconds = time.perf_counter()-start
            traces = self.llm.collective_rpc('inkling_aux_end', args=(str(self.root),))
            _require(len(traces) == self.info['identity']['world'], 'missing auxiliary ranks')
            return dict(seconds=seconds, actual_prompt_tokens=len(ids), input_ids_sha256=digest(ids),
                        sampler_discarded=True, capture=False, floor_only=True, anchor_visit=anchor, traces=traces)
        if self.role == 'mini' and route in {'/capture', '/native-mini'}:
            requested = 48 if route == '/native-mini' else json.loads(
                (self.root/body['artifact']/'arena.json').read_text())['source_visit_limit']
            self.llm.collective_rpc('inkling_terminal_plan', args=(len(body['input_ids']),
                self.metadata['settings']['max_num_batched_tokens'], requested < 48))
        result = super().request(route, body, emit)
        if route == '/generate' and getattr(self, 'profile_pending', False):
            result['diagnostic_model_profile'] = self.llm.collective_rpc('inkling_speed_profile_end')
            self.profile_pending = False
        return result


def implementation_digest():
    return digest([fused.implementation_digest(), *[file_digest(Path(__file__).with_name(name)) for name in
                   ('inkling_terminal_cache.py', 'inkling_speed_profile.py', 'inkling_small_aux.py')]])


create_arena = fused.create_arena
resident_class = fused.resident_class
FastMapper = fused.FastMapper
reference_check = fused.reference_check


def measure(args):
    try:
        return fast.measure(args, create=create_arena, mapper_class=FastMapper,
                            implementation=implementation_digest, scope=SCOPE, resident_class=resident_class)
    finally:
        POOL.clear()


if __name__ == '__main__':
    fast.main(service=Service, measurement=measure)
