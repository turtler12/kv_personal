"""Dedicated deterministic Mini local features at the original token positions."""

import json
import time
from pathlib import Path

import torch

from kvt_vllm import inkling_aux_transfer as auxiliary
from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_fixed_tail_device import DeviceEmbeddingWorker
from kvt_vllm.inkling_local_tail import ACTION, TailArena, tail_plan
from kvt_vllm.inkling_terminal_cache import FinalCacheWritten
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_uninstrumented_generation import UninstrumentedGenerateMixin
from kvt_vllm.inkling_worker import _require


class LocalTailWorker(auxiliary.AuxiliaryWorker):
    def inkling_terminal_plan(self, length, chunk, enabled):
        self.local_tail_active = False
        return super().inkling_terminal_plan(length, chunk, enabled)

    def inkling_local_tail_begin(self, length, chunk):
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        plan = tail_plan(length)
        _require(chunk == 8192, 'fixed local tail currently requires an 8192-token native chunk')
        self.inkling_terminal_plan(length, chunk, True)
        self.inkling_depth_mode(6)
        self.terminal_seen, self.terminal_full_start = plan['start'], length
        self.local_tail_active = True
        if not getattr(self, 'local_tail_hook_installed', False):
            inner = self.model_runner.get_model().model
            native = inner.forward

            def forward(positions, embeddings):
                if self.local_tail_active:
                    with gpu_sync_allowed():
                        expected = torch.arange(self.terminal_seen, self.terminal_seen+len(positions),
                                                device=positions.device, dtype=positions.dtype)
                        _require(torch.equal(positions, expected), 'local tail native positions were rebased')
                return native(positions, embeddings)

            inner.forward = forward
            # A short prefill can use the native decode kernel; its K/V
            # prologue has the same feature-only exit boundary.
            attention = inner.layers[5].attn
            native_decode = attention._decode_attention

            def decode(*args, **kwargs):
                if self.local_tail_active:
                    _require(self.terminal_skip and self.active_depth == 6,
                             'global decode exit outside local feature capture')
                    raise FinalCacheWritten()
                return native_decode(*args, **kwargs)

            attention._decode_attention = decode
            self.local_tail_hook_installed = True
        return plan

    def inkling_local_tail_end(self):
        plan = tail_plan(self.terminal_length)
        traces = self.depth_steps
        self.local_tail_active = False
        position = plan['start']
        for step in traces:
            _require(step['original_start'] == position and step['visits'] == 6
                     and step['cache_only_final_attention'] and step['native_final_attention_queries'] == 0,
                     'local tail executed a different original-position feature path')
            position += step['tokens']
        _require(position == plan['stop'], 'local tail omitted final positions')
        return dict(local_tail=plan, donor_steps=traces, sampler_output_discarded=True)

    def inkling_local_tail_embeddings(self, input_ids, directory, artifact):
        # Full-position normalized input features remain exact, independently
        # of the bounded transformer computation.
        return DeviceEmbeddingWorker.inkling_live_embeddings(self, input_ids, directory, artifact)


class Service(UninstrumentedGenerateMixin, auxiliary.Service):
    scope = 'native-auxiliary-with-fixed-local-mini-features-v1'
    max_chunk_tokens = 16384  # Standalone Small control; bounded Mini still requires exactly8192.

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        settings['worker_extension_cls'] = 'kvt_vllm.inkling_local_tail_service.LocalTailWorker'
        if role == 'mini':
            settings['kv_transfer_config'].update(kv_connector='InklingLocalTailConnector',
                kv_connector_module_path='kvt_vllm.inkling_local_tail_connector')

    def implementation_digest(self):
        return implementation_digest()

    def request(self, route, body, emit):
        if route != '/local-tail-capture':
            return super().request(route, body, emit)
        _require(self.role == 'mini' and body['deployment_sha256'] == self.metadata['deployment_sha256'],
                 'local feature service identity differs')
        ids, artifact = body['input_ids'], body['artifact']
        arena = TailArena(self.root/artifact)
        try:
            _require(arena.config['local_tail'] == tail_plan(len(ids))
                     and arena.config['source']['identity'] == self.info['identity']
                     and arena.config['prefix_sha256'] == digest(ids), 'local feature prefix differs')
            self.llm.collective_rpc('inkling_local_tail_begin',
                                   args=(len(ids), self.metadata['settings']['max_num_batched_tokens']))
            try:
                output = pilot.native_generate(self.llm, ids, {}, capture=True,
                    transfer={'inkling_action': ACTION, 'inkling_artifact': artifact})
            finally:
                traces = self.llm.collective_rpc('inkling_local_tail_end')
            world = self.info['identity']['world']
            deadline = time.monotonic()+120
            while not all((arena.directory/f'source.{r}.ready.json').exists() for r in range(world)):
                _require(time.monotonic() < deadline, 'local feature capture timed out')
                time.sleep(.001)
            embeddings = self.llm.collective_rpc('inkling_local_tail_embeddings',
                                                args=(ids, str(self.root), artifact))
            _require(len(traces) == world and sorted(r['rank'] for r in embeddings) == list(range(world)),
                     'local feature capture omitted worker ranks')
            return dict(artifact=artifact, generation=arena.config['generation'], request_id=output.request_id,
                        rank_receipts=[arena.ready('source', r) for r in range(world)],
                        local_tail_traces=traces, full_position_embeddings=embeddings,
                        full_global_cache_available=False,
                        capture_profiles=[json.loads((arena.directory/f'source.{r}.profile.json').read_text())
                                          for r in range(world)])
        finally:
            arena.close()


def implementation_digest():
    return digest([auxiliary.implementation_digest(), *[file_digest(Path(__file__).with_name(name)) for name in
                   ('inkling_local_tail.py', 'inkling_local_tail_connector.py', 'inkling_local_tail_service.py',
                    'inkling_uninstrumented_generation.py')]])


if __name__ == '__main__':
    def unsupported_measurement(args):
        raise ValueError('local feature capture requires the dedicated auxiliary recipe client')

    fast.main(service=Service, measurement=unsupported_measurement)
