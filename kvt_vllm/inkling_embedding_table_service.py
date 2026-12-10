"""Isolated native-table GPU audit; ordinary transfer behavior is unchanged."""

from pathlib import Path

import torch

from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm import inkling_local_tail_service as local
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_embedding_table import NormalizedEmbeddingTable, audit_native_rows, capture_native_vocabulary
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require


class Worker(local.LocalTailWorker):
    @torch.inference_mode()
    def inkling_normalized_table_audit(self, identity, prompts):
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        info = pilot.worker_geometry(self, identity['model_revision'])
        _require(info['identity'] == identity and identity['world'] == 8,
                 'normalized table audit native identity differs')
        _require(getattr(self, 'embedding_capture', None) is None,
                 'cannot audit vocabulary during an active feature capture')
        native = self.model_runner.get_model()
        rank, model, config = info['rank'], native.model, native.text_config
        vocab, hidden = int(config.vocab_size), int(config.hidden_size)
        table = torch.empty((vocab, hidden), dtype=torch.bfloat16,
                            device=model.embed_tokens.weight.device) if rank == 0 else None
        with gpu_sync_allowed():
            capture = capture_native_vocabulary(model, table, rank=rank, world=8,
                                                vocabulary_size=vocab, identity=identity)
            lookup = NormalizedEmbeddingTable(table, capture) if rank == 0 else None
            records = []
            for ids in prompts:
                bound = lookup.bind(ids, expected_identity=identity) if lookup is not None else None
                records.append(audit_native_rows(model, bound, ids, rank=rank))
            torch.cuda.synchronize(model.embed_tokens.weight.device)
        return dict(rank=rank, capture=capture, prompts=records,
                    implementation_sha256=implementation_digest(), timing_claim=False,
                    full_mapper_integration=False)


class Service(local.Service):
    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        settings['worker_extension_cls'] = 'kvt_vllm.inkling_embedding_table_service.Worker'

    def implementation_digest(self):
        return implementation_digest()

    def request(self, route, body, emit):
        if route != '/embedding-table-audit':
            return super().request(route, body, emit)
        _require(self.role == 'mini' and body['deployment_sha256'] == self.metadata['deployment_sha256'],
                 'normalized table audit is for the frozen Mini service')
        prompts = body['prompts']
        _require(isinstance(prompts, list) and 2 <= len(prompts) <= 4
                 and all(isinstance(ids, list) and ids
                         and all(type(i) is int and i >= 0 for i in ids) for ids in prompts),
                 'requires two to four explicit original token sequences')
        replies = self.llm.collective_rpc('inkling_normalized_table_audit', args=(self.info['identity'], prompts))
        return dict(ranks=replies, implementation_sha256=implementation_digest(),
                    input_ids_sha256=[digest(ids) for ids in prompts], timing_claim=False)


def implementation_digest():
    return digest([local.implementation_digest(), *[file_digest(Path(__file__).with_name(name)) for name in
                   ('inkling_embedding_table.py', 'inkling_embedding_table_service.py')]])


if __name__ == '__main__':
    def unsupported_measurement(args):
        raise ValueError('use the explicit table audit or auxiliary timing clients')

    fast.main(service=Service, measurement=unsupported_measurement)
