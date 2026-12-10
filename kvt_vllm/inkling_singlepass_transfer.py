"""Terminal-cache transfer with exact embedding features from the same Mini pass."""

from pathlib import Path

from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm import inkling_terminal_cache as terminal
from kvt_vllm.inkling_capture_embeddings import CaptureEmbeddingMixin
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require

SCOPE = 'trained-depth-single-prefill-embedding-capture-v1'


class SinglePassWorker(CaptureEmbeddingMixin, terminal.TerminalCacheWorker):
    pass


class Service(terminal.Service):
    scope = SCOPE

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        settings['worker_extension_cls'] = 'kvt_vllm.inkling_singlepass_transfer.SinglePassWorker'

    def implementation_digest(self):
        return implementation_digest()

    def request(self, route, body, emit):
        if route == '/embedding-reference':
            _require(self.role == 'mini' and body['deployment_sha256'] == self.metadata['deployment_sha256'],
                     'embedding reference deployment differs')
            return self.llm.collective_rpc('inkling_check_native_embeddings',
                args=(body['input_ids'], str(self.root), body['artifact']))
        if self.role != 'mini' or route != '/capture':
            return super().request(route, body, emit)
        _require(body['deployment_sha256'] == self.metadata['deployment_sha256'], 'capture deployment differs')
        try:
            self.llm.collective_rpc('inkling_bind_embedding_capture', args=(body['input_ids'], str(self.root), body['artifact']))
            return super().request(route, body, emit)
        except BaseException:
            # Join worker cleanup before the client releases the owning CUDA allocations.
            self.llm.collective_rpc('inkling_abort_embedding_capture')
            raise


def implementation_digest():
    return digest([terminal.implementation_digest(), *[file_digest(Path(__file__).with_name(name)) for name in
                   ('inkling_singlepass_transfer.py', 'inkling_capture_embeddings.py')]])


create_arena = terminal.create_arena
resident_class = terminal.resident_class
FastMapper = terminal.FastMapper
reference_check = terminal.reference_check


def measure(args):
    try:
        return fast.measure(args, create=create_arena, mapper_class=FastMapper,
                            implementation=implementation_digest, scope=SCOPE, resident_class=resident_class)
    finally:
        POOL.clear()


if __name__ == '__main__':
    fast.main(service=Service, measurement=measure)
