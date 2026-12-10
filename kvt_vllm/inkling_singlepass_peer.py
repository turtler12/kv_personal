"""Compose verified single-pass source features with direct peer target writes."""

from pathlib import Path

from kvt_vllm import inkling_peer_scatter as peer
from kvt_vllm import inkling_singlepass_transfer as service
from kvt_vllm.inkling_transfer import digest, file_digest

implementation_digest = service.implementation_digest
create_arena = service.create_arena
resident_class = service.resident_class
FastMapper = peer.FastMapper
reference_check = service.reference_check


def mapper_implementation_digest():
    return digest([peer.mapper_implementation_digest(), file_digest(Path(__file__))])
