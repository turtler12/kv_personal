"""Build evaluation from the accepted admission-retry training endpoint."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path

STUDY = Path(__file__).resolve().parent


def builder():
    path = STUDY / 'build_evaluation_bundle.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != '4fb58ce38357932820106aabd6f900527151d7bc52c7335182f0db11c1024bdf':
        raise ValueError('reviewed evaluation builder changed')
    spec = importlib.util.spec_from_file_location('retry_endpoint_evaluation_builder', path)
    if spec is None or spec.loader is None:
        raise ImportError('evaluation builder unavailable')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    setattr(module, 'TRAIN', STUDY / 'training-admission-retry-v1')
    return module


if __name__ == '__main__':
    print(json.dumps(builder().build(), indent=2, sort_keys=True))
