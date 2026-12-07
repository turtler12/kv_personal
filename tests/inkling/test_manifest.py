"""Manifest replay/audit invariants; these are synthetic unit fixtures, not benchmark data."""

import copy
import hashlib
from pathlib import Path

import pytest

from kvt.config.load import load_evals, to_dict
from scripts.inkling_pilot_manifest import audit, compose


def bundle(source):
    return {'pools': {'ruler@off': [
        dict(id=str(i), doc=f'doc-{i}', context=f'key{i}=blue', question='Find key.', options=[],
             gold='["blue"]', history=[], meta={'task': 'niah_single_1', 'length': '4096'}) for i in range(2)]},
        'provenance': {'evals': {'ruler@off': {
            'spec': to_dict(load_evals().evals['ruler@off']), 'bench_version': 'v1',
            'sources': [{'local_path': str(source), 'sha256': hashlib.sha256(b'original').hexdigest()}]}}}}


def test_exact_frozen_pool_replay(tmp_path):
    source = tmp_path / 'source'
    source.write_bytes(b'original')
    pools = bundle(source)
    manifest = compose(pools, 2, 42)
    shuffled = copy.deepcopy(pools)
    shuffled['pools']['ruler@off'].reverse()
    assert compose(shuffled, 2, 42) == manifest
    report = audit(manifest, pools, verify_sources=True)
    assert report['exact_pool_replay'] and report['source_files_verified'] == 1
    assert report['manifest_sha256'] == manifest['manifest_sha256']
    assert report['quality_harness_code_matches'] is None


def test_changed_records_and_provenance_do_not_silently_replay(tmp_path):
    pools = bundle(tmp_path / 'source')
    manifest = compose(pools, 2, 42)
    pools['pools']['ruler@off'][0]['context'] = 'changed input'
    with pytest.raises(ValueError, match='exact frozen-pool replay'):
        audit(manifest, pools)
    pools = bundle(tmp_path / 'source')
    pools['provenance']['comment'] = 'changed provenance'
    with pytest.raises(ValueError, match='exact frozen-pool replay'):
        audit(manifest, pools)


def test_source_hashes_checked_after_explicit_relocation(tmp_path):
    original = Path('/old/experiment')
    pools = bundle(original / 'source')
    manifest = compose(pools, 2, 42)
    (tmp_path / 'source').write_bytes(b'original')
    assert audit(manifest, pools, verify_sources=True, source_root=(original, tmp_path))['source_files_verified'] == 1
    (tmp_path / 'source').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='source hash mismatch'):
        audit(manifest, pools, verify_sources=True, source_root=(original, tmp_path))


def test_full_input_and_item_count_required(tmp_path):
    pools = bundle(tmp_path / 'source')
    with pytest.raises(ValueError, match='exceeds'):
        compose(pools, 3, 42)
    del pools['pools']['ruler@off'][0]['context']
    with pytest.raises(ValueError, match='full string context'):
        compose(pools, 2, 42)
