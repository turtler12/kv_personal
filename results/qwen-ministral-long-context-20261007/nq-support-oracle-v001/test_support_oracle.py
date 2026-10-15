import copy
import json
from pathlib import Path

import pytest
import support_oracle as o


@pytest.fixture(scope='module')
def originals():
    return o.load_cases(o.DEFAULT_BUNDLE)


@pytest.fixture(scope='module')
def scorers():
    return o.load_scorers()


def test_all_48_identity_metadata_bounds_and_roundtrips(originals, scorers):
    totals = [0, 0, 0, 0]
    for _, original in originals:
        before = o.digest(original)
        case, record = o.transform_case(original)
        assert before == o.digest(original)
        assert case == o.transform_case(copy.deepcopy(original))[0]
        assert 'budget' not in case and 'audited_lengths' not in case and 'audited_prefix_metadata' not in case
        assert case['original_budget'] == original['budget']
        assert case['id'] == original['id'] and case['question'] == original['question']
        for field in ('all_original_annotations', 'raw_original_annotations', 'raw_annotation_sha256'):
            assert case[field] == original[field]
        assert case['original_case_metadata'] == {k: v for k, v in original.items() if k not in ('prefix', 'retained_token_to_character')}
        left, right = case['original_prefix_char_bounds']
        assert case['prefix'].encode() == original['prefix'][left:right].encode()
        assert len(case['retained_token_to_character']) == len(original['retained_token_to_character'])
        for old, new in zip(original['retained_token_to_character'], case['retained_token_to_character']):
            assert new == ([old[0] - left, old[1] - left] if old and left <= old[0] and old[1] <= right else None)
        fixtures = o.verify_roundtrips(case, record, *scorers)
        totals[0] += len(fixtures)
        totals[1] += sum(len(f['expected_original_token_spans']) for f in fixtures)
        totals[2] += len(original['all_original_annotations'])
        totals[3] += record['distinct_long_support_regions'] > 1
        assert all(f['original_scorer_result']['original_annotations_sha256'] == original['original_annotations_sha256'] for f in fixtures)
    assert totals == [187, 243, 240, 22]


def test_occurrence_recomputed_after_excerpt_and_subtoken_ignored(scorers):
    prefix = 'cater cat cat'
    sidecar = [[0, 5], [6, 9], [10, 13]]
    assert o.quote_for_span(prefix, sidecar, [2, 3]) == {'quote': 'cat', 'occurrence': 1}
    excerpt = prefix[6:]
    shifted = [None, [0, 3], [4, 7]]
    entry = o.quote_for_span(excerpt, shifted, [1, 2])
    assert entry == {'quote': 'cat', 'occurrence': 0}
    projection, _ = scorers
    answer = projection.project_prediction(excerpt, shifted, projection.RawModelOutput(json.dumps({'kind': 'spans', 'spans': [entry]}), 'stop', (0,), (0,)))
    assert answer.token_spans == ((1, 2),)


def test_duplicate_and_overlapping_span_sets_not_merged(scorers):
    projection, _ = scorers
    prefix, sidecar = 'alpha beta gamma', [[0, 5], [6, 10], [11, 16]]
    spans = [[0, 2], [1, 3], [0, 2]]
    entries = [o.quote_for_span(prefix, sidecar, s) for s in spans]
    answer = projection.project_prediction(prefix, sidecar, projection.RawModelOutput(json.dumps({'kind': 'spans', 'spans': entries}), 'stop', (0,), (0,)))
    assert answer.token_spans == ((0, 2), (1, 3))
    assert answer.duplicate_spans_removed == 1


@pytest.mark.parametrize('mutation', ['final', 'missing_annotation', 'short_endpoint', 'ambiguous_short', 'incomplete_support', 'duplicate_retention'])
def test_malformed_inputs_fail_closed(originals, mutation):
    original = copy.deepcopy(originals[0][1])
    retained = original['audited_prefix_metadata']['retention']['annotations']
    positive = next(r for r in retained if r['positive_extractive'])
    if mutation == 'final':
        original['split'] = 'final'
    elif mutation == 'missing_annotation':
        original['all_original_annotations'].pop()
    elif mutation == 'short_endpoint':
        positive['short_spans'][0]['retained_char_span'][0] += 1
    elif mutation == 'ambiguous_short':
        positive['short_spans'][0]['projection_ambiguous'] = True
    elif mutation == 'incomplete_support':
        positive['complete_supported_annotation'] = False
    else:
        retained[1]['annotation_id'] = retained[0]['annotation_id']
    with pytest.raises(ValueError):
        o.transform_case(original)


def test_manifest_hash_and_output_reuse_fail_closed(tmp_path):
    (tmp_path / 'manifest.json').write_text('{}')
    with pytest.raises(ValueError, match='fixed DEV48'):
        o.load_cases(tmp_path)
    with pytest.raises(ValueError, match='new attempt directory'):
        o.build(o.DEFAULT_BUNDLE, tmp_path)


def test_wrong_scorer_hash_rejected(tmp_path):
    for name in o.SCORER_HASHES:
        (tmp_path / name).write_text('# changed')
    with pytest.raises(ValueError, match='original scorer changed'):
        o.load_scorers(tmp_path)


def test_build_binds_files_and_deterministic_manifest(tmp_path):
    one, two = tmp_path / 'one', tmp_path / 'two'
    a = o.build(o.DEFAULT_BUNDLE, one)
    b = o.build(o.DEFAULT_BUNDLE, two)
    assert a == b and (one / 'manifest.json').read_bytes() == (two / 'manifest.json').read_bytes()
    assert a['cases_verified'] == 48 and a['positive_annotation_span_sets'] == 187
    assert not a['model_token_lengths_verified'] and not a['final_accessed']
    for row in a['cases']:
        assert o.sha((one / row['path']).read_bytes()) == row['sha256']
        assert o.sha((one / row['fixture_path']).read_bytes()) == row['fixture_sha256']
        assert o.digest(o.read(one / row['path'])) == row['transformed_case_sha256']
