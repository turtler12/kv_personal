"""Synthetic CPU-only exactness, metadata, propagation and immutable-input checks."""
from array import array
import itertools
import json
from pathlib import Path
import random
import sqlite3
import zlib

import pytest

import grouping as g
import run_audit as runner

HERE = Path(__file__).resolve().parent


@pytest.fixture
def helpers():
    return g.pinned_helpers(HERE.parent / 'nq-prefix-eligibility-v003')


def joined(tmp_path, values):
    store = g.ShingleStore(tmp_path)
    try:
        for value in values:
            store.add(array('Q', sorted(value)))
        return {(min(e['left'], e['right']), max(e['left'], e['right'])): e for e in store.edges()}
    finally:
        store.close()


def brute(values):
    return {(i, j) for i, a in enumerate(values) for j, b in enumerate(values) if i < j and g.qualifies(len(a), len(b), len(a & b))}


def test_exact_prefix_join_matches_all_nonempty_subsets(tmp_path):
    values = [set(c) for n in range(1, 8) for c in itertools.combinations(range(7), n)]
    assert set(joined(tmp_path, values)) == brute(values)


def test_frequency_order_join_matches_seeded_bruteforce_with_equal_and_nested_sets(tmp_path):
    rng = random.Random(20261014)
    values = [set(rng.sample(range(60), rng.randrange(1, 61))) for _ in range(180)]
    values += [set(range(50)), set(range(40)), set(range(41)), set(range(50)), {2**64 - 1}]
    assert set(joined(tmp_path, values)) == brute(values)


@pytest.mark.parametrize('small,large,expected', [(4, 5, True), (79, 100, False), (80, 100, True), (81, 100, True), (1, 1, True), (1, 2, False)])
def test_exact_threshold_and_length_bound_no_float_rounding(tmp_path, small, large, expected):
    values = [set(range(small)), set(range(large))]
    edges = joined(tmp_path, values)
    assert ((0, 1) in edges) is expected
    if expected:
        assert edges[0, 1]['intersection'] == small
        assert edges[0, 1]['union'] == large
        assert edges[0, 1]['jaccard'] == small / large


@pytest.mark.parametrize('length', range(1, 21))
def test_prefix_integer_boundary(length):
    import math
    assert g.prefix_size(length) == length - math.ceil(.8 * length) + 1


def test_no_candidate_order_dependence_and_global_frequency_ties(tmp_path):
    values = [set(range(10)), set(range(8)), set(range(1, 11)), {10, 11}, {11}]
    a = tmp_path / 'a'
    b = tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    assert set(joined(a, values)) == brute(values)
    assert set(joined(b, list(reversed(values)))) == brute(list(reversed(values)))


def test_nfkc_casefold_unicode_words_short_and_empty_lexical_document():
    assert g.shingles('CAFÉ Ａ B C D!')[0] == g.shingles('café a b c d')[0]
    assert g.shingles('Straße_a １２ café')[0] == g.shingles('strasse_a 12 CAFÉ')[0]
    assert len(g.shingles('a b c d')[0]) == 1
    assert len(g.shingles('a b c d e f')[0]) == 2
    assert len(g.shingles('!!!')[0]) == len(g.shingles('')[0]) == 0
    assert g.shingles('a b a b a b a')[0] == g.shingles('a b a b a b')[0]


def synthetic_database():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE documents (sha TEXT PRIMARY KEY,payload BLOB)')
    db.execute('CREATE TABLE records (shard INTEGER,ordinal INTEGER,example_id TEXT,raw_sha TEXT,document_sha TEXT,article TEXT,title TEXT,visible_sha TEXT,report TEXT)')
    return db


def add_record(db, helpers, number, *, text='a b c d e', title=None, url_title=None, shard=1,
               ordinal=None, eligible=True, error=None, document=None):
    title = title or f'Article {number}'
    url_title = url_title or title
    document = document or dict(url='https://en.wikipedia.org/wiki/' + url_title.replace(' ', '_'), title=title, html='original:' + text)
    article, declared, unresolved = helpers[1](document['url'], document['title'])
    example = str(number)
    document_sha, visible_sha = g.sha(g.canonical(document)), g.sha(text)
    raw_sha = g.sha('row:' + example)
    report = dict(example_id=example, original_row_sha256=raw_sha, document_sha256=document_sha,
                  visible_text_sha256=visible_sha, article=article, title=declared, unresolved_identity=unresolved,
                  prefix_variants={str(b): dict(cohort_eligible=dict(strict_support=eligible)) for b in g.BUDGETS})
    if error:
        report['error'] = error
        report['unresolved_identity'] = True
        document_sha = visible_sha = ''
        for key in ('document_sha256', 'visible_text_sha256'):
            report.pop(key)
    else:
        payload = zlib.compress(g.canonical(dict(document=document, text=text, token_to_character=[[0, len(text)]])).encode())
        db.execute('INSERT OR IGNORE INTO documents VALUES (?,?)', (document_sha, payload))
    db.execute('INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?)',
               (shard, number if ordinal is None else ordinal, example, raw_sha, document_sha, article, declared, visible_sha, g.canonical(report)))
    return report


def audit(db, tmp_path, helpers):
    return g.audit_database(db, tmp_path, helpers, expected_rows=db.execute('SELECT count(*) FROM records').fetchone()[0], enforce_error_ledger=False)


def test_all_rows_grouped_before_filter_and_quarantine_pilot_propagate_transitively(tmp_path, helpers):
    db = synthetic_database()
    # A--B share original title; B--C near duplicates. A is a noneligible pilot.
    add_record(db, helpers, 1, title='Bridge', text='unrelated alpha beta', eligible=False, shard=0, ordinal=199)
    add_record(db, helpers, 2, title='Bridge', text=' '.join(f'w{i}' for i in range(30)))
    add_record(db, helpers, 3, title='Remote', text=' '.join(f'w{i}' for i in range(31)))
    # A failing input with the C title quarantines the complete final component.
    add_record(db, helpers, 4, title='Remote', error='original parser failure')
    result = audit(db, tmp_path, helpers)
    assert len(result['clusters']) == 1
    cluster = result['clusters'][0]
    assert cluster['example_ids'] == ['1', '2', '3', '4']
    assert cluster['pilot_reserved']
    assert 'original_input_failure' in cluster['quarantine_reasons']
    assert cluster['strict_support_budgets'] == []
    assert cluster['eligible_case_ids_by_budget'] == {'16384': [], '32768': []}
    assert result['strict_support']['eligible_clusters'] == {'16384': 0, '32768': 0}
    assert not result['final_split_created'] and not result['independent_review_passed']


def test_observed_url_and_title_mismatch_unions_both_identities_then_quarantines(tmp_path, helpers):
    db = synthetic_database()
    add_record(db, helpers, 1, title='A', url_title='B', text='x')
    add_record(db, helpers, 2, title='B', text='y')
    add_record(db, helpers, 3, title='A', text='z')
    result = audit(db, tmp_path, helpers)
    assert len(result['clusters']) == 1
    assert result['quarantined_components'] == 1
    assert not result['external_redirect_resolution_performed']


def test_exact_visible_hash_unions_different_full_documents(tmp_path, helpers):
    db = synthetic_database()
    add_record(db, helpers, 1, text='exact same visible')
    add_record(db, helpers, 2, text='exact same visible')
    result = audit(db, tmp_path, helpers)
    assert result['distinct_full_documents'] == 2
    assert result['exact_near_duplicate_edges'] == 1
    assert len(result['clusters']) == 1
    edge = json.loads((tmp_path / 'near-duplicate-edges.jsonl').read_text())
    assert edge['left_visible_text_sha256'] == edge['right_visible_text_sha256']
    assert edge['jaccard'] == 1


def test_same_document_payload_is_deduplicated_but_all_eligible_examples_retained(tmp_path, helpers):
    db = synthetic_database()
    document = dict(title='Common', url='https://en.wikipedia.org/wiki/Common', html='same')
    add_record(db, helpers, 1, document=document)
    add_record(db, helpers, 2, document=document)
    result = audit(db, tmp_path, helpers)
    assert result['distinct_full_documents'] == 1 and result['exact_near_duplicate_edges'] == 0
    assert result['clusters'][0]['eligible_case_ids_by_budget']['16384'] == ['1', '2']


def test_duplicate_document_inconsistent_visible_metadata_fails_closed(tmp_path, helpers):
    db = synthetic_database()
    document = dict(title='Common', url='https://en.wikipedia.org/wiki/Common', html='same')
    add_record(db, helpers, 1, document=document)
    add_record(db, helpers, 2, document=document, text='changed visible')
    with pytest.raises(g.IntegrityError, match='duplicate document metadata'):
        audit(db, tmp_path, helpers)


@pytest.mark.parametrize('change', ['duplicate_id', 'duplicate_position', 'report_hash', 'missing_document', 'unreferenced_document'])
def test_source_integrity_errors_are_not_silently_filtered(tmp_path, helpers, change):
    db = synthetic_database()
    add_record(db, helpers, 1)
    if change.startswith('duplicate'):
        add_record(db, helpers, 2)
        db.execute('UPDATE records SET ' + ('example_id=\'1\'' if change == 'duplicate_id' else 'ordinal=1') + ' WHERE example_id=\'2\'')
    elif change == 'report_hash':
        db.execute("UPDATE records SET raw_sha=?", ('0' * 64,))
    elif change == 'missing_document':
        db.execute('DELETE FROM documents')
    else:
        db.execute('INSERT INTO documents VALUES (?,?)', ('0' * 64, b'bad'))
    with pytest.raises(g.IntegrityError):
        audit(db, tmp_path, helpers)


def test_pilot_boundaries_and_component_identity_deterministic(helpers):
    rows = [dict(id=str(i), shard=shard, ordinal=ordinal, article='', title='', unresolved=False,
                 error=None, eligible=[16384,32768]) for i, (shard, ordinal) in enumerate([(0,0),(0,199),(0,200),(1,0)])]
    groups = g.Components()
    result = g.finalize_groups(rows, groups, helpers[0])
    flags = {c['example_ids'][0]: c['pilot_reserved'] for c in result['clusters']}
    assert flags == {'0': True, '1': True, '2': False, '3': False}
    assert result == g.finalize_groups(list(reversed(rows)), g.Components(), helpers[0])


def test_existing_24_dev_64_final_allocator_reused_without_adopting_split(helpers):
    pool = {str(i) for i in range(88)}
    result = helpers[0]({b: pool for b in g.BUDGETS}, {str(i) for i in range(24)})
    assert result['feasible_under_observed_grouping']
    assert all(len(x) == 24 for x in result['development_panels'].values())
    assert all(len(x) == 64 for x in result['untouched_final_panels'].values())
    assert result['pilot_final_overlap'] == result['development_final_overlap'] == 0
    assert not result['allocation_is_adopted_split']
    assert not helpers[0]({b: pool - {'87'} for b in g.BUDGETS}, set())['feasible_under_observed_grouping']


def test_readonly_input_hashes_include_sidecars_and_refuse_live_sqlite(tmp_path):
    database, sidecar = tmp_path / 'audit.sqlite', tmp_path / 'policy.json'
    database.write_bytes(b'readonly fixture')
    sidecar.write_text('{}')
    bindings = dict(database=dict(path=str(database), sha256=runner.file_hash(database)),
                    sidecars=[dict(path=str(sidecar), sha256=runner.file_hash(sidecar))])
    before = runner.fingerprint(bindings)
    assert runner.fingerprint(bindings) == before
    sidecar.write_text('{"changed":true}')
    with pytest.raises(g.IntegrityError, match='input file changed'):
        runner.fingerprint(bindings)
    Path(str(database) + '-wal').write_bytes(b'')
    with pytest.raises(g.IntegrityError, match='WAL'):
        runner.fingerprint(bindings)


def test_resource_stop_does_not_weaken_join(tmp_path):
    store = g.ShingleStore(tmp_path)
    store.add(array('Q', range(30)))
    store.add(array('Q', range(31)))
    def stop(**kwargs):
        raise runner.ResourceStop('fixture capacity exhausted')
    store.check = stop
    with pytest.raises(runner.ResourceStop):
        list(store.edges())
    assert (tmp_path / 'sets/00000.u64').exists()
    store.close()


def test_empty_normalized_document_quarantine_propagates_through_observed_identity(tmp_path, helpers):
    db = synthetic_database()
    add_record(db, helpers, 1, text='!!!', title='Shared')
    add_record(db, helpers, 2, text='actual words', title='Shared')
    result = audit(db, tmp_path, helpers)
    assert len(result['clusters']) == 1
    assert result['clusters'][0]['quarantine_reasons'] == ['empty_normalized_document']
    assert result['strict_support']['eligible_clusters'] == {'16384': 0, '32768': 0}
    assert result['exact_near_duplicate_edges'] == 0


def worker_fixture(tmp_path, helpers, monkeypatch):
    import time
    from types import SimpleNamespace
    source, output = tmp_path / 'source', tmp_path / 'output'
    source.mkdir()
    output.mkdir()
    db = synthetic_database()
    add_record(db, helpers, 1)
    db.commit()
    database = source / 'audit.sqlite'
    target = sqlite3.connect(database)
    db.backup(target)
    target.close()
    db.close()
    sidecar = source / 'policy.json'
    sidecar.write_text('{}')
    bindings = dict(database=dict(path=str(database), sha256=runner.file_hash(database)),
                    sidecars=[dict(path=str(sidecar), sha256=runner.file_hash(sidecar))])
    path = source / 'bindings.json'
    path.write_text(json.dumps(bindings))
    config = dict(output_dir=str(output), started_monotonic=time.monotonic(), protocol_sha256='fixture',
                  bindings=str(path), bindings_sha256=runner.file_hash(path))
    monkeypatch.setattr(runner, 'restrict_worker', lambda: None)
    monkeypatch.setattr(runner, 'verify_bundle', lambda _: dict(input_bindings_sha256=config['bindings_sha256']))
    monkeypatch.setattr(runner.resource, 'getrusage', lambda _: SimpleNamespace(ru_maxrss=1024))
    original = g.audit_database
    def small_audit(db, output, helper_functions, **kwargs):
        return original(db, output, helper_functions, expected_rows=1, enforce_error_ledger=False, **kwargs)
    monkeypatch.setattr(g, 'audit_database', small_audit)
    return config, output, sidecar


def test_synthetic_worker_closes_readonly_input_and_binds_complete_output(tmp_path, helpers, monkeypatch):
    config, output, _ = worker_fixture(tmp_path, helpers, monkeypatch)
    assert runner.worker(config) == 0
    before = json.loads((output / 'input-before.json').read_text())
    after = json.loads((output / 'input-after.json').read_text())
    status = json.loads((output / 'worker-status.json').read_text())
    assert before == after
    assert status['input_unchanged_verified']
    assert status['grouping_result_sha256'] == runner.file_hash(output / 'grouping-result.json')
    assert not status['model_cases_emitted'] and not status['gpu_work_performed']


def test_input_change_after_join_preserves_failed_pending_result(tmp_path, helpers, monkeypatch):
    config, output, sidecar = worker_fixture(tmp_path, helpers, monkeypatch)
    original = g.audit_database
    def mutate_after(*args, **kwargs):
        result = original(*args, **kwargs)
        sidecar.write_text('{"changed":true}')
        return result
    monkeypatch.setattr(g, 'audit_database', mutate_after)
    assert runner.worker(config) == 1
    status = json.loads((output / 'worker-status.json').read_text())
    assert not status['input_unchanged_verified']
    assert (output / 'grouping-result.pending.json').is_file()
    assert not (output / 'grouping-result.json').exists()


def test_worker_preserves_capacity_failure_and_verifies_input_after(tmp_path, helpers, monkeypatch):
    config, output, _ = worker_fixture(tmp_path, helpers, monkeypatch)
    def exhausted(*args, **kwargs):
        (output / 'partial-marker.txt').write_text('incomplete candidate pass')
        raise runner.ResourceStop('test disk cap')
    monkeypatch.setattr(g, 'audit_database', exhausted)
    assert runner.worker(config) == 1
    status = json.loads((output / 'worker-status.json').read_text())
    assert status['status'] == 'resource_stopped' and status['input_unchanged_verified']
    assert (output / 'partial-marker.txt').is_file()
    assert not (output / 'grouping-result.json').exists()


def test_compressed_payload_rejects_truncation_trailing_data_and_capacity_overflow(monkeypatch):
    payload = zlib.compress(g.canonical(dict(document={}, text='some words', token_to_character=[])).encode())
    for changed in (payload[:-1], payload + b'junk', payload + payload):
        with pytest.raises(g.IntegrityError):
            g.decoded_document(changed)
    monkeypatch.setattr(g, 'MAX_DOCUMENT_BYTES', 8)
    with pytest.raises(g.IntegrityError, match='oversized'):
        g.decoded_document(payload)


def test_full_original_document_hash_is_verified(tmp_path, helpers):
    db = synthetic_database()
    add_record(db, helpers, 1)
    checksum, payload = db.execute('SELECT sha,payload FROM documents').fetchone()
    value = g.decoded_document(payload)
    value['document']['html'] = 'changed original bytes'
    db.execute('UPDATE documents SET payload=? WHERE sha=?', (zlib.compress(g.canonical(value).encode()), checksum))
    with pytest.raises(g.IntegrityError, match='full document SHA256'):
        audit(db, tmp_path, helpers)


def test_frozen_protocol_code_parent_and_input_bindings():
    protocol = runner.verify_bundle(runner.file_hash(HERE / 'protocol.json'))
    assert protocol['threshold'] == dict(numerator=4, denominator=5, inclusive=True)
    assert protocol['required_source_records'] == 7830
    assert protocol['input_bindings_sha256'] == runner.file_hash(HERE.parent / 'nq-document-grouping-input-inventory.json')
    assert protocol['allocation']['cohort'] == 'strict_support'
    assert not protocol['independent_review_passed'] and not protocol['corpus_run_performed']
