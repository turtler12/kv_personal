"""Read-only verification of the one-shot published cohort; no reselection."""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import stat

ROOT = Path('/Users/medha/Desktop/yc/kv_cache')
STUDY = ROOT / 'results/four-model-communication-20260926/qwen-granite-latent-capacity-v1'
COHORT = STUDY / 'cohort-count-contract-v1'
FLAGS = ('quality_certified', 'qualification_allowed', 'route_qualified', 'promotion_allowed', 'winner_selected')


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    path = Path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        assert stat.S_ISREG(before.st_mode)
        with os.fdopen(os.dup(fd), 'rb') as f:
            raw = f.read()
        after, current = os.fstat(fd), path.lstat()
        ident = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
        assert ident(before) == ident(after) == ident(current)
        assert len(raw) == before.st_size
    finally:
        os.close(fd)
    return raw, {'path': str(path), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def check(binding):
    raw, actual = read(binding['path'])
    assert actual == binding, binding['path']
    return raw


def main():
    raw, data_binding = read(COHORT / 'data-v1/cases-v1.json')
    data = json.loads(raw)
    payload = dict(data)
    digest = payload.pop('payload_sha256')
    assert canonical(payload) == digest
    assert data['schema'] == 'qwen-granite-latent-capacity-cases/v1'
    assert all(data[k] is False for k in FLAGS)
    assert data['selection_seed'] == 2026100308 and data['runtime_seed'] == 2026100222
    assert data['data_selected'] is True and data['selection_performed'] is True
    assert data['selection_outcome_blind'] is True and data['selection_reperformed'] is False
    assert all(data[k] is False for k in ('tensor_values_read', 'model_forward_performed', 'gpu_used', 'network_used'))
    for key in ('proposal', 'proposal_review', 'availability_audit', 'availability_audit_acceptance', 'identity_contract_amendment', 'identity_contract_review', 'availability_auditor', 'availability_auditor_review', 'selector', 'selector_review', 'cohort_freezer_review'):
        check(data[key])
    review = json.loads(check(data['cohort_freezer_review']))
    assert review['approved'] is True and review['verdict'] == 'APPROVE_ONE_SHOT_DEV64_COHORT_FREEZER'
    assert len(review['files']) == 19
    for binding in review['files'].values():
        check(binding)
    audit = json.loads(check(data['availability_audit']))
    lookup = {(r['prefix_bucket'], r['id']): {k:v for k,v in r.items() if k != 'audit_only_eligible_candidate'} for r in audit['inventory']['eligible_candidates']}
    rows = data['validation_cases']
    ids = [r['id'] for r in rows]
    assert len(rows) == len(set(ids)) == len({r['article_sha256'] for r in rows}) == 64
    assert ids == data['validation_ids'] and canonical(ids) == data['validation_order_sha256']
    assert all(lookup[(r['prefix_bucket'], r['id'])] == r for r in rows)
    buckets = ('approximately-256', 'approximately-512')
    strata = ('q1', 'q2', 'q3', 'q4')
    counts = collections.Counter((r['prefix_bucket'], r['granite_prefix_quantile_stratum']) for r in rows)
    assert counts == {(b,q):8 for b in buckets for q in strata}
    rank = lambda r: (buckets.index(r['prefix_bucket']), strata.index(r['granite_prefix_quantile_stratum']), hashlib.sha256(f"2026100308:dev:{r['id']}".encode()).hexdigest(), r['id'])
    assert rows == sorted(rows, key=rank)
    expected_evidence = []
    expected_donors = {}
    for b in buckets:
        group = [r for r in rows if r['prefix_bucket'] == b]
        for i, row in enumerate(group):
            donor = group[(i+1) % 32]
            assert donor['article_sha256'] != row['article_sha256']
            expected_donors[row['id']] = donor['id']
            expected_evidence.append({'case_id': row['id'], 'case_article_sha256': row['article_sha256'], 'donor_case_id': donor['id'], 'donor_article_sha256': donor['article_sha256'], 'prefix_bucket': b, 'method': 'cyclic_next_within_bucket'})
    assert expected_donors == data['wrong_source_ids'] and expected_evidence == data['wrong_source_evidence']
    token_counts = [r['render_checks']['qwen3']['prefix_tokens'] for r in rows]
    total = sum(token_counts)
    raw_bytes = total * 36 * 2048 * 4
    serialized = math.ceil(raw_bytes * 1.10) + 64 * (2 << 20)
    expected_storage = {'bytes_per_value':4,'dev_cases':64,'training_cases':0,'source_layers':36,'source_width':2048,'qwen_source_prefix_tokens':total,'minimum_prefix_tokens':min(token_counts),'maximum_prefix_tokens':max(token_counts),'source_capture_files':64,'source_capture_raw_bytes':raw_bytes,'source_serialized_bytes_maximum':serialized,'training_source_capture_files':0,'training_source_capture_raw_bytes':0,'training_recollection_performed':False,'disk_reserve_bytes':30<<30,'minimum_free_bytes':serialized+(30<<30),'serialization_formula':'ceil(source_raw_bytes*1.10)+64*2MiB'}
    assert data['source_prefix_tokens_total'] == total
    assert data['projected_source_capture_raw_bytes'] == raw_bytes and data['storage_projection'] == expected_storage
    assert not (COHORT / 'data-v1/cohort-freeze-failure-v1.json').exists()
    claim_raw, claim_binding = read(COHORT / 'data-v1/cohort-freeze-v1.claim')
    claim = json.loads(claim_raw)
    exit_raw, exit_binding = read('/private/tmp/latent-capacity-cohort-count-repair-20261005-exit.json')
    exit_record = json.loads(exit_raw)
    assert exit_record['exit_code'] == 0 and exit_record['finish_unix'] >= exit_record['start_unix']
    assert exit_record['pid'] == claim['pid'] == 52312
    assert claim['claim_acquired_before_phase_checks'] is True
    repair = data['count_contract_repair']
    assert len(repair['bindings']) == 8
    for binding in repair['bindings'].values():
        check(binding)
    repair_review = json.loads(check(repair['code_review']))
    assert repair_review['approved'] is True and repair_review['files'] == repair['bindings']
    assert repair_review['verdict'] == 'APPROVE_ONE_COUNT_CONTRACT_COHORT_FREEZE'
    assert claim['producer'] == repair['bindings']['producer']
    assert claim['output'] == str(COHORT / 'data-v1/cases-v1.json')
    status_raw, status_binding = read(ROOT / 'results/four-model-communication-20260926/status.json')
    assert status_binding['sha256'] == 'ee24729e41d6f3681910b3a86a6a704b03c1a3400fa12ce3e87e2c27ef515259'
    print(json.dumps({'verdict':'PASS_READ_ONLY_COHORT_PUBLICATION_REPLAY','data':data_binding,'claim':claim_binding,'exit':exit_binding,'validated_cases':64,'validated_articles':64,'strata':8,'cases_per_stratum':8,'validated_donors':64,'validated_lineage_files':27,'order_sha256':data['validation_order_sha256'],'source_tokens':total,'source_raw_bytes':raw_bytes,'source_serialized_maximum':serialized,'exposure_closure_evidence':'approved producer before/after scan; this verification did not re-enumerate exposure or reselect','tensor_values_read':False,'selection_reperformed':False,**{k:False for k in FLAGS}},indent=2))


if __name__ == '__main__':
    main()
