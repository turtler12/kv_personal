from copy import deepcopy

import pytest

from kvt_vllm.inkling_transfer import digest
from scripts.inkling_embedding_table_gate import validate


def proof_fixture():
    prompts = [[0, 1, 0], [2, 3, 4, 5, 6]]
    meta = dict(identity={'model_revision': 'mini', 'world': 8}, implementation_sha256='frozen',
                signature=[{'hidden_size': 4}])
    rows = []
    for rank in range(8):
        capture = dict(rank=rank, world=8, identity=meta['identity'], vocabulary_size=9, hidden_size=4,
                       chunks=[dict(start=0, stop=4), dict(start=4, stop=8), dict(start=8, stop=9)])
        audits = [dict(rank=rank, prefix_sha256=digest(ids), tokens=len(ids),
                       all_paired_rows_equal=rank == 0, compared_bytes=len(ids)*16 if rank == 0 else 0)
                  for ids in prompts]
        rows.append(dict(rank=rank, capture=capture, prompts=audits, implementation_sha256='frozen'))
    return dict(ranks=rows, implementation_sha256='frozen', input_ids_sha256=list(map(digest, prompts))), meta, prompts


def test_gate_counts_every_feature_byte_and_all_eight_native_participants():
    proof, metadata, prompts = proof_fixture()
    assert validate(proof, metadata, prompts) == sum(map(len, prompts))*16
    proof['ranks'].reverse()
    assert validate(proof, metadata, prompts) == sum(map(len, prompts))*16


@pytest.mark.parametrize('corruption', ['missing-rank', 'incomplete-bytes', 'missing-vocabulary', 'different-prompt'])
def test_gate_rejects_partial_or_mismatched_evidence(corruption):
    proof, metadata, prompts = proof_fixture()
    proof = deepcopy(proof)
    if corruption == 'missing-rank':
        proof['ranks'].pop()
    elif corruption == 'incomplete-bytes':
        proof['ranks'][0]['prompts'][0]['compared_bytes'] -= 2
    elif corruption == 'missing-vocabulary':
        proof['ranks'][4]['capture']['chunks'][-1]['stop'] -= 1
    else:
        proof['ranks'][5]['prompts'][0]['prefix_sha256'] = 'other'
    with pytest.raises(ValueError):
        validate(proof, metadata, prompts)
