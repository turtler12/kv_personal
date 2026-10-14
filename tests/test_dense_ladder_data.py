import pytest

from dense_ladder.data import sample_rows
from dense_ladder.registry import NODES, TRAIN_EDGES, evaluation_edges


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        import torch
        return torch.tensor([[1] * len(messages[0]['content'].split())])


def test_ladder_and_variant_coverage():
    assert len(NODES) == 12
    assert 'B32' not in NODES
    assert len(TRAIN_EDGES) == 10
    edges = evaluation_edges()
    assert len(edges) == 44
    assert len({(row['source'], row['target']) for row in edges}) == 44
    assert sum(row['regime'] == 'trained_pair' for row in edges) == 10
    assert any(row['source'] == 'I4' and row['target'] == 'B8' for row in edges)


def test_shared_sample_rejects_oversize_and_ambiguous_without_truncation():
    rows = [dict(id=str(n), question='one two', task='arc_challenge', gold_answer='A')
            for n in range(10)]
    rows += [dict(id='long', question=' '.join(['token'] * 20))]
    rows += [dict(id='ambiguous', benchmark_labels={'single_choice_scorable': False})]
    sample, exclusions, eligible = sample_rows(rows, 5, Tokenizer(), 4, 8)
    assert eligible == 10
    assert len(sample) == 5
    assert {row['id'] for row in exclusions} == {'long', 'ambiguous'}
    assert sample_rows(rows[::-1], 5, Tokenizer(), 4, 8)[0] == sample


def test_too_small_eligible_pool_is_explicit():
    with pytest.raises(ValueError, match='only 0 eligible'):
        sample_rows([], 2, Tokenizer(), 4, 8)
