"""Source integrity, leakage rejection, native rendering and exact lengths."""
import json
from types import SimpleNamespace

import pytest

from scripts.inkling_day1_documents import (
    FAMILIES,
    Exclusions,
    finalize,
    render_chat,
    select_packed,
    sha,
    verify_pin,
)


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(c) for c in text])

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(chr(i) for i in ids)

    def get_added_tokens_decoder(self):
        return {}


def test_pin_rejects_corrupted_source(tmp_path):
    payload = b'{"uid":"source"}\n'
    (tmp_path / 'units.jsonl').write_bytes(payload)
    manifest = {'pin': 'canonical', 'provenance': {'source': 'public'},
                'files': [{'path': 'units.jsonl', 'size': len(payload), 'sha256': sha(payload)}]}
    (tmp_path / 'MANIFEST.json').write_text(json.dumps(manifest))
    assert verify_pin(tmp_path, 'canonical') == manifest
    (tmp_path / 'units.jsonl').write_bytes(payload.replace(b'source', b'change'))
    with pytest.raises(ValueError, match='hash mismatch'):
        verify_pin(tmp_path, 'canonical')


def test_exclusions_reject_partial_normalized_overlap():
    text = 'one two three four five six seven eight nine ten eleven twelve thirteen fourteen'
    excluded = Exclusions([text, 'short exact'])
    assert excluded.overlaps('PREFIX ' + text.upper() + ' SUFFIX')
    assert excluded.overlaps('short exact')
    assert not excluded.overlaps('an unrelated source document')
    assert not Exclusions([]).overlaps(text)


def test_native_template_preserves_reasoning_and_turns():
    class Renderer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {'tokenize': False, 'add_generation_prompt': False, 'reasoning_effort': 'none'}
            assert messages[1]['reasoning_content'] == 'real source reasoning'
            return 'native template output'
    assert render_chat([{'role': 'user', 'content': 'question'},
                        {'role': 'assistant', 'content': 'answer', 'reasoning_content': 'real source reasoning'}],
                       Renderer()) == 'native template output'


def make_families():
    families, metadata = {}, {}
    for family in FAMILIES:
        docs = []
        for i in range(2):
            uid = f'{family}:{i}'
            metadata[uid] = {'uid': uid, 'group': uid, 'source': 'public'}
            docs.append({'text': f'{family}:{i} authentic content for a source document', 'parts': [uid]})
        families[family] = docs
    return families, metadata


def test_finalize_exact_prefix_split_and_hashes():
    families, metadata = make_families()
    rows = finalize(families, metadata, CharacterTokenizer(), 'tok@pin', tokens=16, train_per_family=1)
    assert len(rows) == 12
    assert [r['split'] for r in rows] == ['train'] * 6 + ['select'] * 6
    assert all(len(r['input_ids']) == 16 for r in rows)
    assert rows[0]['prompt'] == 'code:0 authentic'
    assert rows[0]['prompt_sha256'] == sha(b'code:0 authentic')
    assert rows[0]['input_ids_sha256'] == sha(json.dumps(rows[0]['input_ids'], separators=(',', ':')).encode())


def test_finalize_refuses_padding_and_shared_group():
    families, metadata = make_families()
    families['code'][0]['text'] = 'short'
    with pytest.raises(ValueError, match='padding'):
        finalize(families, metadata, CharacterTokenizer(), 'tok', tokens=16, train_per_family=1)
    families, metadata = make_families()
    metadata['code:1']['group'] = metadata['code:0']['group']
    with pytest.raises(ValueError, match='groups overlap'):
        finalize(families, metadata, CharacterTokenizer(), 'tok', tokens=16, train_per_family=1)


def test_packing_refuses_missing_real_family():
    with pytest.raises(ValueError, match='insufficient'):
        select_packed([], CharacterTokenizer(), None, Exclusions([]), tokens=16, train_per_family=1)


def test_select_repacking_excludes_whole_train_group(monkeypatch):
    import scripts.inkling_day1_documents as builder

    monkeypatch.setattr(builder, 'FAMILIES', ('code', 'multichat'))
    rows = [{'uid': f'code:{i}', 'key': 'code', 'source': 'public', 'text': f'file{i} real source contents',
             'group': 'same_repository' if i < 2 else 'other_repository'} for i in range(3)]
    families, _, _ = select_packed(rows, CharacterTokenizer(), None, Exclusions([]),
                                   tokens=16, train_per_family=1)
    assert families['code'][0]['parts'] == ['code:0']
    assert families['code'][1]['parts'] == ['code:2']


def test_multichat_selects_longest_clean_whole_conversations(tmp_path):
    from scripts.inkling_day1_documents import select_multichat

    class Renderer:
        def apply_chat_template(self, messages, **kwargs):
            return ''.join(m['content'] for m in messages)
    path = tmp_path / 'units.jsonl'
    rows = [{'uid': str(i), 'group': str(i), 'source': 'public', 'license': 'ODC-BY',
             'messages': [{'role': 'user', 'content': str(i) * n}]} for i, n in enumerate((20, 60, 40, 80))]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    docs, _, _ = select_multichat(path, CharacterTokenizer(), Renderer(), Exclusions(['3' * 80]),
                                  count=2, tokens=16)
    assert [d['parts'] for d in docs] == [['1'], ['2']]
    assert [d['n_tokens'] for d in docs] == [60, 40]
