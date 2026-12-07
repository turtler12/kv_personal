"""Build a small, real six-family Inkling stage-1 pool from verified canonical units.

CPU only, offline. The day-1 adaptation takes four train and one select document
per family; it excludes frozen evaluation/timing text and train/select source
groups. Chats are parsed losslessly, then rendered with the pinned Inkling HF
template. It never reuses another model's rendered pool or pads short documents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from kvt.data.chatunits import parse_stored
from kvt.data.longdoc import ngram_hashes
from kvt.data.pool import Unit, load_rule, pack

FAMILIES = ('code', 'dialogue', 'web', 'puzzle', 'chat', 'multichat')
BASE_PIN = 'generic-mix-units-v1'
MULTI_PIN = 'wildchat-multichat-units-v2'
TOKENS = 32768


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def verify_pin(folder: Path, name: str) -> dict:
    manifest = json.loads((folder / 'MANIFEST.json').read_text())
    if manifest.get('pin') != name or not isinstance(manifest.get('provenance'), dict):
        raise ValueError(f'{folder}: wrong pin or missing provenance')
    files = manifest.get('files', [])
    if len(files) != 1 or files[0]['path'] != 'units.jsonl':
        raise ValueError(f'{folder}: expected exactly units.jsonl')
    path, expected = folder / 'units.jsonl', files[0]
    if path.stat().st_size != expected['size'] or file_sha(path) != expected['sha256']:
        raise ValueError(f'{folder}: source size/hash mismatch')
    return manifest


class Exclusions:
    """Strict exact identity + normalized word-13-gram exclusion (no threshold)."""

    def __init__(self, texts):
        self.text_hashes = set()
        grams = []
        for text in texts:
            if not text.strip() or sha(text.encode()) in self.text_hashes:
                continue
            self.text_hashes.add(sha(text.encode()))
            grams.append(ngram_hashes(text))
        self.grams = np.unique(np.concatenate(grams)) if grams else np.array([], dtype=np.uint64)

    def overlaps(self, text: str) -> bool:
        if sha(text.encode()) in self.text_hashes:
            return True
        values = ngram_hashes(text)
        if not len(self.grams) or not len(values):
            return False
        pos = np.searchsorted(self.grams, values)
        valid = pos < len(self.grams)
        return bool(np.any(self.grams[pos[valid]] == values[valid]))


def exclusion_texts(quality: Path, timing: Path):
    rows = json.loads(quality.read_text())['items']
    if len(rows) != 64:
        raise ValueError('Expected the frozen 64-question quality manifest')
    for row in rows:
        for key in ('context', 'question', 'prompt'):
            if isinstance(row.get(key), str):
                yield row[key]
        for message in row.get('history') or []:
            if isinstance(message, dict) and isinstance(message.get('content'), str):
                yield message['content']
    for row in jsonl(timing):
        yield row['text']


def render_chat(messages, tokenizer) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                         reasoning_effort='none')


def load_tokenizers(folder: Path):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    manifest = json.loads((folder / 'manifest.json').read_text())
    for name in ('mini', 'small'):
        for filename, info in manifest['models'][name]['files'].items():
            if file_sha(folder / name / filename) != info['sha256']:
                raise ValueError(f'{name}/{filename}: tokenizer artifact mismatch')
    for filename in ('tokenizer.json', 'chat_template.jinja'):
        if file_sha(folder / 'mini' / filename) != file_sha(folder / 'small' / filename):
            raise ValueError(f'Mini/Small {filename} differ')
    raw = Tokenizer.from_file(str(folder / 'small' / 'tokenizer.json'))
    renderer = AutoTokenizer.from_pretrained(folder / 'small', local_files_only=True, fix_mistral_regex=False)
    # Use exact tokenizer.json bytes for IDs, as the frozen timing inputs do.
    # HF is only the template renderer; no auto-added BOS or regex rewrite.
    return raw, renderer, manifest


def select_packed(base_rows, raw, renderer, excluded, tokens=TOKENS, train_per_family=4):
    rule = replace(load_rule('generic-mix-v4'), docs_per_family=train_per_family + 1, doc_tokens=tokens)
    grouped, by_uid, dropped = {}, {}, Counter()
    specials = {t.content for t in raw.get_added_tokens_decoder().values() if t.special}
    for row in base_rows:
        by_uid[row['uid']] = row
        text = row['text']
        if row['key'] == 'chat':
            messages = [{'role': m.role, 'content': m.content, 'reasoning_content': m.reasoning}
                        for m in parse_stored(BASE_PIN, text)]
            plain = '\n\n'.join(m['content'] + m['reasoning_content'] for m in messages)
            if any(s in plain for s in specials):
                dropped['special_chat'] += 1
                continue
            text = render_chat(messages, renderer)
        if excluded.overlaps(text):
            dropped['eval_or_timing_overlap'] += 1
            continue
        grouped.setdefault(row['key'], []).append(Unit(row['key'], row['uid'], row['source'], text,
                                                       row.get('license')))
    def count(text):
        return len(raw.encode(text, add_special_tokens=False).ids)

    result = {}
    for family in FAMILIES[:-1]:
        candidates = {source: pack(grouped.get(source, []), count, train_per_family + 8, rule)
                      for source in rule.sources[family]}
        selected, used, train_groups = [], set(), set()
        # Preserve repo source rotation and unit order. Repack select after
        # excluding every train source group (especially multi-file code repos).
        while len(selected) < train_per_family:
            progress = False
            for source in rule.sources[family]:
                if not candidates[source] or len(selected) >= train_per_family:
                    continue
                doc = candidates[source].pop(0)
                if excluded.overlaps(doc['text']):
                    continue
                selected.append(doc)
                used.update(doc['parts'])
                train_groups.update(by_uid[uid]['group'] for uid in doc['parts'])
                progress = True
            if not progress and not any(candidates.values()):
                raise ValueError(f'{family}: insufficient uncontaminated train documents')
        sources = rule.sources[family]
        next_source = train_per_family % len(sources)
        for source in (*sources[next_source:], *sources[:next_source]):
            remaining = [u for u in grouped.get(source, [])
                         if u.uid not in used and by_uid[u.uid]['group'] not in train_groups]
            docs = pack(remaining, count, 8, rule)
            choice = next((d for d in docs if not excluded.overlaps(d['text'])), None)
            if choice is not None:
                selected.append(choice)
                break
        if len(selected) != train_per_family + 1:
            raise ValueError(f'{family}: insufficient group-disjoint select documents')
        result[family] = selected
    return result, by_uid, dict(dropped)


def select_multichat(path, raw, renderer, excluded, count=5, tokens=TOKENS):
    # Index byte offsets and a conservative byte bound, so exact longest-first
    # selection need not retain the full 934 MB pin in memory.
    index = []
    with path.open('rb') as f:
        while True:
            offset = f.tell()
            line = f.readline()
            if not line:
                break
            row = json.loads(line)
            bound = sum(len(m['content'].encode()) for m in row['messages']) + 256 * len(row['messages']) + 256
            index.append((bound, row['uid'], offset))
    chosen, audit, metadata = [], Counter(), {}
    specials = {t.content for t in raw.get_added_tokens_decoder().values() if t.special}
    with path.open('rb') as f:
        for bound, uid, offset in sorted(index, key=lambda x: (-x[0], x[1])):
            if len(chosen) == count and bound < chosen[-1][0]:
                break
            f.seek(offset)
            row = json.loads(f.readline())
            if any(s in m['content'] for m in row['messages'] for s in specials):
                audit['special'] += 1
                continue
            text = render_chat(row['messages'], renderer)
            if excluded.overlaps(text):
                audit['eval_or_timing_overlap'] += 1
                continue
            n = len(raw.encode(text, add_special_tokens=False).ids)
            audit['tokenized'] += 1
            if n > bound:
                raise ValueError('Multichat token count exceeds conservative byte bound')
            if n < tokens:
                continue
            chosen.append((n, uid, {'text': text, 'parts': [uid], 'source': row['source'], 'n_tokens': n}))
            metadata[uid] = {k: row[k] for k in ('uid', 'group', 'source', 'license')}
            chosen.sort(key=lambda x: (-x[0], x[1]))
            chosen = chosen[:count]
    if len(chosen) != count:
        raise ValueError('Insufficient uncontaminated multichat conversations')
    return [x[2] for x in chosen], metadata, dict(audit)


def finalize(families, metadata, raw, identity, tokens=TOKENS, train_per_family=4):
    rows = []
    for slot in range(train_per_family + 1):
        for family in FAMILIES:
            doc = families[family][slot]
            ids = raw.encode(doc['text'].strip(), add_special_tokens=False).ids[:tokens]
            if len(ids) != tokens:
                raise ValueError(f'{family}: short document; padding is prohibited')
            prompt = raw.decode(ids, skip_special_tokens=False)
            if raw.encode(prompt, add_special_tokens=False).ids != ids:
                raise ValueError(f'{family}: exact token prefix does not round-trip')
            rows.append({'id': f'inkling-day1-{family}-{slot:02d}',
                         'split': 'train' if slot < train_per_family else 'select', 'family': family,
                         'input_ids': ids, 'context_tokens': len(ids), 'tokenizer': identity,
                         'input_ids_sha256': sha(json.dumps(ids, separators=(',', ':')).encode()),
                         'prompt': prompt, 'prompt_sha256': sha(prompt.encode()),
                         'source_units': [{k: metadata[uid].get(k) for k in ('uid', 'group', 'source', 'license')}
                                          for uid in doc['parts']]})
    train = {u['group'] for r in rows if r['split'] == 'train' for u in r['source_units']}
    select = {u['group'] for r in rows if r['split'] == 'select' for u in r['source_units']}
    if len({r['prompt_sha256'] for r in rows}) != len(rows):
        raise ValueError('Duplicate document text across splits/families')
    if train & select:
        raise ValueError('Train/select source groups overlap')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--tokenizers', type=Path, required=True)
    parser.add_argument('--quality', type=Path, required=True)
    parser.add_argument('--timing-documents', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    if (output / 'documents.jsonl').exists() or (output / 'manifest.json').exists():
        raise ValueError('Refusing to overwrite frozen outputs')
    pins = {pin: verify_pin(args.sources / pin, pin) for pin in (BASE_PIN, MULTI_PIN)}
    raw, renderer, tok_manifest = load_tokenizers(args.tokenizers)
    print('Verified both source pins and tokenizer artifacts; indexing frozen exclusions', flush=True)
    excluded = Exclusions(exclusion_texts(args.quality, args.timing_documents))
    families, metadata, dropped = select_packed(list(jsonl(args.sources / BASE_PIN / 'units.jsonl')),
                                               raw, renderer, excluded)
    print('Packed five families; selecting longest eligible multichat conversations', flush=True)
    families['multichat'], multi_meta, multi_audit = select_multichat(args.sources / MULTI_PIN / 'units.jsonl',
                                                                    raw, renderer, excluded)
    metadata.update(multi_meta)
    rows = finalize(families, metadata, raw, tok_manifest['shared_tokenizer'])
    if any(excluded.overlaps(r['prompt']) for r in rows):
        raise ValueError('Final prompt overlaps frozen inputs')
    output.mkdir(parents=True, exist_ok=True)
    payload = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode()
    (output / 'documents.jsonl').write_bytes(payload)
    manifest = {'format': 'inkling-day1-documents-v1', 'documents': 'documents.jsonl',
                'documents_sha256': sha(payload), 'train': 24, 'select': 6, 'tokens_per_document': TOKENS,
                'family_counts': dict(Counter(r['family'] for r in rows)),
                'tokenizer_manifest': tok_manifest, 'source_manifests': pins,
                'source_locations': {BASE_PIN: 'deepseek_host:/home/ubuntu/glm-n1000-receiver/durable/data/' + BASE_PIN,
                                     MULTI_PIN: 'r2:onetriangle-research/lily_workspace/kvt/data/' + MULTI_PIN},
                'builder_sha256': file_sha(Path(__file__)),
                'rule': 'Day-1 adaptation of generic-mix-v4: original unit order/source rotation; 4 train + 1 '
                        'select per family; select repacked excluding train groups; multichat longest eligible '
                        'whole conversation; exact first 32768 IDs; no padding; no seq_prefix (Inkling has no BOS).',
                'chat_render': {'template': 'pinned Inkling-2-Small chat_template.jinja',
                                'reasoning_effort': 'none', 'add_generation_prompt': False,
                                'stored_chat_parser': 'kvt.data.chatunits.parse_stored',
                                'reasoning_preserved_as': 'reasoning_content'},
                'exclusions': {'quality': str(args.quality), 'quality_sha256': file_sha(args.quality),
                               'timing_documents': str(args.timing_documents),
                               'timing_documents_sha256': file_sha(args.timing_documents),
                               'rule': 'Reject any exact text hash or any shared normalized word-13-gram; '
                                       'zero overlap in final prompts; train/select source groups disjoint.',
                               'unique_texts': len(excluded.text_hashes), 'word_13grams': len(excluded.grams)},
                'dropped_base_units': dropped, 'multichat_audit': multi_audit}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'documents': len(rows), 'sha256': sha(payload), 'output': str(output)}), flush=True)


if __name__ == '__main__':
    main()
