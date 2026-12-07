"""Exact pinned-template token boundaries for quality KV handoff; no inference.

Render original canonical kvt messages through both official Inkling templates
with reasoning_effort=none. Tokenize each complete unmodified rendering exactly
once: never concatenate separately tokenized text fragments. A token crossing a
logical handoff boundary stays native; more than one crossing token is refused.
The official template supplies no assistant opening, so none is invented.

ctx/question: native header, mapped context/question body, native final question
or instruction plus closing markup. History: map the complete prior turns after
the first native header; keep the last user query native. full: retain the header
and final original token native. Store shared original IDs only after checking
every prompt's Mini/Small renderings, IDs, offsets and partitions are identical.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from scripts.inkling_quality import _item, digest, validate_manifest


def sha(data):
    return hashlib.sha256(data).hexdigest()


def render(messages, template):
    from transformers.utils.chat_template_utils import render_jinja_template
    rendered, _ = render_jinja_template([messages], chat_template=template, reasoning_effort='none',
                                         add_generation_prompt=True)
    return rendered[0]


def content_span(messages, index, template, original):
    """Locate literal content with analysis-only sentinels; assert exact removal."""
    markers = ('__INKLING_BOUNDARY_START_6821__', '__INKLING_BOUNDARY_END_6821__')
    if any(marker in original for marker in markers):
        raise ValueError('boundary sentinel already occurs in original prompt')
    marked = copy.deepcopy(messages)
    content = marked[index]['content']
    marked[index]['content'] = markers[0] + content + markers[1]
    probe = render(marked, template)
    if any(probe.count(marker) != 1 for marker in markers):
        raise ValueError('template does not render content exactly once')
    if probe.replace(markers[0], '').replace(markers[1], '') != original:
        raise ValueError('template transforms content when probing boundaries')
    start = probe.index(markers[0])
    end = probe.index(markers[1]) - len(markers[0])
    if original[start:end] != content:
        raise ValueError('content cannot be located without changing original input')
    return start, end


def token_window(offsets, start, end, *, full=False):
    crossing = sorted({i for i, (a, b) in enumerate(offsets)
                       if a < start < b or (not full and a < end < b)})
    if len(crossing) > 1:
        raise ValueError('more than one token crosses logical handoff boundaries')
    first = next((i for i, (a, b) in enumerate(offsets) if a >= start and b > start), len(offsets))
    stop = len(offsets) - 1 if full else next((i for i, (_, b) in enumerate(offsets) if b > end), len(offsets))
    if not 0 <= first < stop < len(offsets):
        raise ValueError('handoff needs a nonempty mapped span and a native suffix')
    return first, stop, crossing


def partition(item, spec, tokenizer, template):
    from kvt.config.load import build
    from kvt.config.schema import EvalSpec
    from kvt.evals.protocol import _chat_parts, api_messages

    resolved = build(EvalSpec, spec)
    if resolved.thinking:
        raise ValueError('ledger requires reasoning_effort=none and thinking-off evals')
    bench_item = _item(item)
    messages = list(api_messages(resolved, bench_item, qonly=False))
    text = render(messages, template)
    first_content, _ = content_span(messages, 0, template, text)
    question, first = _chat_parts(resolved, bench_item, False)
    if resolved.split == 'full':
        logical_end, policy = len(text), 'all_after_head_except_final_token'
    elif bench_item.history:
        if first is not None:
            raise ValueError('history unexpectedly rendered as a single user turn')
        prefix = render(messages[:-1], template)
        if not text.startswith(prefix):
            raise ValueError('rendered history is not an exact full-prompt prefix')
        logical_end, policy = len(prefix), 'complete_prior_chat_turns'
    else:
        if not isinstance(first, str) or messages[0]['content'] != first + question:
            raise ValueError('canonical context/question partition did not reproduce message')
        logical_end = first_content + len(first)
        policy = 'question_options_body' if resolved.split == 'question' else 'context_and_joiner'
    encoded = tokenizer.encode(text, add_special_tokens=False)
    ids, offsets = encoded.ids, encoded.offsets
    if tokenizer.decode(ids, skip_special_tokens=False) != text:
        raise ValueError('full prompt does not round-trip exactly through pinned tokenizer')
    begin, end, crossing = token_window(offsets, first_content, logical_end, full=resolved.split == 'full')
    return dict(uid=item['uid'], eval_id=item['eval_id'], split=resolved.split, partition_policy=policy,
                prompt_sha256=digest(messages), rendered_prompt_sha256=sha(text.encode()),
                input_ids_sha256=digest(ids), input_ids=ids, prompt_tokens=len(ids),
                native_head_tokens=begin, mapped_context_tokens=end - begin, native_suffix_tokens=len(ids) - end,
                mapped_token_slice=[begin, end], logical_mapped_char_slice=[first_content, logical_end],
                actual_mapped_char_slice=[offsets[begin][0], offsets[end - 1][1]],
                crossing_tokens_kept_native=[dict(index=i, token_id=ids[i], char_slice=list(offsets[i])) for i in crossing],
                history_messages=len(bench_item.history), reasoning_effort='none',
                assistant_opening_policy='exact official template; no additional assistant opening')


def build(manifest, tokenizers_dir):
    import tokenizers
    import transformers
    from tokenizers import Tokenizer

    validate_manifest(manifest)
    artifacts = json.loads((tokenizers_dir / 'manifest.json').read_text())
    runtime = {}
    for name in ('mini', 'small'):
        pin = artifacts['models'][name]
        for filename, info in pin['files'].items():
            if sha((tokenizers_dir / name / filename).read_bytes()) != info['sha256']:
                raise ValueError(f'altered pinned tokenizer artifact {name}/{filename}')
        tokenizer = Tokenizer.from_file(str(tokenizers_dir / name / 'tokenizer.json'))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        runtime[name] = (tokenizer, (tokenizers_dir / name / 'chat_template.jinja').read_text())
    rows = []
    for item in manifest['items']:
        spec = manifest['provenance']['evals'][item['eval_id']]['spec']
        mini = partition(item, spec, *runtime['mini'])
        small = partition(item, spec, *runtime['small'])
        if mini != small:
            raise ValueError(f"Mini/Small exact rendering, IDs or boundaries differ for {item['uid']}")
        mini['mini_small_exact_match'] = True
        rows.append(mini)
    body = dict(format='inkling-quality-token-ledger-v1', manifest_sha256=manifest['manifest_sha256'],
                models=artifacts['models'], reasoning_effort='none', n=len(rows), items=rows,
                implementation_sha256=sha(Path(__file__).read_bytes()),
                versions={'tokenizers': tokenizers.__version__, 'transformers': transformers.__version__},
                normalization='none; original full prompt IDs, no regex patch or fragment retokenization')
    return {**body, 'ledger_sha256': digest(body)}


def validate_ledger(ledger, manifest):
    if ledger.get('format') != 'inkling-quality-token-ledger-v1':
        raise ValueError('unsupported token ledger format')
    if digest({k: v for k, v in ledger.items() if k != 'ledger_sha256'}) != ledger.get('ledger_sha256'):
        raise ValueError('token ledger digest mismatch')
    if ledger['manifest_sha256'] != manifest['manifest_sha256']:
        raise ValueError('token ledger belongs to different quality manifest')
    rows = {row['uid']: row for row in ledger['items']}
    if len(rows) != len(ledger['items']) or set(rows) != {item['uid'] for item in manifest['items']}:
        raise ValueError('token ledger must cover every frozen item exactly once')
    for row in rows.values():
        if digest(row['input_ids']) != row['input_ids_sha256']:
            raise ValueError('token IDs differ from ledger digest')
        head, mapped, tail = (row[k] for k in ('native_head_tokens', 'mapped_context_tokens', 'native_suffix_tokens'))
        if (any(type(v) is not int for v in (head, mapped, tail)) or head < 0 or mapped < 1 or tail < 1
                or head + mapped + tail != len(row['input_ids']) or row['mapped_token_slice'] != [head, head + mapped]):
            raise ValueError('invalid exact token partition')
    return rows


def verify_transfer(transfer, row):
    for name in ('mapped_context_tokens', 'native_head_tokens', 'native_suffix_tokens',
                 'input_ids_sha256', 'prompt_sha256', 'rendered_prompt_sha256'):
        if transfer.get(name) != row[name]:
            raise ValueError(f'token ledger transfer mismatch: {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--tokenizers', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    ledger = build(manifest, args.tokenizers)
    validate_ledger(ledger, manifest)
    with args.output.open('x') as stream:
        json.dump(ledger, stream, ensure_ascii=False, indent=2)
    print(json.dumps({'n': ledger['n'], 'ledger_sha256': ledger['ledger_sha256'],
                      'all_mini_small_exact': True,
                      'crossing_tokens': sum(len(row['crossing_tokens_kept_native']) for row in ledger['items']),
                      'mapped_token_range': [min(row['mapped_context_tokens'] for row in ledger['items']),
                                             max(row['mapped_context_tokens'] for row in ledger['items'])]}))


if __name__ == '__main__':
    main()
