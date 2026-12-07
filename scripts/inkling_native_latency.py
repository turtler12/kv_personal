"""Local Mini-only raw-text latency diagnostic; never a matched transfer result.

Uses the already-installed local Ollama model, shared native-pilot preflight and
the pinned exact-ID latency prompts. Selects one different document stream per
length, with disjoint source documents and no shared initial input token. Sends
raw text (no chat template), reserves one output token and verifies the runtime's
prompt token count equals the pinned tokenizer count. A mismatch is an error,
including a runtime-added BOS; this runner never compensates by truncation.

prompt_eval_duration measures the runtime's uncached prompt evaluation, distinct
from client TTFT. Full-prefix timing is labeled cold only when the runtime reports
prompt_eval_cached_count=0. Missing cache counters remain unverified even for
disjoint prompts; a positive cache count is retained as an error. Residency and
load duration are recorded separately. No loading/pulling or warmup calls occur.

API field definitions: https://docs.ollama.com/api/generate
Run as python -m scripts.inkling_native_latency --help from the repository root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from urllib.request import Request

from scripts.inkling_native_pilot import Client, local_url, preflight
from scripts.inkling_quality import digest


class GenerateClient(Client):
    def generate(self, payload):
        request = Request(self.url + '/api/generate', data=json.dumps(payload).encode(),
                          headers={'Content-Type': 'application/json'})
        with self.opener.open(request, timeout=1800) as response:
            for line in response:
                if line.strip():
                    yield json.loads(line)


def select_inputs(rows, corpora, lengths):
    if not 1 <= len(lengths) <= 3 or len(set(lengths)) != len(lengths):
        raise ValueError('select one to three distinct lengths; each needs a different source stream')
    candidates = {}
    for length in lengths:
        choices = []
        for row in rows:
            if len(row['input_ids']) != length:
                continue
            corpus = corpora[row['corpus_id']]
            stop = row['source_char_slice'][1]
            if row['prompt'] != corpus['text'][:stop]:
                raise ValueError('prompt differs from preserved original text')
            if hashlib.sha256(row['prompt'].encode()).hexdigest() != row['prompt_sha256']:
                raise ValueError('prompt text digest mismatch')
            source_docs = {d['sha256'] for d in corpus['documents'] if d['start_char'] < stop}
            choices.append(dict(row, stream=corpus['stream'], source_document_sha256s=sorted(source_docs)))
        candidates[length] = sorted(choices, key=lambda r: r['id'])

    def choose(index, selected):
        if index == len(lengths):
            return selected
        for row in candidates[lengths[index]]:
            docs = set(row['source_document_sha256s'])
            if not docs or not row['input_ids']:
                continue
            if any(row['stream'] == other['stream'] or docs.intersection(other['source_document_sha256s'])
                   or row['input_ids'][0] == other['input_ids'][0] for other in selected):
                continue
            found = choose(index + 1, [*selected, row])
            if found:
                return found
        return None

    selected = choose(0, [])
    if not selected:
        raise ValueError('requested lengths have no disjoint document streams without shared initial token')
    return selected


def measure(client, item, model, context_limit, seed=42, clock=time.perf_counter):
    requested = len(item['input_ids'])
    num_ctx = math.ceil((requested + 1) / 1024) * 1024
    row = dict(item_id=item['id'], requested_prompt_tokens=requested, actual_prompt_tokens=None,
               prompt_eval_cached_count=None, uncached_prompt_tokens=None, raw_response=[],
               ttft_ms=None, engine_prompt_eval_ms=None, cold_prefix_engine_prefill_ms=None,
               prefix_cache_state='unverified', resident_state='unverified', text='', reasoning='',
               status='error', error=None, request_options=dict(temperature=0, seed=seed,
                                                             num_predict=1, num_ctx=num_ctx))
    started = clock()
    try:
        if num_ctx > context_limit:
            raise ValueError('full exact prompt plus one generated token exceeds runtime context allocation')
        # Read-only inventory; no empty-prompt preload or eviction side effects.
        row['resident_inventory_before'] = client.json('/api/ps')
        row['resident_state'] = 'listed' if any(model in (m.get('name'), m.get('model'))
            for m in row['resident_inventory_before'].get('models', [])) else 'not_listed'
        payload = dict(model=model, prompt=item['prompt'], raw=True, think=False, stream=True,
                       keep_alive='5m', options=row['request_options'])
        terminal = None
        started = clock()  # inventory/preflight excluded; request+network+decode included
        for frame in client.generate(payload):
            row['raw_response'].append(frame)
            if frame.get('error'):
                raise ValueError(f"Ollama error: {frame['error']}")
            text, reasoning = frame.get('response', ''), frame.get('thinking', '')
            if text or reasoning:
                if row['ttft_ms'] is None:
                    row['ttft_ms'] = (clock() - started) * 1000
                row['text'] += text
                row['reasoning'] += reasoning
            if frame.get('done'):
                terminal = frame
        if terminal is None or terminal.get('done_reason') not in ('stop', 'length'):
            raise ValueError('stream lacks valid terminal response')
        row['ollama_counters'] = {key: terminal.get(key) for key in
            ('prompt_eval_count', 'prompt_eval_cached_count', 'prompt_eval_duration',
             'eval_count', 'eval_duration', 'load_duration', 'total_duration')}
        count, cached = terminal.get('prompt_eval_count'), terminal.get('prompt_eval_cached_count')
        row.update(actual_prompt_tokens=count, prompt_eval_cached_count=cached)
        duration = terminal.get('prompt_eval_duration')
        if type(duration) is not int or duration < 0:
            raise ValueError('missing/invalid native prompt evaluation duration')
        row['engine_prompt_eval_ms'] = duration / 1e6
        if type(count) is not int or count != requested:
            raise ValueError(f'exact prompt-token mismatch: requested {requested}, runtime reported {count}')
        if cached is not None:
            if type(cached) is not int or not 0 <= cached <= requested:
                raise ValueError('invalid prompt_eval_cached_count')
            row['uncached_prompt_tokens'] = requested - cached
            row['prefix_cache_state'] = 'cold_reported' if cached == 0 else 'reused_reported'
            if cached:
                raise ValueError('runtime reused a prefix; not a full cold-prefix evaluation')
        if row['ttft_ms'] is None:
            raise ValueError('no emitted text/reasoning token; TTFT is unavailable')
        if type(terminal.get('eval_count')) is not int or terminal['eval_count'] != 1:
            raise ValueError('runtime did not report exactly one generated token')
        if cached == 0:
            row['cold_prefix_engine_prefill_ms'] = row['engine_prompt_eval_ms']
        row['status'] = 'ok'
    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
    row['wall_request_ms'] = (clock() - started) * 1000
    return row


def run(args, client=None):
    from tokenizers import Tokenizer
    client = client or GenerateClient(args.url)
    pin = preflight(client, args.model)
    artifacts = json.loads((args.tokenizers / 'manifest.json').read_text())
    tokpath = args.tokenizers / 'mini' / 'tokenizer.json'
    expected = artifacts['models']['mini']['files']['tokenizer.json']['sha256']
    if hashlib.sha256(tokpath.read_bytes()).hexdigest() != expected:
        raise ValueError('pinned tokenizer digest mismatch')
    tokenizer = Tokenizer.from_file(str(tokpath))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    rows = [json.loads(line) for line in args.items.read_text().splitlines() if line.strip()]
    corpora = {r['id']: r for r in map(json.loads, args.corpora.read_text().splitlines())}
    selected = select_inputs(rows, corpora, args.lengths)
    for item in selected:
        if item['tokenizer'] != artifacts['shared_tokenizer']:
            raise ValueError('input tokenizer identity mismatch')
        if tokenizer.encode(item['prompt'], add_special_tokens=False).ids != item['input_ids']:
            raise ValueError('exact prompt ID verification failed')
    settings = dict(url=local_url(args.url), model=args.model, model_digest=pin['digest'],
                    runtime_version=pin['version']['version'], tokenizer_sha256=expected,
                    seed=args.seed, selected_ids=[item['id'] for item in selected])
    run_key = digest(settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with args.output.open('x') as output:
        for item in selected:
            row = measure(client, item, args.model, pin['context_limit'], args.seed)
            row.update(format='inkling-native-latency-v1', arm='mini_native_local_ollama',
                       run_key=run_key, runtime_pin=pin, settings=settings, input=item,
                       claim='Local native diagnostic only; no paired GPU or mapped speedup.')
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
            output.flush()
            records.append(row)
            print(json.dumps({key: row[key] for key in ('item_id', 'status', 'requested_prompt_tokens',
                'actual_prompt_tokens', 'ttft_ms', 'engine_prompt_eval_ms', 'prefix_cache_state', 'error')}), flush=True)
    return 0 if all(row['status'] == 'ok' for row in records) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--items', type=Path, required=True)
    parser.add_argument('--corpora', type=Path, required=True)
    parser.add_argument('--tokenizers', type=Path, required=True)
    parser.add_argument('--lengths', nargs='+', type=int, default=[1024, 4096, 8192])
    parser.add_argument('--url', default='http://127.0.0.1:11591')
    parser.add_argument('--model', default='inkling-2-mini:26b-a5b-nvfp4')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    raise SystemExit(run(parser.parse_args()))


if __name__ == '__main__':
    main()
