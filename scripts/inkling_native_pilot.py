"""Local Ollama Mini-only diagnostic, separate from the paired transfer experiment.

Never downloads models. Select existing frozen IDs with --eval/--per-eval or
--uid. Records actual local model digest, runtime version, full streamed responses,
questions/references and native prompt-evaluation counters. Resident/cache state
is uncontrolled: these timings are NOT cold-prefix or controlled-prefill claims.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener

from scripts.inkling_quality import FINAL_CONTENT, _item, digest, score_response, validate_manifest


def local_url(url):
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https') or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('require a local HTTP(S) URL without credentials/query')
    host = parsed.hostname
    try:
        loopback = host == 'localhost' or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback or parsed.path.rstrip('/'):
        raise ValueError('Ollama endpoint must be loopback and have no path')
    return url.rstrip('/')


class Client:
    def __init__(self, url):
        self.url = local_url(url)
        self.opener = build_opener(ProxyHandler({}))  # no proxy/cloud routing

    def json(self, route, payload=None):
        request = Request(self.url + route, data=None if payload is None else json.dumps(payload).encode(),
                          headers={'Content-Type': 'application/json'})
        with self.opener.open(request, timeout=60) as response:
            return json.load(response)

    def chat(self, payload):
        request = Request(self.url + '/api/chat', data=json.dumps(payload).encode(),
                          headers={'Content-Type': 'application/json'})
        with self.opener.open(request, timeout=1800) as response:
            for line in response:
                if line.strip():
                    yield json.loads(line)


def select_items(manifest, evals=None, uids=None, per_eval=2):
    validate_manifest(manifest)
    if bool(evals) == bool(uids):
        raise ValueError('select either explicit evaluations or explicit frozen UIDs')
    if per_eval < 1:
        raise ValueError('per-eval must be positive')
    available = {item['uid'] for item in manifest['items']}
    if uids:
        if set(uids) - available:
            raise ValueError('requested UID is not in frozen manifest')
        return [item for item in manifest['items'] if item['uid'] in set(uids)]
    if set(evals) - {item['eval_id'] for item in manifest['items']}:
        raise ValueError('requested evaluation is not in frozen manifest')
    counts, selected = {}, []
    for item in manifest['items']:
        name = item['eval_id']
        if name in evals and counts.get(name, 0) < per_eval:
            selected.append(item)
            counts[name] = counts.get(name, 0) + 1
    return selected


def preflight(client, model):
    if 'cloud' in model.lower():
        raise ValueError('cloud model tags are forbidden')
    if model.split(':')[0] != 'inkling-2-mini':
        raise ValueError('this diagnostic is restricted to local inkling-2-mini tags')
    version, tags = client.json('/api/version'), client.json('/api/tags')
    matches = [entry for entry in tags['models'] if model in (entry.get('name'), entry.get('model'))]
    if len(matches) != 1:
        raise ValueError('exact model tag is not already present locally; no pull is performed')
    entry = matches[0]
    if any(entry.get(key) for key in ('remote_model', 'remote_host')):
        raise ValueError('remote/cloud model is forbidden')
    pin = entry.get('digest', '')
    if len(pin.removeprefix('sha256:')) != 64 or not version.get('version'):
        raise ValueError('missing actual model digest or runtime version')
    show = client.json('/api/show', {'model': model})
    if any(show.get(key) for key in ('remote_model', 'remote_host')):
        raise ValueError('remote/cloud model is forbidden')
    limits = [value for key, value in show.get('model_info', {}).items()
              if key.endswith('.context_length') and type(value) is int and value > 0]
    if not limits:
        raise ValueError('runtime must advertise the model context limit')
    return dict(version=version, tag=entry, show=show, digest=pin, context_limit=min(limits))


def allocate_context(content_tokens, messages, max_new, limit):
    # Actual Ollama chat markup is server-owned. Generous explicit markup reserve;
    # observed prompt_eval_count is checked after every request for under-allocation.
    required = content_tokens + 128 * messages + 1024 + max_new
    allocated = math.ceil(required / 1024) * 1024
    if allocated > limit:
        raise ValueError(f'full input/output needs reserved context {allocated}, exceeds model limit {limit}')
    return allocated


def collect(frames, saved):
    text, reasoning, terminal = [], [], None
    for frame in frames:
        saved.append(frame)
        if frame.get('error'):
            raise ValueError(f"Ollama error: {frame['error']}")
        message = frame.get('message', {})
        text.append(message.get('content', ''))
        reasoning.append(message.get('thinking', ''))
        if frame.get('done'):
            terminal = frame
    if terminal is None or terminal.get('done_reason') not in ('stop', 'length'):
        raise ValueError('stream lacks a valid completed response')
    if any(reasoning):
        raise ValueError('runtime returned reasoning despite think:false')
    return ''.join(text), ''.join(reasoning), terminal


def run(args, *, client=None, count_tokens=None):
    from kvt.config.load import build
    from kvt.config.schema import EvalSpec
    from kvt.evals.protocol import api_messages

    manifest = json.loads(args.manifest.read_text())
    items = select_items(manifest, args.evals, args.uids, args.per_eval)
    for item in items:
        if manifest['provenance']['evals'][item['eval_id']]['spec']['think'] != 'off':
            raise ValueError('native pilot think:false requires thinking-off evals')
    client = client or Client(args.url)
    pin = preflight(client, args.model)
    token_pin = manifest['provenance']['tokenizer_context_count']
    tokenizer_path = Path(token_pin['path'])
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != token_pin['sha256']:
        raise ValueError('manifest tokenizer digest mismatch')
    if count_tokens is None:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        def count_tokens(text):
            return len(tokenizer.encode(text, add_special_tokens=False).ids)
    settings = dict(url=local_url(args.url), model=args.model, model_digest=pin['digest'],
                    runtime_version=pin['version']['version'], seed=args.seed, temperature=0, think=False,
                    tokenizer_sha256=token_pin['sha256'], selected_uids=[item['uid'] for item in items])
    run_key = digest([manifest['manifest_sha256'], settings])
    done = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            previous = json.loads(line)
            if previous['run_key'] != run_key:
                raise ValueError('output belongs to different selection/model/runtime/settings')
            done.add(previous['uid'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    snapshot = args.output.with_suffix(args.output.suffix + '.manifest.json')
    if not snapshot.exists():
        snapshot.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    backend = dict(kind='python', model=args.model, revision=pin['digest'], chat='inkling2',
                   response_format=FINAL_CONTENT)
    with args.output.open('a') as stream:
        for item in items:
            if item['uid'] in done:
                continue
            row = dict(format='inkling-native-pilot-v1', arm='small_native_local_ollama', run_key=run_key,
                       manifest_sha256=manifest['manifest_sha256'], uid=item['uid'], id=item['id'],
                       benchmark=item['eval_id'], doc=item['doc'], question=item['question'], gold=item['gold'],
                       context_ref=f"manifest:{manifest['manifest_sha256']}#{item['uid']}",
                       context_sha256=item['context_sha256'], settings=settings, runtime_pin=pin,
                       answer_raw=None, reasoning_raw=None, raw_response=[], status='error', score=None,
                       score_status='not_scored', resident_state='uncontrolled', prefix_cache_state='uncontrolled',
                       latency_claim='native diagnostic; not controlled cold-prefix prefill')
            started = time.perf_counter()
            try:
                spec = build(EvalSpec, manifest['provenance']['evals'][item['eval_id']]['spec'])
                messages = list(api_messages(spec, _item(item), qonly=False))
                content_tokens = sum(count_tokens(message['content']) for message in messages)
                num_ctx = allocate_context(content_tokens, len(messages), spec.budget_first, pin['context_limit'])
                request = dict(model=args.model, messages=messages, think=False, stream=True,
                               options=dict(temperature=0, seed=args.seed, num_predict=spec.budget_first,
                                            num_ctx=num_ctx))
                row.update(prompt_sha256=digest(messages), request_options=request['options'],
                           content_tokens_pinned_tokenizer=content_tokens,
                           template_parity='server-owned Ollama template; exact HF markup parity unverified')
                text, reasoning, terminal = collect(client.chat(request), row['raw_response'])
                row.update(answer_raw=text, reasoning_raw=reasoning, finish=terminal['done_reason'])
                counters = {key: terminal.get(key) for key in ('prompt_eval_count', 'prompt_eval_duration',
                            'eval_count', 'eval_duration', 'load_duration', 'total_duration')}
                row['ollama_counters'] = counters
                prompt_count = counters['prompt_eval_count']
                if type(prompt_count) is not int or prompt_count < content_tokens - 2 * len(messages):
                    raise ValueError('prompt_eval_count absent or below input-token lower bound: possible truncation')
                if prompt_count + spec.budget_first > num_ctx:
                    raise ValueError('actual chat markup exceeded reserved context budget')
                response = dict(response_format=FINAL_CONTENT, text=text, reasoning=reasoning,
                                finish=terminal['done_reason'], think_closed=True, looped=False,
                                gen_tokens=counters['eval_count'], prompt_tokens=prompt_count, context_tokens=None)
                row['status'] = 'ok'
                try:
                    row.update(score_response(manifest, item, response, backend, {}))
                except Exception as exc:
                    row.update(score_status='scoring_error', score_error=f'{type(exc).__name__}: {exc}')
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {exc}'
                if row['raw_response'] and row['answer_raw'] is None:
                    row['answer_raw'] = ''.join(frame.get('message', {}).get('content', '') for frame in row['raw_response'])
                    row['reasoning_raw'] = ''.join(frame.get('message', {}).get('thinking', '') for frame in row['raw_response'])
            row['wall_elapsed_s'] = time.perf_counter() - started
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument('--eval', action='append', dest='evals')
    select.add_argument('--uid', action='append', dest='uids')
    parser.add_argument('--per-eval', type=int, default=2)
    parser.add_argument('--url', default='http://127.0.0.1:11591')
    parser.add_argument('--model', default='inkling-2-mini:26b-a5b-nvfp4')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
