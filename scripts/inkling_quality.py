"""Small, paired quality pilot using frozen kvt items and scorers.

Run from the repository root with ``python -m scripts.inkling_quality --help``.
Selection reads existing dataset pins in offline mode; it never creates synthetic
benchmark items. A manifest contains the entire recoverable input and gold.

Config JSON: ``{"arms": {"small": BACKEND, "big": BACKEND, "mapped": BACKEND},
"generation": {"temperature": 0, "seed": 42}}``. BACKEND needs ``kind``
(openai, transfer_http, or python), ``model``, ``revision``, and ``chat`` (a kvt
chat format). HTTP backends need ``url`` (full POST URL); credentials come only
from ``api_key_env``. Python backends need ``entrypoint`` (module:function).
Mapped backends also need ``source_revision`` and ``mapper_digest``. transfer_http
needs ``capabilities_url``: its GET must return ``protocol=inkling-kv-transfer-v1``
and ``kv_injection=true`` BEFORE any item is sent. An ordinary chat-completions
endpoint cannot be used for the mapped arm.

Python callbacks receive keyword arguments ``item``, ``eval_spec``, ``backend``,
``generation`` and return the same structured response as transfer_http:
``text, finish, think_closed, looped, gen_tokens, prompt_tokens, context_tokens,
served`` and (mapped only) ``transfer``. ``transfer`` must include matching
``mapper_digest``, ``source_revision``, ``target_revision``, positive
``mapped_context_tokens``, and zero ``target_native_context_tokens``. These are
auditable server reports, not independent proof of the server implementation.
The mapped POST carries context/history/question separately, never native messages.
OpenAI native responses preserve the complete API JSON and use message.content as
the scored answer; reasoning_content/reasoning remain separate and in raw_response.
A structurally valid reasoning-only length cap has an empty final and zero credit.
Repair archived native parsing offline with rescore --reparse-native --token-ledger
LEDGER; original bytes are archived beside the fresh output, without inference.
For Inkling's separate reasoning/final outputs, set BACKEND.response_format to
``inkling-final-content-v1`` on Python/mapped arms. Their response must echo that
version and supply string ``text`` (final answer only), ``finish`` in
stop/length/error, and optional separate string/null ``reasoning``. Native OpenAI
transport declares the same contract automatically. This path does not parse or
strip any model's delimiters; ``chat: inkling2`` is a provenance label, not an
invented registered tokenizer format. Raw scoring for unknown formats is refused.

Harness/judge scorers remain explicitly pending unless configured through
``scoring: {SCORER: {harness: PATH, options: {...}}}``. Use ``rescore`` after
provisioning the repository's existing scorer harness; this script never executes
generated code directly. HTTP elapsed time is not a GPU prefill measurement.
Scorer defaults come from the manifest's frozen globals. ``--arm small --arm big``
runs the native baselines first; later ``--arm mapped`` appends to the same run.
Unknown token counts and unverified served revision/thinking are explicit in rows.
Native serving APIs may need ``generation.chat_template_kwargs`` to set the
requested thinking mode; inspect their served evidence before comparing arms.
With ``run --token-ledger quality-token-ledger.json``, mapped responses must match
every item's exact mapped/head/suffix counts and token-ID/rendered-prompt/message
digests; native usage counts, when returned, must match too. The mapped backend
receives the original token IDs and exact partition in item.token_boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ARMS = ("small", "big", "mapped")
PROTOCOL = "inkling-kv-transfer-v1"
FINAL_CONTENT = "inkling-final-content-v1"


class ResponseError(ValueError):
    def __init__(self, message, raw):
        super().__init__(message)
        self.raw = raw


class FinalContentReply:
    """Already-separated final answer: preserve bytes, never borrow model delimiters."""

    def __init__(self, answer_pattern, boxed_fallback):
        self.answer_pattern = answer_pattern
        self.boxed_fallback = boxed_fallback

    def text(self, row):
        return row.text

    def letter(self, text):
        from kvt.scoring.common import Reply
        return Reply.letter(self, text)


def final_content_response(response, backend):
    """A versioned response promises text=final answer, separate optional reasoning."""
    expected = backend.get('response_format', FINAL_CONTENT if backend['kind'] == 'openai' else 'raw')
    if expected == 'raw':
        return False
    if expected != FINAL_CONTENT or response.get('response_format') != FINAL_CONTENT:
        raise ValueError('expected explicit inkling-final-content-v1 response contract')
    if not isinstance(response.get('text'), str) or response.get('finish') not in ('stop', 'length', 'error'):
        raise ValueError('structured final content needs string text and stop/length/error finish')
    if response.get('reasoning') is not None and not isinstance(response['reasoning'], str):
        raise ValueError('structured reasoning must be separate text or null')
    return True


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def freeze_manifest(pools, n, seed, provenance):
    """Balanced deterministic quotas; n bounds DISTINCT inputs across the suite."""
    if not 1 <= n <= 100:
        raise ValueError("pilot n must be between 1 and 100 TOTAL items")
    if not pools or n < len(pools) or any(not rows for rows in pools.values()):
        raise ValueError("need at least one item per nonempty evaluation")
    queues = {}
    for name, rows in sorted(pools.items()):
        if len({r['id'] for r in rows}) != len(rows):
            raise ValueError(f"duplicate item IDs in {name}")
        queues[name] = sorted(rows, key=lambda r: digest([seed, name, r['id']]))
    chosen = []
    while len(chosen) < n and any(queues.values()):
        for name, queue in queues.items():
            if queue and len(chosen) < n:
                item = dict(queue.pop(0))
                item.update(eval_id=name, uid=f"{name}:{item['id']}")
                item['context_sha256'] = digest([item['context'], item.get('history', [])])
                item['input_sha256'] = digest({k: item[k] for k in ('context', 'history', 'question', 'options')})
                chosen.append(item)
    body = dict(format="inkling-items-v1", seed=seed, requested_n=n, n=len(chosen),
                selection="balanced-round-robin-sha256", provenance=provenance, items=chosen)
    return {**body, "manifest_sha256": digest(body)}


def validate_manifest(manifest):
    body = {k: v for k, v in manifest.items() if k != 'manifest_sha256'}
    if digest(body) != manifest.get('manifest_sha256'):
        raise ValueError("manifest digest mismatch")
    items = manifest['items']
    if not 1 <= len(items) <= 100 or manifest['n'] != len(items):
        raise ValueError("manifest must contain 1..100 items")
    if len({r['uid'] for r in items}) != len(items):
        raise ValueError("duplicate manifest item")


def select(evals, n, seed):
    # Set before importing datasets; missing pins must fail rather than fetch.
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    from dataclasses import asdict

    from kvt.config.load import load_evals, load_globals, to_dict
    from kvt.evals.benches import bench
    registry, rules = load_evals(), load_globals()
    pools, specs = {}, {}
    for name in dict.fromkeys(evals):
        spec = registry.evals[name]
        if spec.mode != 'generate':
            raise ValueError(f"{name}: choose a generation eval; option-NLL is a different protocol")
        loader = bench(spec.bench)
        pools[name] = [asdict(r) for r in loader.items('eval', prompt=spec.prompt, rules=rules)]
        specs[name] = dict(spec=to_dict(spec), bench_version=loader.version)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    return freeze_manifest(pools, n, seed, dict(code_commit=commit, evals=specs,
                                               globals=to_dict(rules), offline=True))


def _http(url, backend, payload=None):
    headers = {'Content-Type': 'application/json'}
    if backend.get('api_key_env'):
        headers['Authorization'] = 'Bearer ' + os.environ[backend['api_key_env']]
    request = Request(url, data=None if payload is None else json.dumps(payload).encode(), headers=headers)
    try:
        with urlopen(request, timeout=backend.get('timeout_s', 600)) as response:
            raw = response.read().decode('utf-8', errors='replace')
    except HTTPError as exc:
        raise ResponseError(f'HTTP {exc.code}', exc.read().decode('utf-8', errors='replace')) from exc
    try:
        result = json.loads(raw)
    except ValueError as exc:
        raise ResponseError('response is not JSON', raw) from exc
    if not isinstance(result, dict):
        raise ResponseError('response must be a JSON object', result)
    return result


def validate_config(config):
    if set(config.get('arms', {})) != set(ARMS):
        raise ValueError("exactly small, big, mapped arms are required")
    for arm, backend in config['arms'].items():
        for key in ('kind', 'model', 'revision', 'chat'):
            if not backend.get(key):
                raise ValueError(f"{arm}: missing {key}")
        if backend['kind'] not in ('openai', 'transfer_http', 'python'):
            raise ValueError(f"{arm}: unsupported backend")
        if arm == 'mapped':
            if backend['kind'] == 'openai':
                raise ValueError("mapped arm cannot use an ordinary chat endpoint")
            for key in ('source_revision', 'mapper_digest'):
                if not backend.get(key):
                    raise ValueError(f"mapped: missing {key}")
        elif backend['kind'] == 'transfer_http':
            raise ValueError("native arm cannot use transfer_http")
    mapped, small, big = (config['arms'][a] for a in ('mapped', 'small', 'big'))
    if mapped['revision'] != big['revision'] or mapped['source_revision'] != small['revision']:
        raise ValueError("mapped source/target revisions must match native arms")
    if mapped['model'] != big['model']:
        raise ValueError("mapped decoding model must match big")


def validate_transfer(response, backend):
    transfer = response.get('transfer', {})
    for field, expected in (('mapper_digest', backend['mapper_digest']),
                            ('source_revision', backend['source_revision']),
                            ('target_revision', backend['revision'])):
        if transfer.get(field) != expected:
            raise ValueError(f"transfer evidence mismatch: {field}")
    if not isinstance(transfer.get('mapped_context_tokens'), int) or transfer['mapped_context_tokens'] <= 0:
        raise ValueError("transfer evidence needs positive mapped_context_tokens")
    if transfer.get('target_native_context_tokens') != 0:
        raise ValueError("transfer evidence must exclude target native context prefill")


def _item(row):
    from kvt.evals.base import BenchItem
    from kvt.models.chat import Message
    return BenchItem(**{k: row[k] for k in ('id', 'doc', 'context', 'question', 'gold', 'meta')},
                     options=tuple(row['options']), history=tuple(Message.of(m) for m in row.get('history', [])))


def _spec(manifest, row):
    from kvt.config.load import build
    from kvt.config.schema import EvalSpec
    return build(EvalSpec, manifest['provenance']['evals'][row['eval_id']]['spec'])


def input_payload(row, spec):
    """Only model-visible inputs; gold/evidence/labels in metadata never leave archive."""
    from kvt.config.load import build
    from kvt.config.schema import EvalSpec
    from kvt.evals.protocol import api_messages
    public = {k: row[k] for k in ('id', 'context', 'history', 'question', 'options', 'input_sha256')}
    public['meta'] = {k: row.get('meta', {})[k] for k in ('rendered',) if k in row.get('meta', {})}
    # Compute from the original item because api_messages only reads rendering metadata.
    public['prompt_sha256'] = digest(api_messages(build(EvalSpec, spec), _item(row), qonly=False))
    return public


def generate(row, spec, backend, generation, *, token_boundary=None):
    kind = backend['kind']
    public = input_payload(row, spec)
    if token_boundary is not None:
        public['token_boundary'] = token_boundary
    if kind == 'python':
        module, name = backend['entrypoint'].split(':')
        return getattr(importlib.import_module(module), name)(
            item=public, eval_spec=spec, backend=backend, generation=generation)
    if kind == 'transfer_http':
        # No full native prompt field: serving implementation owns native head/tail.
        return _http(backend['url'], backend, dict(protocol=PROTOCOL, model=backend['model'],
                     item=public, prompt_sha256=public['prompt_sha256'],
                     input_sha256=row['input_sha256'], eval_spec=spec, generation=generation,
                     mapper_digest=backend['mapper_digest']))
    from kvt.config.load import build
    from kvt.config.schema import EvalSpec
    from kvt.evals.protocol import api_messages
    messages = api_messages(build(EvalSpec, spec), _item(row), qonly=False)
    payload = dict(model=backend['model'], messages=list(messages), **generation)
    raw = _http(backend['url'], backend, payload)
    return parse_openai_response(raw)


def parse_openai_response(raw):
    """Normalize native final/reasoning channels while retaining the complete API body."""
    try:
        choice = raw['choices'][0]
        message = choice['message']
        text, finish = message['content'], choice['finish_reason']
        if message.get('role', 'assistant') != 'assistant':
            raise ValueError('response message must be assistant')
        reasoning = message.get('reasoning_content')
        alias = message.get('reasoning')
        if reasoning is not None and alias is not None and reasoning != alias:
            raise ValueError('conflicting reasoning channels')
        reasoning = reasoning if reasoning is not None else alias
        if reasoning is not None and not isinstance(reasoning, str):
            raise ValueError('reasoning must be separate text or null')
        usage = raw.get('usage') or {}
        empty_final = text is None
        if empty_final:
            completed = usage.get('completion_tokens')
            if (finish != 'length' or message.get('role') != 'assistant' or not isinstance(reasoning, str)
                    or type(completed) is not int or completed <= 0 or message.get('tool_calls')
                    or message.get('function_call')):
                raise ValueError('null final is only valid for a reasoning-only length-capped assistant response')
            text = ''
        elif not isinstance(text, str):
            raise ValueError('final content must be text')
        if finish not in ('stop', 'length', 'error'):
            raise ValueError('unsupported native finish reason')
        return dict(text=text, finish=finish, think_closed=finish != 'length', looped=False,
                    response_format=FINAL_CONTENT, reasoning=reasoning,
                    empty_final=empty_final, truncated=finish == 'length',
                    gen_tokens=usage.get('completion_tokens'), prompt_tokens=usage.get('prompt_tokens'),
                    context_tokens=None,
                    served={**raw.get('served', {}), 'model': raw.get('model', ''),
                            'system_fingerprint': raw.get('system_fingerprint')},
                    **{key: raw[key] for key in ('prompt_sha256', 'rendered_prompt_sha256', 'input_ids_sha256')
                       if key in raw}, raw_response=raw)
    except (KeyError, IndexError, TypeError, AttributeError, ValueError) as exc:
        raise ResponseError(f'invalid chat-completions response: {exc}', raw) from exc


def score_response(manifest, item, response, backend, scoring):
    from kvt.evals.base import ResultRow
    from kvt.models.chat import chat_format
    from kvt.scoring.base import scorer_fn, scorer_info
    from kvt.scoring.common import Reply
    spec = _spec(manifest, item)
    structured = final_content_response(response, backend)
    name = spec.scorer
    if name is None:
        raise ValueError("generation eval requires a scorer")
    info = scorer_info(name)
    if structured and response.get('empty_final') is True and response['text'] == '' and response['finish'] == 'length':
        return dict(score=0.0, correct=False, score_status='scored', scorer=name, scorer_version=info.version,
                    score_detail={'score': 0.0, 'correct': False,
                                  'detail': {'kind': 'empty_final', 'outcome': 'truncated_without_final'}})
    setup = scoring.get(name, {})
    options = dict(manifest['provenance'].get('globals', {}).get('scorers', {}).get(name, {}))
    options.update(setup.get('options', {}))
    if (info.harness and not setup.get('harness')) or (info.endpoint and not setup.get('options')):
        return dict(score=None, correct=None, score_status='pending_scorer', scorer=name,
                    reason='requires repository harness or configured judge', scorer_version=info.version)
    row = ResultRow(id=item['id'], doc=item['doc'], arm='', pass_='first', pred=None,
                    gold=item['gold'], correct=None, score=None,
                    finish=response.get('finish', 'error'), looped=response.get('looped', False),
                    think_closed=response.get('think_closed', False), think_tokens=response.get('think_tokens', 0),
                    gen_tokens=response.get('gen_tokens') or 0, prompt_tokens=response.get('prompt_tokens') or 0,
                    context_tokens=response.get('context_tokens') or 0, max_new=spec.budget_first,
                    text=response['text'], gen_ids=None, option_nll=None, option_mass=None, sampler=None)
    if structured:
        reply = FinalContentReply(spec.prompt.answer_pattern, spec.prompt.boxed_fallback)
    else:
        try:
            fmt = chat_format(backend['chat'], backend.get('chat_options', {}))
        except KeyError as exc:
            raise ValueError(f"raw scoring unsupported for {backend['chat']}; require {FINAL_CONTENT}") from exc
        reply = Reply(fmt, spec.thinking, spec.score_after_think,
                      spec.prompt.answer_pattern, spec.prompt.boxed_fallback)
    results = list(scorer_fn(name)([row], {row.id: _item(item)},
                   harness=Path(setup['harness']) if setup.get('harness') else None,
                   reply=reply, **options))
    if len(results) != 1:
        raise ValueError("scorer must return exactly one score")
    result = results[0].to_json()
    return dict(score=result['score'], correct=result['correct'], score_status='scored',
                scorer=name, scorer_version=info.version, score_detail=result)


def accept_response(row, response, *, boundary=None):
    """Apply the live evidence checks; offline reparsing uses this same path."""
    backend, arm, thinking = row['backend'], row['arm'], row['requested_thinking']
    row['raw_response'] = response
    row['answer_raw'] = response.get('text')
    if not isinstance(response.get('text'), str):
        raise ValueError("backend response text must be a string (raw response retained)")
    final_content_response(response, backend)
    if arm == 'mapped':
        validate_transfer(response, backend)
        if boundary is not None:
            from scripts.inkling_quality_tokens import verify_transfer
            verify_transfer(response['transfer'], boundary)
    if boundary is not None and response.get('prompt_tokens') is not None:
        if response['prompt_tokens'] != boundary['prompt_tokens']:
            raise ValueError('served prompt token count differs from exact ledger')
    served = response.get('served', {})
    served_revision = served.get('revision')
    served_thinking = served.get('thinking')
    if served_revision is not None and served_revision != backend['revision']:
        raise ValueError('served revision differs from configured revision')
    if served_thinking is not None and served_thinking != thinking:
        raise ValueError('served thinking mode differs from evaluation protocol')
    if response.get('prompt_sha256', row['prompt_sha256']) != row['prompt_sha256']:
        raise ValueError('served prompt digest differs from canonical prompt')
    observed = response['transfer'] if arm == 'mapped' and boundary is not None else response
    if boundary is not None:
        for digest_name in ('rendered_prompt_sha256', 'input_ids_sha256'):
            if digest_name in observed and observed[digest_name] != boundary[digest_name]:
                raise ValueError(f'served {digest_name} differs from exact ledger')
    row['token_ids_verified'] = (boundary is not None and
                                 observed.get('input_ids_sha256') == boundary['input_ids_sha256'])
    row['revision_verified'] = served_revision == backend['revision']
    row['thinking_verified'] = served_thinking is not None and served_thinking == thinking
    row['prompt_verified'] = observed.get('prompt_sha256') == row['prompt_sha256']
    for name in ('prompt_tokens', 'context_tokens', 'gen_tokens'):
        count = response.get(name)
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError(f'invalid {name}')
        row[name] = count
    row['status'] = 'ok'


def run(manifest, config, output, *, retry_errors=False, arms=ARMS, token_ledger=None):
    validate_manifest(manifest)
    validate_config(config)
    if not arms or not set(arms) <= set(ARMS):
        raise ValueError('select at least one of small, big, mapped')
    identity = [manifest['manifest_sha256'], config]
    boundaries = {}
    if token_ledger is not None:
        from scripts.inkling_quality_tokens import validate_ledger
        boundaries = validate_ledger(token_ledger, manifest)
        if (config['arms']['small']['revision'] != token_ledger['models']['mini']['revision']
                or config['arms']['big']['revision'] != token_ledger['models']['small']['revision']):
            raise ValueError('token ledger model revisions differ from configured arms')
        identity.append(token_ledger['ledger_sha256'])
    key = digest(identity)
    done = set()
    if output.exists():
        for line in output.read_text().splitlines():
            previous = json.loads(line)
            if previous['run_key'] != key:
                raise ValueError("output belongs to a different manifest/config; choose a new output")
            if not retry_errors or previous['status'] == 'ok':
                done.add((previous['uid'], previous['arm']))
    output.parent.mkdir(parents=True, exist_ok=True)
    snapshot = output.with_suffix(output.suffix + '.manifest.json')
    if snapshot.exists():
        if json.loads(snapshot.read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError('saved manifest snapshot mismatch')
    else:
        with snapshot.open('x') as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
    if token_ledger is not None:
        ledger_snapshot = output.with_suffix(output.suffix + '.token-ledger.json')
        if ledger_snapshot.exists():
            if json.loads(ledger_snapshot.read_text()) != token_ledger:
                raise ValueError('saved token ledger snapshot mismatch')
        else:
            with ledger_snapshot.open('x') as stream:
                json.dump(token_ledger, stream, ensure_ascii=False)
    runner_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # Preflight before transmitting ANY contexts to an unproven mapped endpoint.
    mapped = config['arms']['mapped']
    mapped_error = None
    if ('mapped' in arms and mapped['kind'] == 'transfer_http'
            and any((r['uid'], 'mapped') not in done for r in manifest['items'])):
        try:
            capabilities = _http(mapped['capabilities_url'], mapped)
            if capabilities.get('protocol') != PROTOCOL or capabilities.get('kv_injection') is not True:
                raise ValueError("mapped endpoint has not declared the KV-injection protocol")
        except Exception as exc:
            mapped_error = exc
    with output.open('a') as stream:
        for item in manifest['items']:
            for arm in ARMS:
                if arm not in arms or (item['uid'], arm) in done:
                    continue
                backend = config['arms'][arm]
                spec = manifest['provenance']['evals'][item['eval_id']]['spec']
                thinking = spec['think'] == 'on'
                generation = dict(temperature=0, seed=manifest['seed'], max_tokens=spec['budget_first'])
                generation.update(config.get('generation', {}))
                row = dict(format='inkling-quality-v1', run_key=key, manifest_sha256=manifest['manifest_sha256'],
                           quality_harness_sha256=runner_sha256,
                           uid=item['uid'], id=item['id'], doc=item['doc'], benchmark=item['eval_id'], arm=arm,
                           question=item['question'], gold=item['gold'], context_sha256=item['context_sha256'],
                           context_ref=f"manifest:{manifest['manifest_sha256']}#{item['uid']}",
                           backend=backend, generation=generation, scoring_config=config.get('scoring', {}),
                           prompt_sha256=input_payload(item, spec)['prompt_sha256'],
                           requested_thinking=thinking, thinking_verified=False,
                           revision_verified=False, prompt_tokens=None, context_tokens=None, gen_tokens=None,
                           status='error', score=None, correct=None,
                           score_status='not_scored', answer_raw=None, raw_response=None)
                start = time.perf_counter()
                try:
                    if arm == 'mapped' and mapped_error is not None:
                        raise mapped_error
                    boundary = boundaries.get(item['uid'])
                    if boundary is not None:
                        row['token_ledger_sha256'] = token_ledger['ledger_sha256']
                        row['expected_token_boundary'] = {name: boundary[name] for name in (
                            'prompt_tokens', 'mapped_context_tokens', 'native_head_tokens', 'native_suffix_tokens',
                            'input_ids_sha256', 'rendered_prompt_sha256')}
                    if boundary is not None and arm == 'mapped':
                        response = generate(item, spec, backend, generation, token_boundary=boundary)
                    else:
                        response = generate(item, spec, backend, generation)
                    accept_response(row, response, boundary=boundary)
                    try:
                        row.update(score_response(manifest, item, response, backend, config.get('scoring', {})))
                    except Exception as exc:
                        row.update(score_status='scoring_error', score_error=f'{type(exc).__name__}: {exc}')
                except Exception as exc:
                    row['error'] = f'{type(exc).__name__}: {exc}'
                    if isinstance(exc, ResponseError):
                        row['raw_response'] = exc.raw
                row['request_elapsed_s'] = time.perf_counter() - start
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())


def reparse_native(row, manifest, config, boundaries):
    """Repair an archived native API response, never a transport failure or mapped result."""
    if row.get('arm') not in ('small', 'big') or row.get('backend', {}).get('kind') != 'openai':
        return False
    saved = row.get('raw_response')
    if not isinstance(saved, dict):
        return False
    if saved.get('response_format') == FINAL_CONTENT and isinstance(saved.get('raw_response'), dict):
        raw = saved['raw_response']
    elif str(row.get('error', '')).startswith('ResponseError: invalid chat-completions response'):
        raw = saved
    else:
        return False
    item = next((item for item in manifest['items'] if item['uid'] == row['uid']), None)
    if item is None:
        raise ValueError('reparse item is not in frozen manifest')
    for field in ('id', 'doc', 'question', 'gold', 'context_sha256'):
        if row.get(field) != item[field]:
            raise ValueError(f'reparse item mismatch: {field}')
    if row['backend'] != config['arms'][row['arm']]:
        raise ValueError('reparse native backend differs from configured backend')
    spec = manifest['provenance']['evals'][item['eval_id']]['spec']
    generation = dict(temperature=0, seed=manifest['seed'], max_tokens=spec['budget_first'])
    generation.update(config.get('generation', {}))
    if row['generation'] != generation or row['requested_thinking'] != (spec['think'] == 'on'):
        raise ValueError('reparse generation/thinking settings differ')
    prompt_hash = input_payload(item, spec)['prompt_sha256']
    boundary = boundaries[item['uid']]
    if row['prompt_sha256'] != prompt_hash or boundary['prompt_sha256'] != prompt_hash:
        raise ValueError('reparse prompt digest mismatch')
    expected = {name: boundary[name] for name in (
        'prompt_tokens', 'mapped_context_tokens', 'native_head_tokens', 'native_suffix_tokens',
        'input_ids_sha256', 'rendered_prompt_sha256')}
    if row.get('expected_token_boundary') != expected:
        raise ValueError('reparse token boundary differs from exact ledger')
    response = parse_openai_response(raw)
    accept_response(row, response, boundary=boundary)
    row.pop('error', None)
    row.pop('score_error', None)
    return True


def rescore(manifest, config, source, output, *, reparse_native_responses=False, token_ledger=None):
    validate_manifest(manifest)
    validate_config(config)
    if output.exists():
        raise ValueError("rescore output already exists; choose a new path")
    boundaries = {}
    payload = source.read_bytes()
    snapshots = {}
    if reparse_native_responses:
        from scripts.inkling_quality_tokens import validate_ledger
        if token_ledger is None:
            snapshot = source.with_suffix(source.suffix + '.token-ledger.json')
            token_ledger = json.loads(snapshot.read_text())
        boundaries = validate_ledger(token_ledger, manifest)
        if (config['arms']['small']['revision'] != token_ledger['models']['mini']['revision']
                or config['arms']['big']['revision'] != token_ledger['models']['small']['revision']):
            raise ValueError('reparse token ledger model revisions differ from configured arms')
        snapshots = {'.reparse-source.jsonl': payload,
                     '.manifest.json': json.dumps(manifest, ensure_ascii=False).encode(),
                     '.token-ledger.json': json.dumps(token_ledger, ensure_ascii=False).encode()}
        if any(Path(str(output) + suffix).exists() for suffix in snapshots):
            raise ValueError('reparse audit sidecar already exists; choose a fresh output')
    items = {r['uid']: r for r in manifest['items']}
    source_sha = hashlib.sha256(payload).hexdigest()
    parsed = []
    for line_no, line in enumerate(payload.split(b'\n'), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row['manifest_sha256'] != manifest['manifest_sha256'] or row['uid'] not in items:
            raise ValueError("rescore manifest mismatch")
        if reparse_native_responses and row.get('arm') in ('small', 'big'):
            if row.get('token_ledger_sha256') != token_ledger['ledger_sha256']:
                raise ValueError('reparse row token ledger digest mismatch')
            original = json.loads(line)
            provenance = dict(source_file_sha256=source_sha, source_row_sha256=digest(original),
                              source_line=line_no, original_status=row['status'], original_error=row.get('error'),
                              parser_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            try:
                if reparse_native(row, manifest, config, boundaries):
                    row['native_reparse'] = dict(provenance, status='reparsed')
            except (ValueError, KeyError, TypeError) as exc:
                row = original
                row.update(status='error', score=None, correct=None, score_status='not_scored')
                row['native_reparse'] = dict(provenance, status='rejected', error=f'{type(exc).__name__}: {exc}')
                if provenance['original_status'] == 'ok':
                    row['error'] = f'reparse validation failed: {exc}'
        if row['status'] == 'ok':
            row.update(score_response(manifest, items[row['uid']], row['raw_response'], row['backend'],
                                      config.get('scoring', {})))
        row['scoring_config'] = config.get('scoring', {})
        row['rescore_key'] = digest([row['run_key'], row['scoring_config']])
        parsed.append(row)
    with output.open('x') as stream:
        for row in parsed:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    for suffix, content in snapshots.items():
        with Path(str(output) + suffix).open('xb') as stream:
            stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    select_parser = commands.add_parser('select', help='freeze at most 100 TOTAL existing pinned items')
    select_parser.add_argument('--eval', action='append', required=True, dest='evals')
    select_parser.add_argument('--n', type=int, default=100)
    select_parser.add_argument('--seed', type=int, default=42)
    select_parser.add_argument('--output', type=Path, required=True)
    for name in ('run', 'rescore'):
        command = commands.add_parser(name)
        command.add_argument('--manifest', type=Path, required=True)
        command.add_argument('--config', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
        if name == 'run':
            command.add_argument('--retry-errors', action='store_true')
            command.add_argument('--arm', choices=ARMS, action='append', dest='arms')
            command.add_argument('--token-ledger', type=Path)
        else:
            command.add_argument('--source', type=Path, required=True)
            command.add_argument('--reparse-native', action='store_true',
                                 help='reparse archived native API bodies offline, preserving original evidence')
            command.add_argument('--token-ledger', type=Path)
    args = parser.parse_args()
    if args.command == 'select':
        manifest = select(args.evals, args.n, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
    else:
        manifest, config = (json.loads(p.read_text()) for p in (args.manifest, args.config))
        if args.command == 'run':
            ledger = json.loads(args.token_ledger.read_text()) if args.token_ledger else None
            run(manifest, config, args.output, retry_errors=args.retry_errors, arms=args.arms or ARMS,
                token_ledger=ledger)
        else:
            ledger = json.loads(args.token_ledger.read_text()) if args.token_ledger else None
            rescore(manifest, config, args.source, args.output,
                    reparse_native_responses=args.reparse_native, token_ledger=ledger)


if __name__ == '__main__':
    main()
