"""Capture each model separately, enabling 32B transfers on a single H100."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import time

import torch

from dense_latent_replication.data import score_answer
from dense_latent_replication.runtime import (
    greedy_generate, load_model, prefill_content, receiver_ids, source_ids,
    trace_prompt_ids,
)
from dense_latent_replication.train import append, read_rows, sha256, write_json
from .data import PROMPT_PROTOCOL, row_key
from .registry import NODES


TEACHER_ANSWER_NORMALIZER = 'terminal-answer-xml-v1'
TEACHER_MAX_NEW_TOKENS = 1024
_TERMINAL_ANSWER_XML = re.compile(
    r'(?:^|\n)(Answer:[ \t]*<answer>([^<>\r\n]+)</answer>[ \t]*)(?:\r?\n)?\Z'
)


def normalize_teacher_answer(text, row):
    """Accept a raw-correct trace or one exact terminal Qwen answer wrapper.

    This deliberately examines only the final ``Answer:`` line.  It never
    searches reasoning text or consults the gold label while normalizing.
    Correctness remains exclusively the existing public-data scorer's job.
    """
    if score_answer(text, row):
        return text
    matched = _TERMINAL_ANSWER_XML.search(text)
    if matched is None:
        return None
    answer = matched.group(2).strip()
    if not answer:
        return None
    normalized = text[:matched.start(1)] + 'Answer: ' + answer
    return normalized if score_answer(normalized, row) else None


def canonical_tokenizer(models):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(models[NODES['H0.6'].model_id]['path'],
        local_files_only=True, trust_remote_code=False)


def cache_path(root, node, split, row):
    return Path(root) / node / split / (row_key(row) + '.pt')


class CacheLoader:
    def __init__(self, root, node, split, *, require_ledger=True):
        self.root, self.node, self.split = Path(root), node, split
        self._verified = {}
        ledger_path = self.root / node / 'artifacts.json'
        if not ledger_path.exists():
            if require_ledger:
                raise ValueError(f'finalized cache artifact ledger is missing: {ledger_path}')
            self.ledger = None
            return
        self.ledger = json.loads(ledger_path.read_text())
        if (self.ledger.get('node') != node or
                self.ledger.get('revision') != NODES[node].revision):
            raise ValueError('cache artifact ledger identity mismatch')
        complete_path = self.root / node / 'complete.json'
        if require_ledger:
            if not complete_path.exists():
                raise ValueError('cache completion receipt is missing')
            complete = json.loads(complete_path.read_text())
            if complete.get('artifacts_sha256') != sha256(ledger_path):
                raise ValueError('cache artifact ledger hash differs from completion receipt')

    def _verify_artifact(self, path):
        if self.ledger is None:
            return
        relative = str(path.relative_to(self.root / self.node))
        expected = self.ledger.get('artifacts', {}).get(relative)
        if not expected:
            raise ValueError(f'cache artifact is absent from finalized ledger: {relative}')
        stat = path.stat()
        fingerprint = (stat.st_size, stat.st_mtime_ns)
        if self._verified.get(path, ())[:2] == fingerprint:
            return
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f'cache artifact hash mismatch: {relative}')
        self._verified[path] = (*fingerprint, actual)

    def __call__(self, row):
        path = cache_path(self.root, self.node, self.split, row)
        self._verify_artifact(path)
        item = torch.load(path,
                          map_location='cpu', weights_only=True)
        if item['id'] != row['id'] or item['node'] != self.node:
            raise ValueError('cache identity mismatch')
        if item['revision'] != NODES[self.node].revision:
            raise ValueError('cache revision mismatch')
        if item['row_sha256'] != hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest():
            raise ValueError('cache row bytes mismatch')
        return item


def finalize_artifacts(root, node):
    """Write the immutable hash ledger after every cache and trace is complete."""
    root = Path(root)
    out = root / node
    artifacts = {str(path.relative_to(out)): sha256(path)
                 for path in sorted(out.rglob('*.pt'))}
    traces = out / 'traces.jsonl'
    if traces.exists():
        artifacts[str(traces.relative_to(out))] = sha256(traces)
    expected_splits = ('phase1', 'phase2', 'eval') if node.startswith('H') else ('eval',)
    for split in expected_splits:
        if not any(name.startswith(split + '/') for name in artifacts):
            raise ValueError(f'{node}: finalized cache has no {split} artifacts')
    if node.startswith('H') and 'traces.jsonl' not in artifacts:
        raise ValueError(f'{node}: finalized cache has no teacher traces')
    ledger = dict(schema='dense-ladder-cache-artifacts.v1', node=node,
                  revision=NODES[node].revision, artifacts=artifacts)
    path = out / 'artifacts.json'
    write_json(path, ledger)
    return sha256(path)


def validate_complete(root, node, sample_manifest_sha):
    """Validate a finalized node without eagerly rehashing large tensor files."""
    root = Path(root)
    out = root / node
    manifest_path = out / 'manifest.json'
    complete_path = out / 'complete.json'
    ledger_path = out / 'artifacts.json'
    for path in (manifest_path, complete_path, ledger_path):
        if not path.exists():
            raise ValueError(f'finalized cache file is missing: {path}')
    manifest = json.loads(manifest_path.read_text())
    complete = json.loads(complete_path.read_text())
    ledger = json.loads(ledger_path.read_text())
    expected = dict(schema='dense-ladder-cache.v1', node=node,
                    model_revision=NODES[node].revision,
                    sample_manifest_sha=sample_manifest_sha,
                    prompt_protocol=PROMPT_PROTOCOL,
                    teacher_answer_normalizer=TEACHER_ANSWER_NORMALIZER,
                    teacher_max_new_tokens=TEACHER_MAX_NEW_TOKENS)
    for name, value in expected.items():
        if manifest.get(name) != value or complete.get(name) != value:
            raise ValueError(f'cache {name} provenance mismatch for {node}')
    if (ledger.get('schema') != 'dense-ladder-cache-artifacts.v1' or
            ledger.get('node') != node or ledger.get('revision') != NODES[node].revision):
        raise ValueError(f'cache artifact ledger identity mismatch for {node}')
    ledger_sha = sha256(ledger_path)
    if complete.get('artifacts_sha256') != ledger_sha:
        raise ValueError(f'cache artifact ledger hash mismatch for {node}')
    artifacts = ledger.get('artifacts')
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError(f'cache artifact ledger is empty for {node}')
    for relative, digest in artifacts.items():
        path = out / relative
        if not path.is_file() or not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f'cache artifact ledger entry is invalid: {relative}')
    if node.startswith('H'):
        expected_trace = artifacts.get('traces.jsonl')
        if not expected_trace or sha256(out / 'traces.jsonl') != expected_trace:
            raise ValueError(f'teacher trace artifact hash mismatch for {node}')
    return complete


def capture_node(root, sample, models_path, node, device='cuda:0', teacher_count=16):
    root, sample = Path(root), Path(sample)
    models = json.loads(Path(models_path).read_text())
    manifest = json.loads((sample / 'manifest.json').read_text())
    config = manifest['config']
    model_record = models[NODES[node].model_id]
    if model_record['revision'] != NODES[node].revision:
        raise ValueError('model revision differs from registry')
    provenance = dict(schema='dense-ladder-cache.v1', node=node,
        model_revision=NODES[node].revision, sample_manifest_sha=sha256(sample / 'manifest.json'),
        prompt_protocol=PROMPT_PROTOCOL, torch_version=str(torch.__version__),
        teacher_answer_normalizer=TEACHER_ANSWER_NORMALIZER,
        teacher_max_new_tokens=TEACHER_MAX_NEW_TOKENS,
        cache_storage='unrotated FP32 keys, native BF16 values; no quantization')
    out = root / node
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.json').exists():
        if json.loads((out / 'manifest.json').read_text()) != provenance:
            raise ValueError('cache manifest mismatch')
    else:
        write_json(out / 'manifest.json', provenance)
    model, own_tokenizer = load_model(models, NODES[node].model_id, device)
    tokenizer = canonical_tokenizer(models)
    if own_tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError('canonical tokenizer vocabulary differs from model vocabulary')
    splits = ('phase1', 'phase2', 'eval') if node.startswith('H') else ('eval',)
    total = 0
    for split in splits:
        (out / split).mkdir(exist_ok=True)
        for row in read_rows(sample / f'{split}.jsonl'):
            path = cache_path(root, node, split, row)
            if path.exists():
                CacheLoader(root, node, split, require_ledger=False)(row)
                continue
            if split == 'phase1':
                ids = tokenizer.encode(row['text'], add_special_tokens=False)[:config['phase1_cap']]
            else:
                ids = source_ids(tokenizer, row['question'])
                if len(ids) > config[f'{split}_cap']:
                    raise ValueError('question exceeds predeclared cap; never truncate')
            started = time.monotonic()
            content = prefill_content(model, torch.tensor([ids], device=device))
            positions = torch.arange(len(ids), device=device)[None]
            cos, sin = model.model.rotary_emb(
                torch.zeros(1, len(ids), 1, dtype=torch.bfloat16, device=device), positions)
            record = dict(id=row['id'], node=node, revision=NODES[node].revision,
                row_sha256=hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest(),
                token_ids=ids, content=tuple((k.cpu(), v.cpu()) for k, v in content),
                cos=cos.float().cpu(), sin=sin.float().cpu(),
                capture_seconds=time.monotonic()-started)
            temporary = path.with_suffix('.tmp')
            torch.save(record, temporary)
            temporary.replace(path)
            del content, record
            total += 1
            if total % 16 == 0:
                print(json.dumps(dict(event='cache_progress', node=node, split=split, rows=total)), flush=True)
    # Generate correct receiver-self traces only from the separate training pool.
    # This stage is needed only for trained hybrid endpoints, never test rows.
    if node.startswith('H'):
        traces_path = out / 'traces.jsonl'
        traces = read_rows(traces_path) if traces_path.exists() and traces_path.stat().st_size else []
        seen = {row['id'] for row in traces}
        rejected_path = out / 'rejected-traces.jsonl'
        rejected = read_rows(rejected_path) if rejected_path.exists() and rejected_path.stat().st_size else []
        rejected_ids = {row['id'] for row in rejected}
        for row in read_rows(sample / 'phase2.jsonl'):
            if len(traces) >= teacher_count:
                break
            if row['id'] in seen or row['id'] in rejected_ids:
                continue
            result = greedy_generate(
                model, tokenizer, None, trace_prompt_ids(tokenizer, row),
                TEACHER_MAX_NEW_TOKENS)
            text = normalize_teacher_answer(result['text'], row)
            if result['truncated'] or not result['eos'] or text is None:
                append(rejected_path, dict(id=row['id'], result=result,
                    reason='truncated-or-incorrect-teacher-final'))
                continue
            if row['task'] == 'arc_challenge':
                text = text.rstrip() + '\nAnswer: ' + str(row['gold_answer'])
            trace = {**row, 'source_row': row,
                'prompt_ids_aware': receiver_ids(tokenizer, row['question'], row['task']),
                'prompt_ids_unaware': receiver_ids(tokenizer, None, row['task']),
                'prompt_ids': receiver_ids(tokenizer, None, row['task']),
                'trace_ids': tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id],
                'receiver_revision': NODES[node].revision, 'generated': result}
            append(traces_path, trace)
            traces.append(trace)
            print(json.dumps(dict(event='teacher_trace', node=node, accepted=len(traces))), flush=True)
        if len(traces) < teacher_count:
            raise RuntimeError(f'{node}: only {len(traces)}/{teacher_count} correct training self-traces')
    artifacts_sha256 = finalize_artifacts(root, node)
    write_json(out / 'complete.json', dict(provenance, finished=time.time(),
        teacher_count=teacher_count if node.startswith('H') else 0,
        artifacts_sha256=artifacts_sha256))
    del model, own_tokenizer, tokenizer
    gc.collect()
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--sample', required=True, type=Path)
    p.add_argument('--models', required=True, type=Path)
    p.add_argument('--node', choices=list(NODES), required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--teacher-count', type=int, default=16)
    args = p.parse_args()
    capture_node(args.root, args.sample, args.models, args.node, args.device, args.teacher_count)


if __name__ == '__main__':
    main()
