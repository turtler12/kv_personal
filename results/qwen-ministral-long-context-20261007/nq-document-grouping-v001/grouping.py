"""Exact hashed-shingle grouping over read-only NQ metadata, before selection."""
from array import array
import ast
from collections import deque
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import unicodedata
import zlib

BUDGETS = (16384, 32768)
PREFIX_SOURCE_SHA = 'a070e28bcad7741fed67007d387ba1d26b8970db25edfc2338cad76018e49bc8'
BASE_SOURCE_SHA = 'f33b14dac5a387869a72d93732ffbf25951783b334cf03689b79dde5d90a89f2'
ERROR_LEDGER_SHA = '06d58de4eb2a9e77761ca319e9fd30cc9498803b48f2e05a91d2717a9a73590a'
MAX_DOCUMENT_BYTES = 256 * 1024 * 1024


class IntegrityError(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def sha(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def pinned_helpers(directory):
    """Load only reviewed pure functions, never the tokenizer/network entry points."""
    from urllib.parse import parse_qs, unquote, urlparse
    source = Path(directory)
    namespace = dict(BUDGETS=BUDGETS, unicodedata=unicodedata, parse_qs=parse_qs,
                     unquote=unquote, urlparse=urlparse)
    for filename, expected, names in (
        ('audit_prefixes.py', PREFIX_SOURCE_SHA, {'allocation_witness'}),
        ('audit_full_documents.py', BASE_SOURCE_SHA, {'title_key', 'article_identity'}),
    ):
        raw = (source / filename).read_bytes()
        require(sha(raw) == expected, 'pinned helper changed: ' + filename)
        tree = ast.parse(raw)
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        require({node.name for node in nodes} == names, 'pinned functions missing')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, 'exec'), namespace)
    ledger = (source / 'prior-input-failures.json').read_bytes()
    require(sha(ledger) == ERROR_LEDGER_SHA, 'original error ledger changed')
    return namespace['allocation_witness'], namespace['article_identity'], json.loads(ledger)['errors']


def shingles(text, check=lambda: None):
    """Unique SHA256 first-64-bit hashes of normalized five-word windows.

    Inference/scoring text is not changed. Empty lexical text is quarantined;
    nonempty shorter-than-five token sequences produce one whole window.
    """
    require(type(text) is str, 'visible text is not a string')
    normalized = unicodedata.normalize('NFKC', text).casefold()
    window, result, words = deque(maxlen=5), set(), 0
    for match in re.finditer(r'\w+', normalized, flags=re.UNICODE):
        window.append(match.group())
        words += 1
        if words % 4096 == 0:
            check()
        if words >= 5:
            result.add(int.from_bytes(hashlib.sha256(' '.join(window).encode()).digest()[:8], 'big'))
    if 0 < words < 5:
        result.add(int.from_bytes(hashlib.sha256(' '.join(window).encode()).digest()[:8], 'big'))
    return array('Q', sorted(result)), words


def prefix_size(length):
    require(type(length) is int and length > 0, 'nonempty shingle set required')
    return length - (4 * length + 4) // 5 + 1


def exact_intersection(left, right, check=lambda: None):
    i = j = count = iterations = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            count += 1
            i += 1
            j += 1
        elif left[i] < right[j]:
            i += 1
        else:
            j += 1
        iterations += 1
        if iterations % 8192 == 0:
            check()
    return count


def qualifies(left_count, right_count, intersection):
    union = left_count + right_count - intersection
    return union > 0 and 5 * intersection >= 4 * union


class ShingleStore:
    """Disk-backed compact arrays, global frequency table and exact prefix index."""
    def __init__(self, directory, check=lambda **kw: None):
        self.directory, self.check = Path(directory), check
        self.arrays = self.directory / 'sets'
        self.arrays.mkdir()
        self.db = sqlite3.connect(self.directory / 'join.sqlite')
        self.db.execute('PRAGMA journal_mode=DELETE')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('PRAGMA temp_store=FILE')
        self.db.execute('PRAGMA cache_size=-16384')
        self.db.execute('CREATE TABLE frequency (token BLOB PRIMARY KEY, n INTEGER NOT NULL) WITHOUT ROWID')
        self.db.execute('CREATE TABLE postings (token BLOB, size INTEGER, doc INTEGER, PRIMARY KEY(token,size,doc)) WITHOUT ROWID')
        self.db.set_progress_handler(lambda: (self.check() or 0), 10000)
        self.sizes = []

    def add(self, values):
        require(bool(values) and all(a < b for a, b in zip(values, values[1:])), 'shingle array must be sorted and unique')
        doc = len(self.sizes)
        self.check(pending_disk=8 * len(values) + 65536)
        stored = array('Q', values)
        require(stored.itemsize == 8, 'uint64 array representation unavailable')
        if sys.byteorder != 'little':
            stored.byteswap()
        with (self.arrays / f'{doc:05d}.u64').open('xb') as stream:
            stored.tofile(stream)
        with self.db:
            for offset in range(0, len(values), 2048):
                self.check()
                self.db.executemany('INSERT INTO frequency VALUES (?,1) ON CONFLICT(token) DO UPDATE SET n=n+1',
                                    ((int(v).to_bytes(8, 'big'),) for v in values[offset:offset + 2048]))
        self.sizes.append(len(values))
        return doc

    def read(self, doc):
        self.check(pending_disk=0)
        result = array('Q')
        with (self.arrays / f'{doc:05d}.u64').open('rb') as stream:
            result.fromfile(stream, self.sizes[doc])
            require(not stream.read(1), 'shingle array length changed')
        if sys.byteorder != 'little':
            result.byteswap()
        return result

    def prefix(self, values):
        # Only one document's frequency pairs are retained, not a global dict.
        frequencies = []
        for offset in range(0, len(values), 500):
            self.check()
            keys = [int(v).to_bytes(8, 'big') for v in values[offset:offset + 500]]
            marks = ','.join('?' for _ in keys)
            rows = self.db.execute(f'SELECT token,n FROM frequency WHERE token IN ({marks})', keys).fetchall()
            require(len(rows) == len(keys), 'global shingle frequency missing')
            frequencies.extend((n, token) for token, n in rows)
        frequencies.sort()  # One common total order: global DF, then hash bytes.
        return [token for _, token in frequencies[:prefix_size(len(values))]]

    def edges(self):
        """Complete prefix-sharing candidates, then exact full-set Jaccard.

        For any qualifying sets A,B, overlap >=ceil(.8*|A|) and
        >=ceil(.8*|B|). Their prefixes of n-ceil(.8*n)+1 in a shared
        global order must intersect. Length bounds cannot remove a match.
        """
        for doc in sorted(range(len(self.sizes)), key=lambda i: (self.sizes[i], i)):
            values = self.read(doc)
            size = len(values)
            prefix = self.prefix(values)
            minimum = (4 * size + 4) // 5
            candidates = set()
            for offset in range(0, len(prefix), 500):
                self.check()
                tokens = prefix[offset:offset + 500]
                marks = ','.join('?' for _ in tokens)
                query = f'SELECT doc FROM postings WHERE token IN ({marks}) AND size>=? AND size<=?'
                for (other,) in self.db.execute(query, [*tokens, minimum, size]):
                    candidates.add(other)
            for other in sorted(candidates):
                self.check()
                count = exact_intersection(values, self.read(other), self.check)
                if qualifies(size, self.sizes[other], count):
                    union = size + self.sizes[other] - count
                    yield dict(left=other, right=doc, left_count=self.sizes[other], right_count=size,
                               intersection=count, union=union, jaccard=count / union)
            with self.db:
                self.db.executemany('INSERT INTO postings VALUES (?,?,?)', ((token, size, doc) for token in prefix))
            self.check()

    def close(self):
        self.db.close()


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, value):
        self.parent.setdefault(value, value)
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def read_records(db, expected_rows, identity, check=lambda **kw: None, base_edge=lambda edge: None):
    """Preserve all observed identity unions before reading eligibility."""
    rows, seen_ids, seen_positions, keys = [], set(), set(), {}
    components = Components()
    cursor = db.execute('SELECT shard,ordinal,example_id,raw_sha,document_sha,article,title,visible_sha,report FROM records ORDER BY shard,ordinal')
    for shard, ordinal, example, raw_sha, doc, article, title, visible, payload in cursor:
        check()
        require(type(shard) is int and 0 <= shard <= 6 and type(ordinal) is int and ordinal >= 0,
                'invalid corpus position')
        require(type(example) is str and str(int(example)) == example, 'noncanonical example ID')
        require(example not in seen_ids and (shard, ordinal) not in seen_positions, 'duplicate row identity or corpus position')
        seen_ids.add(example)
        seen_positions.add((shard, ordinal))
        for value in (raw_sha, doc, visible):
            require(type(value) is str and (not value or len(value) == 64 and all(c in '0123456789abcdef' for c in value)),
                    'invalid recorded content hash')
        require(bool(raw_sha), 'missing original row hash')
        require(type(article) is str and type(title) is str, 'invalid observed identity keys')
        report = json.loads(payload)
        require(type(report) is dict, 'record report must be an object')
        if 'error' not in report:
            require(report.get('example_id') == example and report.get('original_row_sha256') == raw_sha and
                    report.get('document_sha256') == doc and report.get('visible_text_sha256') == visible and doc and visible,
                    'record/report content binding mismatch')
        require(report.get('article', '') == article and report.get('title', '') == title, 'record/report article mismatch')
        components.find(example)
        for kind, value in (('article', article), ('article', title), ('content', visible)):
            if value:
                key = (kind, value)
                if key in keys:
                    base_edge(dict(left_example_id=keys[key], right_example_id=example,
                                   edge_type='observed_identity', identity_kind=kind, observed_value=value))
                    components.union(example, keys[key])
                else:
                    keys[key] = example
        eligible = []
        if 'error' not in report:
            variants = report.get('prefix_variants', {})
            require(set(variants) == {str(b) for b in BUDGETS}, 'both prefix eligibility variants required')
            for budget in BUDGETS:
                candidate = variants[str(budget)]
                value = candidate.get('cohort_eligible', {}).get('strict_support')
                require(type(value) is bool, 'strict_support eligibility must be boolean')
                if value:
                    eligible.append(budget)
        rows.append(dict(id=example, shard=shard, ordinal=ordinal, document_sha256=doc,
                         visible_text_sha256=visible, article=article, title=title,
                         unresolved=report.get('unresolved_identity') is not False,
                         error=report.get('error'), eligible=eligible))
    require(len(rows) == expected_rows, f'exactly {expected_rows} source records required')
    return rows, components


def decoded_document(payload):
    decoder = zlib.decompressobj()
    raw = decoder.decompress(payload, MAX_DOCUMENT_BYTES + 1)
    require(len(raw) <= MAX_DOCUMENT_BYTES and decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail,
            'invalid/oversized compressed document')
    result = json.loads(raw)
    require(type(result) is dict and set(result) == {'document', 'text', 'token_to_character'}, 'invalid original document payload')
    return result


def validate_document(document_sha, payload, records, identity):
    value = decoded_document(payload)
    require(sha(canonical(value['document'])) == document_sha, 'full document SHA256 mismatch')
    text = value['text']
    require(type(text) is str and type(value['token_to_character']) is list, 'invalid full visible text/sidecar')
    visible = sha(text)
    article, title, unresolved = identity(value['document']['url'], value['document']['title'])
    for row in records:
        require(row['visible_text_sha256'] == visible and row['article'] == article and row['title'] == title,
                'duplicate document metadata differs from original full payload')
        require(row['unresolved'] == unresolved, 'observed URL/title mismatch not consistently quarantined')
    # Hash sidecar separately; retain source coordinates unchanged, never emit cases.
    return text, dict(document_sha256=document_sha, visible_text_sha256=visible,
                      sidecar_sha256=sha(canonical(value['token_to_character'])),
                      compressed_payload_sha256=sha(payload))


def finalize_groups(rows, components, allocation):
    groups = {}
    for row in rows:
        group = groups.setdefault(components.find(row['id']), dict(ids=[], articles=set(), titles=set(),
                    pilot_reserved=False, quarantine_reasons=set(), eligible=set(), cases={str(b): [] for b in BUDGETS}))
        group['ids'].append(row['id'])
        group['articles'].add(row['article'])
        group['titles'].add(row['title'])
        group['pilot_reserved'] |= row['shard'] == 0 and 0 <= row['ordinal'] < 200
        if row['unresolved']:
            group['quarantine_reasons'].add('unresolved_observed_identity')
        if row.get('empty_normalized'):
            group['quarantine_reasons'].add('empty_normalized_document')
        if row['error'] is not None:
            group['quarantine_reasons'].add('original_input_failure')
        group['eligible'].update(row['eligible'])
        for budget in row['eligible']:
            group['cases'][str(budget)].append(row['id'])
    output, reserved, membership = [], set(), {b: set() for b in BUDGETS}
    for group in groups.values():
        cluster = sha('\n'.join(sorted(group['ids'])))
        if group['pilot_reserved']:
            reserved.add(cluster)
        if not group['quarantine_reasons']:
            for budget in group['eligible']:
                membership[budget].add(cluster)
        output.append(dict(cluster_id=cluster, example_ids=sorted(group['ids']),
                           articles=sorted(group['articles']), titles=sorted(group['titles']),
                           pilot_reserved=group['pilot_reserved'], quarantine_reasons=sorted(group['quarantine_reasons']),
                           strict_support_budgets=[] if group['quarantine_reasons'] else sorted(group['eligible']),
                           eligible_case_ids_by_budget={str(b): [] if group['quarantine_reasons'] else sorted(group['cases'][str(b)])
                                                       for b in BUDGETS}))
    witness = allocation(membership, reserved)
    return dict(clusters=sorted(output, key=lambda g: g['cluster_id']),
                strict_support=dict(eligible_clusters={str(b): len(membership[b]) for b in BUDGETS}, allocation=witness),
                quarantined_components=sum(bool(g['quarantine_reasons']) for g in output),
                pilot_reserved_components=len(reserved))


def audit_database(db, output, helpers, *, expected_rows=7830, check=lambda **kw: None, enforce_error_ledger=True):
    allocation, identity, known_errors = helpers
    output = Path(output)
    with (output / 'observed-identity-edges.jsonl').open('x') as base_edges:
        rows, components = read_records(db, expected_rows, identity, check,
            base_edge=lambda edge: base_edges.write(canonical(edge) + '\n'))
    errors = [dict(shard=r['shard'], ordinal=r['ordinal'], id=r['id'], error=r['error']) for r in rows if r['error'] is not None]
    if enforce_error_ledger:
        require(sorted(errors, key=lambda r: r['id']) == sorted(known_errors, key=lambda r: r['id']),
                'original seven input failures changed or disappeared')
    by_document = {}
    for row in rows:
        if row['document_sha256']:
            by_document.setdefault(row['document_sha256'], []).append(row)
    # Unreferenced/missing sidecars are a binding failure, never silently skipped.
    require({r[0] for r in db.execute('SELECT sha FROM documents')} == set(by_document), 'document sidecar inventory mismatch')
    store, descriptors, joined_descriptors = ShingleStore(output, check), [], []
    near_edges = 0
    try:
        with (output / 'documents.jsonl').open('x') as receipts:
            for document_sha in sorted(by_document):
                check()
                payload = db.execute('SELECT payload FROM documents WHERE sha=?', (document_sha,)).fetchone()[0]
                text, descriptor = validate_document(document_sha, payload, by_document[document_sha], identity)
                values, word_count = shingles(text, check)
                doc = store.add(values) if word_count else None
                if not word_count:
                    for row in by_document[document_sha]:
                        row['empty_normalized'] = True
                descriptor.update(join_id=doc, shingle_count=len(values), normalized_word_count=word_count,
                                  representative_example_id=by_document[document_sha][0]['id'])
                descriptors.append(descriptor)
                if doc is not None:
                    joined_descriptors.append(descriptor)
                receipts.write(canonical(descriptor) + '\n')
                del text, payload, values
        with (output / 'near-duplicate-edges.jsonl').open('x') as edges:
            for edge in store.edges():
                left, right = joined_descriptors[edge.pop('left')], joined_descriptors[edge.pop('right')]
                require(left['document_sha256'] != right['document_sha256'], 'self document edge')
                edge.update(left_document_sha256=left['document_sha256'], right_document_sha256=right['document_sha256'],
                            left_visible_text_sha256=left['visible_text_sha256'], right_visible_text_sha256=right['visible_text_sha256'])
                edges.write(canonical(edge) + '\n')
                components.union(left['representative_example_id'], right['representative_example_id'])
                near_edges += 1
                check()
        result = finalize_groups(rows, components, allocation)
        result.update(version='nq-document-grouping-v001', status='complete', source_records=len(rows), distinct_full_documents=len(descriptors),
                      exact_near_duplicate_edges=near_edges, original_input_failures=errors,
                      normalized_hash_shingle_universe=store.db.execute('SELECT count(*) FROM frequency').fetchone()[0],
                      independent_review_passed=False, disjointness_certified=False, strict_support_cohort_adopted=False,
                      adequacy_claimed=False, final_split_created=False, allocation_witness_only=True, model_cases_emitted=False,
                      model_inference_admitted=False, external_redirect_resolution_performed=False,
                      full_text_hashes_used=True, all_rows_grouped_before_cohort_filter=True,
                      hashed_shingle_collision_risk='64-bit SHA256 truncation can collide; exactness is over hashed sets, not a proof of collision-free lexical equivalence.')
        return result
    finally:
        store.close()
