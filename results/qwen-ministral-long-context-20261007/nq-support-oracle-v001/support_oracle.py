"""CPU-only gold-assisted DEV excerpt derivation and original-adapter fixtures.

No model/tokenizer loading, predictions, network, or FINAL reads. Original full
prefix audits are preserved as provenance and never treated as excerpt audits.
"""
import argparse
from collections import Counter
import copy
from dataclasses import asdict
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
MANIFEST_SHA = '1e576e92113b371ef817b0408d968ceb84f463e1e4a412a5153261ff7148e112'
DEFAULT_BUNDLE = HERE.parent / 'nq-native-export-v001/evidence-dev48-20261014T080046446458Z/bundle'
SCORER_HASHES = {
    'projection.py': '63b7bcc69961570c1ecccbc85cc1dbe57d622ed5049d610455980eaf25b60d0a',
    'fixed_decision.py': 'b916dfca3fac5ce4812c7cd903c64e55534fda235d0d9dd6df49d1e943ea4519',
}
LIMITATIONS = [
    'Gold-assisted DEV inputs; ineligible for training, benchmark adoption, headroom certification, FINAL, or transfer-success claims.',
    'Original 16384/32768 budgets are provenance labels only; excerpt model-token lengths have not been measured.',
    'Removed HTML/table structure is not recovered. Complete visible long-support intervals can cross removed markup and ambiguous original projections.',
    'One continuous interval includes every positive annotation support and all intervening text, including multiple distinct supports.',
    'Gold JSON/EOS records below are CPU adapter fixtures, never model predictions, actual generation evidence, or decoding inputs.',
    'Original full-prefix length, retention, query and tokenizer metadata is preserved only under original_case_metadata; it does not certify this excerpt.',
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def sha(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def digest(value):
    return sha(canonical(value))


def read(path):
    return json.loads(Path(path).read_text())


def load_scorers(directory=None):
    directory = Path(directory or HERE.parent / 'nq-scoring-adapter-v001').resolve()
    for name, checksum in SCORER_HASHES.items():
        require(sha((directory / name).read_bytes()) == checksum, 'original scorer changed: ' + name)
    sys.path.insert(0, str(directory))
    modules = [importlib.import_module(name) for name in ('projection', 'fixed_decision')]
    for module in modules:
        require(Path(inspect.getfile(module)).resolve().parent == directory, 'conflicting scorer import')
    return tuple(modules)


def load_cases(bundle):
    bundle = Path(bundle).resolve()
    manifest_bytes = (bundle / 'manifest.json').read_bytes()
    require(sha(manifest_bytes) == MANIFEST_SHA, 'not the fixed DEV48 manifest')
    manifest = json.loads(manifest_bytes)
    require(manifest['split'] == 'dev' and len(manifest['cases']) == 48, 'not DEV48')
    cases = []
    for entry in manifest['cases']:
        relative = Path(entry['path'])
        require(relative == Path('cases') / (entry['id'] + '.json'), 'invalid DEV case path')
        path = bundle / relative
        require(not path.is_symlink(), 'symlink case input')
        raw = path.read_bytes()
        require(sha(raw) == entry['sha256'], 'original case file hash mismatch')
        case = json.loads(raw)
        require(case['id'] == entry['id'] and case['split'] == 'dev', 'case identity mismatch')
        require(case['budget'] == entry['budget'] and case['example_id'] == entry['example_id'], 'case provenance mismatch')
        require(case['prefix_sha256'] == sha(case['prefix']), 'original prefix hash mismatch')
        require(case['sidecar_sha256'] == digest(case['retained_token_to_character']), 'original sidecar hash mismatch')
        require(case['original_annotations_sha256'] == digest(case['all_original_annotations']), 'annotation hash mismatch')
        cases.append((entry, case))
    require(len({c['id'] for _, c in cases}) == 48, 'duplicate case identity')
    require(Counter(c['budget'] for _, c in cases) == {16384: 24, 32768: 24}, 'wrong original budget counts')
    return cases


def checked_span(value, length, label):
    require(isinstance(value, list) and len(value) == 2 and all(type(x) is int for x in value), label + ': invalid span')
    require(0 <= value[0] < value[1] <= length, label + ': span outside prefix')
    return tuple(value)


def transform_case(original):
    """Return (excerpt case, derivation). Selection uses annotations only."""
    require(original['split'] == 'dev', 'only DEV cases permitted')
    prefix, sidecar = original['prefix'], original['retained_token_to_character']
    retention = original['audited_prefix_metadata']['retention']['annotations']
    annotations = original['all_original_annotations']
    require(len(retention) == len(annotations) == original['original_annotation_count'], 'annotation count differs')
    require(len({str(a['id']) for a in annotations}) == len(annotations), 'ambiguous annotation IDs')
    by_id = {str(a['annotation_id']): a for a in retention}
    require(len(by_id) == len(retention) and set(by_id) == {str(a['id']) for a in annotations}, 'retention annotation join differs')
    spans, positives, support_regions = [], [], set()
    for annotation in annotations:
        retained = by_id[str(annotation['id'])]
        shorts = annotation['short_answers']
        require(retained['positive_extractive'] == bool(shorts), 'positive annotation disagrees with original spans')
        if not retained['positive_extractive']:
            continue
        require(retained['certified_complete_short_set'] and retained['complete_supported_annotation'], 'incomplete positive support')
        long_span = checked_span(retained['long_support']['retained_char_span'], len(prefix), 'long support')
        spans.append(long_span)
        support_regions.add(long_span)
        require(len(retained['short_spans']) == len(shorts), 'short span count differs')
        short_records = []
        for gold, retained_short in zip(shorts, retained['short_spans'], strict=True):
            span = checked_span(retained_short['retained_char_span'], len(prefix), 'short answer')
            start, end = gold['start_token'], gold['end_token']
            require(0 <= start < end <= len(sidecar), 'original short token span outside sidecar')
            require(sidecar[start] is not None and sidecar[end - 1] is not None, 'missing short endpoint')
            require((sidecar[start][0], sidecar[end - 1][1]) == span, 'short character/token endpoints disagree')
            require(not retained_short['projection_ambiguous'] and not retained_short['crosses_removed_markup'], 'ambiguous short projection')
            spans.append(span)
            short_records.append(dict(original_token_span=[start, end], original_prefix_char_span=list(span)))
        positives.append(dict(annotation_id=str(annotation['id']), original_long_support_char_span=list(long_span),
                              long_support_projection_ambiguous=retained['long_support']['projection_ambiguous'],
                              long_support_crosses_removed_markup=retained['long_support'].get('crosses_removed_markup', False),
                              short_spans=short_records))
    require(spans, 'no positive support spans')
    left, right = min(s[0] for s in spans), max(s[1] for s in spans)
    excerpt = prefix[left:right]
    shifted = []
    for span in sidecar:
        if span is None or span[1] <= left or span[0] >= right:
            shifted.append(None)
        else:
            require(left <= span[0] < span[1] <= right, 'excerpt boundary bisects a visible token')
            shifted.append([span[0] - left, span[1] - left])
    # Full original metadata remains intact, clearly distinguished from new input.
    original_metadata = {key: copy.deepcopy(value) for key, value in original.items()
                         if key not in ('prefix', 'retained_token_to_character')}
    case = {key: copy.deepcopy(original[key]) for key in (
        'id', 'example_id', 'cluster_id', 'question', 'split', 'all_original_annotations',
        'raw_original_annotations', 'raw_annotation_representation', 'raw_annotation_sha256',
        'raw_original_annotations_sha256', 'original_annotation_count', 'original_annotations_sha256')}
    case.update(schema='nq-support-oracle-case-v001', original_budget=original['budget'],
                gold_assisted=True, benchmark_eligible=False, training_eligible=False,
                headroom_certification_eligible=False, final_eligible=False,
                prefix=excerpt, prefix_sha256=sha(excerpt), retained_token_to_character=shifted,
                sidecar_sha256=digest(shifted), original_case_metadata=original_metadata,
                original_case_sha256=digest(original), original_prefix_char_bounds=[left, right],
                model_token_lengths_verified=False)
    derivation = dict(id=case['id'], original_budget=case['original_budget'], original_case_sha256=digest(original),
                      transformed_case_sha256=digest(case), original_prefix_sha256=sha(prefix),
                      transformed_prefix_sha256=sha(excerpt), original_sidecar_sha256=digest(sidecar),
                      transformed_sidecar_sha256=digest(shifted), original_prefix_char_bounds=[left, right],
                      original_prefix_characters=len(prefix), excerpt_characters=len(excerpt),
                      excerpt_utf8_bytes=len(excerpt.encode()), original_sidecar_length=len(sidecar),
                      transformed_sidecar_length=len(shifted), retained_visible_nq_tokens=sum(s is not None for s in shifted),
                      original_annotation_count=len(annotations), positive_annotation_count=len(positives),
                      distinct_long_support_regions=len(support_regions), positive_annotations=positives,
                      selection_uses_model_outcomes=False, original_metadata_preserved=True)
    return case, derivation


def quote_for_span(prefix, sidecar, token_span):
    """Build a fixture occurrence using only exact token-boundary matches."""
    start, end = token_span
    left, right = sidecar[start][0], sidecar[end - 1][1]
    quote = prefix[left:right]
    starts = {s[0] for s in sidecar if s is not None}
    ends = {s[1] for s in sidecar if s is not None}
    position, occurrence = 0, 0
    while True:
        found = prefix.find(quote, position)
        require(found >= 0, 'fixture quote occurrence missing')
        if found in starts and found + len(quote) in ends:
            if found == left:
                return dict(quote=quote, occurrence=occurrence)
            occurrence += 1
        position = found + 1


def verify_roundtrips(case, derivation, projection, scoring):
    """These synthetic EOS records test the adapter, not model generation."""
    fixtures = []
    for positive in derivation['positive_annotations']:
        expected = [s['original_token_span'] for s in positive['short_spans']]
        entries = [quote_for_span(case['prefix'], case['retained_token_to_character'], span) for span in expected]
        value = dict(kind='spans', spans=entries)
        fixture_text = canonical(value)
        raw = projection.RawModelOutput(fixture_text, 'stop', (0,), (0,))
        answer = projection.project_prediction(case['prefix'], case['retained_token_to_character'], raw)
        require(answer.status == 'answered' and answer.token_spans == tuple(sorted(set(map(tuple, expected)))), 'gold span-set projection failed')
        score = scoring.score_case(case['example_id'], answer, case['all_original_annotations'])
        require(score['is_correct'] and score['original_annotation_count'] == case['original_annotation_count'], 'original complete-annotation scorer failed')
        fixtures.append(dict(annotation_id=positive['annotation_id'], fixture_only=True,
                             synthetic_termination=dict(finish_reason='stop', token_ids=[0], eos_token_ids=[0]),
                             fixture_json_text=fixture_text, expected_original_token_spans=expected,
                             projected_answer=asdict(answer), original_scorer_result=score))
    return fixtures


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n')


def build(bundle, output, scorer_directory=None):
    originals = load_cases(bundle)
    projection, scoring = load_scorers(scorer_directory)
    output = Path(output)
    require(not output.exists(), 'output must be a new attempt directory; preserve every previous attempt')
    output.mkdir(parents=True)
    (output / 'cases').mkdir()
    (output / 'fixtures').mkdir()
    records = []
    for entry, original in originals:
        case, derivation = transform_case(original)
        fixtures = verify_roundtrips(case, derivation, projection, scoring)
        case_path = output / 'cases' / (case['id'] + '.json')
        fixture_path = output / 'fixtures' / (case['id'] + '.json')
        write_json(case_path, case)
        write_json(fixture_path, dict(id=case['id'], fixture_only=True, fixtures=fixtures))
        records.append(dict(**derivation, original_case_file_sha256=entry['sha256'],
                            path=str(case_path.relative_to(output)), sha256=sha(case_path.read_bytes()),
                            fixture_path=str(fixture_path.relative_to(output)), fixture_sha256=sha(fixture_path.read_bytes()),
                            gold_span_sets_roundtripped=len(fixtures), short_spans_roundtripped=sum(len(f['expected_original_token_spans']) for f in fixtures)))
    summary = {}
    for budget in (16384, 32768):
        group = [r for r in records if r['original_budget'] == budget]
        summary[str(budget)] = dict(cases=len(group), **{
            field: dict(min=min(r[field] for r in group), median=statistics.median(r[field] for r in group), max=max(r[field] for r in group))
            for field in ('excerpt_characters', 'retained_visible_nq_tokens')})
    manifest = dict(schema='nq-support-oracle-manifest-v001', status='complete', split='dev', gold_assisted=True,
                    original_manifest_sha256=MANIFEST_SHA, transform_sha256=sha(Path(__file__).read_bytes()),
                    scorer_files=SCORER_HASHES, cases=records, cases_verified=len(records),
                    positive_annotation_span_sets=sum(r['gold_span_sets_roundtripped'] for r in records),
                    short_spans_roundtripped=sum(r['short_spans_roundtripped'] for r in records),
                    all_original_annotations=sum(r['original_annotation_count'] for r in records),
                    original_budget_provenance_summary=summary, model_token_lengths_verified=False,
                    final_accessed=False, model_loaded=False, gpu_used=False, network_used=False,
                    selection_uses_model_outcomes=False, limitations=LIMITATIONS)
    write_json(output / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scorer-directory', type=Path)
    args = parser.parse_args()
    manifest = build(args.bundle, args.output, args.scorer_directory)
    print(canonical({k: manifest[k] for k in ('status', 'cases_verified', 'positive_annotation_span_sets', 'short_spans_roundtripped')}))


if __name__ == '__main__':
    main()
