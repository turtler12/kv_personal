"""Audit frozen final results locally; never treat development as a final pass."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean

from natural_data import parse_natural_answer

BUDGETS = (16384, 32768)


def normalize(text):
    return ' '.join(text.strip().strip('"\'`').rstrip('.').split())


def wilson(correct, count):
    if count == 0:
        return [0., 1.]
    z = 1.95996398454
    proportion = correct / count
    denominator = 1 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count)) / denominator
    return [max(0., center - radius), min(1., center + radius)]


def paired_interval(differences, seed=20261007):
    rng = random.Random(seed)
    if not differences:
        return None
    samples = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(2000))
    return [samples[49], samples[1949]]


def correct(output, natural):
    predicted = parse_natural_answer(output['answer']) if natural else normalize(output['answer'])
    expected = output['expected'] if natural else normalize(output['expected'])
    return predicted == expected


def finite_real(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def token_ids(value):
    return (isinstance(value, list) and bool(value)
            and all(type(token) is int and token >= 0 for token in value))


def audit(rows, *, natural=False):
    failures = []
    report = {}
    required = {'native', 'mapped', 'zero', 'wrong-source', 'no-context', 'source'}
    if not natural:
        required.add('split-native')
    if any(row.get('split') != 'final' for row in rows):
        failures.append('input includes non-final outcomes')
    identities = [(row.get('budget'), row.get('id')) for row in rows]
    if len(identities) != len(set(identities)):
        failures.append('duplicate case identities')
    for budget in BUDGETS:
        selected = [row for row in rows if row.get('budget') == budget]
        prefix = f'{budget}: '
        if len(selected) < 64:
            failures.append(prefix + 'fewer than 64 final cases')
        if natural:
            docs = [row.get('document_sha256') for row in selected]
            if any(not doc for doc in docs) or len(docs) != len(set(docs)):
                failures.append(prefix + 'natural documents missing or duplicated')
        if any(not required <= row.get('arms', {}).keys() for row in selected):
            failures.append(prefix + 'required controls missing')
            continue
        if not selected:
            continue
        accuracy = {}
        flags = {}
        for arm in sorted(required):
            flags[arm] = [correct(row['arms'][arm], natural) for row in selected]
            values = flags[arm]
            accuracy[arm] = dict(correct=sum(values), count=len(values), accuracy=mean(values),
                                 wilson_95=wilson(sum(values), len(values)))
            if any(bool(row['arms'][arm].get('exact')) != value for row, value in zip(selected, values)):
                failures.append(prefix + f'{arm} recorded score disagrees with answer text')
        mapped = accuracy['mapped']['accuracy']
        native = accuracy['native']['accuracy']
        for row in selected:
            output = row['arms']['mapped']
            expected = row['arms']['native']['expected']
            if any(row['arms'][arm]['expected'] != expected for arm in required - {'wrong-source'}):
                failures.append(prefix + f"arms used different target answers: {row['id']}")
            if not natural and row['arms']['wrong-source']['expected'] == expected:
                failures.append(prefix + f"counterfactual answer was not changed: {row['id']}")
            if natural:
                wrong = row['arms']['wrong-source']
                donor = wrong.get('wrong_source', {})
                if (wrong['expected'] != expected or
                        wrong.get('control_type') != 'unrelated_document_original_question' or
                        not donor.get('document_sha256') or
                        donor['document_sha256'] == row.get('document_sha256') or
                        donor.get('split') != row['split'] or donor.get('budget') != budget):
                    failures.append(prefix + f"unrelated-document control invalid: {row['id']}")
            lengths = output.get('forward_lengths', [])
            suffix = row.get('target_suffix_tokens')
            if (type(suffix) is not int or suffix <= 0
                    or not isinstance(lengths, list) or not lengths
                    or any(type(length) is not int or length <= 0 for length in lengths)
                    or lengths[0] != suffix or any(length != 1 for length in lengths[1:])
                    or output.get('receiver_context_prefill') is not False):
                failures.append(prefix + f"receiver prefill audit failed: {row['id']}")
            if (not token_ids(output.get('answer_ids')) or type(row.get('target_positions')) is not int
                    or row['target_positions'] <= 8192):
                failures.append(prefix + f"long-context/token evidence missing: {row['id']}")
            elif isinstance(suffix, int) and row['target_positions'] + suffix + len(output['answer_ids']) > budget:
                failures.append(prefix + f"declared context budget exceeded: {row['id']}")
        if mean(row['arms']['mapped'].get('ended', False) for row in selected) < .95:
            failures.append(prefix + 'mapped answer termination below 95%')
        if natural:
            if mapped < .9 * native:
                failures.append(prefix + 'mapped quality below 90% of native')
            if native - accuracy['no-context']['accuracy'] < .15 - 1e-12:
                failures.append(prefix + 'native vs no-context headroom below 15pp')
            if mapped <= max(accuracy['zero']['accuracy'], accuracy['no-context']['accuracy']):
                failures.append(prefix + 'mapped quality does not exceed context-free controls')
        else:
            if native < .95 or mapped < .95 or native - mapped > .05 + 1e-12:
                failures.append(prefix + 'native/mapped accuracy gate failed')
            if accuracy['wrong-source']['accuracy'] < .9:
                failures.append(prefix + 'counterfactual source-following below 90%')
            if any(mapped - accuracy[arm]['accuracy'] < .5 for arm in ('zero', 'no-context')):
                failures.append(prefix + 'synthetic context dependence below 50pp')
            for row in selected:
                direct, split = row['arms']['native'], row['arms']['split-native']
                cosine = split.get('native_first_cosine')
                maximum_error = split.get('native_first_max_abs')
                if (not token_ids(direct.get('answer_ids')) or
                        not token_ids(split.get('answer_ids')) or
                        direct['answer_ids'] != split['answer_ids'] or
                        not finite_real(cosine) or cosine < .999 or
                        not finite_real(maximum_error) or not 0 <= maximum_error <= .5):
                    failures.append(prefix + f"native cache reconstruction failed: {row['id']}")
        differences = [int(a) - int(b) for a, b in zip(flags['mapped'], flags['native'])]
        entry = dict(quality=accuracy, mapped_minus_native=mean(differences),
                     paired_difference_95=paired_interval(differences))
        if natural:
            wrong_differences = [int(a) - int(b) for a, b in zip(flags['mapped'], flags['wrong-source'])]
            entry['mapped_minus_wrong_document'] = dict(
                mean=mean(wrong_differences), paired_95=paired_interval(wrong_differences))
        if not natural:
            latency_rows = [row for row in selected if 'latency' in row]
            paired = []
            cold = []
            for row in latency_rows:
                values = row['latency']
                warm, direct = values.get('warm_handoff_ms', []), values.get('native_receiver_ms', [])
                fresh = values.get('fresh_source_plus_warm_ms', [])
                if (not all(isinstance(values, list) for values in (warm, direct, fresh))
                        or len(warm) < 3 or len(warm) != len(direct) or len(warm) != len(fresh)
                        or any(not finite_real(x) or x <= 0 for x in [*warm, *direct, *fresh])
                        or any(c < w for c, w in zip(fresh, warm))):
                    failures.append(prefix + 'invalid paired latency measurements')
                    continue
                paired.append((mean(warm), mean(direct)))
                cold.append(mean(fresh))
            if len(paired) < 8:
                failures.append(prefix + 'fewer than eight independent latency cases')
            if paired:
                warm = mean(value[0] for value in paired)
                direct = mean(value[1] for value in paired)
                entry['latency'] = dict(warm_handoff_ms=warm, native_receiver_ms=direct,
                    warm_speedup=direct / warm, paired_savings_95_ms=paired_interval([b - a for a, b in paired]),
                    fresh_source_plus_warm_mean_ms=mean(cold) if cold else None,
                    cold_faster_than_native=(mean(cold) < direct) if cold else None)
                if warm >= direct:
                    failures.append(prefix + 'warm handoff is not faster than native receiver prefill')
                if not cold:
                    failures.append(prefix + 'fresh-source-inclusive latency missing')
        report[str(budget)] = entry
    return dict(passed=not failures, failures=failures, budgets=report,
                scope='natural-document final' if natural else 'synthetic final and warm-handoff latency',
                overall_campaign_complete=False,
                note='A component pass is insufficient: require both final components and checkpoint/model provenance.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('rows', type=Path)
    parser.add_argument('--natural', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.rows.read_bytes()
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    result = audit(rows, natural=args.natural)
    result['input_sha256'] = hashlib.sha256(raw).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(dict(passed=result['passed'], failures=result['failures'])))


if __name__ == '__main__':
    main()
