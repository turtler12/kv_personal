"""Audit native development prerequisites without declaring a transfer pass."""
from __future__ import annotations

import hashlib
import json

from audit_results import finite_real, normalize, token_ids

BUDGETS = (2048, 16384, 32768)
ARMS = ('native', 'split-native', 'no-context')


def audit_native(rows, cases, manifest):
    failures = []
    summaries = {}
    identities = [(row['budget'], row['id']) for row in rows]
    inputs = {(case['budget'], case['id']): case for case in cases}
    if len(set(identities)) != len(identities) or len(inputs) != len(cases):
        failures.append('duplicate case identities')
    if set(identities) != set(inputs):
        failures.append('case and outcome identities differ')
    if any(row.get('split') != 'dev' for row in rows):
        failures.append('native prerequisite must use development only')
    if set(row['budget'] for row in rows) != set(BUDGETS):
        failures.append('unexpected or missing context budgets')
    for budget in BUDGETS:
        selected = [row for row in rows if row['budget'] == budget]
        correct = {arm: 0 for arm in ARMS}
        cosines, errors = [], []
        if len(selected) != 12:
            failures.append(f'{budget}: expected all 12 prespecified development cases')
        for row in selected:
            label = f"{budget}/{row['id']}"
            case = inputs.get((budget, row['id']))
            if case is None:
                failures.append(f'{label}: missing input')
                continue
            digest = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
            if row.get('case_hash') != digest:
                failures.append(f'{label}: input hash mismatch')
            if not all(arm in row.get('arms', {}) for arm in ARMS):
                failures.append(f'{label}: missing native control')
                continue
            suffix, prefix = row['target_suffix_tokens'], row['target_positions']
            if prefix + suffix + 64 > budget or (budget > 8192 and prefix <= 8192):
                failures.append(f'{label}: context budget evidence invalid')
            first_lengths = dict(native=prefix + suffix, **{
                'split-native': suffix,
                'no-context': len(manifest['target_front']) + suffix})
            for arm in ARMS:
                output = row['arms'][arm]
                exact = normalize(output['answer']) == normalize(case['answer'])
                correct[arm] += exact
                if normalize(output['expected']) != normalize(case['answer']) or output['exact'] != exact:
                    failures.append(f'{label}/{arm}: answer scoring mismatch')
                lengths = output.get('forward_lengths', [])
                if (not lengths or lengths[0] != first_lengths[arm]
                        or any(length != 1 for length in lengths[1:])):
                    failures.append(f'{label}/{arm}: forward lengths mismatch')
                if not token_ids(output.get('answer_ids')):
                    failures.append(f'{label}/{arm}: missing answer token IDs')
                if arm != 'no-context' and not output.get('ended'):
                    failures.append(f'{label}/{arm}: answer did not terminate')
            native, split = row['arms']['native'], row['arms']['split-native']
            cosine, error = split.get('native_first_cosine'), split.get('native_first_max_abs')
            if native['answer_ids'] != split['answer_ids']:
                failures.append(f'{label}: reconstructed greedy IDs differ')
            if not finite_real(cosine) or cosine < .999:
                failures.append(f'{label}: reconstruction cosine below .999 or nonfinite')
            else:
                cosines.append(cosine)
            if not finite_real(error) or not 0 <= error <= .5:
                failures.append(f'{label}: reconstruction max error above .5 or invalid')
            else:
                errors.append(error)
        if not selected or correct['native'] / len(selected) < .95:
            failures.append(f'{budget}: native accuracy below fixed 95% gate')
        summaries[str(budget)] = dict(
            count=len(selected), correct=correct,
            min_first_logit_cosine=min(cosines) if cosines else None,
            max_first_logit_error=max(errors) if errors else None,
            memory_allocated_after_arms=[{
                'id': row['id'], **{arm: row['arms'].get(arm, {}).get('memory_allocated_after_arm')
                                   for arm in ARMS}} for row in selected],
            peak_memory_allocated=[row.get('peak_memory_allocated') for row in selected])
    return dict(passed=not failures, failures=failures, budgets=summaries,
                development_only=True, transfer_validated=False,
                scope='Native task and cache-reconstruction prerequisites only')
