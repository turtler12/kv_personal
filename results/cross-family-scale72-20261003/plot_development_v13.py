"""Render V13 development figures only from a completed strict audit."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
AUDIT = HERE / 'remote-evidence' / 'independent-development-validation-v13.json'
TOKENIZER_AUDIT = HERE / 'remote-evidence' / 'campaign-v13-development-tokenizer-audit.json'
SELECTION = HERE / 'remote-evidence' / 'campaign-v13' / 'development' / 'selection.json'
ROWS = HERE / 'remote-evidence' / 'campaign-v13' / 'development' / 'paired-rows.jsonl'
SUPERVISOR = HERE / 'remote-evidence' / 'campaign-v13-supervisor.json'
ADOPTION = HERE / 'remote-evidence' / 'campaign-v13' / 'adoption.json'
PROOF = HERE / 'remote-evidence' / 'campaign-v13' / 'adoption-proof.json'
DECODE_AUDIT = HERE / 'remote-evidence' / 'campaign-v13-generated-token-decode-audit-v1.json'
STRICT_VALIDATOR = HERE / 'validate_development_v13.py'
STEPS = tuple(range(0, 1025, 128))
LENGTHS = (1024, 2048, 4096, 8192)
ARMS = ('native', 'dense', 'sparse')
COLORS = {'native': '#1f4e79', 'dense': '#d97706', 'sparse': '#16803c'}
LABELS = {'native': 'Native Qwen', 'dense': 'Dense transfer', 'sparse': 'Sparse transfer'}
OUTPUTS = (
    'development-v13-quality.png', 'development-v13-quality.pdf',
    'development-v13-latency.png', 'development-v13-latency.pdf',
    'DEVELOPMENT-v13-RESULTS.md',
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _require_adoption_proof(audit: dict) -> tuple[dict, dict]:
    supervisor = json.loads(SUPERVISOR.read_text())
    artifacts = audit.get('artifact_sha256', {})
    if (artifacts.get('supervisor_receipt') != sha(SUPERVISOR)
            or artifacts.get('adoption') != sha(ADOPTION)
            or artifacts.get('adoption_proof') != sha(PROOF)
            or artifacts.get('validator') != sha(STRICT_VALIDATOR)):
        raise ValueError('strict audit does not bind V13 lineage/validator artifacts')
    adoption = json.loads(ADOPTION.read_text())
    proof = json.loads(PROOF.read_text())
    if (adoption.get('schema_version') != 'scale72-adaptive-evaluation-adoption/v1'
            or adoption.get('campaign') != 'campaign-v13'
            or adoption.get('parent_campaign') != 'campaign-v11'
            or adoption.get('protocol_amended') is not True
            or adoption.get('no_training_rerun') is not True
            or adoption.get('evaluation_outcomes_unseen_at_freeze') is not True
            or adoption.get('step512_original_reproduction_requirement') != 'failed'
            or adoption.get('new_policy') != 'execution-lineage-without-cross-run-bit-identity'
            or adoption.get('scientific_evaluation_gates_unchanged') is not True
            or adoption.get('training_mutation_permitted') is not False
            or adoption.get('checkpoint_steps') != list(STEPS)):
        raise ValueError('adaptive adoption policy differs')
    if (proof.get('schema_version') != 'scale72-adopted-training-proof/v1'
            or proof.get('campaign') != 'campaign-v13'
            or proof.get('adopted_parent') != 'campaign-v11'
            or proof.get('validation_passed') is not True
            or proof.get('cpu_only') is not True
            or proof.get('protocol_amended') is not True
            or proof.get('no_training_rerun') is not True
            or proof.get('evaluation_outcomes_unseen_at_freeze') is not True
            or proof.get('failed_cross_run_step512_exact_requirement_recorded') is not True
            or proof.get('numeric_tolerance_substituted_for_exactness') is not False
            or proof.get('step0_matches_v10_all_state') is not True
            or proof.get('frozen_state_bit_identical_all_v11_checkpoints') is not True
            or proof.get('all_floating_state_finite') is not True
            or proof.get('residual_changed_after_step0') is not True
            or proof.get('checkpoint_payloads_remain_in_place') is not True
            or proof.get('models_captures_or_evaluation_loaded') is not False
            or proof.get('quality_or_speed_claim') is not False
            or proof.get('checkpoint_steps') != list(STEPS)
            or len(proof.get('checkpoint_sha256', {})) != 9):
        raise ValueError('adaptive adoption proof differs')
    reports = proof.get('checkpoints')
    if (not isinstance(reports, list)
            or [item.get('step') for item in reports] != list(STEPS)
            or any(item.get('frozen_state_bit_identical') is not True
                   or item.get('all_floating_state_finite') is not True for item in reports)):
        raise ValueError('adopted checkpoint state proof differs')
    expected_first = {
        'pre_update_down_up_exact': True, 'forward_loss_ce_mse_exact': True,
        'raw_up_gradient_nonexact': True, 'post_update_up_nonexact': True,
    }
    if proof.get('first_update_evidence') != {
            'within_A': expected_first, 'within_B': expected_first}:
        raise ValueError('adoption proof lacks validated within-arm nondeterminism')
    if (supervisor.get('campaign') != 'campaign-v13'
            or supervisor.get('source_version') != 'src-v12'
            or supervisor.get('production_source_version') != 'src-v10'
            or supervisor.get('protocol_amended') is not True
            or supervisor.get('no_training_rerun') is not True
            or supervisor.get('adoption_sha256') != sha(ADOPTION)
            or supervisor.get('adoption_proof_sha256') != sha(PROOF)):
        raise ValueError('V13 supervisor adoption binding differs')
    return adoption, proof


def _require_decode_audit(audit: dict, selection: dict) -> dict:
    decoded = json.loads(DECODE_AUDIT.read_text())
    artifacts = decoded.get('artifact_sha256', {})
    tokenizer = decoded.get('tokenizer', {})
    products = decoded.get('selection_products', {})
    development = decoded.get('stages', {}).get('development', {})
    if (decoded.get('schema_version') != 'scale72-v13-generated-token-decode-audit/v1'
            or decoded.get('campaign') != 'campaign-v13'
            or decoded.get('validation_passed') is not True
            or decoded.get('cpu_only') is not True
            or decoded.get('checkpoint_sha256') != selection.get('checkpoint_sha256')
            or decoded.get('supervisor_status') not in {'development_rejected', 'complete'}
            or decoded.get('supervisor_status_bound') != decoded.get('supervisor_status')
            or decoded.get('target_tokenizer_loaded_local_files_only') is not True
            or decoded.get('generated_ids_or_tensor_payloads_transferred') is not False
            or artifacts.get('selection') != sha(SELECTION)
            or artifacts.get('development_rows') != sha(ROWS)
            or artifacts.get('development_cases') != audit['artifact_sha256']['paired_cases']
            or artifacts.get('selected_checkpoint') != selection.get('checkpoint_sha256')
            or artifacts.get('config') != audit['artifact_sha256']['config']
            or development.get('rows_sha256') != sha(ROWS)
            or development.get('cases_sha256') != audit['artifact_sha256']['paired_cases']
            or development.get('rows') != 3840 or development.get('cases') != 256
            or any(development.get(name) is not True for name in (
                'all_answers_redecoded_exactly', 'all_correctness_recomputed',
                'no_terminal_eos_ids_retained', 'termination_trace_geometry_valid'))
            or products.get('checkpoints') != 9 or products.get('rows_per_checkpoint') != 512
            or products.get('total_rows') != 4608
            or products.get('artifact_sha256') != audit.get('selection_artifact_sha256')
            or any(products.get(name) is not True for name in (
                'all_answers_redecoded_exactly', 'all_correctness_recomputed',
                'no_terminal_eos_ids_retained', 'termination_trace_geometry_valid'))
            or not isinstance(tokenizer.get('public_model_manifest_sha256'), str)
            or len(tokenizer['public_model_manifest_sha256']) != 64
            or not isinstance(tokenizer.get('staging_done_sha256'), str)
            or len(tokenizer['staging_done_sha256']) != 64
            or not isinstance(tokenizer.get('target_path'), str)
            or not tokenizer['target_path']
            or not isinstance(tokenizer.get('target_files_sha256'), dict)
            or not tokenizer['target_files_sha256']
            or any(not isinstance(value, str) or len(value) != 64
                   for value in tokenizer['target_files_sha256'].values())):
        raise ValueError('actual-token decode audit binding differs')
    return decoded


def load() -> tuple[dict, dict, dict, list[dict], dict, dict, dict]:
    audit = json.loads(AUDIT.read_text())
    if not (audit.get('schema_version') == 'independent-scale72-adaptive-development-validation/v1'
            and audit.get('campaign') == 'campaign-v13'
            and audit.get('protocol_valid') is True and audit.get('raw_rows') == 3840
            and audit.get('protocol_amended') is True
            and audit.get('no_training_rerun') is True
            and audit.get('causal_second_pass_claim') is False
            and audit.get('private_checkpoint_payloads_accessed') is False
            and audit.get('adopted_checkpoint_count') == 9
            and isinstance(audit.get('driver_accepted'), bool)
            and audit.get('driver_accepted') is audit.get('scientific_acceptance_passed')):
        raise ValueError('expected a completed, protocol-valid V13 development audit')
    accepted = audit['scientific_acceptance_passed']
    expected_verdict = 'ACCEPTED.json' if accepted else 'REJECTED.json'
    verdict_path = SELECTION.parent / expected_verdict
    if (audit.get('verdict') != expected_verdict
            or audit['artifact_sha256']['verdict'] != sha(verdict_path)):
        raise ValueError('development verdict differs from strict acceptance result')
    gates = audit.get('acceptance_gates', {})
    if gates.get('all_timing_logits_finite') is not True:
        raise ValueError('V13 evidence must show finite timing logits')
    tokenizer = json.loads(TOKENIZER_AUDIT.read_text())
    if (tokenizer.get('validation_passed') is not True
            or tokenizer.get('cpu_only') is not True
            or tokenizer.get('campaign') != 'campaign-v13'
            or tokenizer.get('case_count') != 256
            or audit['artifact_sha256']['tokenizer_audit'] != sha(TOKENIZER_AUDIT)):
        raise ValueError('tokenizer-audit binding differs')
    selection = json.loads(SELECTION.read_text())
    if (selection.get('step') not in STEPS
            or selection.get('checkpoint_sha256') != audit.get('checkpoint_sha256')
            or audit['artifact_sha256']['selection'] != sha(SELECTION)
            or selection.get('checkpoint') != str(
                Path('/home/ubuntu/cross-family-scale72-20261003/campaign-v13/train/checkpoints')
                / f"step-{selection['step']:05d}.pt")):
        raise ValueError('development audit does not bind a permitted selected checkpoint')
    matching = [candidate for candidate in selection.get('candidates', [])
                if candidate.get('step') == selection['step']]
    candidates = selection.get('candidates', [])
    if (selection.get('rule')
            != 'highest development exact-answer accuracy, then lower first-token NLL, then earliest step'
            or [candidate.get('step') for candidate in candidates] != list(STEPS)
            or any(candidate.get('validation_errors') != [] for candidate in candidates)
            or len(matching) != 1):
        raise ValueError('selected checkpoint does not match its frozen candidate record')
    best = max(candidates, key=lambda candidate: (
        candidate['accuracy'], -candidate['mean_gold_first_token_nll'], -candidate['step']))
    if (best != matching[0]
            or matching[0].get('checkpoint_sha256') != selection['checkpoint_sha256']
            or matching[0].get('accuracy') != selection.get('accuracy')
            or matching[0].get('mean_gold_first_token_nll')
            != selection.get('mean_gold_first_token_nll')):
        raise ValueError('selected checkpoint does not match its frozen candidate record')
    expected_selection = {
        f'selection-step-{step:05d}{suffix}'
        for step in STEPS
        for suffix in ('.jsonl', '.summary.json')
    }
    if set(audit['selection_artifact_sha256']) != expected_selection:
        raise ValueError('selection artifact set differs')
    for name, expected in audit['selection_artifact_sha256'].items():
        if sha(SELECTION.parent / name) != expected:
            raise ValueError('selection-artifact binding differs: ' + name)
    rows = jsonl(ROWS)
    if sha(ROWS) != audit['artifact_sha256']['paired_rows'] or len(rows) != 3840:
        raise ValueError('paired-row binding differs')
    adoption, proof = _require_adoption_proof(audit)
    decoded = _require_decode_audit(audit, selection)
    if (audit.get('adopted_checkpoint_proof_sha256') != sha(PROOF)
            or audit.get('superseded_v12_preparation_sha256')
            != adoption['required_evidence']['campaign-v12/adoption-preparation-DONE.json']):
        raise ValueError('strict audit adaptive-lineage summary differs')
    return audit, tokenizer, selection, rows, adoption, proof, decoded


def style(axis):
    axis.set_xscale('log', base=2)
    axis.set_xticks(LENGTHS, labels=['1K', '2K', '4K', '8K'])
    axis.set_xlabel('Context length (Qwen tokens; 1K = 1,024)')
    axis.grid(axis='y', alpha=.24, linewidth=.8)
    axis.spines[['top', 'right']].set_visible(False)


def save(figure, stem):
    for suffix in ('.png', '.pdf'):
        figure.savefig(HERE / f'{stem}{suffix}', dpi=300, bbox_inches='tight')
    plt.close(figure)


def parity_mismatches(rows: list[dict]) -> tuple[int, dict[int, int]]:
    indexed = {(row['case'], row['repeat'], row['arm']): row for row in rows}
    mismatches = []
    for key, dense in indexed.items():
        if key[2] != 'dense':
            continue
        sparse = indexed[(key[0], key[1], 'sparse')]
        if (dense['generated_ids'], dense['terminated']) != (sparse['generated_ids'], sparse['terminated']):
            mismatches.append(dense)
    return len(mismatches), dict(Counter(row['bucket'] for row in mismatches))


def failed_control_gates(gates: dict[str, bool]) -> list[str]:
    words = ('wrong_', 'zero', 'no_context', 'counterfactual', 'geometry',
             'token', 'native_split', 'finite', 'parity')
    return sorted(name for name, passed in gates.items()
                  if not passed and any(word in name for word in words))


def quality(audit: dict, selection: dict, rows: list[dict]):
    figure, axis = plt.subplots(figsize=(8.4, 5.8))
    figure.subplots_adjust(left=.11, right=.98, top=.78, bottom=.25)
    metrics = audit['metrics']['per_bucket']
    for arm in ARMS:
        values = [100 * metrics[str(length)]['arms'][arm]['accuracy'] for length in LENGTHS]
        axis.plot(LENGTHS, values, marker='o', markersize=6, linewidth=2.2,
                  linestyle='--' if arm == 'dense' else '-', color=COLORS[arm], label=LABELS[arm])
    for length in LENGTHS:
        for arm, offset in (('native', (0, 7)), ('dense', (15, -12)), ('sparse', (15, 7))):
            metric = metrics[str(length)]['arms'][arm]
            if arm == 'native':
                horizontal = 'center'
            elif length == 8192:
                offset = (-12, offset[1])
                horizontal = 'right'
            else:
                horizontal = 'left'
            axis.annotate(f"{metric['correct']}/64", (length, 100 * metric['accuracy']), xytext=offset,
                          textcoords='offset points', ha=horizontal, fontsize=8, color=COLORS[arm])
    axis.axhline(95, color='#9a3412', linewidth=1.3, linestyle='--', label='95% quality threshold')
    axis.set_ylim(-2, 102)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.0f}%'))
    axis.set_ylabel('Exact-answer accuracy')
    mismatch_count, _ = parity_mismatches(rows)
    status = 'passed development gates' if audit['scientific_acceptance_passed'] else 'failed development gates'
    control_failures = failed_control_gates(audit['acceptance_gates'])
    control_text = 'Control checks failed; see the report.' if control_failures else 'Control checks passed.'
    figure.suptitle('Llama 3.1 8B → Qwen2.5 72B', x=.11, y=.965, ha='left', fontweight='bold', fontsize=15)
    figure.text(.11, .91,
                f"Development · checkpoint {selection['step']} · {status}\n"
                'Synthetic recall: 8 fact sets × 8 questions per length', fontsize=9, va='top')
    style(axis)
    axis.legend(frameon=False, loc='lower left', fontsize=8)
    figure.text(.11, .055,
                'Training contexts ≤1K; 2K–8K are extrapolation. Final test remains unused.\n'
                f"{control_text} Dense/sparse answer parity {'passes' if mismatch_count == 0 else 'fails'}.\n"
                'Questions share fact sets; independent-question error bars would mislead.',
                fontsize=8, color='#4b5563')
    save(figure, 'development-v13-quality')


def latency(audit: dict, selection: dict):
    figure, axis = plt.subplots(figsize=(8.4, 5.8))
    figure.subplots_adjust(left=.11, right=.98, top=.78, bottom=.25)
    metrics = audit['metrics']['per_bucket']
    for arm in ARMS:
        values = [metrics[str(length)]['arms'][arm]['median_total_first_logit_ms'] for length in LENGTHS]
        axis.plot(LENGTHS, values, marker='o', markersize=6, linewidth=2.2,
                  linestyle='--' if arm == 'dense' else '-', color=COLORS[arm], label=LABELS[arm])
    for length in LENGTHS:
        paired = metrics[str(length)]['paired']['sparse_vs_native']
        sparse = metrics[str(length)]['arms']['sparse']['median_total_first_logit_ms']
        axis.annotate(f"{paired['median_percent_saved']:.1f}% saved", (length, sparse),
                      xytext=(18, 8) if length == 1024 else ((0, -9) if length >= 4096 else (0, 8)),
                      textcoords='offset points', ha='left' if length == 1024 else 'center', fontsize=8,
                      va='top' if length >= 4096 else 'baseline', color=COLORS['sparse'])
    axis.set_ylim(bottom=0)
    axis.set_ylabel('Median total first-logit latency (ms)')
    figure.suptitle('Llama 3.1 8B → Qwen2.5 72B', x=.11, y=.965, ha='left', fontweight='bold', fontsize=15)
    figure.text(.11, .91,
                f"Development · checkpoint {selection['step']} · "
                f"{'passed development gates' if audit['scientific_acceptance_passed'] else 'failed development gates'}\n"
                '192 paired timings per length (64 questions × 3 repeats)', fontsize=9, va='top')
    style(axis)
    axis.legend(frameon=False, ncol=3, loc='upper left')
    figure.text(.11, .055,
                'Includes fresh source prefill and cold metadata; excludes full-answer decoding.\n'
                'Native uses 3 H100s; transfer adds a fourth for Llama and the mapper.\n'
                'Per-request latency comparison; development results, with final test unused.',
                fontsize=8, color='#4b5563')
    save(figure, 'development-v13-latency')


def report(audit: dict, tokenizer: dict, selection: dict, rows: list[dict],
           adoption: dict, proof: dict, decoded: dict):
    metrics, gates = audit['metrics']['per_bucket'], audit['acceptance_gates']
    failed = sorted(name for name, passed in gates.items() if not passed)
    failed_text = ', '.join(failed) if failed else 'none'
    failed_controls = failed_control_gates(gates)
    failed_control_text = ', '.join(failed_controls) if failed_controls else 'none'
    quality_table, latency_table = [], []
    for length in LENGTHS:
        arms = metrics[str(length)]['arms']
        saved = metrics[str(length)]['paired']['sparse_vs_native']['median_percent_saved']
        quality_table.append(
            f"| {length // 1024}K | {arms['native']['correct']}/64 ({100 * arms['native']['accuracy']:.2f}%) | "
            f"{arms['dense']['correct']}/64 ({100 * arms['dense']['accuracy']:.2f}%) | "
            f"{arms['sparse']['correct']}/64 ({100 * arms['sparse']['accuracy']:.2f}%) |")
        latency_table.append(
            f"| {length // 1024}K | {arms['native']['median_total_first_logit_ms']:.2f} | "
            f"{arms['dense']['median_total_first_logit_ms']:.2f} | "
            f"{arms['sparse']['median_total_first_logit_ms']:.2f} | {saved:.2f}% |")
    ranges = defaultdict(list)
    for case_id, value in tokenizer['cases'].items():
        match = re.search(r'-t(\d+)-q\d+$', case_id)
        if match is None:
            raise ValueError('tokenizer-audit case ID lacks a context length')
        ranges[int(match.group(1))].append(value['target_prefix_tokens'])
    range_text = ', '.join(f"{length // 1024}K: {min(values)}–{max(values)}"
                           for length, values in sorted(ranges.items()))
    mismatch_count, mismatch_buckets = parity_mismatches(rows)
    accepted = audit['scientific_acceptance_passed']
    status = 'accepted for a fresh-final evaluation' if accepted else 'scientifically rejected'
    verdict_sentence = ('passed scientific acceptance for a fresh-final evaluation'
                        if accepted else 'confirmed scientific rejection')
    parity = ('passes with exact generated-token/EOS equality' if mismatch_count == 0 else
              f"fails for {mismatch_count} repeated rows across " +
              ', '.join(f'{length // 1024}K={count}' for length, count in sorted(mismatch_buckets.items())))
    content = f"""# Development v13 results — {status}

These strict-audit, development-only results adaptively evaluate one immutable inherited V11
trajectory for a Llama 3.1 8B → Qwen2.5 72B cache translator on synthetic 8-record box recall.
This is not a final
benchmark or a fresh-final result. Quality and timing use selected checkpoint step {selection['step']}
(`{audit['checkpoint_sha256']}`).

V13 did not rerun or mutate training. Before evaluation outcomes were seen, its adoption record
amended the proof policy after the original cross-run step-512 exactness requirement failed. The
replacement policy accepts the recorded execution lineage without claiming cross-run step-512
identity or a causal effect from the second training pass. The CPU-only adoption proof verifies
step-0 state equality, finite inherited checkpoint tensors, bit-identical frozen state across all
nine inherited checkpoints {list(STEPS)}, and independently observed within-arm backward/update
nondeterminism without substituting a numeric tolerance. Adoption SHA-256: `{sha(ADOPTION)}`;
proof SHA-256: `{sha(PROOF)}`.

The independent audit marked the 3,840 raw-row evidence chain protocol-valid and
{verdict_sentence}. All timing logits are finite. Exact dense/sparse generated-token and EOS parity
{parity}. Development evidence does not make a fresh-final quality or deployment claim.
The independent CPU audit re-decoded all4,608 selection rows and3,840 paired rows
with the pinned target tokenizer. The producer omits terminal EOS IDs: validation
checks the recorded termination flag and forward/cache geometry but cannot
recover or independently verify the omitted terminal ID from the saved rows.

Each length contains 64 questions from 8 shared fact sets × 8 questions. No independent-question
confidence intervals are shown because those questions are not independent. Training used contexts
up to 1K; 2K–8K are extrapolation. The CPU tokenizer audit measured target prefix-token ranges:
{range_text}.

![Development v13 quality](development-v13-quality.png)

![Development v13 latency](development-v13-latency.png)

| Context | Native exact | Dense exact | Sparse exact |
| --- | ---: | ---: | ---: |
{chr(10).join(quality_table)}

| Context | Native median ms | Dense median ms | Sparse median ms | Sparse vs native savings |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(latency_table)}

Failed acceptance gates: `{failed_text}`.

Failed control gates: `{failed_control_text}`.

Median total first-logit latency uses 192 paired timings per length (64 questions × 3 repeats),
including fresh source prefill and cold metadata. Native, dense, and sparse share the same three-H100
Qwen receiver placement. Transfer adds one H100 for Llama/mapper work (four total versus three for
native), so these are per-request first-logit latency comparisons, not equal-total-GPU throughput;
they do not measure generated-answer end-to-end latency.

Source: [independent v13 development audit](remote-evidence/independent-development-validation-v13.json),
SHA-256 `{sha(AUDIT)}`; [CPU tokenizer audit](remote-evidence/campaign-v13-development-tokenizer-audit.json),
SHA-256 `{sha(TOKENIZER_AUDIT)}`; [adaptive adoption record]
(remote-evidence/campaign-v13/adoption.json), SHA-256 `{sha(ADOPTION)}`; [CPU-only adoption proof]
(remote-evidence/campaign-v13/adoption-proof.json), SHA-256 `{sha(PROOF)}`; and
[independent actual-token decode audit]
(remote-evidence/campaign-v13-generated-token-decode-audit-v1.json), SHA-256 `{sha(DECODE_AUDIT)}`.
"""
    if (adoption.get('training_mutation_permitted') is not False
            or proof.get('quality_or_speed_claim') is not False
            or decoded.get('validation_passed') is not True):
        raise ValueError('report requires validated adaptive lineage and decoded outputs')
    with (HERE / 'DEVELOPMENT-v13-RESULTS.md').open('x') as stream:
        stream.write(content)


def main():
    existing = [name for name in OUTPUTS if (HERE / name).exists()]
    if existing:
        raise FileExistsError('refusing to overwrite V13 development artifacts: ' + ', '.join(existing))
    audit, tokenizer, selection, rows, adoption, proof, decoded = load()
    quality(audit, selection, rows)
    latency(audit, selection)
    report(audit, tokenizer, selection, rows, adoption, proof, decoded)


if __name__ == '__main__':
    main()
