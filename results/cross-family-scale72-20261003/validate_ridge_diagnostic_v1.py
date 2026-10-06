"""Independently bind the ridge diagnostic and check its numerical conclusions."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / 'remote-evidence'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    output = EVIDENCE / 'ridge-diagnostic-v1-validation.json'
    assert not output.exists(), 'Never overwrite published validation'
    paths = {
        'result': EVIDENCE / 'ridge-diagnostic-v1/result.json',
        'done': EVIDENCE / 'ridge-diagnostic-v1/DONE.json',
        'supervisor_receipt': EVIDENCE / 'ridge-diagnostic-v1-supervisor.json',
        'exit_receipt': EVIDENCE / 'ridge-diagnostic-v1-exit.json',
    }
    result, done, supervisor, exited = [read(path) for path in paths.values()]
    manifest_path = ROOT / 'ridge-diagnostic-deployment-manifest-v1.json'
    manifest = read(manifest_path)
    assert sha(manifest_path) == 'd3a9852cff9ad069bb053973ff8a179c5adc60493499a1aa138db573a5b5595a'
    for name, expected in manifest['files'].items():
        assert sha(ROOT / name) == expected
    assert supervisor['status'] == 'complete' and supervisor['exit_code'] == exited['exit_code'] == 0
    assert supervisor['worker_pid'] == exited['worker_pid']
    assert supervisor['script_sha256'] == manifest['files']['diagnose_ridge_v1.py']
    assert supervisor['source_manifest_sha256'] == manifest['source_manifest_sha256']
    assert done['result_sha256'] == sha(paths['result'])
    assert result['schema_version'] == done['schema_version'] == 'cross-family-scale72-ridge-diagnostic/v1'
    assert result['final_or_development_data_read'] is done['final_or_development_data_read'] is False
    assert result['tensor_exported'] is done['tensor_exported'] is False
    provenance = result['provenance']
    assert provenance['diagnostic_script_sha256'] == manifest['files']['diagnose_ridge_v1.py']
    parent = EVIDENCE / 'campaign-v5'
    bindings = {
        'config_sha256': parent / 'config.json',
        'capture_manifest_sha256': parent / 'train/capture-manifest.json',
        'capture_contexts_sha256': parent / 'train/paired-capture-contexts.json',
        'train_cases_sha256': parent / 'data/train.json',
        'derived_cases_sha256': parent / 'prepare/derived-counterfactual-cases.json',
        'independent_tokenizer_audit_sha256': parent / 'prepare/independent-tokenizer-audit.json',
        'train_done_sha256': parent / 'train/DONE.json',
    }
    for field, path in bindings.items():
        assert provenance[field] == sha(path), field
    checkpoint_sha = '419428cfd3e8c77a5be41163d0ae4bef57423bce5d26c5a492f86b947f2e40ab'
    assert provenance['checkpoint_sha256'] == done['checkpoint_sha256'] == checkpoint_sha
    assert read(parent / 'train/DONE.json')['checkpoint_sha256']['step-00000.pt'] == checkpoint_sha
    assert done['capture_manifest_sha256'] == provenance['capture_manifest_sha256']
    captures = read(parent / 'train/capture-manifest.json')
    assert result['captures']['contexts'] == len(captures) == 1024
    assert result['captures']['bytes_rehashed'] == sum(row['bytes'] for row in captures)
    design = result['design']
    assert design['rows'] == result['captures']['rows'] == 494272
    assert design['input_features'] == 4096 and design['output_features'] == 2048
    assert design['normalized_x_finite'] and design['normalized_y_finite']
    assert design['ridge_lambda'] == design['normalized_diagonal_addition'] == .01
    assert math.isclose(design['unnormalized_diagonal_addition_lambda_times_n'], .01 * 494272)
    bound = design['maximum_target_column_l2_norm'] / (2 * math.sqrt(.01 * 494272))
    assert math.isclose(bound, design['maximum_spd_ridge_solution_bound'], rel_tol=1e-12)
    assert bound <= 5.0001
    assert result['gpu']['visible_devices'] == '0' and 'H100' in result['gpu']['name']
    assert result['gpu']['float32_matmul_precision'] == 'highest'
    assert result['gpu']['cuda_matmul_allow_tf32'] is False
    solutions = result['solutions']
    saved = solutions['saved_step_zero']
    original = solutions['recomputed_original_fp32_gram_double_solve']
    stable = solutions['fp64_gram_fp64_cholesky_solve']
    for solution in solutions.values():
        assert solution['finite'] and all(math.isfinite(solution[key]) for key in (
            'max_abs_coefficient', 'max_output_column_l2_norm',
            'true_relative_residual_against_fp64_system'))
        assert solution['bound_satisfied'] == (solution['max_output_column_l2_norm'] <= bound * (1 + 1e-10))
    assert math.isclose(result['selected_layer']['saved_worst_coordinate']['absolute_value'],
                        saved['max_abs_coefficient'], rel_tol=1e-6)
    matrix64 = result['matrix_comparison']['fp64_regularized_system']
    # These weights are rounded back to FP32 after the double solve. Check the
    # rounded system residual at FP32 tolerance, not an FP64-only tolerance.
    matched = (original['relative_difference_from_saved'] < .005
               and original['max_abs_difference_from_saved'] < .001
               and original['relative_residual_against_fp32_system'] < 1e-5
               and saved['relative_residual_against_fp32_system'] < 1e-5)
    defect = (matched and not saved['bound_satisfied'] and not original['bound_satisfied']
              and original['true_relative_residual_against_fp64_system'] > max(
                  1e-5, 100 * original['relative_residual_against_fp32_system']))
    supported = (defect and stable['bound_satisfied'] and stable['cholesky_info'] == 0
                 and matrix64['cholesky_info'] == 0 and not matrix64['non_positive_definite']
                 and matrix64['minimum_eigenvalue'] >= .01 - 1e-8
                 and stable['true_relative_residual_against_fp64_system'] < 1e-8)
    audit = {
        'schema_version': 'independent-scale72-ridge-diagnostic-validation/v1',
        'validation_passed': True,
        'numerical_defect_confirmed': defect,
        'fp64_repair_supported': supported,
        'artifact_sha256': {name: sha(path) for name, path in paths.items()},
        'diagnostic_manifest_sha256': sha(manifest_path),
        'validator_sha256': sha(Path(__file__)),
        'step_zero_matches_original_recompute': matched,
        'ridge_bound': bound,
        'selected_layer': result['selected_layer'],
        'solutions': solutions,
        'matrix_comparison': result['matrix_comparison'],
        'scope': 'Training-only numerical diagnosis; no quality, speed or final acceptance claim.',
        'limitations': ['Private tensor payloads remain remote. Matrix computations are from the reviewed GPU script; this audit independently verifies bindings and derived conclusions.'],
    }
    with output.open('x') as stream:
        json.dump(audit, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps({key: audit[key] for key in (
        'validation_passed', 'numerical_defect_confirmed', 'fp64_repair_supported', 'ridge_bound')}))


if __name__ == '__main__':
    main()
