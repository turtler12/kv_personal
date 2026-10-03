"""CPU-only rendering check against all frozen tokenization records."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE'):
        os.environ[key] = '1'
    os.environ['USE_TF'] = '0'
    os.environ['USE_FLAX'] = '0'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(args.code))
    import cuda_plan
    plan = cuda_plan.validate_plan(args.plan, verify_models=True, verify_environment=True)
    driver = cuda_plan.load_driver(plan)
    helpers = driver.load_bound_helpers(plan)
    core = driver.load_frozen_core(plan)
    _, selection, tokenization = cuda_plan.read_bundle(plan, helpers['scorer'])
    stages = driver._load_bound_modules(('runtime_stages',), plan['bindings'])['runtime_stages']
    config = json.loads(Path(plan['config_path']).read_text())
    tokenizers = {
        side: core['mesh_campaign'].AutoTokenizer.from_pretrained(
            config['models'][alias]['path'], use_fast=True,
            trust_remote_code=False, local_files_only=True,
        )
        for side, alias in (('source', 'qwen3'), ('target', 'phi3'))
    }
    tokens = {record['case_id']: record for record in tokenization['cases']}
    records = []
    for case in selection['cases']:
        for variant in ('original', 'counterfactual'):
            for side, tokenizer in tokenizers.items():
                rendered = core['mesh_rendering'].render_case(
                    tokenizer, case, counterfactual=variant == 'counterfactual',
                )
                expected = tokens[case['id']]['geometry'][variant][side]
                stages.validate_rendering(rendered, expected)
                records.append({'case_id': case['id'], 'variant': variant, 'side': side,
                                'prefix_ids_sha256': expected['prefix_ids_sha256'],
                                'geometry_sha256': expected['geometry_sha256']})
    import torch
    import jinja2
    if torch.cuda.is_initialized() or len(records) != 128:
        raise RuntimeError('CPU-only preflight inventory or device boundary changed')
    result = {
        'schema': 'counterfactual-cuda-prompt-preflight/v1',
        'plan_file_sha256': hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'jinja2_version': importlib.metadata.version('Jinja2'),
        'jinja2_path': jinja2.__file__, 'cuda_initialized': False,
        'production_models_loaded': False, 'validated_renderings': len(records),
        'cases': len(selection['cases']), 'records': records,
        'quality_certified': False,
    }
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'records'}))


if __name__ == '__main__':
    main()
