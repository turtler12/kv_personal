"""Replay exact tokenizer and alignment bindings without model/GPU execution."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    spec = importlib.util.spec_from_file_location('fit_render_preflight', Path(config['code']['driver']['path']))
    assert spec and spec.loader
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    payload = driver.validate_config(config, args.config, driver.sha256(args.config))
    rendering_path = driver.check(config['helpers']['mesh_rendering'])
    sys.path.insert(0, str(rendering_path.parent))
    rendering = driver.load_module('mesh_rendering', rendering_path)
    import torch
    from transformers import AutoTokenizer
    manifest = json.loads(driver.check(config['manifest']).read_text())
    tokenizers = {a: AutoTokenizer.from_pretrained(manifest['models'][a]['path'], use_fast=True,
                  trust_remote_code=False, local_files_only=True) for a in ('qwen3', 'granite')}
    rows = []
    for case in payload['cases']:
        rendered = {}
        for alias, tokenizer in tokenizers.items():
            result = rendering.render_natural(tokenizer, case, scored_tokens=64)
            expected = case['render_checks'][alias]
            for key in ('prefix_ids', 'continuation_ids', 'target_ids'):
                if (len(result[key]) != expected[key]['count']
                        or driver.canonical(result[key]) != expected[key]['sha256']):
                    raise ValueError('frozen tokenizer binding changed: ' + case['id'] + '/' + alias)
            rendered[alias] = result
        plan = rendering.alignment_plan(rendered['qwen3']['geometry'], rendered['granite']['geometry'])
        dense = plan.to_dense()
        expected_shape = (len(rendered['granite']['prefix_ids']), len(rendered['qwen3']['prefix_ids']))
        if tuple(dense.shape) != expected_shape or not torch.isfinite(dense).all():
            raise ValueError('alignment shape or finite check failed')
        if not torch.allclose(dense.sum(dim=1), torch.ones(expected_shape[0]), atol=1e-6, rtol=0):
            raise ValueError('alignment rows are not normalized')
        rows.append({'case_id': case['id'], 'alignment_shape': list(dense.shape), 'token_ids_match': True})
    if torch.cuda.is_initialized():
        raise ValueError('CPU-only preflight initialized CUDA')
    print(json.dumps({'passed': True, 'cases': rows, 'cuda_initialized': False, 'model_forwards': 0}, sort_keys=True))


if __name__ == '__main__':
    main()
