"""CPU-only check against the deployed interpreter and actual frozen device API."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback
import weakref


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    record = protocol['code']['study_driver']
    path = Path(record['path'])
    assert path.stat().st_size == record['bytes']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
    driver = load('probe_driver', path)
    driver.validate(args.protocol)
    context = driver.load('probe_context', driver.check(protocol['code']['base_capture_driver']))
    _base, plan, original, device = context.context(protocol)
    driver.validate_runtime_stage_binding(protocol, plan)
    recipient = driver.load('probe_recipient', driver.check(protocol['code']['routing_recipient']))
    import torch
    assert not torch.cuda.is_initialized()
    model = torch.nn.Linear(3, 2)
    manifest = device.parameter_manifest(torch, model)
    recipient._validate_parameter_manifest(model, manifest)
    try:
        recipient._validate_parameter_manifest(model, {**manifest, 'finite': True})
    except recipient.RoutingRecipientError:
        pass
    else:
        raise AssertionError('incorrect manifest schema accepted')
    core = original.load_frozen_core(plan)
    execution = driver.load(
        'probe_routing_execution', driver.check(protocol['code']['routing_execution'])
    )
    parent_record = protocol['inputs']['parent_checkpoint']
    parent, parent_manifest = execution._load_parent_checkpoint(
        torch,
        driver.check(parent_record),
        parent_record,
        modules={'routing_recipient': recipient, 'mesh_campaign': core['mesh_campaign']},
        active_device=torch.device('cpu'),
        parameter_manifest=lambda value: device.parameter_manifest(torch, value),
    )
    assert type(parent).__name__ == 'PositionAwareAdapter'
    assert parent_manifest['tensor_count'] == 13
    parent_manifest_sha256 = parent_manifest['manifest_sha256']
    del parent, parent_manifest, core
    gc.collect()
    refs = []
    def model_failure():
        temporary = torch.nn.Linear(2, 2)
        refs.append(weakref.ref(temporary))
        raise ValueError('portable primary failure')
    try:
        model_failure()
    except ValueError as error:
        assert refs[0]() is not None
        driver.clear_exception_frames(error)
        assert refs[0]() is None
        assert any(v.name == 'model_failure' for v in traceback.extract_tb(error.__traceback__))
    assert not torch.cuda.is_initialized()
    result = {'schema':'routing-target-runtime-contract-probe/v2', 'python':sys.version,
              'torch':torch.__version__, 'parameter_manifest_keys':sorted(manifest),
              'actual_device_api_accepted':True, 'fabricated_manifest_rejected':True,
              'actual_step116_parent_cpu_loaded':True,
              'parent_state_manifest_sha256':parent_manifest_sha256,
              'exception_frames_released':True, 'primary_trace_preserved':True,
              'gpu_initialized':False, 'quality_certified':False,
              'protocol_sha256':hashlib.sha256(args.protocol.read_bytes()).hexdigest()}
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
