"""Endpoint evaluation using frozen measurement and scoring, with honest lineage."""
from __future__ import annotations

from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Iterator


SOURCE_IDENTITY = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"
TARGET_IDENTITY = "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"
PARENT_SHA256 = "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137"
PARENT_STEP = 4608
ENDPOINT_STEP = 64
ENDPOINT_SCHEMA = "paired-source-training-stage-result/v1"
ARMS = ("parent", "control", "sensitivity")
CASE_INVENTORY = (
    ("primary", "split_native", "original"),
    ("primary", "split_native", "counterfactual"),
    ("primary", "mapped", "original"),
    ("primary", "mapped", "counterfactual"),
    ("primary", "source_zero", "original"),
    ("primary", "source_zero", "counterfactual"),
    ("auxiliary", "full_native", "original"),
    ("auxiliary", "full_native", "counterfactual"),
    ("auxiliary", "zero_target", "original"),
    ("auxiliary", "zero_target", "counterfactual"),
    ("auxiliary", "no_context", "original"),
    ("auxiliary", "no_context", "counterfactual"),
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _binding(path: Path, record: Any, label: str) -> None:
    if not isinstance(record, dict) or set(record) != {"path", "sha256", "bytes"}:
        raise ValueError(f"invalid {label} binding")
    if (
        path.resolve() != Path(record["path"]).resolve()
        or not path.is_file()
        or path.stat().st_size != record["bytes"]
        or file_sha256(path) != record["sha256"]
    ):
        raise ValueError(f"{label} file differs from evaluation plan")


def case_inventory(protocol: dict, case_id: str) -> list[dict]:
    rows = [
        item
        for group in ("primary", "auxiliary")
        for item in protocol["inventory"][group]
        if item["case_id"] == case_id
    ]
    actual = tuple((item.get("inventory"), item.get("arm"), item.get("variant")) for item in rows)
    if actual != CASE_INVENTORY:
        raise ValueError("six-arm case inventory or order changed")
    return rows


def _adapter_domain(torch: Any, adapter: Any, *, device_type: str) -> None:
    tensors = [
        value
        for value in [*adapter.parameters(), *adapter.buffers()]
        if getattr(value, "is_floating_point", lambda: False)()
    ]
    if (
        not tensors
        or any(
            value.dtype != torch.float32
            or value.device.type != device_type
            or not bool(torch.isfinite(value).all())
            for value in tensors
        )
    ):
        raise ValueError("evaluation adapter is not finite FP32 on the required device")


def _endpoint_result(
    evaluation_plan: dict,
    *,
    expected_arm: str,
    expected_step: int,
    checkpoint_path: Path,
    checkpoint_manifest: dict,
) -> dict:
    record = evaluation_plan.get("bindings", {}).get("endpoint_stage_result")
    if not isinstance(record, dict):
        raise ValueError("endpoint evaluation lacks a bound training-stage result")
    result_path = Path(record.get("path", ""))
    _binding(result_path, record, "endpoint stage result")
    result = json.loads(result_path.read_text())
    expectation = evaluation_plan["checkpoint_expectation"]
    checkpoint = result.get("checkpoint")
    adapter = result.get("adapter")
    if (
        result.get("schema") != ENDPOINT_SCHEMA
        or result.get("arm") != expected_arm
        or result.get("training_protocol_sha256") != expectation.get("training_protocol_sha256")
        or result.get("plan_sha256") != expectation.get("training_plan_sha256")
        or result.get("parent_checkpoint_sha256") != expectation.get("parent_checkpoint_sha256")
        or result.get("source_identity") != SOURCE_IDENTITY
        or result.get("target_identity") != TARGET_IDENTITY
        or result.get("prepared_sha256") != expectation.get("prepared_sha256")
        or result.get("capture_manifest_sha256") != expectation.get("capture_manifest_sha256")
        or result.get("updates") != 64
        or result.get("epochs") != 4
        or result.get("case_count") != 16
        or result.get("optimizer_resumed") is not False
        or result.get("target_parameters_unchanged") is not True
        or result.get("quality_certified") is not False
        or result.get("promotion_allowed") is not False
        or not isinstance(checkpoint, dict)
        or Path(str(checkpoint.get("path", ""))).resolve() != checkpoint_path.resolve()
        or checkpoint.get("sha256") != evaluation_plan["bindings"]["checkpoint"]["sha256"]
        or checkpoint.get("bytes") != checkpoint_path.stat().st_size
        or checkpoint.get("step") != expected_step
        or checkpoint.get("source_identity") != SOURCE_IDENTITY
        or checkpoint.get("target_identity") != TARGET_IDENTITY
        or checkpoint.get("state_manifest") != checkpoint_manifest
        or not isinstance(adapter, dict)
        or adapter.get("dtype") != "torch.float32"
        or adapter.get("device") != "cuda:0"
        or adapter.get("finite") is not True
        or adapter.get("state_manifest") != checkpoint_manifest
        or not isinstance(adapter.get("changed_tensors"), int)
        or isinstance(adapter.get("changed_tensors"), bool)
        or adapter["changed_tensors"] <= 0
        or result.get("adapter_changed_tensors") != adapter["changed_tensors"]
    ):
        raise ValueError("endpoint training-stage result differs from loaded checkpoint")
    return result


def validate_checkpoint(
    *,
    torch: Any,
    device: Any,
    evaluation_plan: dict,
    checkpoint_path: Path,
    saved: dict,
    adapter: Any,
    expected_step: int,
    expected_arm: str,
    expected_device_type: str = "cuda",
) -> dict:
    if expected_arm not in ARMS:
        raise ValueError("unknown evaluation checkpoint arm")
    expected = evaluation_plan.get("checkpoint_expectation")
    if (
        not isinstance(expected, dict)
        or expected.get("arm") != expected_arm
        or expected.get("step") != expected_step
        or expected.get("source_identity") != SOURCE_IDENTITY
        or expected.get("target_identity") != TARGET_IDENTITY
    ):
        raise ValueError("evaluation checkpoint expectation changed")
    _binding(checkpoint_path, evaluation_plan.get("bindings", {}).get("checkpoint"), "checkpoint")
    provenance = saved.get("provenance")
    if (
        saved.get("schema") != "mesh-directed-adapter/v2"
        or saved.get("step") != expected_step
        or saved.get("quality_certified") is not False
        or not isinstance(provenance, dict)
        or provenance.get("source_identity") != SOURCE_IDENTITY
        or provenance.get("target_identity") != TARGET_IDENTITY
    ):
        raise ValueError("evaluation checkpoint metadata changed")
    if expected_arm == "parent":
        if (
            expected_step != PARENT_STEP
            or evaluation_plan["bindings"]["checkpoint"]["sha256"] != PARENT_SHA256
            or "endpoint_stage_result" in evaluation_plan.get("bindings", {})
        ):
            raise ValueError("original parent checkpoint expectation changed")
    else:
        objective = provenance.get("paired_source_objective")
        if (
            expected_step != ENDPOINT_STEP
            or expected.get("parent_checkpoint_sha256") != PARENT_SHA256
            or not _is_sha256(expected.get("training_protocol_sha256"))
            or not _is_sha256(expected.get("training_plan_sha256"))
            or not _is_sha256(expected.get("prepared_sha256"))
            or not _is_sha256(expected.get("capture_manifest_sha256"))
            or evaluation_plan["bindings"]["checkpoint"]["sha256"] == PARENT_SHA256
            or not isinstance(objective, dict)
            or objective.get("arm") != expected_arm
            or objective.get("relative_step") != ENDPOINT_STEP
            or objective.get("parent_checkpoint_sha256") != expected.get("parent_checkpoint_sha256")
            or objective.get("training_protocol_sha256") != expected.get("training_protocol_sha256")
            or objective.get("training_plan_sha256") != expected.get("training_plan_sha256")
            or objective.get("prepared_sha256") != expected.get("prepared_sha256")
            or objective.get("capture_manifest_sha256") != expected.get("capture_manifest_sha256")
            or objective.get("source_identity") != SOURCE_IDENTITY
            or objective.get("target_identity") != TARGET_IDENTITY
            or objective.get("fresh_optimizer") is not True
            or objective.get("optimizer_resumed") is not False
        ):
            raise ValueError("paired endpoint checkpoint provenance changed")
    _adapter_domain(torch, adapter, device_type=expected_device_type)
    manifest = device.parameter_manifest(torch, adapter)
    endpoint = None
    if expected_arm != "parent":
        endpoint = _endpoint_result(
            evaluation_plan,
            expected_arm=expected_arm,
            expected_step=expected_step,
            checkpoint_path=checkpoint_path,
            checkpoint_manifest=manifest,
        )
    return {
        "arm": expected_arm,
        "step": expected_step,
        "sha256": evaluation_plan["bindings"]["checkpoint"]["sha256"],
        "bytes": checkpoint_path.stat().st_size,
        "state_manifest": manifest,
        "endpoint_stage_result_sha256": (
            evaluation_plan["bindings"]["endpoint_stage_result"]["sha256"]
            if endpoint is not None
            else None
        ),
    }


@contextmanager
def fp32_artifacts(device: Any, cache_tools: Any) -> Iterator[None]:
    previous = cache_tools.CacheArtifact
    candidate = device.float32_cache_artifact_class(cache_tools)
    device.cache_dtype_only_ast_proof(cache_tools, candidate)
    cache_tools.CacheArtifact = candidate
    try:
        yield
    finally:
        cache_tools.CacheArtifact = previous


def map_reused_source_case(
    output: Path, sources: dict, token_case: dict, runtime: Any, adapter: Any,
    core: dict, capture_plan: dict, evaluation_plan: dict,
) -> dict:
    """Verify original capture provenance; map with the actual endpoint identity."""
    import torch
    stages = sys.modules['runtime_stages']
    cache_tools = sys.modules['runtime_cache']
    records = {}
    committed = 0
    required_spool = sum(
        2 * stages._content_bytes(token_case['geometry'][variant]['target'])
        for variant in ('original', 'counterfactual')
    )
    cache_tools.check_spool_budget(required_spool)
    for variant in ('original', 'counterfactual'):
        record = sources[variant]
        stages._validate_source_record(record, token_case, variant, capture_plan)
        source_bytes = stages._content_bytes(token_case['geometry'][variant]['source'])
        target_bytes = stages._content_bytes(token_case['geometry'][variant]['target'])
        cache_tools.check_resident_budget(2 * source_bytes, 3 * target_bytes)
        semantic = record['metadata']['semantic_geometry']
        alignment = core['mesh_rendering'].alignment_plan(
            semantic['source'], semantic['target'], device='cpu')
        for arm in ('mapped', 'source_zero'):
            source = cache_tools.load_content(record['path'], record)
            intervention = None
            if arm == 'source_zero':
                source, intervention = cache_tools.zero_content(source)
            with torch.no_grad():
                prediction = core['mesh_adapter'].map_content(adapter, source.to(runtime.device), alignment)
            del source
            target_geometry = token_case['geometry'][variant]['target']
            if list(prediction.shape) != target_geometry['content_shape']:
                raise ValueError('endpoint mapped cache geometry changed')
            cpu = prediction.detach().cpu().float()
            del prediction
            derivation = {
                'kind': arm, 'method': 'adapter-map-content' if arm == 'mapped' else 'zero-source-adapter-map-content',
                'source_file_sha256': record['file_sha256'],
                'source_content_sha256': record['content_sha256'],
                'source_geometry_sha256': token_case['geometry'][variant]['source']['geometry_sha256'],
                'checkpoint_sha256': evaluation_plan['bindings']['checkpoint']['sha256'],
                'plan_sha256': evaluation_plan['plan_sha256'],
                'capture_plan_sha256': capture_plan['plan_sha256'],
            }
            mapped = cache_tools.save_content(output / f'{variant}-{arm}.pt', cpu, {
                'case_id': token_case['case_id'], 'variant': variant, 'arm': arm,
                'domain': 'mapped' if arm == 'mapped' else 'zero',
                'model_identity': runtime.identity,
                'geometry_sha256': target_geometry['geometry_sha256'],
                'derivation': derivation, **{k: v for k, v in derivation.items()
                                           if k not in ('kind', 'method')},
                'target_geometry_sha256': target_geometry['geometry_sha256'],
                'intervention': intervention, 'quality_certified': False}, committed_bytes=committed)
            committed = mapped['committed_bytes']
            records[f'{variant}:{arm}'] = mapped
            del cpu
            runtime.cleanup_callback()
    return records


def frozen_adapter_evidence(torch: Any, device: Any, adapter: Any, before: dict) -> dict:
    """Prove evaluation did not alter any adapter tensor."""
    after = device.parameter_manifest(torch, adapter)
    if after != before:
        raise ValueError('evaluation changed frozen adapter coefficients')
    return {'before_state_manifest': before, 'after_state_manifest': after,
            'identical': True}


def evaluate(
    output: Path, evaluation_plan: dict, capture_plan: dict, core: dict,
    device: Any, source_manifest_path: Path, bundle: tuple,
    checkpoint_path: Path, expected_step: int, expected_arm: str,
) -> dict:
    """Recompute all six frozen diagnostic arms for one real checkpoint."""
    import torch
    stages = sys.modules['runtime_stages']
    cache_tools = sys.modules['runtime_cache']
    measure = sys.modules['runtime_measure']
    validate = sys.modules['runtime_validate']
    scorer = sys.modules['scorer']
    protocol, selection, tokenization = bundle
    sources = json.loads(source_manifest_path.read_text())
    ids = [case['id'] for case in selection['cases']]
    if sources['plan_sha256'] != capture_plan['plan_sha256'] or set(sources['cases']) != set(ids):
        raise ValueError('reused DEV source inventory or original capture plan changed')
    # The coordinator binds the complete source manifest, completion and release.
    manifest_sha = scorer.file_sha256(source_manifest_path)
    runtime = device.build_runtime(evaluation_plan, core, output, 'recipient')
    before = device.parameter_manifest(torch, runtime.model)
    adapter, saved = core['mesh_campaign'].load_adapter(checkpoint_path, 'cuda:0',
        source_identity=tokenization['runtime']['source_identity'],
        target_identity=tokenization['runtime']['target_identity'])
    checkpoint_evidence = validate_checkpoint(
        torch=torch, device=device, evaluation_plan=evaluation_plan,
        checkpoint_path=checkpoint_path, saved=saved, adapter=adapter,
        expected_step=expected_step, expected_arm=expected_arm,
    )
    adapter.eval().requires_grad_(False)
    tokens = {case['case_id']: case for case in tokenization['cases']}
    spool = output / 'temporary-case-spool'
    spool.mkdir(exist_ok=False)
    evidence = output / 'case-evidence'
    evidence.mkdir(exist_ok=False)
    rows_path = output / 'raw-rows.jsonl'
    if rows_path.exists():
        raise FileExistsError(rows_path)
    all_rows = []
    with fp32_artifacts(device, cache_tools):
        for case in selection['cases']:
            stages.require_disk(output, evaluation_plan)
            case_id = stages._safe_case(case['id'])
            token_case = tokens[case_id]
            current = spool / case_id
            current.mkdir()
            records = map_reused_source_case(current, sources['cases'][case_id], token_case,
                runtime, adapter, core, capture_plan, evaluation_plan)
            source_case = sources['cases'][case_id]
            norms = {
                'source': cache_tools.norm_block(source_case['original']['path'], source_case['counterfactual']['path'], 'source'),
                'mapped': cache_tools.norm_block(records['original:mapped']['path'], records['counterfactual:mapped']['path'], 'mapped'),
                'zero': cache_tools.norm_block(records['original:source_zero']['path'], records['counterfactual:source_zero']['path'], 'zero'),
            }
            rows = []
            inventory = case_inventory(protocol, case_id)
            for item in inventory:
                arm, variant = item['arm'], item['variant']
                artifact = prefill = intervention = None
                artifact_id = f'{case_id}:{variant}:{arm}'
                if arm == 'split_native':
                    geometry = token_case['geometry'][variant]['target']
                    artifact, prefill = measure.capture_native(runtime, geometry['prefix_ids'],
                        artifact_id=artifact_id, case_id=case_id, variant=variant,
                        geometry_sha256=geometry['geometry_sha256'])
                elif arm in ('mapped', 'source_zero', 'zero_target'):
                    source_arm = 'source_zero' if arm == 'source_zero' else 'mapped'
                    record = records[f'{variant}:{source_arm}']
                    artifact, intervention = stages._artifact_from_content(record, runtime,
                        core['mesh_architectures'], artifact_id, token_case, variant, zero=arm == 'zero_target')
                    if arm == 'source_zero':
                        intervention = record['metadata']['intervention']
                row = measure.measure_row(runtime, token_case, arm, variant, cache_artifact=artifact,
                    native_prefill_trace=prefill, perturbation_norms=norms if item['inventory'] == 'primary' else None,
                    intervention=intervention)
                row.update(source_capture_manifest_sha256=manifest_sha,
                    capture_plan_sha256=capture_plan['plan_sha256'], plan_sha256=evaluation_plan['plan_sha256'])
                validate.validate_runtime_row(row, token_case, expected_runtime={
                    'model_identity': runtime.identity, 'source_identity': runtime.source_identity,
                    'model_artifacts_sha256': runtime.model_artifacts_sha256,
                    'process_artifact_id': runtime.process_artifact_id,
                    'process_artifact_sha256': evaluation_plan['plan_sha256'],
                    'runtime_measure_sha256': evaluation_plan['bindings']['runtime_measure.py']['sha256'],
                })
                stages._append(rows_path, row)
                rows.append(row)
                del artifact, prefill
                runtime.cleanup_callback()
            local_bundle = stages._subset(protocol, selection, tokenization, case_id)
            scorer.validate_rows(*local_bundle, rows)
            stages._json(evidence / f'{case_id}.json', {'content_artifacts': records, 'norms': norms,
                'physical_rows': len(rows), 'quality_certified': False})
            all_rows.extend(rows)
            shutil.rmtree(current)
            device.record_memory(evaluation_plan, output, 'recipient', 'case_complete', runtime.device,
                completed_cases=len(all_rows) // 12, completed_rows=len(all_rows))
    report = scorer.score_rows(protocol, selection, tokenization, all_rows)
    stages._json(output / 'score.json', report)
    adapter_frozen = frozen_adapter_evidence(
        torch, device, adapter, checkpoint_evidence['state_manifest'])
    if device.parameter_manifest(torch, runtime.model) != before:
        raise ValueError('frozen Phi coefficients changed')
    del adapter, saved, runtime
    gc.collect()
    cleanup = device.cleanup(evaluation_plan, output, 'recipient', final=True)
    return {'schema': 'paired-source-endpoint-evaluation-result/v1',
        'physical_rows': len(all_rows), 'runtime_validations': len(all_rows),
        'score_sha256': scorer.file_sha256(output / 'score.json'),
        'raw_rows_sha256': scorer.file_sha256(rows_path),
        'evaluated_checkpoint': {'arm': expected_arm, 'step': expected_step,
            'sha256': evaluation_plan['bindings']['checkpoint']['sha256']},
        'checkpoint_step': expected_step, 'checkpoint_arm': expected_arm,
        'checkpoint_evidence': checkpoint_evidence, 'adapter_frozen': adapter_frozen,
        'checkpoint_sha256': evaluation_plan['bindings']['checkpoint']['sha256'],
        'final_cleanup': cleanup, 'quality_certified': False, 'promotion_allowed': False}
