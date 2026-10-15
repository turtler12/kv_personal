"""Externally admitted fixed support-oracle DEV48; separate from benchmark gates.

No operator, model loader, GPU admission, mapper, training, or FINAL path.
"""
import gc
import hashlib
import inspect
import json
from pathlib import Path
import time
import traceback

PREPARATION_SHA = 'a9171ad7a8a80fb7fe9386a81c0172b7259aeffbc7f11901e180c48a9c07634e'
HARNESS_SHA = 'b7a1b7e1f89f3a1a905ccabe7c753e777f3a09a77e2be00e800d42933dff6c65'
PROMPT_SHA = 'e91bac9fd81af03f617555b814520e46221037dcd8613fdfd5b21d7da72c3cd9'
PLAN_SHA = 'f218f0e100a883d31e48afa0e5779d5d021f5229377c60135c26bd6e201dc163'
DESIGN_SHA = 'b67f262ff9dfee3372ed18e8cd35b947b9e4bfe1caff1ced133d41620af5355d'
ARMS = ('native', 'split-native', 'no-context')
MAX_ARTIFACT_BYTES = 1024**3
MAX_CUDA_BYTES = 65 * 1024**3
SCOPE = dict(gold_assisted=True, benchmark_eligible=False, training_eligible=False,
             headroom_certification_eligible=False, final_eligible=False,
             transfer_success=False, original_budget_is_provenance_only=True,
             long_context_benchmark=False, original_gates_changed=False)


class ResourceError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def check_artifacts(root):
    count = sum(path.stat().st_size for path in Path(root).rglob('*') if path.is_file())
    if count > MAX_ARTIFACT_BYTES:
        raise ResourceError('1 GiB artifact cap exceeded')
    return count


def token_ids(case, runtime, prompt, token_receipt, core):
    """Oracle token preparation has its own explicit receipt, never a fake budget."""
    require(case['split'] == 'dev' and case.get('gold_assisted') is True
            and all(case.get(k) is False for k in ('benchmark_eligible', 'training_eligible', 'headroom_certification_eligible', 'final_eligible')),
            'oracle-only scope required')
    require('budget' not in case and 'audited_lengths' not in case, 'benchmark schema forbidden for excerpt')
    require(token_receipt['excerpt_case_sha256'] == core.digest(case), 'excerpt receipt mismatch')
    require(token_receipt['prompt_sha256'] == PROMPT_SHA and core.sha(prompt) == PROMPT_SHA, 'v002 prompt changed')
    query = prompt.replace('{question}', case['question'])
    require(core.sha(query) == token_receipt['query_sha256'], 'query changed')
    result = {}
    for name in ('source', 'target'):
        doc, offsets = runtime['encode'](runtime[name+'_tokenizer'], case['prefix'])
        question, _ = runtime['encode'](runtime[name+'_tokenizer'], query)
        protocol = runtime[name+'_protocol']
        prefix, suffix = protocol.prefix(doc), protocol.suffix(question)
        observed = dict(document_tokens=len(doc), query_tokens=len(question),
            chat_front_tokens=len(protocol.front), chat_back_tokens=len(protocol.back),
            prefix_tokens=len(prefix), suffix_tokens=len(suffix), framed_input_tokens=len(prefix)+len(suffix),
            reserve_tokens=256,total_with_reserve=len(prefix)+len(suffix)+256,
            document_ids_sha256=core.digest(doc),query_ids_sha256=core.digest(question),
            prefix_ids_sha256=core.digest(prefix),suffix_ids_sha256=core.digest(suffix),offsets_sha256=core.digest(offsets))
        require(observed == token_receipt['streams'][name], 'fresh oracle tokens differ: '+name)
        result[name] = dict(prefix=prefix, suffix=suffix, total=observed['total_with_reserve'])
    return result


def prepare_panel(cpu_operator, cpu_bundle, binding, cpu_runtime, preparation_path, output_directory):
    import torch
    require(not torch.cuda.is_initialized(), 'oracle rederivation must precede CUDA/model initialization')
    preparation_path, output = Path(preparation_path), Path(output_directory)
    require(file_sha(preparation_path) == PREPARATION_SHA, 'completed preparation hash differs')
    expected = json.loads(preparation_path.read_text())
    cpu_operator.validate_preparation(expected)
    output.mkdir(exist_ok=False)
    try:
        actual = cpu_operator.derive(cpu_bundle, binding, cpu_runtime, output/'rederived')
        require(actual == expected, 'full DEV48 preparation rederivation differs')
        core = cpu_operator.load_module(Path(cpu_bundle)/cpu_operator.CORE, cpu_operator.FILES[cpu_operator.CORE], 'oracle_gpu_transform')
        prompt = (Path(cpu_bundle)/cpu_operator.PROMPT).read_text()
        prepared = []
        for record in actual['cases']:
            def load(kind):
                path = output/'rederived'/record[kind]['path']
                require(file_sha(path) == record[kind]['sha256'], 'rederived file binding differs')
                return json.loads(path.read_text())
            case, receipt = load('cases'), load('token_receipt')
            prepared.append(dict(case=case, token_receipt=receipt, tokens=token_ids(case,cpu_runtime,prompt,receipt,core)))
        require(len(prepared)==48 and [x['case']['id'] for x in prepared]==expected['original_case_ids'], 'fixed DEV48 order changed')
        require(not torch.cuda.is_initialized(), 'CPU rederivation initialized CUDA')
        write_new(output/'gpu-input-binding.json',dict(preparation_sha256=PREPARATION_SHA,
            original_case_ids=expected['original_case_ids'], all_48_rederived_before_model_load=True,
            preparation_equal=True, **SCOPE))
        check_artifacts(output)
        return dict(cases=prepared,prompt=prompt,core=core,preparation=actual,output_directory=str(output.resolve()))
    except Exception:
        write_new(output/'preparation-failure.json',dict(status='failed',error=traceback.format_exc(),**SCOPE))
        raise


def raw_trace(lm, h):
    class ActualPositions(h.ForwardTrace):
        def __init__(self,lm):
            self.raw_positions=[]
            super().__init__(lm)
        def before(self,module,args,kwargs):
            super().before(module,args,kwargs)
            self.raw_positions.append(dict(kind='decoder', event_index=len(self.events)-1,
                tensors={key:kwargs[key].detach().cpu().clone() for key in ('cache_position','position_ids') if kwargs.get(key) is not None}))
        def rotary(self,module,args,kwargs):
            positions=kwargs.get('position_ids',args[1] if len(args)>1 else None)
            super().rotary(module,args,kwargs)
            self.raw_positions.append(dict(kind='rotary',event_index=len(self.events)-1,positions=positions.detach().cpu().clone()))
        def reset(self):
            super().reset();self.raw_positions.clear()
    return ActualPositions(lm)


def evaluate_oracle_case(case, tokens, runtime, lm, h, *, common_input_load_ms=0.0, arm_sink=None):
    """One externally selected DEV case; gold is used only after each projection."""
    import torch
    bound = h.bound

    if case.get("split") != "dev":
        raise bound.AdmissionError("final/non-DEV evaluation forbidden")
    if not isinstance(common_input_load_ms, (float, int)) or common_input_load_ms < 0:
        raise ValueError("input loading time must be recorded")
    frozen_before = h.frozen_evidence(lm)
    target = tokens["target"]
    prefix, suffix = target["prefix"], target["suffix"]
    projection = runtime["projection"]
    scoring = runtime["scoring"]
    sidecar_start = time.perf_counter()
    sidecar_bytes = bound.canonical(case["retained_token_to_character"])
    common_sidecar_ms = (time.perf_counter() - sidecar_start) * 1000
    row = dict(
        id=case["id"],
        example_id=case["example_id"],
        original_budget=case["original_budget"],
        gold_assisted=True, long_context_benchmark=False,
        split="dev",
        cluster_id=case["cluster_id"],
        prefix_sha256=bound.sha(case["prefix"].encode()),
        source_total_with_reserve=tokens["source"]["total"],
        target_total_with_reserve=target["total"],
        input_token_sha256=bound.digest(tokens),
        reserve=256,
        common_input_load_ms=common_input_load_ms,
        tokenization_prepared_before_run=True,
        tokenization_cost_included=False,
        common_sidecar_serialization_ms=common_sidecar_ms,
        frozen_before=frozen_before,
        arms={},
    )
    vectors = {}
    trace = raw_trace(lm, h)
    try:
        for arm in ARMS:
            trace.reset()
            lm.forward_lengths.clear()
            if lm.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(lm.device)
            ids, ended, first = [], False, None
            error = None
            started = time.perf_counter()
            arm_start = time.perf_counter()
            try:

                def generate():
                    native_raw = None
                    try:
                        if arm == "split-native":
                            native_raw = lm.capture(prefix)
                        ids_in = (
                            prefix + suffix
                            if arm == "native"
                            else suffix
                            if arm == "split-native"
                            else list(runtime["target_protocol"].front) + suffix
                        )
                        return lm.decode(
                            native_raw,
                            ids_in,
                            eos_ids=runtime["eos"],
                            max_new_tokens=256,
                        )
                    finally:
                        del native_raw

                (ids, ended, first), model_ms = h.synchronized_ms(generate, lm.device)
            except Exception:
                error = traceback.format_exc()
                if lm.device.type == "cuda":
                    try:
                        torch.cuda.synchronize(lm.device)
                    except Exception:
                        error += traceback.format_exc()
                model_ms = (time.perf_counter() - started) * 1000
            text_started = time.perf_counter()
            try:
                text = runtime["target_tokenizer"].decode(ids, skip_special_tokens=True)
            except Exception:
                text = ""
                error = (error or "") + traceback.format_exc()
            text_ms = (time.perf_counter() - text_started) * 1000
            raw = projection.RawModelOutput(
                text,
                "error" if error else "stop" if ended else "length",
                tuple(ids),
                tuple(runtime["eos"]),
            )
            sidecar_start = time.perf_counter()
            sidecar = json.loads(sidecar_bytes)
            sidecar_ms = (time.perf_counter() - sidecar_start) * 1000
            project_start = time.perf_counter()
            answer = projection.project_prediction(case["prefix"], sidecar, raw)
            projection_ms = (time.perf_counter() - project_start) * 1000
            arm_wall_ms = (time.perf_counter() - arm_start) * 1000
            # Gold is accessed only AFTER no-gold document-assisted projection.
            score = scoring.score_case(
                case["example_id"], answer, case["all_original_annotations"]
            )
            if (
                score["original_annotations_sha256"]
                != case["original_annotations_sha256"]
            ):
                raise bound.AdmissionError(
                    "scorer did not receive complete immutable original annotations"
                )
            positions = h.verify_trace(
                arm,
                trace.events,
                len(prefix),
                len(suffix),
                len(runtime["target_protocol"].front),
                len(ids),
                ended,
            )
            output = dict(
                token_ids=list(ids),
                ended=bool(ended),
                raw_text=text,
                finish_reason=raw.finish_reason,
                generation_error=error,
                token_ids_scope="complete returned sequence"
                if error is None
                else "no sequence returned by immutable decode after exception; partial tokens unavailable",
                eos_token_ids=list(runtime["eos"]),
                score=score,
                forward_lengths=list(lm.forward_lengths),
                actual_forward_trace=json.loads(json.dumps(trace.events)),
                position_gate=positions,
                timing=dict(
                    model_capture_reconstruction_decode_ms=model_ms,
                    text_decode_ms=text_ms,
                    sidecar_handling_ms=sidecar_ms,
                    document_assisted_projection_ms=projection_ms,
                    audited_arm_wall_ms=arm_wall_ms,
                    prepared_input_to_output_ms=common_input_load_ms
                    + common_sidecar_ms
                    + arm_wall_ms,
                    input_boundary="already loaded CPU-prepared oracle case and token IDs",
                    common_sidecar_serialization_ms=common_sidecar_ms,
                    includes_common_preprocessing=False,
                    excludes_cpu_preparation=True,
                    excludes_tokenization=True,
                    excludes_transport=True,
                    includes_projection=True,
                    excludes_gold_scoring=True,
                    excludes_model_load=True,
                ),
                peak_memory_allocated=torch.cuda.max_memory_allocated(lm.device)
                if lm.device.type == "cuda"
                else None,
                peak_memory_reserved=torch.cuda.max_memory_reserved(lm.device)
                if lm.device.type == "cuda"
                else None,
            )
            row["arms"][arm] = output
            vectors[arm] = (
                first.detach().float().cpu().clone() if first is not None else None
            )
            if arm_sink:
                arm_sink(arm, output, vectors[arm], trace.raw_positions)
            if output["peak_memory_allocated"] is not None and output["peak_memory_allocated"] > MAX_CUDA_BYTES:
                raise ResourceError("65 GiB CUDA allocation cap exceeded")
            del first
            gc.collect()
        row["reconstruction_gate"] = h.reconstruction(
            row["arms"]["native"],
            row["arms"]["split-native"],
            vectors["native"],
            vectors["split-native"],
        )
        row["all_position_gates_passed"] = all(
            a["position_gate"]["passed"] for a in row["arms"].values()
        )
        row["frozen_after"] = h.frozen_evidence(lm)
        return row, vectors
    finally:
        trace.close()



def validate_admitted_runtime(runtime, lm, h, prepared):
    require(file_sha(inspect.getfile(h)) == HARNESS_SHA, 'native low-level harness changed')
    modules = h.components(runtime['source_directory'], runtime['scoring_directory'])
    require(type(lm) is modules['modeling'].FrozenLM, 'original FrozenLM wrapper required')
    require(runtime['encode'] is modules['tokenization'].encode_with_offsets
            and runtime['projection'] is modules['projection']
            and runtime['scoring'] is modules['fixed_decision'], 'original tokenizer/scorer implementations required')
    require(runtime['tokenizer_identity'] == prepared['preparation']['tokenizer_identity'], 'tokenizer asset identity differs')
    for name, revision in (('source','b968826d9c46dd6066d109eabc6255188de91218'),('target','62fe147ff09274aafff903249ac86f3e6c827a85')):
        require(Path(runtime[name+'_tokenizer'].name_or_path).name == revision, 'tokenizer snapshot changed')
        require(runtime[name+'_protocol'] == modules['chat_protocol'].ChatProtocol.build(runtime[name+'_tokenizer']), 'chat framing changed')
    frozen = h.frozen_evidence(lm)
    require(frozen['devices']==['cuda:1'] and frozen['total_parameters']==13945031680 and str(lm.device)=='cuda:1', 'exact target placement/size required')
    require(lm.decoder.config._attn_implementation == 'sdpa', 'unchanged SDPA required')
    require(h.bound.digest(lm.wrapper.config.to_dict()) == runtime['target_config_sha256'], 'target runtime config changed')
    eos = lm.wrapper.generation_config.eos_token_id
    eos = [eos] if type(eos) is int else list(eos)
    require(runtime['eos'] == eos and eos, 'original receiver EOS set changed')


def describe_results(rows):
    require(len(rows)==48 and len({r['id'] for r in rows})==48, 'fixed48 denominator required')
    groups = {}
    for budget, baseline in ((16384,3),(32768,6)):
        group = [row for row in rows if row['original_budget']==budget]
        require(len(group)==24, 'original budget provenance membership changed')
        counts = {arm:sum(bool(row.get('arms',{}).get(arm,{}).get('score',{}).get('is_correct',False)) for row in group) for arm in ARMS}
        gain=counts['native']-baseline
        groups[str(budget)] = dict(cases=24, correct=counts, original_full_prefix_v002_native_correct=baseline,
            native_gain_cases=gain, descriptive_gain_at_least_four=gain>=4,
            failed_rows=sum(row.get('status')=='failed' for row in group),
            reconstruction_passes=sum(row.get('reconstruction_gate',{}).get('passed',False) for row in group),
            all_position_gates_passed=all(row.get('all_position_gates_passed',False) for row in group),
            actual_excerpt_target_total_with_reserve=[row.get('target_total_with_reserve') for row in group])
    return dict(status='complete',cases=48,original_budget_provenance=groups,**SCOPE,
        scientific_interpretation='A gain of at least 4/24 suggests a contribution from reduced document burden. Gold-assisted excerpts jointly change retrieval distance, absolute positions and distractors; this does not isolate retrieval or establish long-context headroom, mapper quality, native benchmark gate success or transfer success.',
        baseline_comparison='Fixed original v002 native counts 3/24 and 6/24; paired per-case reanalysis is separate.',
        timing_scope='Native/split-native/no-context diagnostic timings only; no mapped warm-handoff or cold-source-inclusive transfer measurements exist in this target-only panel.')


def run_panel(prepared, runtime, lm, h, output_directory):
    import torch
    output=Path(output_directory)
    require(str(output.resolve())==prepared['output_directory'], 'prepared output binding differs')
    panel=output/'panel'
    panel.mkdir(exist_ok=False)
    rows=[]
    try:
        require(file_sha(output/'rederived/preparation.json')==PREPARATION_SHA, 'persisted preparation changed')
        require(json.loads((output/'rederived/preparation.json').read_text())==prepared['preparation'], 'in-memory preparation changed')
        validate_admitted_runtime(runtime,lm,h,prepared)
        require(len(prepared['cases'])==48 and [item['case']['id'] for item in prepared['cases']]==prepared['preparation']['original_case_ids'], 'all48 fixed identities/order required')
        # Rebind every token stream and case before any receiver forward.
        for item, record in zip(prepared['cases'],prepared['preparation']['cases'],strict=True):
            for kind, value in (('cases',item['case']),('token_receipt',item['token_receipt'])):
                path=output/'rederived'/record[kind]['path']
                require(file_sha(path)==record[kind]['sha256'] and json.loads(path.read_text())==value, 'immutable prepared case/token receipt changed')
            require(token_ids(item['case'],runtime,prepared['prompt'],item['token_receipt'],prepared['core'])==item['tokens'], 'in-memory prepared token IDs changed')
        write_new(panel/'run-binding.json',dict(preparation_sha256=PREPARATION_SHA,plan_sha256=PLAN_SHA,design_sha256=DESIGN_SHA,
            prompt_sha256=PROMPT_SHA,harness_sha256=HARNESS_SHA,runner_sha256=file_sha(__file__),
            placement=dict(target='cuda:1',source_weights_loaded=False,transport='already loaded local oracle cases; no cache transport'),
            all_48_rebound_before_first_forward=True,**SCOPE))
        for item in prepared['cases']:
            case=item['case'];case_dir=panel/hashlib.sha256(case['id'].encode()).hexdigest();case_dir.mkdir()
            def sink(arm, record, vector, actual_positions):
                write_new(case_dir/(arm+'-output.json'),record)
                if vector is not None:
                    path=case_dir/(arm+'-first-logits.pt')
                    with path.open('xb') as stream:torch.save(vector,stream)
                    write_new(case_dir/(arm+'-vector-receipt.json'),dict(sha256=file_sha(path),shape=list(vector.shape),dtype=str(vector.dtype)))
                path=case_dir/(arm+'-actual-positions.pt')
                with path.open('xb') as stream:torch.save(actual_positions,stream)
                write_new(case_dir/(arm+'-positions-receipt.json'),dict(sha256=file_sha(path),events=len(actual_positions),actual_tensors=True))
                check_artifacts(output)
            try:
                row,_=evaluate_oracle_case(case,item['tokens'],runtime,lm,h,arm_sink=sink)
                row['status']='complete'
            except ResourceError:
                write_new(case_dir/'case-resource-failure.json',dict(id=case['id'],status='failed',error=traceback.format_exc()))
                raise
            except Exception:
                row=dict(id=case['id'],example_id=case['example_id'],original_budget=case['original_budget'],status='failed',
                         error=traceback.format_exc(),arms={},**SCOPE)
            write_new(case_dir/'case-row.json',row);rows.append(row)
            check_artifacts(output)
        report=describe_results(rows)
        report['artifact_bytes_before_report']=check_artifacts(output)
        write_new(panel/'dev-summary.json',report)
        write_new(panel/'terminal.json',dict(status='completed',rows=48,failed_rows=sum(r['status']=='failed' for r in rows),**SCOPE))
        check_artifacts(output)
        return report
    except Exception:
        failure=dict(status='failed',completed_rows=len(rows),error=traceback.format_exc(),**SCOPE)
        if not (panel/'failure.json').exists():write_new(panel/'failure.json',failure)
        if not (panel/'terminal.json').exists():write_new(panel/'terminal.json',failure)
        raise
