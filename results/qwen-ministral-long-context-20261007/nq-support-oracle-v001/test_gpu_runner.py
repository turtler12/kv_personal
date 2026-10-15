import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import gpu_runner as g
import support_oracle as core
import operate_oracle_cpu_lily as cpu

CAMPAIGN=Path(__file__).parent.parent
sys.path.insert(0,str(CAMPAIGN/'nq-native-candidate-v001'))
import test_harness as f
import harness as h


def fixture_case(index=0,budget=16384):
    case=f.case(budget,index)
    case['original_budget']=case.pop('budget')
    case.pop('audited_lengths');case.pop('audited_prefix_metadata')
    case.update({k:v for k,v in g.SCOPE.items() if k!='original_budget_is_provenance_only'})
    case['prefix']='one '+'x'*1100;case['prefix_sha256']=core.sha(case['prefix'])
    case['retained_token_to_character']=[[0,3],[4,len(case['prefix'])]]
    case['sidecar_sha256']=core.digest(case['retained_token_to_character'])
    return case


def inputs(case=None):
    case=case or fixture_case()
    runtime=f.runtime()
    prompt=(CAMPAIGN/'nq-native-prompt-v002/prompt.txt').read_text()
    receipt=cpu.tokenize_case(case,runtime,prompt,core)
    return case,runtime,prompt,receipt,g.token_ids(case,runtime,prompt,receipt,core)


def test_oracle_tokens_use_separate_receipt_without_fake_benchmark_budget():
    case,runtime,prompt,receipt,tokens=inputs()
    assert tokens['target']['total'] < 0.9*case['original_budget']
    assert 'budget' not in case and 'audited_lengths' not in case
    assert tokens['target']['prefix']==[90]+[1]*len(case['prefix'])
    for change in ('query','token_hash','offsets','budget','scope'):
        c=copy.deepcopy(case);r=copy.deepcopy(receipt)
        if change=='query':c['question']+=' changed'
        if change=='token_hash':r['streams']['target']['prefix_ids_sha256']='changed'
        if change=='offsets':r['streams']['source']['offsets_sha256']='changed'
        if change=='budget':c['budget']=16384
        if change=='scope':c['gold_assisted']=False
        with pytest.raises(ValueError):g.token_ids(c,runtime,prompt,r,core)


def test_actual_evaluator_keeps_original_scorer_vectors_eos_and_position_tensors():
    case,runtime,_,_,tokens=inputs()
    sink=Mock()
    row,vectors=g.evaluate_oracle_case(case,tokens,runtime,f.FakeLM(),h,arm_sink=sink)
    assert sink.call_count==3 and set(row['arms'])==set(g.ARMS)
    assert row['reconstruction_gate']['passed'] and row['all_position_gates_passed']
    assert row['arms']['native']['score']['is_correct']
    assert row['original_budget']==16384 and 'budget' not in row
    assert row['gold_assisted'] and not row['long_context_benchmark']
    for arm,record,vector,positions in (call.args for call in sink.call_args_list):
        assert vector is not None and record['eos_token_ids']==[2]
        timing=record['timing']
        assert 'standalone_end_to_end_ms' not in timing
        assert timing['prepared_input_to_output_ms']>=timing['audited_arm_wall_ms']
        assert not timing['includes_common_preprocessing']
        assert all(timing[k] for k in ('excludes_cpu_preparation','excludes_tokenization','excludes_transport','excludes_model_load'))
        # Mock sees mutable list after trace resets; make a real copy in next test.
        assert record['score']['original_annotations_sha256']==case['original_annotations_sha256']
    assert runtime['projection'] is f.projection and runtime['scoring'] is f.scoring


def test_actual_positions_are_retained_and_gold_fixtures_never_enter_decode():
    case,runtime,_,_,tokens=inputs()
    lm=f.FakeLM();captured=[];decode=lm.decode
    calls=[]
    def observed(raw,ids,**kwargs):
        calls.append(list(ids));assert kwargs['max_new_tokens']==256
        return decode(raw,ids,**kwargs)
    lm.decode=observed
    def sink(arm,record,vector,positions):captured.append((arm,copy.deepcopy(positions)))
    g.evaluate_oracle_case(case,tokens,runtime,lm,h,arm_sink=sink)
    assert calls==[tokens['target']['prefix']+tokens['target']['suffix'],tokens['target']['suffix'],[90]+tokens['target']['suffix']]
    assert len(captured)==3 and all(records for _,records in captured)
    assert all(isinstance(record['positions'],torch.Tensor) for _,records in captured for record in records if record['kind']=='rotary')
    assert next(r['positions'] for r in captured[1][1] if r['kind']=='rotary').numel()==len(tokens['target']['prefix'])


@pytest.mark.parametrize('options',[dict(split_delta=.75),dict(length_stop=True),dict(bad_positions=True)])
def test_unchanged_reconstruction_and_position_failures_survive(options):
    case,runtime,_,_,tokens=inputs()
    row,_=g.evaluate_oracle_case(case,tokens,runtime,f.FakeLM(**options),h)
    assert not (row['reconstruction_gate']['passed'] and row['all_position_gates_passed'])
    assert set(row['arms'])==set(g.ARMS)


def test_preparation_hash_fails_before_operator_or_model(tmp_path):
    path=tmp_path/'bad.json';path.write_text('{}');operator=Mock()
    with pytest.raises(ValueError,match='preparation hash'):
        g.prepare_panel(operator,tmp_path,{}, {},path,tmp_path/'out')
    operator.derive.assert_not_called()


def test_changed_full_cpu_rederivation_fails_closed(monkeypatch,tmp_path):
    expected={'cases':['original']};path=tmp_path/'prep.json';g.write_new(path,expected)
    monkeypatch.setattr(g,'PREPARATION_SHA',g.file_sha(path))
    operator=SimpleNamespace(validate_preparation=lambda row:None,derive=lambda *args:{'cases':['changed']})
    with pytest.raises(ValueError,match='rederivation differs'):
        g.prepare_panel(operator,tmp_path,{}, {},path,tmp_path/'out')
    assert json.loads((tmp_path/'out/preparation-failure.json').read_text())['status']=='failed'


def test_summary_denominator_and_gain_never_claim_benchmark_success():
    rows=[]
    for budget in (16384,32768):
        for index in range(24):
            rows.append(dict(id=f'{budget}:{index}',original_budget=budget,status='complete',arms={arm:dict(score={'is_correct':index<(7 if budget==16384 else 9)}) for arm in g.ARMS},reconstruction_gate={'passed':True},all_position_gates_passed=True))
    report=g.describe_results(rows)
    assert report['original_budget_provenance']['16384']['descriptive_gain_at_least_four']
    assert not report['original_budget_provenance']['32768']['descriptive_gain_at_least_four']
    assert all(report[key] is False for key in ('benchmark_eligible','headroom_certification_eligible','transfer_success','final_eligible'))
    rows[0].update(status='failed',arms={})
    report=g.describe_results(rows)
    assert report['original_budget_provenance']['16384']['failed_rows']==1
    assert report['original_budget_provenance']['16384']['cases']==24
    assert report['original_budget_provenance']['16384']['correct']['native']==6
    with pytest.raises(ValueError):g.describe_results(rows[:-1])


def test_artifact_cap_and_new_files_only(tmp_path,monkeypatch):
    g.write_new(tmp_path/'x.json',{})
    with pytest.raises(FileExistsError):g.write_new(tmp_path/'x.json',{})
    monkeypatch.setattr(g,'MAX_ARTIFACT_BYTES',1)
    with pytest.raises(g.ResourceError):g.check_artifacts(tmp_path)


def make_prepared(tmp_path,monkeypatch):
    root=tmp_path/'attempt';(root/'rederived/cases').mkdir(parents=True);(root/'rederived/tokens').mkdir()
    items=[];records=[]
    for budget in (16384,32768):
        for index in range(24):
            case,runtime,prompt,receipt,tokens=inputs(fixture_case(index,budget))
            record={'id':case['id'],'original_budget':budget,'status':'complete'}
            for kind,folder,value in (('cases','cases',case),('token_receipt','tokens',receipt)):
                path=root/'rederived'/folder/(case['id'].replace(':','-')+'.json')
                g.write_new(path,value);record[kind]={'path':str(path.relative_to(root/'rederived')),'sha256':g.file_sha(path)}
            records.append(record);items.append(dict(case=case,token_receipt=receipt,tokens=tokens))
    preparation=dict(cases=records,original_case_ids=[r['id'] for r in records],tokenizer_identity={'fixture':True})
    g.write_new(root/'rederived/preparation.json',preparation)
    monkeypatch.setattr(g,'PREPARATION_SHA',g.file_sha(root/'rederived/preparation.json'))
    monkeypatch.setattr(g,'validate_admitted_runtime',lambda *args:None)  # CPU fixture replaces external GPU admission only.
    return dict(cases=items,prompt=prompt,core=core,preparation=preparation,output_directory=str(root.resolve())),runtime,root


def test_full_runner_persists_all_48_rows_144_vectors_actual_positions_and_errors(tmp_path,monkeypatch):
    prepared,runtime,root=make_prepared(tmp_path,monkeypatch)
    report=g.run_panel(prepared,runtime,f.FakeLM(error_no_context=True),h,root)
    assert report['cases']==48 and not report['transfer_success']
    assert len(list((root/'panel').glob('*/case-row.json')))==48
    assert len(list((root/'panel').glob('*/*-first-logits.pt')))==96  # no-context throws before first vector, never fabricated.
    assert len(list((root/'panel').glob('*/*-actual-positions.pt')))==144
    errors=[json.loads(p.read_text()) for p in (root/'panel').glob('*/no-context-output.json')]
    assert len(errors)==48 and all(x['generation_error'] and not x['score']['is_correct'] for x in errors)
    assert json.loads((root/'panel/terminal.json').read_text())['rows']==48
    assert report['original_budget_provenance']['16384']['correct']['native']==24
    assert report['original_budget_provenance']['32768']['correct']['no-context']==0
    with pytest.raises(FileExistsError):g.run_panel(prepared,runtime,f.FakeLM(),h,root)


def test_last_case_tamper_rejected_before_any_forward(tmp_path,monkeypatch):
    prepared,runtime,root=make_prepared(tmp_path,monkeypatch)
    prepared['cases'][-1]['tokens']['target']['prefix'][0]+=1
    lm=f.FakeLM();lm.decode=Mock();lm.capture=Mock()
    with pytest.raises(ValueError,match='in-memory prepared token IDs'):
        g.run_panel(prepared,runtime,lm,h,root)
    lm.decode.assert_not_called();lm.capture.assert_not_called()
    assert json.loads((root/'panel/terminal.json').read_text())['completed_rows']==0


def test_corrupt_preparation_prevents_evaluation(tmp_path,monkeypatch):
    prepared,runtime,root=make_prepared(tmp_path,monkeypatch)
    (root/'rederived/preparation.json').write_text('{}')
    lm=f.FakeLM();lm.decode=Mock()
    with pytest.raises(ValueError,match='persisted preparation changed'):
        g.run_panel(prepared,runtime,lm,h,root)
    lm.decode.assert_not_called()
