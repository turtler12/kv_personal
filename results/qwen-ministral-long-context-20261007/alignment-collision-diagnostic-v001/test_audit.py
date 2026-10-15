"""CPU artifact fixtures only; no model, tokenizer, CUDA or network operations."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('independent_collision_audit',HERE/'audit_results.py')
a=importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def inputs():
    return dict(alignment=[0,0,1,2,2,2],front_length=1,prefix_ids=[1]*7,source_content=3,fact_token_positions=[2,3,6])


def collision_fixture():
    groups=a.groups_for(inputs())
    rows=torch.tensor([[1,2],[3,6],[2,4],[5,7],[8,10]],dtype=torch.bfloat16)
    means=torch.tensor([[2,4],[5,7]],dtype=torch.float32)
    payload=dict(native_rows=rows,means_fp32=means,means_bf16=means.bfloat16(),
                 group_indices=torch.tensor([0,2]),target_positions=torch.tensor([1,2,4,5,6]))
    metric=dict(shape=[7,2],left_dtype='torch.bfloat16',right_dtype='torch.bfloat16',finite=True,
                unchanged_noncollisions=True,max_abs=3.,equal=False,rms=0.)
    return groups,payload,metric


def test_real_cpu_derivation_and_original_case_binding():
    design=a.read(HERE/'design.json')
    path=HERE/'transport-v001/status-20261014T183116822721Z/result/derivation.json'
    derivation=a.read(path)
    original=HERE.parent/'norm-balanced-v008-operator/status-20261014T161307794056Z/result/dev-cases.jsonl'
    assert a.sha(original)==design['case_file_sha256']
    cases={c['id']:c for c in (json.loads(line) for line in original.read_text().splitlines())}
    for entry,expected in zip(derivation['cases'],design['cases'],strict=True):
        groups=a.check_inputs(entry,cases[entry['id']],expected)
        assert sum(g['size'] for g in groups)==entry['target_content']
    assert len(derivation['cases'])==12


def test_independent_group_means_cast_and_no_mutation():
    groups,payload,metric=collision_fixture()
    original={k:v.clone() for k,v in payload.items()}
    result=a.collision_tensor(payload,groups,1,metric)
    assert result['groups']==2 and result['collision_rows']==5
    assert result['fp32_means_exact'] and result['bf16_cast_exact']
    assert groups[0]['fact_positions']==[2] and groups[1]['fact_positions']==[3]
    assert all(torch.equal(original[k],payload[k]) for k in original)


def test_v002_recomputes_means_without_redundant_fp32_artifact():
    groups,payload,metric=collision_fixture()
    del payload['means_fp32']
    result=a.collision_tensor(payload,groups,1,metric)
    assert result['fp32_means_retained'] is False and result['fp32_means_exact'] is None
    assert result['bf16_cast_exact'] is True
    payload['means_bf16'][0,0]+=1
    with pytest.raises(ValueError,match='BF16 cast'):
        a.collision_tensor(payload,groups,1,metric)


@pytest.mark.parametrize('kind',['means_fp32','means_bf16','group_indices','target_positions','native_rows'])
def test_corrupt_collision_payload_fails(kind):
    groups,payload,metric=collision_fixture()
    payload[kind].reshape(-1)[0]+=1
    with pytest.raises(ValueError):a.collision_tensor(payload,groups,1,metric)


def test_preservation_receipt_is_required_but_not_tensor_proof():
    groups,payload,metric=collision_fixture()
    metric['unchanged_noncollisions']=False
    with pytest.raises(ValueError,match='preservation'):a.collision_tensor(payload,groups,1,metric)


@pytest.mark.parametrize('alignment',[[-1,0,1,2,2,2],[0,1,0,2,2,2],[0,0,1,2,2,3],[0,0], [False,0,1,2,2,2]])
def test_alignment_rejects_invalid_values(alignment):
    x=inputs();x['alignment']=alignment
    with pytest.raises(ValueError):a.groups_for(x)


def position(start,length):
    values=list(range(start,start+length))
    return dict(count=length,first=start,last=start+length-1,contiguous=True,sha256=a.digest(values,compact=True),actual=[values])


def trace():
    p=position(7,2)
    return [dict(kind='decoder',input_length=2,cache_before=7,cache_after=9,use_cache=True,returned=True,
                 cache_position={k:v for k,v in p.items() if k!='actual'},position_ids={k:v for k,v in p.items() if k!='actual'},
                 cache_position_actual=list(range(7,9)),position_ids_actual=[list(range(7,9))],rotary_positions=[p])]


def test_actual_trace_hash_and_cache_positions():
    events=trace()
    assert a.check_trace(events,[2],[7],7)
    assert 'position_ids_actual' not in a.compact(events)[0]


@pytest.mark.parametrize('mutation',['actual','digest','cache','start','rotary'])
def test_actual_position_corruption_fails(mutation):
    events=trace();e=events[0]
    if mutation=='actual':e['position_ids_actual'][0][0]=8
    elif mutation=='digest':e['cache_position']['sha256']='0'*64
    elif mutation=='cache':e['cache_after']=10
    elif mutation=='start':e['cache_before']=0
    else:e['rotary_positions'][0]['actual']=[[8,9]]
    with pytest.raises(ValueError):a.check_trace(events,[2],[7],7)


def test_tensor_value_hash_not_serialization_identity(tmp_path):
    tensor=torch.tensor([[1,2],[3,4]],dtype=torch.bfloat16)
    assert a.tensor_hash(tensor)==a.tensor_hash(tensor.clone())
    other=tensor.clone();other[0,0]+=1
    assert a.tensor_hash(tensor)!=a.tensor_hash(other)
    assert a.tensor_hash(tensor)!=a.tensor_hash(tensor.float())


def test_artifacts_require_exact_bytes_and_safe_paths(tmp_path):
    p=tmp_path/'x.pt';torch.save(torch.arange(3),p)
    receipt=dict(path='x.pt',sha256=a.sha(p),bytes=p.stat().st_size)
    artifact=a.Artifacts(tmp_path)
    assert torch.equal(artifact.tensor(receipt),torch.arange(3))
    for change in [dict(path='../x.pt'),dict(sha256='0'*64),dict(bytes=1),dict(path='missing.pt')]:
        with pytest.raises(ValueError):artifact.tensor(dict(receipt,**change))


def test_original_normalized_exact_does_not_repair_native_ids():
    assert a.normalized(' Bellweather in 2049. ')==a.normalized('Bellweather in 2049')
    left=dict(token_ids=[4,5,2],ended=True,generation_error=None)
    right=dict(token_ids=[4,5,6,2],ended=True,generation_error=None)
    result=a.native_gate(left,right,dict(cosine=.99999,max_abs=.1))
    assert not result['passed'] and result['failures']==['greedy_ids_differ']


@pytest.mark.parametrize('cosine,maximum,passed',[(.999,.5,True),(.998999,.5,False),(.999,.500001,False)])
def test_native_raw_thresholds(cosine,maximum,passed):
    arm=dict(token_ids=[4,2],ended=True,generation_error=None)
    assert a.native_gate(arm,arm,dict(cosine=cosine,max_abs=maximum))['passed']==passed


def panel(losses=(0,0)):
    rows=[]
    for repeat in (0,1):
        for budget,loss in zip(a.BUDGETS,losses):
            for index in range(6):
                task=('lookup','composition','prose')[index%3]
                hard_index={0:0,1:1,3:2,4:3}.get(index,99)
                arms={arm:dict(exact=True,ended=True,token_ids=[1,2],first_value_sha256='a',forced_value_sha256='b',trace_value_sha256='c') for arm in a.ARMS}
                arms[a.ARMS[2]]['exact']=hard_index>=loss
                rows.append(dict(case_id=f'{budget}:{index}',repeat=repeat,budget=budget,task=task,arms=arms,collisions=[]))
    return rows


@pytest.mark.parametrize('losses,label',[((0,0),'mechanism-downranked'),((1,1),'inconclusive'),((2,1),'material-contribution-one-budget'),((2,2),'material-contribution-both-budgets')])
def test_fixed_two_of_four_loss_rule(losses,label):
    summary=a.conclusions(panel(losses))
    assert summary['descriptive_conclusion']==label
    assert summary['hard_case_losses']=={str(b):[n,n] for b,n in zip(a.BUDGETS,losses)}


def test_nonreproducible_values_are_inconclusive():
    rows=panel((2,2));rows[-1]['arms'][a.ARMS[0]]['first_value_sha256']='changed'
    assert a.conclusions(rows)['descriptive_conclusion']=='inconclusive-nonreproducible'
    with pytest.raises(ValueError):a.conclusions(rows[:-1])


def test_cli_preserves_failed_audit_for_missing_attempt(tmp_path):
    output=tmp_path/'audit.json'
    result=subprocess.run([sys.executable,str(HERE/'audit_results.py'),'--attempt-dir',str(tmp_path/'missing'),'--output',str(output)],capture_output=True,text=True)
    assert result.returncode==1
    assert a.read(output)['audit_integrity_passed'] is False
    assert a.read(output)['status']=='failed'


def feasibility_fixture():
    row=dict(id='fixture',inputs=dict(inputs(),answer_ids=[10,11]))
    # Five raw collision rows, two means; 327680 bytes per retained row.
    detail=dict(case_id='fixture',native_collision_rows=5,collision_groups=2,
                native_rows_bytes=1638400,projected_bf16_means_bytes=655360,
                first_and_forced_logits_bytes=12582912,removed_redundant_fp32_means_bytes=1310720)
    total=14876672
    receipt=dict(format='collision-native-rows-and-bf16-means-v002',
        target_geometry=dict(num_hidden_layers=40,num_key_value_heads=8,head_dim=128,vocab_size=131072),
        repeats=2,kv_kinds=2,arms=3,bf16_bytes=2,logit_dtype_bytes=4,cases=[detail],
        required_tensor_bytes=total,overhead_reserve_bytes=2147483648,
        required_with_reserve_bytes=total+2147483648,limit_bytes=17179869184,fits=True,
        old_layout_tensor_bytes=total+1310720)
    return row,receipt


def test_feasibility_recounts_groups_and_exact_tensor_payload():
    row,receipt=feasibility_fixture()
    assert a.check_feasibility([row],receipt)==receipt


@pytest.mark.parametrize('field',['fits','required_tensor_bytes','overhead_reserve_bytes','limit_bytes','old_layout_tensor_bytes'])
def test_feasibility_rejects_mutated_receipt(field):
    row,receipt=feasibility_fixture()
    receipt[field]=False if field=='fits' else receipt[field]+1
    with pytest.raises(ValueError,match='estimate differs'):a.check_feasibility([row],receipt)


def test_cpu_entry_forbids_model_network_and_cuda():
    code=f'''import importlib.util
s=importlib.util.spec_from_file_location("audit",{str(HERE/'audit_results.py')!r})
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
t=a.cpu_only()
import socket
for action in (lambda: __import__('transformers'),lambda: socket.getaddrinfo('localhost',80),t.cuda.init):
    try: action()
    except RuntimeError as e: assert 'forbids' in str(e)
    else: raise AssertionError('operation unexpectedly permitted')
assert not t.cuda.is_initialized()
'''
    run=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True)
    assert run.returncode==0,run.stderr
