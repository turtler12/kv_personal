import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import worker as w


class TinyRotary(torch.nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        inv = torch.tensor([1., .1234], dtype=dtype)
        self.register_buffer('inv_freq', inv)
        self.register_buffer('original_inv_freq', inv.clone())
        self.attention_scaling = 1.

    def forward(self, x, position_ids):
        inv = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        pos = position_ids[:, None, :].float()
        freqs = (inv.float() @ pos.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def test_fixed_design_and_segments(tmp_path):
    design = dict(w.FIXED, config_path=str(tmp_path / 'config.json'), resources=dict(primary_tensor_bytes=400816128, position_bytes=4175168, reserve_bytes=67108864, estimated_with_reserve_bytes=472100160))
    assert w.validate_design(design) == design
    sequence = w.segments(32557,57,9)
    assert sequence[:3] == [('full',0,32614),('prefix',0,32557),('suffix',32557,32614)]
    assert sequence[-1] == ('decode-08',32622,32623)
    assert len(sequence) == 12
    for key in w.FIXED:
        changed = copy.deepcopy(design)
        changed[key] = None
        with pytest.raises(ValueError, match='frozen design mismatch'):
            w.validate_design(changed)


@pytest.mark.parametrize('suffix',[1,3])
@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_real_dispatch_capture_full_split_repeat_and_buffer_sensitivity(suffix,dtype):
    rotary = TinyRotary(dtype)
    dummy = torch.empty((1,1,1),dtype=torch.bfloat16)
    prefix = 7
    full = w.rotary_record(rotary, torch.arange(prefix+suffix).unsqueeze(0), dummy, torch)
    split = w.rotary_record(rotary, torch.arange(prefix,prefix+suffix).unsqueeze(0), dummy, torch)
    repeat = w.rotary_record(rotary, torch.arange(prefix,prefix+suffix).unsqueeze(0), dummy, torch)
    assert full['inv_freq'].dtype == dtype
    assert torch.equal(full['inv_freq'],rotary.inv_freq)
    assert split['positions'].tolist() == [list(range(prefix,prefix+suffix))]
    assert split['position_stride'] == [suffix,1]
    for field in ('frequencies_fp32','cos_bf16','sin_bf16'):
        assert w.compare_tensor(full[field][:,prefix:],split[field])['equal']
        assert w.compare_tensor(split[field],repeat[field])['equal']
    assert split['explicit_bmm_comparison']['equal']
    assert split['explicit_bmm_comparison']['actual_sha256'] == split['explicit_bmm_comparison']['explicit_sha256']
    assert 'explicit_frequencies_fp32' not in split  # avoid the previous duplicate-artifact failure
    assert len(split['actual_bmm_operand_shapes']) == 2


def test_comparison_detects_real_changes_and_rejects_nonfinite():
    a,b=torch.tensor([1.,2.]),torch.tensor([1.,2.5])
    assert w.compare_tensor(a,b)['max_abs'] == .5
    assert w.compare_tensor(a,b)['different_elements'] == 1
    with pytest.raises(ValueError,match='nonfinite'):
        w.compare_tensor(a,torch.tensor([float('nan'),2.]))
    with pytest.raises(ValueError,match='shape/dtype'):
        w.compare_tensor(a,b.to(torch.bfloat16))


def test_bf16_buffer_sensitivity_is_real():
    dummy=torch.empty((1,1,1),dtype=torch.bfloat16)
    pos=torch.tensor([[32000]])
    fp=w.rotary_record(TinyRotary(),pos,dummy,torch)
    bf=w.rotary_record(TinyRotary(torch.bfloat16),pos,dummy,torch)
    assert not w.compare_tensor(fp['frequencies_fp32'],bf['frequencies_fp32'])['equal']


def test_limits_and_never_overwrite(tmp_path):
    path=tmp_path/'receipt.json'
    w.write_new(path,{'status':'complete'})
    before=path.read_bytes()
    with pytest.raises(FileExistsError):w.write_new(path,{'status':'replaced'})
    assert path.read_bytes()==before
    with pytest.raises(ValueError,match='artifact byte cap'):w.check_limits(tmp_path,1)
    with pytest.raises(ValueError,match='CUDA allocated'):w.check_limits(tmp_path,10000,allocated=11,allocated_limit=10)


def test_failed_design_receipt_without_gpu(tmp_path):
    design=tmp_path/'design.json'; design.write_text('{}')
    out=tmp_path/'out'
    result=subprocess.run([sys.executable,str(Path(w.__file__)),'--design',str(design),'--output',str(out)],capture_output=True,text=True)
    assert result.returncode != 0
    assert json.loads((out/'result.json').read_text())['status']=='failed'
    assert not (out/'high').exists()


def test_scope_guards_in_fresh_process(tmp_path):
    code='''import pathlib,socket,sys
sys.path.insert(0,sys.argv[1]);import worker
worker.install_guards(sys.argv[2])
for action in (lambda:socket.socket(),lambda:open('/tmp/model.safetensors','rb'),lambda:open('/tmp/weights.pt','rb')):
 try:action()
 except RuntimeError:pass
 else:raise AssertionError('guard failed')
'''
    result=subprocess.run([sys.executable,'-c',code,str(Path(w.__file__).parent),str(tmp_path)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_missing_actual_bmm_fails():
    class Broken(TinyRotary):
        def forward(self,x,pos):return torch.ones((1,pos.numel(),4),dtype=x.dtype),torch.zeros((1,pos.numel(),4),dtype=x.dtype)
    with pytest.raises(ValueError,match='exactly one'):
        w.rotary_record(Broken(),torch.tensor([[1]]),torch.empty((1,1,1),dtype=torch.bfloat16),torch)


def test_guard_allows_torch_import_in_fresh_child(tmp_path):
    code="import sys;sys.path.insert(0,sys.argv[1]);import worker;worker.install_guards(sys.argv[2]);import torch;assert not torch.cuda.is_initialized()"
    result=subprocess.run([sys.executable,'-c',code,str(Path(w.__file__).parent),str(tmp_path)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_parent_cpu_comparison_detects_cross_policy_and_checks_hashes(tmp_path):
    design=dict(prefix_length=7,suffix_length=1,decode_count=9,policies=['high','highest'])
    for policy in design['policies']:
        root=tmp_path/policy;root.mkdir();records=[]
        for repeat in range(2):
            rotary=TinyRotary()
            if policy=='highest':rotary.inv_freq[1] += .001
            for segment,start,end in w.segments(7,1,9):
                value=w.rotary_record(rotary,torch.arange(start,end).unsqueeze(0),torch.empty((1,1,1),dtype=torch.bfloat16),torch)
                path=root/f'{repeat}-{segment}.pt';torch.save(value,path)
                records.append(dict(arm='constructor',repeat=repeat,segment=segment,start=start,end=end,path=path.name,sha256=w.sha(path)))
        w.write_new(root/'child-result.json',dict(status='complete',records=records))
    result=w.compare_outputs(design,tmp_path)
    assert result['parent_cuda_initialized'] is False and result['all_tested_tensors_equal'] is False
    cross=[r for r in result['comparisons'] if r['kind']=='cross_policy']
    assert len(cross)==24 and any(not r['tensors']['frequencies_fp32']['equal'] for r in cross)
    assert all(v['equal'] for r in result['comparisons'] if r['kind'] in ('repeat','full_vs_split') for v in r['tensors'].values())
    receipt=json.loads((tmp_path/'high/child-result.json').read_text())
    path=tmp_path/'high'/receipt['records'][0]['path'];path.write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='tensor hash mismatch'):w.compare_outputs(design,tmp_path)


@pytest.mark.parametrize('value',['','0','1'])
def test_forced_tf32_override_rejected_and_preserved(monkeypatch,value):
    monkeypatch.setenv('NVIDIA_TF32_OVERRIDE',value)
    with pytest.raises(ValueError,match='NVIDIA_TF32_OVERRIDE is present'):
        w.reject_precision_overrides()
    assert w.precision_environment()['NVIDIA_TF32_OVERRIDE']==value


def test_precision_receipt_readback_without_gpu(monkeypatch,tmp_path):
    monkeypatch.delenv('NVIDIA_TF32_OVERRIDE',raising=False)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    w.reject_precision_overrides()
    before=torch.get_float32_matmul_precision()
    initial_cuda=torch.cuda.is_initialized()
    try:
        for policy in ('high','highest'):
            torch.set_float32_matmul_precision(policy)
            readback=w.precision_readback(torch)
            assert readback['float32_matmul_precision']==policy
            assert readback['cuda_matmul_allow_tf32']==torch.backends.cuda.matmul.allow_tf32
            assert readback['cuda_matmul_allow_tf32']==(policy=='high')
            assert readback['environment']['NVIDIA_TF32_OVERRIDE'] is None
            assert readback['environment']['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
            assert readback['cudnn_allow_tf32']==torch.backends.cudnn.allow_tf32
            assert readback['cuda_matmul_allow_bf16_reduced_precision_reduction']==torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            w.write_new(tmp_path/(policy+'.json'),readback)
            assert w.read(tmp_path/(policy+'.json'))==readback
    finally:
        torch.set_float32_matmul_precision(before)
    assert torch.cuda.is_initialized()==initial_cuda


def test_override_failure_receipt_precedes_config_or_cuda_access(tmp_path):
    import os
    design=dict(w.FIXED,config_path=str(tmp_path/'missing-config.json'),resources=dict(primary_tensor_bytes=400816128,position_bytes=4175168,reserve_bytes=67108864,estimated_with_reserve_bytes=472100160))
    path=tmp_path/'design.json';w.write_new(path,design)
    output=tmp_path/'child';output.mkdir()
    environment=dict(os.environ,NVIDIA_TF32_OVERRIDE='0',ROTARY_PROBE_CHILD_POLICY='high',CUDA_VISIBLE_DEVICES='0,1')
    result=subprocess.run([sys.executable,str(Path(w.__file__)),'--design',str(path),'--output',str(output),'--child-policy','high'],env=environment,capture_output=True,text=True)
    assert result.returncode != 0
    receipt=w.read(output/'child-result.json')
    assert receipt['status']=='failed'
    assert 'NVIDIA_TF32_OVERRIDE is present' in receipt['error']
    assert receipt['precision_environment']['NVIDIA_TF32_OVERRIDE']=='0'
    assert not list(output.glob('*.pt'))
