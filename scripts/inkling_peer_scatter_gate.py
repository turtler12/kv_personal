"""Eight-GPU direct peer-write byte gate, including replicated and sliced states."""

import argparse
import math
from pathlib import Path

import torch

from kvt_vllm.inkling_peer_scatter import enable_peer_writes, mapper_implementation_digest
from kvt_vllm.inkling_peer_scatter_kernel import scatter
from kvt_vllm.inkling_transfer import atomic_write


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda:4')
    enable_peer_writes(device, range(8))
    records=[]
    for n,width,replica in [(1,128,False),(17,128,False),(8193,128,False),(3,4608,True)]:
        y=torch.arange(n*width*(1 if replica else 8),device=device,dtype=torch.float32).remainder(257).to(torch.bfloat16).reshape(n,-1)
        buffers=[torch.full((n+4,width),-99,dtype=torch.bfloat16,device=f'cuda:{r}') for r in range(8)]
        ptrs=torch.tensor([v.data_ptr() for v in buffers],dtype=torch.int64,device=device)
        with torch.cuda.device(device):
            scatter[(math.ceil(n*width/1024),8)](y,ptrs,rows=n,width=width,world=8,row_offset=2,replica=replica,BLOCK=1024,num_warps=4)
        torch.cuda.synchronize(device)
        for rank,actual in enumerate(buffers):
            expected=y if replica else y[:,rank*width:(rank+1)*width]
            assert torch.equal(actual[2:-2].cpu().view(torch.uint8),expected.cpu().contiguous().view(torch.uint8))
            assert bool((actual[:2]==-99).all()) and bool((actual[-2:]==-99).all())
        records.append(dict(rows=n,width=width,replica=replica,all_eight_ranks_byte_equal=True,untouched_rows_equal=True,status='ok'))
    atomic_write(output/'summary.json',dict(complete=True,records=records,mapper_sha256=mapper_implementation_digest()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
