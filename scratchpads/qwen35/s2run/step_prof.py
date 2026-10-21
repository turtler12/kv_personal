"""Q35-S2RUN: torch.profiler of one eager decode step of the 4B hybrid state (w rows at 4k tokens)."""
import sys, time
import torch
from kvt.config.schema import SpeedConfig
from kvt.models import registry
from kvt.models.base import Placement
from kvt.models import fuse as mfuse

w = int(sys.argv[1]) if len(sys.argv) > 1 else 32
a = registry.load(registry.model_spec("qwen3.5-4b"), Placement(("cuda:0",)), speed=SpeedConfig())
st = a.new_decode_state(w, 5200)
ids = torch.zeros(w, dtype=torch.long); act = torch.ones(w, dtype=torch.bool)
def one():
    st._len[:w] = 4096
    with mfuse.eager():
        st.step(ids, act)
for _ in range(3): one()
torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, with_stack=True) as prof:
    for _ in range(5): one()
    torch.cuda.synchronize()
print(prof.key_averages(group_by_input_shape=True).table(sort_by="cuda_time_total", row_limit=12, max_name_column_width=40, max_shapes_column_width=120))
print(prof.key_averages(group_by_stack_n=6).table(sort_by="cuda_time_total", row_limit=6, max_name_column_width=40, max_src_column_width=300))
