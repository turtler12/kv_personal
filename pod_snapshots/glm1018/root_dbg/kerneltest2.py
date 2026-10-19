import sys, torch
sys.path.insert(0, "/opt/kv_cache")
from transformers.integrations import finegrained_fp8 as f8
orig = f8.fp8_linear
M = int(sys.argv[1]); N, K = 28672, 512; dev = "cuda:0"
w = (torch.randn(N, K, device=dev) * 0.1).to(torch.float8_e4m3fn)
s = torch.rand(N // 128, K // 128, device=dev) * 0.01 + 0.001
x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
ref = orig(x[:70000], w, s, [128, 128])
import kvt.glm5 as g; g.install_fp8_row_chunking()
y = f8.fp8_linear(x, w, s, [128, 128]); torch.cuda.synchronize()
print("M", M, "chunked OK; first 70000 rows bitwise equal to one call:", bool(torch.equal(y[:70000], ref)), flush=True)
