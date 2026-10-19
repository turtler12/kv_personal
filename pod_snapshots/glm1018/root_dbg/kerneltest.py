import sys, torch
from transformers.integrations import finegrained_fp8 as f8
M = int(sys.argv[1]); N, K = 28672, 512
dev = "cuda:0"
w = (torch.randn(N, K, device=dev) * 0.1).to(torch.float8_e4m3fn)
s = torch.rand(N // 128, K // 128, device=dev) * 0.01 + 0.001
x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
y = f8.fp8_linear(x, w, s, [128, 128])
torch.cuda.synchronize()
ref_last = (x[-4:].float() @ (w.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)).T)
print("M", M, "M*N", M * N, ">2^31" if M * N >= 2**31 else "<2^31", "last-rows rel err", float((y[-4:].float() - ref_last).norm() / ref_last.norm()), flush=True)
