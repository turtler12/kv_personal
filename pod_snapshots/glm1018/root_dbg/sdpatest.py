import sys, torch
q_len, T, H = int(sys.argv[1]), int(sys.argv[2]), 64
dev = "cuda:0"
q = torch.randn(1, H, q_len, 256, device=dev, dtype=torch.bfloat16)
k = torch.randn(1, H, T, 256, device=dev, dtype=torch.bfloat16)
v = torch.randn(1, H, T, 256, device=dev, dtype=torch.bfloat16)
m = torch.ones(1, 1, q_len, T, device=dev, dtype=torch.bool).tril(T - q_len)
o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m)
torch.cuda.synchronize()
print("q", q_len, "T", T, "H*q*T", H * q_len * T, ">=2^31" if H * q_len * T >= 2**31 else "<2^31", "OK", float(o.float().abs().mean()), flush=True)
