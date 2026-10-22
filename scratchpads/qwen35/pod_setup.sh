#!/bin/bash
# Qwen3.5 mapper pod (branch qwen35-mapper): venv from the /workspace env artifact (read-only) into /root/kvc/.venv,
# flash-linear-attention + causal-conv1d for the fast Gated DeltaNet kernels (branch-only, not in uv.lock), pinned Qwen3.5
# weights in /dev/shm.
set -uo pipefail
say() { echo "$(date -u +%FT%TZ) $*"; }
cd /root/kvc || exit 1
export KVT_DURABLE=/workspace/kvt
bash scripts/venv/restore_env.sh /root/kvc /root/kvc/.venv
UV_PROJECT_ENVIRONMENT=/root/kvc/.venv UV_CACHE_DIR=/root/uv-cache UV_LINK_MODE=copy uv sync --locked --extra scorers || { say "uv sync failed"; exit 1; }
UV_CACHE_DIR=/root/uv-cache uv pip install --python /root/kvc/.venv/bin/python "flash-linear-attention==0.5.2" 2>&1 | tail -3
# causal-conv1d: the fused DeltaNet conv kernel (else transformers falls back to a slow torch conv). Prebuilt wheel for
# torch 2.9 / cu12 / cxx11 ABI / cp312 / x86_64 from the GitHub release (PyPI has only an sdist), sha256-pinned.
CC1D=causal_conv1d-1.7.0+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
curl -sL --max-time 600 -o "/root/$CC1D" "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/$CC1D"
echo "506b7a7c7d89790340b99bac53be5a292237d71d4ac9f1ef1ac5ad98cdcc30c1  /root/$CC1D" | sha256sum -c - || { say "causal-conv1d wheel sha mismatch"; exit 1; }
UV_CACHE_DIR=/root/uv-cache uv pip install --python /root/kvc/.venv/bin/python --no-deps "/root/$CC1D" 2>&1 | tail -2
# tilelang (stage 2 on Hopper): fla 0.5.2 refuses its gated chunk BACKWARD on sm90 with 3.4 <= Triton < 3.7.1 (fla
# #640; torch 2.9.1 pins Triton 3.5.1) unless tilelang is importable and an nvcc exists, then fla routes that one
# backward kernel (chunk_bwd_dqkwg) through tilelang; forwards are unchanged. Decision 2026-10-21 (Q35-TRAIN): measured
# on H100 vs transformers' torch reference: rms error ratios o/S/grads 2e-3..5e-3 (bf16), 10x faster than the reference
# at an 8k prefix (scratchpads/qwen35/train/s2_bench.py). Pins: tilelang 0.1.12 (the release fla 0.5.2 shipped against)
# + its deps not already in the venv, --no-deps so torch / triton stay untouched. Wheels are fetched from PyPI's CDN
# (slow from RunPod: ~80 MB); pre-stage them in /root/wheels-q35 (e.g. rsync from the lead VM) to skip the download.
command -v nvcc >/dev/null || [ -x /usr/local/cuda/bin/nvcc ] || { say "no nvcc: tilelang cannot JIT, stage 2 falls back to the torch reference"; }
mkdir -p /root/wheels-q35
while read -r SHA URL; do
  F=/root/wheels-q35/$(basename "$URL")
  echo "$SHA  $F" | sha256sum -c --status - 2>/dev/null || curl -sL --max-time 1800 -o "$F" "$URL"
  echo "$SHA  $F" | sha256sum -c - || { say "wheel sha mismatch: $F"; exit 1; }
done <<'WHEELS'
bbeb5573cbe2544a51a5c9a6cc737c5e3b5c2d95411caa3687fd9b08eb9d5f97 https://files.pythonhosted.org/packages/d1/53/f281a0bd9ee7e03d6a97828fc0e443321ed26ea2b0bd74bf9f1d9451d30f/tilelang-0.1.12-cp38-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
78aa1857b04a2ea718317041ab3f01288b3d496e6036eb1b99ebdc9da0fdaef5 https://files.pythonhosted.org/packages/36/99/2848df4e8ed5bf51df1d286d1718510584fa61e88adbc9c5b23d71b38f7c/apache_tvm_ffi-0.1.11-cp312-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
7e103a6f203f505b8b8b8e5c931cc407c95b61556512d4921c1ddc0b3f41b08e https://files.pythonhosted.org/packages/21/c9/bb51a96af0091324c81b803f16c49f719f9f6ea0b0bb52200f5c97ec4892/z3_solver-4.15.4.0-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
3b4a480aa8fd54a1805b8ac10f3f91763926a74f73c0c364c10f9231854f4170 https://files.pythonhosted.org/packages/c7/f9/7d76c1eae866f5d4636401b31b6d6dd90e4b4ced1fa7cfdfcca9c60e4bd3/ml_dtypes-0.6.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
e6f9da4bb9af70e27facc777458be62e10dbbbddda7672d16138db0553c5a524 https://files.pythonhosted.org/packages/e2/79/a914539b4785f3e44f891aa012a886edb8bc10fe081c440981c57543ce21/torch_c_dlpack_ext-0.1.5-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl
WHEELS
UV_CACHE_DIR=/root/uv-cache uv pip install --python /root/kvc/.venv/bin/python --no-deps --no-index /root/wheels-q35/*.whl 2>&1 | tail -6
rm -rf /root/uv-cache
.venv/bin/python -c "import torch, transformers, fla, causal_conv1d, tilelang, triton; print('torch', torch.__version__, 'triton', triton.__version__, 'tf', transformers.__version__, 'fla', fla.__version__, 'causal_conv1d', causal_conv1d.__version__, 'tilelang', tilelang.__version__, 'cuda', torch.cuda.is_available())"
# stage-2 kernel gate (GPU): fla's chunk gated delta rule forward + backward vs transformers' torch reference (rms
# error ratios; ~5e-3 expected in bf16; the full gate is tests/models_qwen35/test_qwen35_train.py)
.venv/bin/python - <<'PY' 2>&1 | grep -v TileLang | tail -2
import torch
from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fast
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as f
while isinstance(f, torch.nn.Module) or hasattr(f, "__wrapped__"):   # hub Func module / fallback wrapper -> torch
    f = next(c.cell_contents for c in type(f).forward.__closure__ if callable(c.cell_contents)) \
        if isinstance(f, torch.nn.Module) else f.__wrapped__
g = torch.Generator().manual_seed(0); r = lambda *s: torch.randn(*s, generator=g).cuda()
t, h, d = 1000, 32, 128
xs = [r(1, t, h, d).bfloat16(), r(1, t, h, d).bfloat16(), r(1, t, h, d).bfloat16(), -torch.nn.functional.softplus(r(1, t, h)) * 0.5,
      torch.sigmoid(r(1, t, h)).bfloat16(), r(1, h, d, d) * 0.1]
def run(fn):
    ys = [x.clone().requires_grad_(True) for x in xs]
    o, s = fn(*ys[:3], g=ys[3], beta=ys[4], initial_state=ys[5], output_final_state=True, use_qk_l2norm_in_kernel=True)
    return [o, s, *torch.autograd.grad(o.float().sum() + s.float().pow(2).sum(), ys)]
err = [float((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()) for a, b in zip(run(fast), run(f))]
print("gdr fla vs torch rms ratios (o, S, dq, dk, dv, dg, dbeta, dS0):", [f"{e:.1e}" for e in err], "OK" if max(err) < 2e-2 else "BAD")
PY
say VENV_DONE
# Weights (the pinned revisions of configs/models/qwen3.5-*.toml; hf_cache = "shm" -> /dev/shm/hf-hub). The 2B ladder
# (configs/pipelines/qwen3.5-2b-ladder.toml) adds 2B / 9B / 27B: whole checkpoints (visual + mtp included, HF drops
# them at load) 0.8B 1.8 + 2B 4.6 + 4B 9.3 + 9B 19.3 + 27B 55.6 = ~91 GB of /dev/shm. If /dev/shm has < 110 GB free,
# the 27B's repo dir is a symlink to local disk ($KVT_HOT_DISK, default /root/kvt-q35/weights-disk): same cache path for
# kvt (hf_cache stays "shm", no key moves), bytes on disk.
mkdir -p /dev/shm/hf-hub
SHM_FREE_GB=$(df --output=avail -BG /dev/shm | tail -n 1 | tr -dc 0-9)
R27=/dev/shm/hf-hub/models--Qwen--Qwen3.5-27B
if [ "${SHM_FREE_GB:-0}" -lt 110 ] && [ ! -e "$R27" ]; then
  DISK=${KVT_HOT_DISK:-/root/kvt-q35/weights-disk}
  mkdir -p "$DISK/models--Qwen--Qwen3.5-27B" && ln -s "$DISK/models--Qwen--Qwen3.5-27B" "$R27"
  say "/dev/shm has ${SHM_FREE_GB} GB free: the 27B goes to $DISK (symlinked)"
fi
HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for repo, rev in [("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
                  ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
                  ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
                  ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
                  ("Qwen/Qwen3.5-27B", "fc05daec18b0a78c049392ed2e771dde82bdf654")]:
    print(repo, snapshot_download(repo, revision=rev, cache_dir="/dev/shm/hf-hub"), flush=True)
PY
df -h /dev/shm | tail -n 1
say WEIGHTS_DONE
