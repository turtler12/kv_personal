#!/bin/bash
# Fast DeltaNet kernels for Qwen3.5 / Qwen3.8 (fla 0.5.2 + tilelang 0.1.12 for its Hopper backward), --no-deps on top
# of the locked venv: torch / Triton stay as locked. Wheels: durable copy first, else their URLs; every sha256 checked.
#   bash scripts/venv/install_deltanet.sh <venv python>
set -euo pipefail
PY=$1
DUR="${KVT_DURABLE:-/workspace/kvt}/envs/wheels-deltanet"
TMP="${KVT_HOT:-/root/kvt}/_hot/wheels-deltanet"
mkdir -p "$TMP"
while read -r SHA URL; do
  W=$(basename "$URL")
  if [ ! -s "$TMP/$W" ] || ! echo "$SHA  $TMP/$W" | sha256sum -c - > /dev/null 2>&1; then
    timeout 300 cp "$DUR/$W" "$TMP/$W" 2> /dev/null || curl -sfL --max-time 600 -o "$TMP/$W" "$URL"
  fi
  echo "$SHA  $TMP/$W" | sha256sum -c - > /dev/null || { echo "install_deltanet: sha256 mismatch: $W" >&2; exit 1; }
done << 'EOF'
dcf405d81f5426393b59037097aa700d0f4a841465d5028d5aa543f4502f2400 https://files.pythonhosted.org/packages/90/d2/2070e3cf2148c5cce99ca4876633c4b7b89ec085323600bd3d47aeacd306/flash_linear_attention-0.5.2-py3-none-any.whl
5e830c85bad3d0d34677f98ac7074d08687a3756f0f0499d95ceb96eb6920761 https://files.pythonhosted.org/packages/2d/ed/dfe19c4da779957eb6a42a26812f9b4e2280bf757a17a71933ff59ffcb98/fla_core-0.5.2-py3-none-any.whl
919387eb55330f5757c6bea9165c5ff5cfe63a642682ea788a6d472576d81737 https://files.pythonhosted.org/packages/87/62/9773de14fe6c45c23649e98b83231fffd7b9892b6cf863251dc2afa73643/einops-0.8.1-py3-none-any.whl
9acb47f6afd73f60dc1df93bb801b472f05ff42fa6c84167d25cb206be1fbf4a https://files.pythonhosted.org/packages/88/39/799be3f2f0f38cc727ee3b4f1445fe6d5e4133064ec2e4115069418a5bb6/cloudpickle-3.1.2-py3-none-any.whl
506b7a7c7d89790340b99bac53be5a292237d71d4ac9f1ef1ac5ad98cdcc30c1 https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
bbeb5573cbe2544a51a5c9a6cc737c5e3b5c2d95411caa3687fd9b08eb9d5f97 https://files.pythonhosted.org/packages/d1/53/f281a0bd9ee7e03d6a97828fc0e443321ed26ea2b0bd74bf9f1d9451d30f/tilelang-0.1.12-cp38-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
78aa1857b04a2ea718317041ab3f01288b3d496e6036eb1b99ebdc9da0fdaef5 https://files.pythonhosted.org/packages/36/99/2848df4e8ed5bf51df1d286d1718510584fa61e88adbc9c5b23d71b38f7c/apache_tvm_ffi-0.1.11-cp312-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
3b4a480aa8fd54a1805b8ac10f3f91763926a74f73c0c364c10f9231854f4170 https://files.pythonhosted.org/packages/c7/f9/7d76c1eae866f5d4636401b31b6d6dd90e4b4ced1fa7cfdfcca9c60e4bd3/ml_dtypes-0.6.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
e6f9da4bb9af70e27facc777458be62e10dbbbddda7672d16138db0553c5a524 https://files.pythonhosted.org/packages/e2/79/a914539b4785f3e44f891aa012a886edb8bc10fe081c440981c57543ce21/torch_c_dlpack_ext-0.1.5-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl
7e103a6f203f505b8b8b8e5c931cc407c95b61556512d4921c1ddc0b3f41b08e https://files.pythonhosted.org/packages/21/c9/bb51a96af0091324c81b803f16c49f719f9f6ea0b0bb52200f5c97ec4892/z3_solver-4.15.4.0-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
EOF
UV_CACHE_DIR="$TMP/uv-cache" uv pip install --python "$PY" --no-deps --no-index "$TMP"/*.whl > /dev/null
rm -rf "$TMP/uv-cache"
"$PY" -c "import fla, tilelang, causal_conv1d; print('deltanet: fla', fla.__version__, 'tilelang', tilelang.__version__)"
