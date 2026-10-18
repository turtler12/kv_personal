#!/usr/bin/env bash
# fetch the 7 nvidia wheels from download.pytorch.org (same files / sha256 as uv.lock), verify sha, then finish the venv
set -uo pipefail
mkdir -p /root/wheels; cd /root/wheels; rm -f *.whl
for spec in nvidia-cublas-cu12:nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl \
 nvidia-cudnn-cu12:nvidia_cudnn_cu12-9.10.2.21-py3-none-manylinux_2_27_x86_64.whl \
 nvidia-cufft-cu12:nvidia_cufft_cu12-11.3.3.83-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl \
 nvidia-cusolver-cu12:nvidia_cusolver_cu12-11.7.3.90-py3-none-manylinux_2_27_x86_64.whl \
 nvidia-cusparse-cu12:nvidia_cusparse_cu12-12.5.8.93-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl \
 nvidia-cusparselt-cu12:nvidia_cusparselt_cu12-0.7.1-py3-none-manylinux2014_x86_64.whl \
 nvidia-nccl-cu12:nvidia_nccl_cu12-2.27.5-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl; do
  pkg=${spec%%:*}; f=${spec#*:}
  href=$(curl -s https://download.pytorch.org/whl/$pkg/ | grep -o "href=\"[^\"]*$f[^\"]*\"" | head -1 | sed 's/href="//; s/"$//')
  url=${href%%#*}; case $url in http*) ;; *) url=https://download.pytorch.org$url;; esac
  want=$(grep -o "$f\", hash = \"sha256:[0-9a-f]*" /opt/kv_cache/research/kv-transfer/uv.lock | head -1 | sed 's/.*sha256://')
  curl -s -o "$f" "$url"
  got=$(sha256sum "$f" | cut -d" " -f1)
  echo "$f $( [ "$got" = "$want" ] && echo SHA_OK || echo SHA_BAD got=$got want=$want )"
done
