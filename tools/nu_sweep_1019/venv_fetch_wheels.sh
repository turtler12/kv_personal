#!/usr/bin/env bash
# NOTE (1019): the pytorch-mirror triton-3.5.1 wheel has a DIFFERENT sha than uv.lock (SHA_BAD) -- fetch triton from the
# uv.lock files.pythonhosted.org URL instead (slow, ~0.7 MB/s on this pod, but sha-correct). Then run venv_finish.sh.
# remaining heavy wheels (uv.lock files + sha256), pytorch mirror where it hosts them; then finish the venv and setup
set -uo pipefail
cd /root/wheels
python3 - > /root/nu/wheels2.txt <<"PY"
import tomllib
lock = tomllib.load(open("/opt/kv_cache/research/kv-transfer/uv.lock","rb"))
want = {"nvidia-cuda-nvrtc-cu12","nvidia-curand-cu12","nvidia-nvjitlink-cu12","nvidia-nvshmem-cu12","pyarrow","triton"}
for p in lock["package"]:
    ok = p["name"] in want or (p["name"] == "torch" and p["version"] == "2.9.1+cu128")
    for w in (p.get("wheels", []) if ok else []):
        u = w["url"]
        if ("cp312" in u or "py3-none" in u) and "x86_64" in u and "manylinux" in u:
            print(p["name"], u, w["hash"].split(":")[1])
PY
get() {
  name=$1; url=$2; sha=$3; f=$(basename "${url//%2B/+}")
  if [[ $url == *files.pythonhosted.org* ]]; then
    alt=$(curl -s --max-time 30 https://download.pytorch.org/whl/$name/ | grep -o "href=\"[^\"]*${f//+/%2B}[^\"]*\"" | head -1 | sed "s/href=\"//; s/\"$//; s/#.*//")
    [ -n "$alt" ] && { case $alt in http*) url=$alt;; *) url=https://download.pytorch.org$alt;; esac; }
  fi
  curl -s --retry 3 -o "$f" "$url"
  got=$(sha256sum "$f" | cut -d" " -f1)
  echo "$f $( [ "$got" = "$sha" ] && echo SHA_OK || echo SHA_BAD ) via ${url%%/whl*}${url:0:30}"
}
while read -r n u s; do get "$n" "$u" "$s" & done < /root/nu/wheels2.txt
wait
grep -q SHA_BAD /root/nu/logs/fetch2.log && { echo FETCH2_FAILED; exit 1; }
for p in $(ps -eo pid,args | awk "\$2==\"uv\" && \$3==\"sync\" {print \$1}"); do kill -TERM $p; done
for p in $(ps -eo pid,args | awk "\$2==\"bash\" && \$3==\"/root/nu/fixvenv.sh\" {print \$1}"); do kill -TERM $p; done
sleep 3; rm -rf /root/uv-cache/.tmp*
cd /opt/kv_cache
export UV_PROJECT_ENVIRONMENT=/opt/kv-venv UV_CACHE_DIR=/root/uv-cache UV_LINK_MODE=copy UV_HTTP_TIMEOUT=60
NP=""
for n in nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-cusparselt-cu12 nvidia-nccl-cu12 nvidia-cuda-nvrtc-cu12 nvidia-curand-cu12 nvidia-nvjitlink-cu12 nvidia-nvshmem-cu12 pyarrow torch triton; do NP="$NP --no-install-package $n"; done
uv sync --project research/kv-transfer --locked $NP 2>&1 | tail -5; echo "SYNC_RC=${PIPESTATUS[0]}"
uv pip install --python /opt/kv-venv/bin/python --no-deps /root/wheels/*.whl 2>&1 | tail -5; echo "PIP_RC=${PIPESTATUS[0]}"
/opt/kv-venv/bin/python -c "import torch, pyarrow, transformers; print(\"torch\", torch.__version__, torch.cuda.get_device_name(0)); x=torch.randn(64,64,device=\"cuda\"); print(\"matmul ok\", (x@x).sum().item()!=0)"
rm -rf /root/uv-cache
grep -q "matmul ok True" /root/nu/logs/fetch2.log && bash /opt/kv_cache/tools/nu_sweep_1019/setup.sh > /root/nu/logs/setup.log 2>&1
