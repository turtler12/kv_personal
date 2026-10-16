# hedgehog TTFT launch (run on hannah or nipun from ~/kv_cache after git pull)
# 72B sharded on cuda:0,1,2; A + driver on cuda:3
set -e
cd ~/kv_cache && git fetch origin manifold-1015 && git checkout manifold-1015 && git pull
mkdir -p ~/results
KVT_SHARD="q25-72B=cuda:0,1,2" ~/kv-venv/bin/python tools/ttft_bench.py \
  --prefill q25-7B --decode q25-72B --run-config sweeps/1015v_nu4.json \
  --lengths 32768 --anchor-m 0 1024 --reps 10 --warmup 3 --device cuda:3 \
  --out ~/results/ttft-anchor-7b.json
KVT_SHARD="q25-72B=cuda:0,1,2" ~/kv-venv/bin/python tools/ttft_bench.py \
  --prefill q25-14B --decode q25-72B --run-config sweeps/1015v_rank64.json \
  --lengths 32768 --anchor-m 0 1024 --reps 10 --warmup 3 --device cuda:3 \
  --out ~/results/ttft-anchor-14b.json
