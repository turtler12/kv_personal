R=".venv/bin/python -m torch.distributed.run --standalone"
O=/root/kvt-test/tp-perf7/dot; mkdir -p $O
date -u; uptime
export CUDA_VISIBLE_DEVICES=2,3
for mix in default 0; do
  for burn in 0 4; do
    if [ $mix = 0 ]; then export NCCL_GRAPH_MIXING_SUPPORT=0; fi
    timeout 120 taskset -c 90-93 $R --nproc-per-node 2 tests/tp/nccl_graph_nodes.py --out $O --burn $burn 2>&1 | grep "NODES\|Error"
  done
done
grep -o 'label="[^"]*' $O/graph_r0_mixdefault.dot | head -30
date -u
