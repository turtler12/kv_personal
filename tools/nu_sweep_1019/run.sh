#!/usr/bin/env bash
# 1019 nu sweep on the canonical generic recipe (rc-8660e1807241 = G2n8-sup1k); ONE knob: kv_nu in NUS.
#   1. stage 1: ONE streaming moment pass over the run config's exact 200 base train docs (tools/why_scale.py), every
#      nu rung solved from the same moments (uncentered ridge, lambda .01: kvt's ridge_distill stage 1);
#      k8 is compared with the canonical kvt-learn base (reproduction check).
#   2. stage 2: the run config's own DistillConfig unchanged (data, budget, early stop, seed) on each base
#      (tools/stage2_on_base.py); its step-0 held-out KL = the base's held-out KL on the same 100 rows.
#   3. long generic validation (tools/why_round3.py longval, the §10.5 selection metric) of every base and map + the
#      canonical sup1k map, then longsum.
# Resumable step by step (each step skips when its output exists). No evals.
set -euo pipefail
source /opt/kv_cache/tools/nu_sweep_1019/env.sh
NUS=${NUS:-"8 4 12 16"}
RUNGS=$(for n in $NUS; do printf 'k%s,' $n; done); RUNGS=${RUNGS%,}
log() { echo "[nu_sweep $(date -u +%H:%M:%S)] $*"; }

# stage-1 out on /dev/shm: the moments file (31 GB) + its 20 GB save margin do not fit the 50 GB container disk;
# keeping the moments lets more nu rungs be solved later (why_scale.py solve) without a new capture
S1=${S1:-/dev/shm/nu_s1}
if ! ls $NU/s1/base_*_k16.safetensors >/dev/null 2>&1; then
  log "stage 1: rungs $RUNGS -> $S1"
  $PY tools/why_scale.py fit --from-run-config $RC --stride 16 --rungs $RUNGS --out $S1 --keep-moments latest \
      > $NU/logs/s1.log 2>&1
  cp $S1/base_*.safetensors $S1/base_*.json $S1/snapshot_*.json $NU/s1/ 2>/dev/null || cp $S1/base_*.safetensors $NU/s1/
fi
base() { ls $NU/s1/base_*_k$1.safetensors | head -1; }
$PY tools/why_scale.py compare $(base 8) $NU/maps/canon_base_k8.safetensors 2>&1 | tee $NU/logs/s1_k8_vs_canon.txt

s2() {  # one lane: its nus in order (two lanes share the H200: ~40 GB peak each)
  for n in "$@"; do
    [ -s $NU/maps/sup1k_n$n.safetensors ] && continue
    log "stage 2: nu $n"
    $PY tools/stage2_on_base.py --run-config $RC --base-file $(base $n) --k $n --name sup1k_n$n --out $NU/maps \
        > $NU/logs/s2_n$n.log 2>&1 || log "stage 2 nu $n FAILED"
  done
}
s2 ${LANE_A:-8 12} &
sleep 120  # stagger the two model loads
s2 ${LANE_B:-4 16} &
wait
for n in $NUS; do [ -s $NU/maps/sup1k_n$n.safetensors ] || { log "missing stage-2 map nu $n"; exit 1; }; done

ARMS="canon=file:$NU/maps/G2n8sup1k.safetensors"
for n in $NUS; do ARMS="$ARMS b$n=file:$(base $n) m$n=file:$NU/maps/sup1k_n$n.safetensors"; done
log "longval: $ARMS"
KVT_POLICY_STORE=$NU/policy_cont16k $PY tools/why_round3.py longval --cap 16384 --max-len 24576 --tag nu1019 \
    --arms $ARMS > $NU/logs/longval.log 2>&1
$PY tools/why_round3.py longsum --tag nu1019 > $NU/logs/longsum.log 2>&1
log "ALL_DONE"
