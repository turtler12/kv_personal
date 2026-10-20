#!/usr/bin/env bash
# Stage-1-only rungs (e.g. NUS="2"): solve the base from the saved moments (no new capture), then its stage-1
# validation = the stage-2 code's step -1 held-out KL on the same 100 held-out rows as the full arms
# (tools/stage2_on_base.py, killed once that line is printed; no training).
set -euo pipefail
source /opt/kv_cache/tools/nu_sweep_1019/env.sh
NUS=${NUS:-2}
S1=${S1:-/dev/shm/nu_s1}
TAG=${TAG:-6553600}
log() { echo "[s1only $(date -u +%H:%M:%S)] $*"; }
RUNGS=$(for n in $NUS; do printf 'k%s,' $n; done); RUNGS=${RUNGS%,}
log "solve $RUNGS from $S1/moments_$TAG.pt"
$PY tools/why_scale.py solve --moments $S1/moments_$TAG.pt --rungs $RUNGS --out $S1 --tag $TAG > $NU/logs/s1only_solve.log 2>&1
for n in $NUS; do
  cp $S1/base_${TAG}_k$n.safetensors $NU/s1/
  f=$NU/logs/s1only_n$n.log
  setsid $PY tools/stage2_on_base.py --run-config $RC --base-file $NU/s1/base_${TAG}_k$n.safetensors --k $n \
      --name s1only_n$n --out $NU/maps_s1only > $f 2>&1 &
  pid=$!
  until grep -q "base (step -1) heldout KL=" $f || ! kill -0 $pid 2>/dev/null; do sleep 10; done
  kill -TERM -- -$pid 2>/dev/null || true
  log "nu $n: $(grep -oE "base \(step -1\) heldout KL=[0-9.]+" $f || echo "NO BASE LINE (see $f)")"
done
log "S1ONLY_DONE"
