#!/usr/bin/env bash
# when fit_32B ends OK: queue the 1.7B->32B map evals (smoke + core on GPU 3, the other 13 on GPU 2)
until grep -q "end fit_32B" /root/rs/q/worker3.log; do sleep 30; done
grep -q "end fit_32B rc=0" /root/rs/q/worker3.log || { echo "fit_32B failed"; exit 1; }
bash /root/rs/map_eval_jobs.sh 32B 3 smoke
bash /root/rs/map_eval_jobs.sh 32B 3 core
bash /root/rs/map_eval_jobs.sh 32B 2 rest
echo "queued $(date -u +%FT%TZ)"
