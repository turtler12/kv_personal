#!/usr/bin/env bash
# Phase 0: copy shared inputs from /workspace to local disk ONCE (serial; one reader/writer).
set -euo pipefail
source /root/rs_env.sh
L=/workspace/lambda_OT
cpf() { mkdir -p "$(dirname "$2")"; [ -s "$2" ] || { timeout 600 cp "$1" "$2.tmp" && mv "$2.tmp" "$2"; }; echo "ok $2"; }
cpf $L/hf/kvt-raw/domain/generic-mix-v1.jsonl $RS/domain/generic-mix-v1.jsonl
cpf $L/hf/kvt-raw/domain/generic-mix-v1.json $RS/domain/generic-mix-v1.json
cpf $L/kvt/reasoning_corpus/generic-selfstudy-v1.jsonl $RS/selfstudy/generic-selfstudy-v1.jsonl
cpf $L/kvt/reasoning_corpus/generic-selfstudy-v1.meta.json $RS/selfstudy/generic-selfstudy-v1.meta.json
cpf $L/kvt/v2_sup1k/runconfigs/rc-8660e1807241.json $RS/runconfigs/rc-8660e1807241.json
cpf $L/kvt/reason/qmsum/keyfacts_gemini-2.5-flash.json $RS/reason/qmsum/keyfacts_gemini-2.5-flash.json
# existing natives (model-keyed; small files) of the 5 core benches
for b in zebralogic deveval qmsum; do
  for m in 1.7B 4B 8B 32B; do
    s=$L/kvt/reason/$b/native/$m
    [ -d $s ] || continue
    mkdir -p $RS/reason/$b/native/$m
    timeout 900 rsync -rl --no-perms --no-owner --no-group --omit-dir-times $s/ $RS/reason/$b/native/$m/
    echo "ok $b/$m"
  done
done
for m in 1.7B 4B 8B 32B; do
  for f in quality_d50q10_abcd longbench2_28k_abcd; do
    [ -f $L/kvt/cache/native/$m/$f.json ] && cpf $L/kvt/cache/native/$m/$f.json $RS/cache/native/$m/$f.json
  done
done
mkdir -p $RS/mappers $RS/policy_cont $RS/deveval_logs /root/q
touch /root/q/ARTIFACTS_READY
sha256sum $RS/selfstudy/generic-selfstudy-v1.jsonl $RS/domain/generic-mix-v1.jsonl
echo COPY_DONE
