source /root/rs/scorer_env.sh; export HF_DATASETS_OFFLINE=1; cd /opt/kv_cache
OUT=${OUT:-/root/m18/plots/1018_mistral_accuracy_core3.png}
timeout 1200 nice -n 10 /opt/kv-venv/bin/python tools/plot_1018_mistral.py --only quality_d50q10 zebralogic_cot deveval \
  --out $OUT --table-md ${OUT%.png}.md --table-json ${OUT%.png}.json $EXTRA \
  --header-line "Map = rc-fdbb2bdf6ef3: KVLingo generic sup1k, kv_nu 16, stage-1 docs <s>-prefixed (base.bos); it beat the nu 8 map rc-f6d4a0544319 (pre-registered: DevEval +.042*, QuALITY tie)." \
  --header-line "Hardware: every bar from 2xB200 (128B over both GPUs, bf16 from FP8); the H200 3B DevEval run (.280) is superseded by the B200 rerun. Long-QA reasoning-on (_think) benches dropped: the 3B answers immediately under reasoning_effort none." 2>&1 | grep -v -i warn | tail -25
