#!/bin/sh
set +e
cd /home/ubuntu/onetriangle-qwen-generalization-20261004 || exit 97
HF_HOME=/dev/shm/onetriangle-qwen-cache /home/ubuntu/cross-family-scale72-20261003/runtime-v2/bin/python demos/onetriangle-transfer/musique_no_context.py --base-url http://127.0.0.1:8777 --manifest results/onetriangle-qwen-generalization-20261004/data/musique-no-context-manifest.json --receipt results/onetriangle-qwen-generalization-20261004/data/musique-no-context-receipt.json --output results/onetriangle-qwen-generalization-20261004/musique-no-context-control.json > results/onetriangle-qwen-generalization-20261004/runtime/musique-no-context-control.stdout.log 2> results/onetriangle-qwen-generalization-20261004/runtime/musique-no-context-control.stderr.log
code=$?
echo "$code" > results/onetriangle-qwen-generalization-20261004/runtime/musique-no-context-control.exit-code
exit "$code"
