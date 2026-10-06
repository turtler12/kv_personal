#!/bin/sh
set +e
cd /home/ubuntu/onetriangle-qwen-generalization-20261004 || exit 97
HF_HOME=/dev/shm/onetriangle-qwen-cache /home/ubuntu/cross-family-scale72-20261003/runtime-v2/bin/python demos/onetriangle-transfer/musique_probe.py --phase native --base-url http://127.0.0.1:8776 --selection results/onetriangle-qwen-generalization-20261004/data/musique-selection.json --selection-receipt results/onetriangle-qwen-generalization-20261004/data/musique-selection-receipt.json --output results/onetriangle-qwen-generalization-20261004/musique-native-baseline-remote-v1.json > results/onetriangle-qwen-generalization-20261004/runtime/musique-native-remote-v1.stdout.log 2> results/onetriangle-qwen-generalization-20261004/runtime/musique-native-remote-v1.stderr.log
code=$?
echo "$code" > results/onetriangle-qwen-generalization-20261004/runtime/musique-native-remote-v1.exit-code
exit "$code"
