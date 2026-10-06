#!/bin/sh
set +e
research/kv-transfer/.venv/bin/python demos/onetriangle-transfer/musique_probe.py --phase native --base-url http://127.0.0.1:8776 --selection results/onetriangle-qwen-generalization-20261004/data/musique-selection.json --selection-receipt results/onetriangle-qwen-generalization-20261004/data/musique-selection-receipt.json --output results/onetriangle-qwen-generalization-20261004/musique-native-baseline.json > results/onetriangle-qwen-generalization-20261004/runtime/musique-native.stdout.log 2> results/onetriangle-qwen-generalization-20261004/runtime/musique-native.stderr.log
code=$?
echo "$code" > results/onetriangle-qwen-generalization-20261004/runtime/musique-native.exit-code
exit "$code"
