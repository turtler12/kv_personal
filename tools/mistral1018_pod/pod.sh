#!/bin/bash
# usage: pod.sh 'cmd'   or   pod.sh < script      (address: .rs1018/pod_addr = "<ip> <port>")
read -r IP PORT < "$(dirname "$0")/pod_addr"
O="-o ConnectTimeout=15 -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new"
if [ $# -gt 0 ]; then ssh $O root@$IP -p $PORT -i ~/.ssh/id_ed25519 "$@"
else ssh $O root@$IP -p $PORT -i ~/.ssh/id_ed25519 bash -s; fi
