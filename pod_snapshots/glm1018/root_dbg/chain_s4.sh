#!/bin/bash
until grep -q B3B_RC /root/logs/run_b3.log; do sleep 10; done
while pgrep -f dbg/bisect2.py > /dev/null; do sleep 5; done
bash /root/dbg/run_s4.sh
