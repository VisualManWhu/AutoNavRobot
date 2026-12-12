#!/bin/bash
# wait until no other heavy GPU jobs run (recon3d eval_scene) and GPU utilisation stays < 20 % for 2 min
while true; do
  busy=0
  pgrep -f "scripts/eval_scene.py" >/dev/null && busy=1
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
  [ "${u:-100}" -ge 20 ] && busy=1
  if [ $busy = 0 ]; then n=$((${n:-0}+1)); [ $n -ge 4 ] && exit 0; else n=0; fi
  sleep 30
done
