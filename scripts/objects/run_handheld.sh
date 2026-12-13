#!/bin/bash
# Hand-held 1.4 m viewpoint data and the same segmentation pipeline: scripts/objects/run_handheld.sh [render] [process]
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
P=.venv/bin/python
VP=$HOME/Recon3D/server/vision/.venv/bin/python
declare -A SID=([0016]=840873 [0013]=840910)
if [[ " $* " == *" render "* ]]; then
  for s in 0016 0013; do
    $P -m autonav.objects.handheld_traj --scene $s
    scripts/objects/wait_sim_gap.sh   # stagger with the other threads' dog simulations
    sg docker -c "scripts/objects/isaac_worktree.sh sim/handheld_render.py --scene ${SID[$s]} --traj outputs/objects/handheld/$s/traj.json --out outputs/objects/handheld/$s"
  done
fi
if [[ " $* " == *" process "* ]]; then
  for s in 0016 0013; do
    H=outputs/objects/handheld/$s
    $VP -m autonav.semantic.sam3_masks --kf $H/kf --out $H/sam3
    $P -m autonav.semantic.instances3d --kf $H/kf --sam3 $H/sam3 --out $H/s2
    $P -m autonav.objects.scene --scene ${s}h
    $P -m autonav.objects.convert --scene ${s}h
    $P -m autonav.objects.l0 --scene ${s}h
    $P -m autonav.objects.maskclust --scene ${s}h --out outputs/objects/${s}h/mc
    $P -m autonav.objects.o1 --scene ${s}h --vlm_debias --out outputs/objects/${s}h/o1d
    $P -m autonav.objects.o2 --scene ${s}h
    $P -m autonav.objects.o1 --scene ${s}h --no_vlm --out outputs/objects/${s}h/o1n
    $P -m autonav.objects.o2 --scene ${s}h --l1 o1n --out outputs/objects/${s}h/o3
    for m in s2 mc o1d o2 o1n o3; do $P -m autonav.objects.eval_obj --scene ${s}h --objects outputs/objects/${s}h/$m/objects.json --name $m > /dev/null; done
  done
  $P -m autonav.objects.summary --scenes 0016 0016h 0013 0013h --methods s2 m2 mc o1d o2 --out outputs/objects/summary_viewpoint.md
fi
