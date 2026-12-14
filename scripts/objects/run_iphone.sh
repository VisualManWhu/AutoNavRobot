#!/bin/bash
# New method (O3d, O3n) on the iPhone scenes. GPU steps go through the workstation queue (gpu_queue/gpuq):
# SAM 3 one job per scene (heavy, ~10 GB, <= 25 min), Qwen3-VL naming one short job per scene (heavy, ~18 GB, ~1 min);
# the CPU part of a scene runs as soon as its masks exist, while the next scene's SAM 3 job waits / runs.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
P=.venv/bin/python
VP=$HOME/Recon3D/server/vision/.venv/bin/python
Q=/home/admine/AutoNavRobot/gpu_queue/gpuq
cpu_part() {
  s=$1
  $P -m autonav.objects.scene --scene $s
  $P -m autonav.objects.l0 --scene $s
  $P -m autonav.objects.o1 --scene $s --no_vlm --depth_layer --out outputs/objects/$s/o1n_dl
  $P -m autonav.objects.o2 --scene $s --l1 o1n_dl --depth_layer --out outputs/objects/$s/o3d
  $Q run --name objects-vlm-$s --vram 18 --est 3 -- $P -m autonav.objects.namer --scene $s --src o3d --out o3n
  echo "[done] $s"
}
for s in ${@:-i2103 i1811 ib95}; do
  D=outputs/objects/iphone/$s
  $Q run --name objects-sam3-$s --vram 10 --est 25 -- $VP -m autonav.semantic.sam3_masks --kf $D/kf --out $D/sam3
  cpu_part $s > outputs/objects/logs/iphone_cpu_$s.log 2>&1 &
done
wait
echo "[all done]"
