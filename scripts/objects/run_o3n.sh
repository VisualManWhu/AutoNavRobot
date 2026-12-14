#!/bin/bash
# O3n (VLM category check on O3d) for the four datasets, VLM staggered with the dog simulations
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
P=.venv/bin/python
scripts/objects/wait_sim_gap.sh
for s in 0016h 0013h 0016 0013; do
  $P -m autonav.objects.namer --scene $s --src o3d --out o3n
  for m in o3d o3n; do $P -m autonav.objects.eval_obj --scene $s --objects outputs/objects/$s/$m/objects.json --name $m > /dev/null; done
done
$P -m autonav.objects.summary --scenes 0016h 0013h 0016 0013 --methods s2 o3 o3d o3n --out outputs/objects/summary_o3n.md > /dev/null
