#!/bin/bash
# O0 baselines + O1 (and ablations) for the object-centric experiments: scripts/objects/run_o1.sh [scenes...]
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
P=.venv/bin/python
for s in ${@:-0016 0013}; do
  $P -m autonav.objects.convert --scene $s
  $P -m autonav.objects.l0 --scene $s
  $P -m autonav.objects.maskclust --scene $s --out outputs/objects/$s/mc
  $P -m autonav.objects.maskclust --scene $s --out outputs/objects/$s/mc_pl --partial_label
  $P -m autonav.objects.o1 --scene $s --out outputs/objects/$s/o1                       # full O1
  $P -m autonav.objects.o1 --scene $s --grow --out outputs/objects/$s/o1_grow            # with geodesic shape completion
  $P -m autonav.objects.o1 --scene $s --no_vlm --out outputs/objects/$s/o1_novlm        # ambiguous pairs kept apart
  $P -m autonav.objects.o1 --scene $s --vlm_all_merge --out outputs/objects/$s/o1_allmerge  # ambiguous pairs all merged
  for m in s2 m2 mc mc_pl o1 o1_grow o1_novlm o1_allmerge; do
    $P -m autonav.objects.eval_obj --scene $s --objects outputs/objects/$s/$m/objects.json --name $m > /dev/null
  done
  $P -m autonav.objects.cards --scene $s --method o1
done
$P -m autonav.objects.summary --methods s2 m2 mc mc_pl o1 o1_grow o1_novlm o1_allmerge
