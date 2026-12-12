#!/bin/bash
# S2 + 3D evaluation + evidence cards for one scene: scripts/run_s2.sh <id> <igs> <kf run>
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
id=$1; igs=$2; run=$3
P=.venv/bin/python
$P -m autonav.semantic.instances3d --kf outputs/pointnav/$run/kf --sam3 outputs/semantic/$id/sam3 --out outputs/semantic/$id/s2 &&
$P -m autonav.semantic.eval3d --objects outputs/semantic/$id/s2/objects.json --kf outputs/pointnav/$run/kf --labels data/InteriorGS/$igs/labels.json &&
$P -m autonav.semantic.evidence_cards --objects outputs/semantic/$id/s2/objects.json --kf outputs/pointnav/$run/kf --sam3 outputs/semantic/$id/sam3 --labels data/InteriorGS/$igs/labels.json --out outputs/semantic/$id/cards --title "$igs object evidence cards (S2)"
