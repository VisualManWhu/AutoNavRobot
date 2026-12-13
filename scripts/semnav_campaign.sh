#!/bin/bash
# Frozen-procedure campaign (2026-12-13): GT-label tier on unseen task set 2, then the dog's own memory (balanced live
# fusion) on task sets 1 and 2: pre-built memory without / with exploration, cold start with safe exploration.
cd "$(dirname "$0")/.."
export TIME_LIMIT=300
for s in 0016_840873 0013_840910; do id=${s#*_}
  TASKS=config/semnav_${id}_set2.json MEMORY=gt MEMORY_NAME=gt_report_set2 scripts/run_semnav_safe.sh $s
done
for set in "" _set2; do
  for s in 0016_840873 0013_840910; do id=${s#*_}; M=$PWD/outputs/seg_bench/${id}_gdb_sam_split_clip_memory.json
    export TASKS=config/semnav_${id}${set}.json PERCEPTION_FUSION=balanced MEMORY=topic
    MEMORY_NAME=rep_own${set} MEMORY_INIT=$M scripts/run_semnav_safe.sh $s
    MEMORY_NAME=rep_own_explore${set} MEMORY_INIT=$M EXPLORE=1 scripts/run_semnav_safe.sh $s
    MEMORY_NAME=rep_cold_safeexplore${set} EXPLORE=1 SAFE_EXPLORE=1 scripts/run_semnav_safe.sh $s
    unset TASKS PERCEPTION_FUSION MEMORY
  done
done
