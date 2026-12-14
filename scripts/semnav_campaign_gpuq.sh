#!/bin/bash
# Rest of the frozen-procedure campaign, one gpuq job per evaluation run (exclusive), same order and parameters as
# scripts/semnav_campaign.sh. Waits for the run that was already in progress (pid $1) first.
cd "$(dirname "$0")/.."
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 20; done
Q="gpu_queue/gpuq run --vram 18 --exclusive --est 45"
run() { local name=$1; shift; [ -s "outputs/semnav/$name/summary_strict.txt" ] && return; $Q --name "semnav-$name" -- env TIME_LIMIT=300 "$@"; }
for set in "" _set2; do
  for s in 0016_840873 0013_840910; do id=${s#*_}; M=$PWD/outputs/seg_bench/${id}_gdb_sam_split_clip_memory.json
    T=config/semnav_${id}${set}.json
    run ${id}_rep_own${set} TASKS=$T PERCEPTION_FUSION=balanced MEMORY=topic MEMORY_NAME=rep_own${set} MEMORY_INIT=$M scripts/run_semnav_safe.sh $s
    run ${id}_rep_own_explore${set} TASKS=$T PERCEPTION_FUSION=balanced MEMORY=topic MEMORY_NAME=rep_own_explore${set} MEMORY_INIT=$M EXPLORE=1 scripts/run_semnav_safe.sh $s
    run ${id}_rep_cold_safeexplore${set} TASKS=$T PERCEPTION_FUSION=balanced MEMORY=topic MEMORY_NAME=rep_cold_safeexplore${set} EXPLORE=1 SAFE_EXPLORE=1 scripts/run_semnav_safe.sh $s
  done
done
