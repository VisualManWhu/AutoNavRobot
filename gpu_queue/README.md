# gpuq - shared GPU queue (A6000, 48 GB)

All GPU jobs of this project go through `gpu_queue/gpuq`: Isaac Sim navigation / semantic-navigation evaluations,
semantic / segmentation benchmarks, the iPhone-scene segmentation work, Qwen3-VL labelling, ... so that sub-tasks
neither wait on each other needlessly nor fight over the GPU.

```
gpu_queue/gpuq run    --name NAME --vram GB [--class exclusive|heavy|light] [--priority N] [--est MIN] -- CMD...
gpu_queue/gpuq submit (same options) -- CMD...      # detached; prints the log file (gpu_queue/logs/)
gpu_queue/gpuq status
gpu_queue/gpuq cancel JOB_ID
```

* `--vram`: declared peak VRAM in GB (required; be honest - the scheduler trusts it until the job has allocated).
* `--class`
  * `exclusive` - compute-exclusive: Isaac Sim evaluations (PointNav, semantic navigation, door tests ...).
    Never runs alongside `heavy` or other `exclusive` jobs: GPU compute contention lowers the simulator's
    real-time factor (0.66 -> 0.22-0.40 next to SAM 3 batch inference) and changes the results.
  * `heavy` (default) - GPU compute jobs (training, batch inference, SAM 3 / DINO / CLIP benchmarks). Run in
    parallel with each other when VRAM fits.
  * `light` - resident memory that is mostly idle (model servers waiting for requests). May run next to anything
    that fits in VRAM, including exclusive jobs (measured: see below).
* `--priority` higher first (default 0); same priority = first come first served.
* `--est` expected minutes: jobs with est <= 30 min may fill gaps (backfill) while a longer job waits.

## Rules

1. A job starts when its VRAM fits: free = 48 GB - 3 GB safety - nvidia-smi used (counts everything, including
   processes outside gpuq such as the Remy / recon3d services) - declared VRAM of jobs started < 2 min ago.
2. Class compatibility: exclusive alone (light allowed alongside); heavy with heavy; light with anything.
3. Order: priority, then submit time. The head job keeps its VRAM reserved; later jobs may start first only if they
   fit next to that reservation and are short (est <= 30 min), or if the head is blocked by class alone. While an
   exclusive job waits for heavy jobs to drain, no new long heavy job is started.
4. Jobs whose process died are released at once (pid check), as are queued jobs whose client is gone - no dead locks.
5. Long evaluation campaigns are submitted as one job per evaluation run (not one job for the whole campaign), so
   short jobs of other threads can run between runs.

## Examples

```
# one semantic-navigation evaluation run (Isaac Sim + Nav2 + perception node)
gpu_queue/gpuq run --name semnav-0016-own --vram 14 --exclusive --est 40 -- env TIME_LIMIT=300 MEMORY=gt scripts/run_semnav_safe.sh 0016_840873
# a segmentation benchmark
gpu_queue/gpuq submit --name seg-0013-sam3 --vram 10 --est 25 -- ~/Recon3D/server/vision/.venv/bin/python -m autonav.semantic.sam3_masks ...
# a resident VLM server that mostly waits
gpu_queue/gpuq submit --name qwen3vl-server --vram 18 --class light -- python serve_qwen.py
```

## Measured coexistence with the simulator (2026-12-14)

| next to a running Isaac Sim evaluation (Go2 + Nav2 + perception node) | sim real-time factor |
|---|---|
| nothing else | 0.66 (PointNav), 0.57 (semantic navigation incl. its own perception node) |
| idle process holding 8 GB VRAM (= a resident model server between requests) | 0.57 -> 0.57 (no change) |
| SAM 3 batch inference (heavy) | 0.66 -> 0.22 |
| another team's active vision service (heavy) | 0.66 -> 0.40 |

=> VRAM alone does not slow the simulator, GPU compute does: servers that mostly wait are `light`, anything that
computes continuously is `heavy`, simulator evaluations are `exclusive`.

Typical declarations: semantic-navigation run (Isaac Sim ~8 GB + perception node ~6-8 GB) `--vram 18 --exclusive`;
PointNav run `--vram 10 --exclusive`; SAM 3 masks `--vram 10`; Grounding DINO + SAM2 + CLIP benchmark `--vram 10`.

## Processes started outside gpuq

A GPU process started before gpuq existed (or by hand) is invisible to the class rules (its memory is still counted via
nvidia-smi). Register it so the scheduler plans around it until it exits:

    gpu_queue/gpuq adopt PID --vram 18 --exclusive --name semnav-current
