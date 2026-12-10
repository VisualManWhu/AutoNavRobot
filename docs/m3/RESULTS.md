# M3 results (2026-12-10)

All runs: Isaac Sim 5.1, Go2 with the `indoor` v2 policy, Grounding DINO tiny + 3D spatial memory (ground-truth
odometry), 10 queries per scene (`config/search_queries.txt`, zh/en). GT scoring with `autonav/eval/*`.
"rescue" = the bridge's `--rescue` eval aid moved a wedged robot 0.4 m (a person would have to free the real robot).

## Exploration + memory

| scene | method | goals reached | path | GT objects seen | precision @1 m | recall @1 m (seen) | falls + rescues |
|---|---|---|---|---|---|---|---|
| 840873 | M2 room tour (A* on GT map) | 3 / 6 rooms | ~10 m | 47 / 64 | 65 % | 36 % | 0 |
| 840873 | Nav2 round 1 (no watchdog) | 0 / 8 | 13.6 m | 34 / 64 | 58 % | 29 % | wedged at t≈400 s |
| 840873 | Nav2 + watchdog | 0 / 9 | 22.1 m | 44 / 64 | 50 % | 30 % | 0 |
| 840873 | Nav2 + watchdog + rescue | 2 / 32 | 13.5 m | 39 / 64 | 62 % | 26 % | 7 |
| 840873 | option 3: room tour + rescue | — | — | 48 / 64 | 52 % | 29 % | 4 |
| 840910 | M2 room tour | 1 / 7 rooms | ~19 m | 28 / 67 | 80 % | 29 % | 0 |
| 840910 | Nav2 + watchdog | 0 / 16 | 30.1 m | 58 / 67 | 58 % | 24 % | 0 |
| 840910 | Nav2 + watchdog + rescue | 2 / 7 | 19.7 m | 45 / 67 | 61 % | 31 % | 9 |
| 840910 | option 3: room tour + rescue | — | — | 57 / 67 | 55 % | 30 % | 1 |

## Object search (10 queries per scene)

| scene | navigation | GT success | self-reported found | precision of self-report | SPL | mean time |
|---|---|---|---|---|---|---|
| 840873 | Nav2 (round 1) | 0 / 2 (stopped) | 0 | — | 0 | 175 s |
| 840873 | Nav2 + watchdog + rescue | 2 / 10 | 6 / 10 | 33 % | 0.10 | 18 s |
| 840873 | option 3 (room-tour planner) | 4 / 10 | 7 / 10 | 43 % | 0.06 | 57 s |
| 840910 | option 3 (room-tour planner) | 3 / 10 | 7 / 10 | 29 % | 0.01 | 48 s |
| 840910 | Nav2 + watchdog + rescue (candidates incl. TENTATIVE) | 1 / 5 valid (+5 invalid: sim hung after a rescue) | 3 / 5 | 33 % | 0 | 29 s |

Success = the robot stops within 1.0 m of a GT instance of the queried class with it inside the front camera's
+-45 deg FOV. SPL uses the geodesic distance on the GT occupancy map from the query's start pose; queries run back to
back, so a query often starts next to an object already (shortest path 0) - SPL is then degenerate.

## What limits it

1. Locomotion in clutter: the blind (proprioceptive) policy gets wedged between furniture, door leaves and walls.
   v3 (trained among boxes with a contact penalty) tracked commands worse than v2 and was not adopted.
2. Dataset: in 840873 a door is open in the SAGE-3D collision mesh but closed in the InteriorGS annotations /
   occupancy map; the robot repeatedly got wedged in that door leaf.
3. Verification is too lenient (self-report precision 29-43 %): "re-detected a landmark of that class within 1.5 m"
   accepts views where the object is not actually in front of the robot.
4. Detector recall: built-in cabinets / wardrobes and small plants are rarely detected.

## Reliability problems seen in these runs (not yet fixed)

- `--rescue` can put the robot into geometry; one run's physics hung after a rescue (840910 search, t~300 s).
- The containerised Nav2/search node sometimes misses latched /tf_static or /semantic_memory from the host
  (DDS discovery between the root container and the host user), so a query run can start without memory / frames.
  The 840873 rerun with TENTATIVE candidates crashed on this ("world" frame not found); its numbers above are from
  the earlier run that used CONFIRMED candidates only.

## Round 3 (strict verification + start-pose protocol, 2026-12-10)

Changes: unified DDS (UDPv4 everywhere, Nav2 container as host user, /tf_static re-sent every 2 s; 5/5 checks
received the `world` frame and /semantic_memory within 0.1-2.9 s); strict arrival verification
(`autonav/nav/verify.py`); each query starts from a seeded random free pose >= 3 m geodesic from any GT instance of
the class (2 / 1.5 m for crowded classes, skipped if impossible: cabinets in both scenes, lamps in 840910);
GT success = base within 1.0 m (and 1.5 m) of a GT footprint with the object within +-45 deg of the heading.

| scene | navigation | valid queries | GT success @1.0 m | @1.5 m | self-reported | precision of self-report | SPL | mean time | falls + rescues |
|---|---|---|---|---|---|---|---|---|---|
| 840873 | Nav2 + watchdog | 9 | 0 | 0 | 0 | — | 0 | 76 s | 51 |
| 840873 | room-tour A* (GT map) | 9 | 0 | 0 | 1 | 0 % | 0 | 107 s | 15 |
| 840910 | Nav2 + watchdog | 8 | 0 | 2 | 3 | 0 % | 0 | 103 s | 14 |
| 840910 | room-tour A* (GT map) | 8 | 1 | 2 | 5 | 20 % | 0.09 | 41 s | 0 |

Findings:
- With honest starts (>= 3 m away) the dog rarely reaches the object; in 840873 it is rescued 15-51 times per 9
  queries (wedged among furniture / doors). Locomotion + local avoidance is the bottleneck.
- The strict geometric check works, but the detector's class confusions pass it (840910: a side table accepted as a
  chair, a chair as a plant, a sofa as a chair). Next: verify the crop with a stronger model.
- The robot often stops ~1.1 m from the edge of large objects (sofa, bed): success @1.5 m is reported as well.

## b: obstacle-aware locomotion (840873, same 9 start poses, Nav2 + watchdog, strict verification)

| configuration | queries | GT success @1.0 m | self-reported (correct) | SPL | falls | wedged rescues |
|---|---|---|---|---|---|---|
| v2, no stop zone (round 3) | 9 | 0 | 0 | 0 | 24 | 28 |
| v2 + collision_monitor stop zone (L1 /scan_l1 + /scan, ~8 cm) | 9 | 1 | 1 (1) | 0.02 | 15 | 20 |
| indoor_rough (height scan, trained in clutter) + stop zone | 7 (stopped at the 2 h limit) | 0 | 0 | 0 | 46 | 7 |

- The stop zone helps a little (34 vs 52 incidents, first verified correct find).
- The perceptive policy gets wedged much less (7 vs 20) but falls far more (46 in 7 queries): the indoor scan sees
  furniture edges as terrain steps, and 800 iterations in box/clutter terrain did not make it stable around them.
  Not adopted; v2 + stop zone is the current default.
