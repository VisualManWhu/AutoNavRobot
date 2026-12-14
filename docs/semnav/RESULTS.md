# Navigation by semantic instructions - results

Default stack (exact collision, L1 band 0.42 m, default Nav2, GT pose + map). Tasks: `config/semnav_<id>.json`,
20 per scene (14 "find an object of class X", 6 "the A next to the B"; ~2/3 Chinese), any valid instance counts.
Memory tiers: GT labels (upper bound) / the dog's own memory built offline from its exploration keyframes
(`outputs/seg_bench/<id>_<pipeline>_memory.json`: m2 = Grounding DINO tiny live pipeline; gdb_sam_split_clip =
Grounding DINO base, split prompts, CLIP verification, SAM2 masks).

**Official success criterion since 2026-12-13 (user decision): "report"** - the dog stops within 2 m of a valid target
(horizontal distance to the nearest point of its footprint) and reports where the target is relative to itself;
reported direction error < 30 deg and distance error < 30 cm against the GT object (nearest footprint point), within
the time limit. Centre-based errors and line of sight are logged as notes only. Runs from before the report was
logged are re-scored with the report rebuilt from the remembered object and the final pose.
*Earlier criteria (history):* relaxed = 1 m / raised objects 1.3 m without 2D line of sight; strict = 1 m + line of
sight for every object.
(`autonav/semantic_nav/evaluate.py`, `--strict`):
- *strict*: stopped <= 1.0 m from the target footprint, facing it (<= 45 deg), 2D line of sight on the GT map, in time;
- *relaxed*: as strict, but raised objects (bottom > 0.6 m: ceiling lamps, wall TV) count within 1.3 m and skip the
  2D line-of-sight test (the 2D map draws the furniture under them as walls).

| scene | memory | strict | relaxed | false claims (strict / relaxed) |
|---|---|---|---|---|
| 0016 | GT labels (run 1) | 10/20 | 15/20 | 8/18 / 4/18 |
| 0016 | GT labels (viewpoint 0.45 m first) | 10/20 | 15/20 | 9/19 / 4/19 |
| 0016 | own, m2 | 4/20 | 5/20 | 12/16 / 11/16 |
| 0016 | own, gdb_sam_split_clip | 10/20 | 12/20 | 4/14 / 2/14 |
| 0013 | GT labels | 16/20 | 16/20 | 4/20 / 4/20 |
| 0013 | own, m2 | 6/20 | 6/20 | 11/17 / 11/17 |
| 0013 | own, gdb_sam_split_clip | 9/20 | 9/20 | 0/9 / 0/9 |

The 0016 GT-label rise from 10/20 to 15/20 is entirely the relaxed criterion (same runs), not a runner change.
With its own memory the dog fails by going to wrong objects (m2: low precision) or by not having the object in memory
(gdb_sam_split_clip: low recall).

## Exploration when the memory has no answer (2026-12-13)

Live memory from the perception node (Grounding DINO base + split prompts + CLIP + SAM2, relaxed fusion: confirm
after 2 observations from 1 view, prune after 20 misses, no demotion / expiry); when no usable candidate: go to the
reachable spot with the most unseen area (camera coverage, 90 deg / 3.5 m) per metre, spin, query again.
Time limit 300 s (the rows above: 150 s). Cold start = empty memory at task 0, accumulating over the 20 tasks.

| scene | memory | relaxed | strict | false claims (relaxed) | falls |
|---|---|---|---|---|---|
| 0016 | cold start + exploration | 14/20 | 10/20 | 3/17 | 8 |
| 0016 | own pre-built (precise) + exploration | 14/20 | 11/20 | 3/17 | 0 |
| 0013 | cold start + exploration | 9/20 | 9/20 | 9/18 | 1 |
| 0013 | own pre-built (precise) + exploration | 8/20 | 7/20 | 9/17 | 0 |

0016: exploration lifts the own-memory tier from 12/20 to 14/20 and a cold start reaches the same. 0013: no gain -
the relaxed live fusion lets false detections into the memory (false claims 0/9 -> 9/17). The cold-start falls in
0016 come from spinning in tight exploration spots (`--safe_explore` added, not yet evaluated).

## Upper bound with GT-label memory, official "report" criterion (2026-12-13)

New procedure: stop at any easy spot within reach (arrive <= 1.8 m of the footprint), report direction / distance;
no forced facing, no line-of-sight requirement. Time limit 300 s.

| scene | success | within 150 s | mean time | false claims | falls | stop distance to target | report error (median / max) |
|---|---|---|---|---|---|---|---|
| 0016 | **20/20** | 20 | 27 s | 0 | 0 | 0.38-1.42 m | 0 deg / 26 deg, 0 cm / 16 cm |
| 0013 | **20/20** | 20 | 43 s | 0 | 0 | 0.63-1.47 m | 0 deg / 2 deg, 0 cm / 23 cm |

History of the GT-label tier (same 20 tasks): 150 s, first runner: 10-15/20 (0016), 16/20 (0013) -> path-ranked
candidates, edge-based viewpoints, line of sight, per-candidate drive budget (1 m criterion): 18/20, 20/20 -> report
criterion with the relaxed stopping rule: 20/20, 20/20. With perfect object knowledge the navigation side of
semantic-instruction navigation is solved on both apartments; what remains is the dog's own memory.

## Own-memory campaign, official report criterion (2026-12-14)

Frozen procedure, both task sets (orig + set2), both scenes; 20 tasks per run; `python3 scripts/semnav_report.py`
regenerates the table (`docs/semnav/campaign_report.json`). Full report: `docs/semnav/report_2026-12-14.html`.

| config | 0016 orig | 0013 orig | 0016 set2 | 0013 set2 | pooled | false claims | not found | report err | nav |
|---|---|---|---|---|---|---|---|---|---|
| GT labels (upper bound) | 20 | 20 | 20 | 20 | 80/80 | 0 | 0 | 0 | 0 |
| own memory, pre-built | 9 | 9 | 9 | 9 | 36/80 | 15 | 19 | 10 | 0 |
| pre-built + explore | 9 | 11 | 9 | 7 | 36/80 | 23 | 13 | 8 | 0 |
| cold start + safe explore | 8 | 9 | 10 | 10 | 37/80 | 18 | 16 | 8 | 1 |

All successes within 150 s. Correct-target report errors (pooled): median 1.4–2.7 deg / 5–6 cm, p90 20–40 deg / 36–38 cm.
Per class (3 own configs pooled, object tasks): chair 22/24, cabinet 15/24, plant 10/24 (14 wrong target), lamp 8/24
(8 wrong, 8 report error), table 6/18, TV 0/12 and toilet 0/12 (never in memory). Exploration adds false claims
without adding successes; cold start + safe explore matches pre-built memory with 0 falls.
