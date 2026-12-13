# Navigation by semantic instructions - results

Default stack (exact collision, L1 band 0.42 m, default Nav2, GT pose + map). Tasks: `config/semnav_<id>.json`,
20 per scene (14 "find an object of class X", 6 "the A next to the B"; ~2/3 Chinese), any valid instance counts.
Memory tiers: GT labels (upper bound) / the dog's own memory built offline from its exploration keyframes
(`outputs/seg_bench/<id>_<pipeline>_memory.json`: m2 = Grounding DINO tiny live pipeline; gdb_sam_split_clip =
Grounding DINO base, split prompts, CLIP verification, SAM2 masks).

**Two success criteria, until the user decides** (`autonav/semantic_nav/evaluate.py`):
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
