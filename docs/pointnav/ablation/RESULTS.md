# Doorway ablation on 0016_840873 (21 seeded PointNav episodes, GT pose, no rescue)

| config | change (only this vs. baseline) | 2-4 m | 4-8 m | >8 m | all | SPL | falls | recov. | episodes through door 67 |
|---|---|---|---|---|---|---|---|---|---|
| baseline | Nav2 default (inflation 0.55, RPP, stop zone) on the dataset GT map | 6/7 | 2/7 | 0/7 | **8/21** | 0.33 | 4 | 97 | 0 |
| A | inflation_radius 0.15 (below the footprint inscribed radius; Nav2 logs an error) | 4/7 | 2/7 | 0/7 | **6/21** | 0.25 | 3 | 102 | 0 |
| B | inflation 0.30, cost_scaling 3.0 | 6/7 | 3/7 | 0/7 | **9/21** | 0.39 | 15 | 99 | 0 |
| C | RPP lookahead 0.4 / min 0.25, rotate_to_heading 0.3 rad, stop zone front/rear 0.37 | 5/7 | 3/7 | 1/7 | **9/21** | 0.35 | 6 | 80 | 0 |
| D | GT map with door openings widened to the collision mesh (door 67: 0.40 -> 0.60 m) | 6/7 | 3/7 | 1/7 | **10/21** | 0.42 | 4 | 84 | 0 |
| X | scene physics with exact triangle collision instead of convexDecomposition | 6/7 | 3/7 | 1/7 | **10/21** | 0.41 | 5 | 90 | 0 |
| G9 | X + passage skill (perceive opening, align, straight through at 0.45 m/s) | 6/7 | 1/7 | 0/7 | **7/21** | 0.30 | 1 | 68 | 1 |
| M | step 2 nav memory map (prior + live L1/scan/depth + experience layer), v1 | 6/7 | 2/7 | 1/7 | **9/21** | 0.38 | 1 | 86 | 0 |
| M2 | nav memory map v2 (prior obstacle interiors locked, boundaries refined live) | 6/7 | 3/7 | 1/7 | **10/21** | 0.43 | 0 | 84 | 0 |

Diagnostics (`diag_840873_*.txt`, from the runs' logs): in every config most stuck events are at door 67
(baseline 76/110); the dog meets it at a median ~40 deg to the passage direction while tracking the Nav2 plan within
2-10 cm; the stopping layer is physical contact (not the collision_monitor) in ~75 % of events. Door 67: labelled
frame 0.90 m, clear width 0.57 m in the collision mesh but 0.42 m in occupancy.png, followed by a 0.7 m long 0.58 m
wide channel; the approach is a sharp turn from a narrow room.

Passage skill (perceive the opening from L1 / scan / depth, align on the midline, go straight): perception works
(door 67 detected as 0.57-0.62 m wide, centre stable to a few cm, RGB "door" hits agree); alignment reaches 1-2 cm /
1-2 deg after fixing command dead zones (the walking policy ignores |v| < ~0.15-0.2 m/s) - but in all smoke tests the
dog stalls or falls once its front is ~0.3 m into the channel, with the collision_monitor quiet. 

**Physical door walk test** (`door_walk_test.txt`; teleported onto the midline in front of the door, constant straight
command, no Nav2): with the dataset's convexDecomposition colliders the dog falls at the door 67 line (tilt 97 deg at
0.3 m/s, 33 deg at 0.5 m/s, flips in reverse; even the 0.68 m door 61 blocks it); with exact triangle colliders it walks
through door 67 at 0.5 m/s upright, and door 61 at 0.3 m/s. => the convex hulls of the door objects close part of the
opening that the ray-cast sensors (exact triangles) see as free: a simulator artefact.
The walking policy also barely moves at <= 0.2 m/s commands (~0.03 m/s) and ignores lateral commands < ~0.2 m/s.

G9 issues: the passage detector also counts geometry 0.45-0.5 m above the floor (an overhanging object in the channel
behind door 67, which the 0.4 m tall dog passes under) -> the channel is measured 0.42 m and declared impassable 22x;
repeated approach failures at a 0.62 m furniture gap cost time. Passes that were attempted mostly worked (5 passed,
4 stuck). M v1 cleared furniture interiors (rays under tables, sparse L1 band) -> fixed by locking prior obstacle
interiors (M2).

## 2026-12-12: door 67 resolved - simulator artefacts, not navigation

| config (0016_840873, 21 episodes, exact collision) | success | SPL | falls | recoveries | door 67 crossed / reached |
|---|---|---|---|---|---|
| X: default Nav2, /scan_l1 band 0.06-0.50 m | 10/21 | 0.41 | 5 | 90 | 0 / 9 |
| GM3: + memory map + passage skill | 10/21 | 0.42 | 4 | 67 | 2 / 9 |
| GM4: GM3 + /scan_l1 band 0.06-0.42 m | 17/21 | 0.71 | 3 | 35 | 8 / 10 |
| **X2: default Nav2 + band 0.06-0.42 m** | **19/21** | **0.83** | **1** | **18** | **11 / 11** |

The open door leaf in the channel behind door 67 hangs 0.45 m above the floor: inside the old 0.50 m L1 band it
stopped the dog through the collision monitor although the 0.4 m tall dog passes under it. With exact collision and
the band at the dog's height the default stack passes door 67 every time; the passage skill and the memory map add
nothing on this benchmark (GM4 < X2). Defaults from now on: exact collision, L1 band 0.42 m, default Nav2 (no
passage skill). The 0040 / 0013 baselines are re-run with the new band.
