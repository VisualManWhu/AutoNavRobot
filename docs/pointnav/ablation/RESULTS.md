# Doorway ablation on 0016_840873 (21 seeded PointNav episodes, GT pose, no rescue)

| config | change (only this vs. baseline) | 2-4 m | 4-8 m | >8 m | all | SPL | falls | recov. | episodes through door 67 |
|---|---|---|---|---|---|---|---|---|---|
| baseline | Nav2 default (inflation 0.55, RPP, stop zone) on the dataset GT map | 6/7 | 2/7 | 0/7 | **8/21** | 0.33 | 4 | 97 | 0 |
| A | inflation_radius 0.15 (below the footprint inscribed radius; Nav2 logs an error) | 4/7 | 2/7 | 0/7 | **6/21** | 0.25 | 3 | 102 | 0 |
| B | inflation 0.30, cost_scaling 3.0 | 6/7 | 3/7 | 0/7 | **9/21** | 0.39 | 15 | 99 | 0 |
| C | RPP lookahead 0.4 / min 0.25, rotate_to_heading 0.3 rad, stop zone front/rear 0.37 | 5/7 | 3/7 | 1/7 | **9/21** | 0.35 | 6 | 80 | 0 |
| D | GT map with door openings widened to the collision mesh (door 67: 0.40 -> 0.60 m) | 6/7 | 3/7 | 1/7 | **10/21** | 0.42 | 4 | 84 | 0 |
| X | scene physics with exact triangle collision instead of convexDecomposition | 6/7 | 3/7 | 1/7 | **10/21** | 0.41 | 5 | 90 | 0 |

Diagnostics (`diag_840873_*.txt`, from the runs' logs): in every config most stuck events are at door 67
(baseline 76/110); the dog meets it at a median ~40 deg to the passage direction while tracking the Nav2 plan within
2-10 cm; the stopping layer is physical contact (not the collision_monitor) in ~75 % of events. Door 67: labelled
frame 0.90 m, clear width 0.57 m in the collision mesh but 0.42 m in occupancy.png, followed by a 0.7 m long 0.58 m
wide channel; the approach is a sharp turn from a narrow room.

Passage skill (perceive the opening from L1 / scan / depth, align on the midline, go straight): perception works
(door 67 detected as 0.57-0.62 m wide, centre stable to a few cm, RGB "door" hits agree); alignment reaches 1-2 cm /
1-2 deg after fixing command dead zones (the walking policy ignores |v| < ~0.15-0.2 m/s) - but in all smoke tests the
dog stalls or falls once its front is ~0.3 m into the channel, with the collision_monitor quiet. Next: a direct
physical test (teleport aligned in front of door 67, walk straight, no Nav2) to separate locomotion / collision
geometry from navigation.
