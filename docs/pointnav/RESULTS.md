# Point-goal navigation benchmark (GT pose + GT map)

> **2026-12-11: simulator collision switched to exact triangle meshes** (decision by the user). The dataset's
> convexDecomposition colliders closed parts of door openings that the ray-cast sensors see as free (door walk test,
> `ablation/door_walk_test.txt`). All results below this note used convexDecomposition and are kept as history only;
> the exact-collision reruns are in "Exact-collision baselines" at the end.

Setup: Go2 indoor v2 policy, Nav2 (RPP + collision_monitor + watchdog recovery) on the GT static map
(InteriorGS occupancy corrected with the collision mesh: floorless cells and missed walls -> occupied; map_server,
no SLAM), live /scan + /scan_l1 in the costmaps, GT localization. No rescue teleports (stuck = failure), pose reset
between episodes. 21 seeded episodes per scene (7 per GT shortest-path bin), start/goal with >= 0.35 m clearance on
floored cells. Success = within 0.3 m of the goal; timeout = max(60 s, 6 L / 0.4 m/s).
Time = time to first come within 0.3 m (successful episodes).

| scene | 2-4 m | 4-8 m | >8 m | all | SPL | falls | recoveries |
|---|---|---|---|---|---|---|---|
| 0040_839882 (spacious, shop) | 7/7 | 7/7 | 7/7 | **21/21 (100%)** | 0.99 | 0 | 1 |
| 0013_840910 (apartment) | 7/7 | 5/7 | 3/7 | **15/21 (71%)** | 0.67 | 1 | 40 |
| 0016_840873 (cramped apartment) | 6/7 | 2/7 | 0/7 | **8/21 (38%)** | 0.33 | 4 | 97 |
| total | 20/21 | 14/21 | 10/21 | **44/63 (70%)** | 0.66 | 5 | 138 |

Failure reasons (19 failures, all timeouts - no planner-only failure except 840873 ep 8):
almost all are "stuck in / next to a doorway" - the dog's body jams on a door frame or open door leaf, the watchdog
recovery (back up + rotate) does not get it through, and the time runs out; 3 episodes include a fall at a door.
See `<scene>_summary.txt` and `<scene>_trajectories.png` (green = success, red = failure).

Videos (not in git): `outputs/pointnav/<scene>/clips/` - `success_epXX.mp4`, `failure_epXX.mp4` and
`all_episodes_2x.mp4`, each frame = follow cam | head RGB | nav map (GT map, start, goal, Nav2 global plan,
GT pose arrow, trajectory, episode / time / distance / state).
