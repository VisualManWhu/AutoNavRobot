# M3 status (2026-12-10)

Pipeline works end to end (`scripts/run_m3.sh 0016_840873`): Isaac Sim bridge -> slam_toolbox (online map from
/scan, GT odometry) -> Nav2 (costmaps from the SLAM map, /scan and /scan_l1, Regulated Pure Pursuit) -> frontier
exploration -> perception + 3D memory -> object search (zh/en query -> memory -> Nav2 viewpoint -> re-detection).

Fixed on the way (several affected M1/M2 too):
- /scan rays did not follow the body yaw -> spiral maps (scan now binned from hit points, see scan_fixed_vs_gt.png)
- lidar origin: RayCaster.data.pos_w is the body origin, the 0.28 m mount offset was missing
- slam_toolbox scan matching rotated the map by 87 deg -> off (odometry is ground truth)
- RPP rotate-to-heading never started: accel limited relative to the measured yaw rate + the legged policy ignores
  tiny commands -> deadlock at wz = 0.06 rad/s
- odom had two parents (map from SLAM, world from the bridge) -> world is now a child of odom
- scans paused while the robot is fallen (they painted the floor into the costmaps)

Open problem: the dog gets physically wedged (head inside plants / curtains / door frames, legs under furniture);
Nav2 then reports "failed to make progress" and never recovers. 840873, last run: 8 frontier goals, 0 reached,
13.6 m travelled, 34/64 GT objects seen (M2 room tour: 47/64); object search 0/2 before the run was stopped.
