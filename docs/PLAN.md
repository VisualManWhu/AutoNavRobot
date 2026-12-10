# Robot-dog simulation: navigation roadmap

Status of the earlier milestones (M0 env + walking, M1 ROS 2 bridge, M2 open-vocab detection + 3D spatial memory,
M3 Nav2 object search, PointNav benchmark with GT pose + GT map): see `docs/m2/`, `docs/m3/RESULTS.md`,
`docs/pointnav/RESULTS.md`. PointNav baseline: 44/63 (70%); spacious scene 100%, cramped apartments 38-71%, failures
almost all at doorways (door 67 in 0016_840873: 0.57 m physical clear width, drawn 0.42 m in occupancy.png; dog
enters at ~42 deg; RPP tracks the plan to 2 cm).

Order agreed with the user (2026-12-10). Each step is measured on the same seeded PointNav episodes against the
previous step; one change at a time.

1. **(current) Doorway ablation + passage perception / alignment skill.**
   Nav2 parameter ablation on 0016_840873 (A inflation 0.15, B 0.30 + gentler decay, C tighter RPP + smaller stop
   zone, D best / door-corrected map) and diagnostics (`docs/pointnav/ablation/`).
   Skill: detect narrow passages from the robot's own range sensors (L1 band, 2D scan, depth), cross-check with
   Grounding DINO "door" on RGB, lock centre / axis / clear width into a passage memory; when the plan crosses one:
   pre-passage pose on the midline facing the normal, fine alignment (yaw + sidestep), straight through with live
   lateral correction; impassable if narrower than body + margin. GT pose, RPP unchanged, geometric safety layer stays.
2. **(next) Updatable navigation costmap / 2D memory.** Prior = dataset occupancy map; corrected live from the L1
   point cloud body-height band (5-50 cm) + depth camera: log-odds + last-seen time per cell, ray clearing. Experience
   layer modelled on EmbodiedAgent `laptop/slam/traverse_grid.py` (github.com/VisualManWhu/EmbodiedAgent): SAFE where
   driven, DANGER where blocked / stuck / fallen, cleared after successful passes. Output `nav_msgs/OccupancyGrid`
   to Nav2, persisted to disk. No sensor noise for now; GT pose first.
3. **Semantic cost layer** (open-vocab segmentation projected with depth: glass/mirrors, low clutter, doorways,
   people) merged into the costmap of step 2, linked to the M2 object memory.
4. **Estimated pose instead of GT:** leg odometry (+ IMU) and AMCL on the fixed prior map (corrected map used only for
   navigation, never for localization); shadow mode first (estimate logged next to GT, ATE), then closed loop.
5. **VLM route selection** (slow layer: candidate local trajectories drawn on the image, VLM picks; geometric
   controller + collision monitor execute and guard).
6. **Back to object search** and changing-environment experiments (moved / added / removed objects) on top of the
   spatial memory.
