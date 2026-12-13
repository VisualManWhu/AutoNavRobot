# Robot-dog simulation: navigation roadmap

Status of the earlier milestones (M0 env + walking, M1 ROS 2 bridge, M2 open-vocab detection + 3D spatial memory,
M3 Nav2 object search, PointNav benchmark with GT pose + GT map): see `docs/m2/`, `docs/m3/RESULTS.md`,
`docs/pointnav/RESULTS.md`. PointNav baseline: 44/63 (70%); spacious scene 100%, cramped apartments 38-71%, failures
almost all at doorways (door 67 in 0016_840873: 0.57 m physical clear width, drawn 0.42 m in occupancy.png; dog
enters at ~42 deg; RPP tracks the plan to 2 cm).

**Default simulation / navigation configuration (since 2026-12-12)**: exact triangle collision
(`data/scenes_usda/<id>_exactcol.usda`, bridge default; `--convex_collision` for the old one), `/scan_l1` = L1 points
0.06-0.42 m above the floor (the dog's height; `--l1_band_max`), default Nav2 (`config/nav2/nav2_params.yaml`), GT
pose + GT map. The passage skill (`autonav/ros/door_guide_runner.py`) is OFF by default (kept for genuinely narrow
doors); the nav memory map (`autonav/ros/nav_memory_node.py`) is not used for navigation by default - it is kept for
the changing-environment experiments. 0016_840873 PointNav: 19/21, SPL 0.83 (was 8/21 with the old setup).

Order agreed with the user (2026-12-10). Each step is measured on the same seeded PointNav episodes against the
previous step; one change at a time.

1. **(done 2026-12-12) Doorway ablation + passage perception / alignment skill.** Result: door 67 was a simulator
   artefact (convex-hull colliders + L1 band above the dog's height); see docs/pointnav/ablation/RESULTS.md.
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
3. **Semantic layer**, in two parts:
   a. **3D semantic segmentation quality first** (the foundation): benchmark the 3D semantic map against the scene
      GT (labels.json instances; cell/voxel-level GT from points inside the GT boxes): per-class precision / recall /
      IoU, vs. viewing distance. M2 baseline (Grounding DINO tiny boxes + depth, multi-view votes): P ~65 %, R ~30-36 %
      of seen objects @1 m. Levers: stronger open-vocab detector / SAM2 masks / CLIP re-scoring, mask-level multi-view
      voxel fusion, distance gating against 3DGS close-range blur, active re-observation.
      Pass bar (agreed): precision >= 85 %, recall of seen objects >= 70 % before 3b. 3a runs in parallel with step 2
      (offline evaluation on the GPU whenever the simulator is idle).
   b. **Semantic cost layer** merged into the costmap of step 2. Costs = class rules as the *initial prior*, overridden
      by *learned experience* (higher priority): traversal outcomes (passed / slowed / stuck / contact / fall) update a
      per-cell experience layer and a per-class trouble rate (Bayesian, weight grows with evidence count); cell
      experience > learned class cost > rule prior. Hard-safety classes (drops, glass) are never lowered by
      experience alone. Semantics only add cost, never delete geometric obstacles.
4. **Estimated pose instead of GT:** leg odometry (+ IMU) and AMCL on the fixed prior map (corrected map used only for
   navigation, never for localization); shadow mode first (estimate logged next to GT, ATE), then closed loop.
5. **VLM route selection** (slow layer: candidate local trajectories drawn on the image, VLM picks; geometric
   controller + collision monitor execute and guard).
5b. **(current) Navigation by semantic instructions**: N1 object search on the default stack; N2 task suites on
   0016 / 0013 (~20 tasks each: object class first, then rooms and relations; Chinese first, English supported), success =
   stopped within 2 m of a matching GT object and reporting its direction / distance relative to the dog with
   errors < 30 deg / < 30 cm (user decision 2026-12-13; earlier: 1 m, raised objects 1.3 m), within the time limit; memory tiers: GT
   labels (upper bound) and the dog's own memory; failure attribution (instruction / wrong target / navigation) and
   the "claimed found but wrong" rate.
6. **Back to object search** and changing-environment experiments (moved / added / removed objects) on top of the
   spatial memory.

## Side issues to revisit later (do not change the plan above)

- **Detecting empty openings (doorways).** An opening has no surface, so it is inferred from what bounds it: the
  current skill finds a short narrow gap between jambs in the range-hit grid along the planned path (shortest chord
  -> axis / width / centre) and uses Grounding DINO "door / doorway / door frame" on RGB only as a label and
  cross-check. Open points for later: frameless openings and archways, half-open / swinging door leaves, openings
  seen only from far or at grazing angles, narrow furniture gaps vs. real doors, a dedicated opening detector
  (semantic segmentation of the "opening" region or a learned passability head) and its precision / recall against
  the labelled doors.
