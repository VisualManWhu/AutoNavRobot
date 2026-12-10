"""Fine-tune the Isaac Lab flat Go2 velocity policy for indoor teleop/navigation.

Why: the pretrained *flat* policy is stable (1-3 deg body tilt) but does not turn in place - its stepping reward
(feet_air_time) is gated on |v_xy| > 0.1, so for pure yaw commands it learned to stand still. The pretrained
*rough* policy turns, but stands with ~12-13 deg body tilt even on a flat plane and gets worse indoors.

Changes vs Isaac-Velocity-Flat-Unitree-Go2-v0:
  - feet_air_time is also active for pure yaw commands (|wz| > 0.1)
  - commands sampled directly as (vx, vy, wz) like a joystick/teleop (no heading command), 25% standing
  - stand-still reward: hold the default joint stance while the command is zero (v1 flipped after ~3 s standing)
  - 30% of envs get pure-rotation commands (vx = vy = 0) so turning in place is actually trained
  - stronger yaw tracking and flat-orientation reward
Starts from the pretrained flat checkpoint.

    sim/run_in_isaaclab.sh sim/train_go2_indoor.py --iterations 600
    v3 (clutter): sim/run_in_isaaclab.sh sim/train_go2_indoor.py --obstacles --init <v2 ckpt> --out .../go2_indoor_v3
"""
import argparse
import builtins
import functools
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--iterations", type=int, default=800)
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--init", default="/workspace/autonav/data/checkpoints/go2_flat/checkpoint.pt")
parser.add_argument("--out", default="/workspace/autonav/data/checkpoints/go2_indoor")
parser.add_argument("--perceptive", action="store_true",
                    help="indoor_rough: start from the rough (height-scan) policy; scan rays start 0.6 m above the base "
                         "like indoors (below ceilings); trained in clutter (implies --obstacles)")
parser.add_argument("--obstacles", action="store_true",
                    help="v3: train among random boxes / low clutter with a body-contact penalty")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
print = functools.partial(builtins.print, flush=True)
simulation_app = AppLauncher(args).app

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2FlatPPORunnerCfg,
    UnitreeGo2RoughPPORunnerCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from rsl_rl.runners import OnPolicyRunner


def feet_air_time_incl_yaw(env, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.norm(cmd[:, :2], dim=1) > 0.1) | (cmd[:, 2].abs() > 0.1)
    return reward * moving


def stand_still_joint_deviation(env, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """|q - q_default| summed over joints, only while the command is ~zero (hold the default stance)."""
    asset = env.scene[asset_cfg.name]
    dev = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    cmd = env.command_manager.get_command(command_name)
    still = (torch.norm(cmd[:, :2], dim=1) < 0.1) & (cmd[:, 2].abs() < 0.1)
    return dev * still


class TurnInPlaceVelocityCommand(UniformVelocityCommand):
    """Uniform (vx, vy, wz) commands; a fraction of envs gets pure yaw commands."""

    rel_turn_envs = 0.3

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        turn = torch.rand(len(env_ids), device=self.device) < self.rel_turn_envs
        ids = env_ids[turn]
        self.vel_command_b[ids, :2] = 0.0
        # make sure pure-turn commands are not tiny
        wz = self.vel_command_b[ids, 2]
        self.vel_command_b[ids, 2] = torch.sign(wz) * torch.clamp(wz.abs(), min=0.3)


if args.perceptive:
    args.obstacles = True
cfg = UnitreeGo2RoughEnvCfg() if args.perceptive else UnitreeGo2FlatEnvCfg()
if args.perceptive:
    cfg.scene.height_scanner.offset.pos = (0.0, 0.0, 0.6)  # same as deployment indoors
    cfg.curriculum.terrain_levels = None
    cfg.events.push_robot = None
cfg.scene.num_envs = args.num_envs
cfg.commands.base_velocity.class_type = TurnInPlaceVelocityCommand
cfg.commands.base_velocity.heading_command = False
cfg.commands.base_velocity.rel_heading_envs = 0.0
cfg.commands.base_velocity.rel_standing_envs = 0.1
cfg.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
cfg.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
cfg.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
cfg.rewards.feet_air_time.func = feet_air_time_incl_yaw
cfg.rewards.track_ang_vel_z_exp.weight = 1.0
cfg.rewards.flat_orientation_l2.weight = -5.0
# v2: the first version flipped over after ~3 s of standing still -> more standing envs + hold-the-stance reward
cfg.commands.base_velocity.rel_standing_envs = 0.25
from isaaclab.managers import RewardTermCfg

cfg.rewards.stand_still = RewardTermCfg(func=stand_still_joint_deviation, weight=-0.5,
                                        params={"command_name": "base_velocity"})

if args.obstacles:
    # v3: indoor-like clutter. The policy is blind (proprioception only), so it cannot avoid obstacles; what it can
    # learn is to stay upright and keep turning / backing off when its body is pushed against something, and to
    # step over low clutter (cables, rugs, thresholds).
    import isaaclab.terrains as terrain_gen
    from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
    from isaaclab.managers import RewardTermCfg
    import isaaclab_tasks.manager_based.locomotion.velocity.mdp as vmdp

    B = terrain_gen.MeshRepeatedBoxesTerrainCfg
    cfg.scene.terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="generator", max_init_terrain_level=None,
        terrain_generator=TerrainGeneratorCfg(
            size=(8.0, 8.0), border_width=10.0, num_rows=8, num_cols=10, horizontal_scale=0.1, vertical_scale=0.005,
            slope_threshold=0.75, use_cache=False, curriculum=False,
            sub_terrains={
                "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.3),
                "furniture": B(proportion=0.4, platform_width=1.6,
                               object_params_start=B.ObjectCfg(num_objects=10, height=0.30, size=(0.3, 0.3)),
                               object_params_end=B.ObjectCfg(num_objects=22, height=0.70, size=(0.8, 0.8))),
                "clutter": terrain_gen.MeshRandomGridTerrainCfg(proportion=0.3, grid_width=0.45,
                                                                grid_height_range=(0.01, 0.06), platform_width=1.6),
            }),
        physics_material=cfg.scene.terrain.physics_material,
    )
    cfg.rewards.body_contact = RewardTermCfg(
        func=vmdp.undesired_contacts, weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base", ".*_thigh", ".*_hip"]),
                "threshold": 1.0})
    cfg.terminations.base_contact = None  # bumping the body into furniture must not end the episode; it is penalized

env = ManagerBasedRLEnv(cfg=cfg)

agent = UnitreeGo2RoughPPORunnerCfg() if args.perceptive else UnitreeGo2FlatPPORunnerCfg()
agent.max_iterations = args.iterations
agent.experiment_name = "go2_indoor"
wenv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
os.makedirs(args.out, exist_ok=True)
runner = OnPolicyRunner(wenv, agent.to_dict(), log_dir=args.out, device=env.device)
if args.init and os.path.exists(args.init):
    runner.load(args.init, load_optimizer=False)
    print(f"[TRAIN] initialized from {args.init}")
runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
import glob
import shutil

final = max(glob.glob(os.path.join(args.out, "model_*.pt")), key=lambda p: int(p.rsplit("_", 1)[1][:-3]))
shutil.copy(final, os.path.join(args.out, "checkpoint.pt"))  # iteration numbers continue from the init checkpoint
print(f"[TRAIN] done -> {args.out}/checkpoint.pt")
if os.environ.get("HOST_UID"):
    for dp, dns, fns in os.walk(args.out):
        for n in [dp] + [os.path.join(dp, f) for f in fns]:
            os.chown(n, int(os.environ["HOST_UID"]), int(os.environ["HOST_GID"]))
env.close()
simulation_app.close()
