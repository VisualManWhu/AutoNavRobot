# AutoNavRobot

让机器人在变化的室内环境中**自主探索、寻找物体**的自主导航研究，底层是**基于空间记忆的场景理解**。

本仓库目前是其中的**机器狗仿真子项目**：Unitree Go2 在 Isaac Sim 里，在 InteriorGS / SAGE-3D 的真实感 3DGS 室内场景中行走、感知、寻物。（另外两个子项目：树莓派小车 EmbodiedAgent、Pixel 手机三维重建 Remy，不在本仓库。）

## 里程碑

| | 内容 | 状态 |
|---|---|---|
| M0 | 环境搭建：Isaac Sim 5.1 容器 + Isaac Lab 2.3.2；Go2 预训练策略在 InteriorGS 场景中行走，头部 RGB + 深度 | ✅ 完成 |
| M1 | ROS 2 接口：`/cmd_vel` 控制，发布 odom / TF / 相机 / 深度 / 激光，像真机一样用 | ✅ 基本完成 |
| M2 | 认物 + 空间记忆（真值位姿）：开放词汇检测 + 3D 语义记忆 + 按房间探索 + 对比 labels 评测 | ✅ 基线完成（见 docs/m2/） |
| M3 | Nav2 寻物：slam_toolbox 在线建图 + Nav2 + 前沿探索 + 中英文寻物 | 进行中（链路通了，到达率低，见 docs/m3/STATUS.md） |
| M4 | 寻物：给定物体名称，利用空间记忆规划并找到物体 | 计划 |
| M5 | 变化环境：物体被移动后记忆的更新与重新寻找 | 计划 |
| M6 | 向真机 / 其他子项目迁移 | 计划 |

## 环境（实验室服务器）

- Ubuntu 24.04，RTX 6000 Ada 48 GB，NVIDIA 驱动 580.196.07（未升级，Isaac Sim 5.1 正常）
- Docker 29 + nvidia-container-toolkit 1.20
- Isaac Sim 5.1.0 容器 `nvcr.io/nvidia/isaac-sim:5.1.0`（不需要 NGC 登录）
- Isaac Lab v2.3.2，Docker 镜像 `isaac-lab-base`（需要本仓库的补丁，见下）
- 宿主机 ROS 2 Jazzy（M1 使用）

## 快速开始

```bash
# 1. 第三方代码（IsaacLab v2.3.2 + 补丁，SAGE-3D_Official 固定 commit）
scripts/setup_third_party.sh
cd third_party/IsaacLab && echo n | python3 docker/container.py build base && cd -

# 2. 数据：先在网页上同意 InteriorGS 条款，并 `hf auth login`
#    下载 4 个场景 + SAGE-3D usdz/碰撞网格 + Go2 预训练权重，生成 USDA 场景和深度网格
scripts/download_scenes.sh

# 3. 运行 M0 演示（60 秒避障探索，视频输出到 outputs/go2_interiorgs_<id>/）
sim/run_in_isaaclab.sh sim/go2_interiorgs_demo.py --scene 840873 --seconds 60
```

**自己开狗**（A6000 本机显示器上，一条命令：Isaac Sim 窗口 + rviz2 + 键盘遥控窗口）
```bash
scripts/play.sh            # 默认场景 840873；也可以 scripts/play.sh 840910
```
在标题为 "Go2 keyboard" 的终端里按键：i 前进、, 后退、j 左转、l 右转、k 停、u/o 前进转弯、q/z 加/减速；关掉这个终端即全部退出。

M1：ROS 2 桥（宿主机用 Jazzy 直接看到话题）
```bash
sim/run_in_isaaclab.sh sim/go2_ros2_bridge.py --scene 840873            # 一直运行；--duration 秒数, --record outputs/xx.mp4
source /opt/ros/jazzy/setup.bash && python3 scripts/ros2_drive_test.py   # 另一个终端：发 /cmd_vel，打印 /odom
```

M2：认物 + 空间记忆（宿主机 uv 环境：`uv venv --python /usr/bin/python3.12 .venv && uv pip install --python .venv/bin/python torch torchvision transformers accelerate pillow scipy opencv-python-headless matplotlib pyyaml imageio imageio-ffmpeg`）
```bash
scripts/run_m2.sh 0016_840873    # 仿真 + 感知/记忆节点 + 按房间探索 + 评测，结果在 outputs/m2/840873/
```

使用的场景（InteriorGS id → SAGE id）：0010_840154、0013_840910、0016_840873、0019_840447（均为多房间住宅）。

## 目录

```
sim/        仿真脚本（详见 sim/README.md）
scripts/    环境 / 数据准备脚本
patches/    第三方代码的本地补丁
data/       数据集、生成的场景、权重（不入库）
outputs/    视频、日志（不入库）
third_party/ IsaacLab、SAGE-3D_Official（由脚本拉取，不入库）
```

## 已知坑

- **Isaac Lab v2.3.2 的 Docker 镜像直接构建会坏**：setuptools≥81 去掉 pkg_resources（flatdict 编译失败）、新 tensordict 需要 torch≥2.8、升级 packaging 会删掉 Kit 自带 pip 的文件。`patches/isaaclab-v2.3.2-dockerfile.patch` 用 pip 约束解决。
- **3DGS 没有深度**：NuRec 体积在 RTX 相机里 RGB 正常，但 depth AOV 全是 inf。深度改为对合并后的碰撞网格做射线投射（`sim/build_depth_mesh.py` + RayCasterCamera）。
- **坐标系**：InteriorGS 标注（labels / occupancy / structure）相对 SAGE-3D 场景绕 Z 转了 180°：world_xy = −annotation_xy；occupancy.png 行号 → +y（从 min_y 起），列号 → −x（从 max_x 起）。见 `sim/interiorgs_utils.py`。
- **天花板**：场景有天花板（约 2.8 m），rough 策略的高度扫描射线要从机身上方 0.6 m 开始打，否则打到天花板会翻车。
- **预训练策略都不适合室内遥控**：flat 策略不会原地转向（纯 yaw 指令时站着不动，因为它的抬脚奖励只在有平移指令时才给）；rough 策略在平地上站着就前倾约 11°，场景里边走边转时会歪到 50° 以上。现在默认用自己微调的 **indoor 策略**（`sim/train_go2_indoor.py`，从 flat 权重继续训 600 轮，约 6 分钟）：场景里各种指令下身体倾角 ≤3°，速度/转向跟踪误差 <0.05。对比见 `docs/stability_840873.txt`。权重不入库，需要先跑一次：`sim/run_in_isaaclab.sh sim/train_go2_indoor.py`。
- 部分门在 3DGS 画面和碰撞网格里开关状态不一致。
- 容器（root）和宿主机之间 Fast DDS 共享内存不通：能发现话题但收不到数据。`sim/run_in_isaaclab.sh` 里设了 `FASTDDS_BUILTIN_TRANSPORTS=UDPv4`。
