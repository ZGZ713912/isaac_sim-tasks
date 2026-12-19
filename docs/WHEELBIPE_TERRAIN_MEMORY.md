# V102 云台深度与双轮地形记忆

在 [V102 入口](../scripts/train_v102_stairs.py) 显式传入 `--memory-geometry DIR` 选择 `wheel_track_memory_v1`。车辆走 [V31](../contracts/wheelbipe_coupled_real2sim_v31.json) 的控制、延迟和随机化路径。[感知合同](../contracts/wheelbipe_terrain_memory.json) 覆盖旧相机量程和视场，策略独立初始化。默认深度入口与旧 ToF 模型的 checkpoint 均不可用来初始化此策略。

## 几何

从 V3.2 的 01_urdf 给出的原始碰撞位置和 STL 构建独立资产。脚本逐件校验仓内 CAD 源，按单个刚体裁剪三角形、做局部凸分解并限制每块顶点数，保留 V31 的惯量、质量、关节和双轮圆柱。需要 NumPy、SciPy、trimesh 和空间索引。新目录内含 robot.usda、geometry.json 及指向仓内 meshes 的链接。移动到新机器后链接须在该机器解析到同一套几何。geometry.json 的 max_plane_error_m 是原始分块顶点超出精简凸包支撑面的最大正偏差，无法量化凹面被凸包填平的误差。

```sh
python scripts/build_terrain_collision.py "$V32_URDF" "$NEW_ASSET_DIR"
bash scripts/train_v102_stairs.sh --python "$ISAAC_PY" --mode preflight \
  --memory-geometry "$NEW_ASSET_DIR" --num-envs 16 --steps 100 \
  --physics-hz 200 --policy-hz 50 --seed 102 --randomization requested \
  --sensor-stage noisy --output "$NEW_PROBE_DIR"
```

## 策略与传感器边界

物理 200 Hz，策略 50 Hz。训练输入为从新到旧的 5×35 维本体序列、竖装 64×48 距离与帧龄、左右两条各 40 点的高度/置信度/帧龄、相对 yaw 正余弦、pitch 和健康系数，共 3492 维。critic 为 168 维。动作为左右髋、左右膝、左右轮共 6 维。单阶、连续台阶及坡面不向策略公布地形类型，普通上阶不要求显式跳跃。最高障碍为 250 mm 主体加 30 mm 坎，`tunnel_profile` 要求传入跨度及坎的位置，未加入普通迈阶课程。

[运动学](../src/wheeled_tasks/wheelbipe_port/terrain_memory.py) 按 URDF 的偏轴和杆臂计算相机位姿，光心输入是底盘坐标下的云台零位。深度用 0.25–2.5 m 单位射线距离，视场水平 45.3°、竖直 67.9°。实机若给光轴深度需按内参换算。首版对 M_link2 遮挡使用零位静态射线掩码。运动学扫描不改变固定云台的物理惯量分布。曝光时刻随帧保存估计位姿，滚动里程计只取带噪底盘 IMU 和编码器。真实底盘姿态仅供仿真发射射线和特权路径使用。相对角加入零偏和漂移代理，尚未模拟独立云台 IMU 滤波或受控关节反作用。

[环境](../src/wheeled_tasks/wheelbipe_port/terrain_memory_env.py) 把已到达的新帧变换到当前底盘水平系，写入 4 cm 网格。沿车体 ±0.22 m 两条轮带读出，范围 −0.4 至 1.55 m。当前是直线近似，急转弧形查询和深度配准纠偏另行验证。共享轮带编码器的和、差与深度 CNN、姿态共同进入视觉 GRU。本体头不读取视觉隐状态。健康系数为零时清空视觉隐状态并逐元素选择本体动作，恢复时等 3 个新帧后渐入。该性质只约束同一个策略的推理输出，无法保证新训本体与 V31 既有权重行为一致。

空间记忆参考 [Neural Volumetric Memory](https://arxiv.org/abs/2304.01201)，融合参考 [Miki 等](https://arxiv.org/abs/2201.08117)。轮式双足基线参见 [Ascento 盲上阶](https://arxiv.org/abs/2402.06143) 和 [CTBC](https://arxiv.org/abs/2509.02986)。评估需按地形、入射角、扫动、关机与重连分组，并对照相同种子下的纯本体、无历史、无相对位姿及固定云台策略。实车准入另按[能力清单](WHEEL_LEG_ACCEPTANCE.md)逐项验证。

## 带本体反馈和轮带高度残差的实验

同时指定 `--memory-geometry DIR --balance-memory` 选择 `wheel_track_balance_v2`。[独立合同](../contracts/wheelbipe_memory_balance.json) 与基础合同合并计算摘要。原版的入口和权重保持独立。预检执行新策略的初始确定性均值。

最新一帧位于前 35 维。轮端先按左右编码器相反的符号取差，使用水平速度指令、俯仰重力分量和俯仰角速度形成反馈。当前动作尺度为 10 rad/s，轮半径为 0.06 m。该反馈限定在当前训练观测和执行器尺度下，尚未做硬件验证。腿部位置均值和轮端均值修正通过 tanh 限幅，随机探索另计。深度掉线直接选择本体动作。

轮带高度按置信度和帧龄加权，在 −0.15 至 1.50 m 的 32 个位置重采样。该值直接进入视觉动作分支，辅助头学习相对于它的修正。因而评估时要分开报告原始轮带、修正后的几何估计及闭环动作收益。对非平地样本加权的相对高度损失以每条轮带前四点为基准，降低共同高度误差影响。`Aux/nonflat_shape_rmse_m` 单位为米，只有 `Aux/nonflat_active_samples` 大于零时有意义。

热身只在训练阶段收窄指令。额外的高阶样本不改变正常课程的级别。超过原合同阈值的禁碰接触，或重力方向竖直分量大于 −0.70 时终止本回合。日志中的 `V102/Balance/clean_support_fraction` 只指至少一轮有支撑且无禁碰的采样比例，不能充当通过率。评估按相同指令比较有深度、无深度、去轮带、每帧清空 GRU、仅当前帧以及错配地形。判断历史依赖性时需固定当前输入并单独替换过去的深度序列。
