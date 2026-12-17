# V102 零蹭阶多级楼梯感知策略（8×8 ToF + IMU）

V102 在 V101（8×8 ToF 15 Hz / 1 ms 延迟 + 自车高程图 + `dual_gru` 记忆 + 非对称 Critic）基础上，新增多级楼梯（3–22 cm × 2–8 级）与独立设计的零蹭阶交替迈步奖励，面向零蹭阶连续上下多级楼梯，同时保持平地运动、主动跳跃、坡道、单级台阶与禁跳停车能力。

- 合同：[wheelbipe_stair_v102.json](../contracts/wheelbipe_stair_v102.json)
- 传感器合同：[wheelbipe_tof_v101.json](../contracts/wheelbipe_tof_v101.json)（通过 `--sensor-stage stair_noisy | stair_full` 启用距离噪声、边缘混合像素、单区失效和外参扰动）

## 1. P0 机构运动学与 ToF 视野核算

基于冻结 CAD（`model/wheel_leg_v2.0.2/friction_v1/isaac/model_spec.json` + `reset_kinematics.json` + `collision_support.json`）：

- **腿槽无干涉**：`base_link` 在左腿运动平面 `y ∈ (0.155, 0.255)` 内无碰撞顶点，髋/膝主动轴连续可转（内夹角 40°–110°）。
- **缩腿 + 前摆可达抬升**（支撑腿竖直 `L = 0.377 m`，水平车身）：
  - `L = 0.162 m`，前摆 `30°`：轮心前伸 `+8.1 cm`，轮底抬高 `+23.6 cm`，连杆最低点抬高 `+25.9 cm`；
  - `L = 0.162 m`，前摆 `45°`：轮心前伸 `+11.5 cm`，轮底抬高 `+26.2 cm`，连杆最低点抬高 `+23.1 cm`；
  - `L = 0.162 m`，前摆 `60°`：轮心前伸 `+14.0 cm`，轮底抬高 `+29.5 cm`，但后置膝部 `L_link2` 低于 22 cm（`+19.9 cm`）。
- **底盘间隙**：高站立下，前端（`x ∈ [0.20, 0.30]`，`z_min = -0.144 m`）离下级地面 `29.3 cm`，中部腹底（`z_min = -0.181 m`）离地 `25.6 cm`。
- **ToF 视野（站高 `0.365 m`，8×8、45°×45°）**：
  - 在 `22 cm × 32 cm` 楼梯上，默认上仰 `-6°` 在接近段（`x = -0.50 m`）可见前 4 级（`64/64` 有效，近端盲区 `0.50 m`）；上楼中途可见前方下一级（盲区 `0.36 m`，约 1.1 级），因此高程图在 `0.0–0.65 m` 近轮盲区的低衰减无扩散记忆至关重要。

## 2. 相对 V101 的核心改动

1. **多级楼梯地形（`stair_terrain.py`）**：
   - 新增 `stairs_up`、`stairs_down`，与原有 6 种地形共 8 类在同一个 `StairTerrainBank` 中混合采样；
   - 阶高 3→22 cm 课程递增，级数 2–3 级渐增到 5–8 级，踏面 25–35 cm、每级 ±6% 随机高度抖动、斜向出生偏航 ±20°、顶部/底部平台 1.4 m；
   - 全部 2D 拉伸剖面直接复用 `AnalyticProfileRaycaster`。
2. **ToF 真实化（`perceptive_tof.py`）**：
   - 新增距离相关噪声 `distance_noise_ratio`、阶梯边缘混合像素噪声 `edge_noise_m`、单测区随机失效 `zone_dropout`、光心位置外参扰动 `pos_error_m`，提供 `stair_noisy` / `stair_full` 预设。
3. **高程图锚点式轮下记忆修复（`elevation_map.py`）**：
   - 将高程图保持在偏航锚定局部系，小偏航波动（`< 0.35 rad ≈ 20°`）只做零扩散整格平移，仅在读出观测时旋转采样，避免斜向爬楼反复双线性模糊台阶立面；
   - 进入近轮盲区（`x ∈ [-0.25, 0.65] m`）的格子时间衰减放慢 4 倍，并新增 `V102/Map/under_wheel_uncertainty` 诊断与 `flatten_height` 消融接口。
4. **独立楼梯奖励（`stair_rewards.py`，不沿用 V2x/V101 奖励公式）**：
   - 任务：`vel_tracking`、`yaw_tracking`、`stair_progress`；
   - 零蹭阶：`wheel_stumble`（水平/竖直接触力比）、`riser_contact`（立面擦碰）、`edge_contact`（踩边惩罚）；
   - 跨步与交替：`swing_clearance`（过缘净空）、`alternating_step`（鼓励单侧支撑 + 对侧缩腿前摆）、`double_flight`（楼梯上限制双轮长时间同时腾空）；
   - 姿态与平顺：`attitude`、`base_height`（楼梯目标站高 `0.375 m`）、`action_rate`、`joint_torque`、`joint_acc`；
   - 腿部借力对照开关：`--allow-leg-support`（默认关闭；开启后仅将底盘/云台/气簧判为碰撞，允许腿连杆在冲击限幅 `leg_support_impact` 内触阶发力，并单独记录 `leg_support_contact_rate` 与峰值力）。
5. **命令协议**：
   - 验证期 `stairs_up` 暂复用 `jump_permit = 1`；后续稳定后可迁移到预留命令槽 4–6。
6. **可选蒸馏模块（`distill.py`）**：
   - 默认走从零开始的端到端非对称 Critic PPO；`DaggerDistiller` 留作后续获授权后的特权教师 → ToF 学生蒸馏复用。

## 3. 启动与消融命令

```sh
# 1. 原生预检（8 地形，零动作安全校验）
scripts/train_v102_stairs.sh --python "$ISAAC_PY" --mode preflight \
  --arch dual_gru --num-envs 16 --steps 45 --physics-hz 200 --policy-hz 50 --seed 102 \
  --output .opencode/report/v102/preflight

# 2. 训练（默认纯交替零蹭阶，走 trainctl 进程名 V102-dual_gru）
scripts/train_v102_stairs.sh --python "$ISAAC_PY" --mode train \
  --arch dual_gru --sensor-stage stair_noisy \
  --num-envs 1024 --iterations 8000 --physics-hz 200 --policy-hz 50 --seed 102 \
  --output .opencode/artifacts/v102/dual_gru_stair_noisy

# 3. 对照实验：放开腿连杆受控触阶发力
scripts/train_v102_stairs.sh --python "$ISAAC_PY" --mode train \
  --arch dual_gru --sensor-stage stair_noisy --allow-leg-support \
  --num-envs 1024 --iterations 8000 --physics-hz 200 --policy-hz 50 --seed 103 \
  --output .opencode/artifacts/v102/dual_gru_leg_support

# 4. 评测与感知消融（置平高程图 / 完全盲走）
scripts/train_v102_stairs.sh --python "$ISAAC_PY" --mode evaluate \
  --arch dual_gru --checkpoint "$MODEL" --flatten-map \
  --num-envs 64 --steps 600 --physics-hz 200 --policy-hz 50 --seed 612 \
  --output .opencode/report/v102/eval_flatten_map
```

## 4. 验收指标（TensorBoard & `episodes.json`）

- 分地形成功率：`V102/{terrain}/success_rate`、`V102/stairs_{up,down}/zero_scuff_success_rate`、`progress_ratio`
- 擦碰与净空：`V102/stairs_{up,down}/{scuffed_step_ratio,left_scuffed_steps,right_scuffed_steps,min_swing_clearance_m}`
- 步态与姿态：`double_flight_fraction`、`abs_pitch_mean_deg`、`abs_pitch_peak_deg`、`abs_roll_mean_deg`
- 感知与记忆：`V102/Map/under_wheel_uncertainty`、`V102/Map/known_fraction`，配合 `--flatten-map` 与 `--blind` 消融对比
- 腿支撑诊断：`leg_support_contact_rate`、`leg_support_peak_force_N`
