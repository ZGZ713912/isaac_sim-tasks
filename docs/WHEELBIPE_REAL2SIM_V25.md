# V25 耦合辨识 Real2Sim 模型与后续训练基准

使用 `--training-profile foundation-jump-v25 --task flat` 选择基于 [V24 零速追踪与下台阶课程](WHEELBIPE_ZERO_HOLD_V24.md) 切换物理被控对象至 [V25 Real2Sim 合同](../contracts/wheelbipe_real2sim_v25.json) 的训练配置，面向 V25 及后续新一代训练复用（`foundation-jump-v1` 至 `foundation-jump-v24` 保持原合同不变）。

## 辨识参数资产

标定参数固定保存在 [2026-12-10 轮腿耦合辨识模型](../model/leg_coupled_20261210/model.json)（数据源自 `V10-motion-tracking` 提交 `7aec16d7` 的 1 kHz 竖直架空台架全闭环辨识，并在留出集 `right_small` 与 `right_turn_repeat` 完成验证）：

- **四主动腿电机**（`L_joint1, LL_joint1, R_joint1, RR_joint1`）：
  - 附加惯量 `armature_kg_m2`：`[0.00967, 0.016724, 0.00967, 0.014293]` kg·m²。
  - 静剥离摩擦 `static_friction_nm`：`[2.5480, 2.5581, 2.3790, 2.1355]` N·m。
  - 动滑动摩擦 `dynamic_friction_nm`：`[2.4331, 2.4227, 2.1751, 1.9282]` N·m。
  - 粘性阻尼 `viscous_friction_nm_s_per_rad`：`[0.0015, 0.0031, 0.0023, 0.0014]` N·m·s/rad。
  - 力矩一阶滞后时间常数（悬空慢斜坡 `180 N·m/s` 辨识先验）：`[0.0214, 0.0214, 0.0008, 0.0008]` ms；着地运行合同按 V24 实车 CSV 与 1 kHz `right_small` 稳定边界重标定为 `nominal = [6.0, 6.0, 6.0, 6.0] ms`、`range = [2.0, 7.0] ms`（见下文）。
- **双侧气簧机构**（`L_spring_slide, R_spring_slide`，基于 `model/gas_spring_20261112/gas_spring_model.json`）：
  - 弹性力比例缩放 `force_scale`：`[1.01509, 1.04674]`（固定值，不随域随机化缩放；控制侧前馈继续使用已部署查表 `13db9ada...`）。
  - 滑动副库仑摩擦 `slider_friction_n`：`[15.9845, 16.6151]` N。
  - 轴向粘性阻尼 `slider_damping_n_s_per_m`：`[205.70, 196.19]` N·s/m。

## 着地实车延迟与负载效率重标定（V24 Ground CSV）

基于实车 `V24长时间运动测试.csv` 的 21 个有效活跃切片（静止、平动/转向与跳跃）与 1 kHz `right_small` 留出悬空扫频回归联合校准，在保持 `model/leg_coupled_20261210/model.json` 哈希冻结不变的前提下，合同 [wheelbipe_real2sim_v25.json](../contracts/wheelbipe_real2sim_v25.json) 补充了三项着地运行动力学标定：

1. **子帧策略排队延迟 (`PolicyActionDelay`)**：`policy_action_delay_ms` 标称 `10.0 ms`（200 Hz 下 `2` 拍），DR 区间 `[5.0, 15.0] ms`（`1..3` 拍），仅延迟送入 PD/轮控的目标动作而不污染观测历史 `last_action`；同时置 `policy_action_delay_replaces_frame_age = true`，将旧二值 `0/20 ms` `policy_age` 清零以避免延迟双倍叠加。
2. **前向执行延迟与物理轴力矩滞后**：扣除回传 CAN 反馈年龄后，前向纯延迟 `actuation_delay_ms` 设为标称 `1.5 ms`、`[0.5, 3.0] ms`（支持多拍历史插值，上限 `4` 拍 / `20 ms`）；结合 1 kHz `right_small`（`Kp=[90, 55]`）回归证实在 `tau >= 8.0 ms` 时 `5–6 Hz` 即出现闭环失稳（说明 DM8009 CAN `/torque` 回传含内部遥测低通平滑），将物理轴 `torque_time_constant_ms` 标定在稳定安全上限 `nominal = [6.0, 6.0, 6.0, 6.0] ms`、`range = [2.0, 7.0] ms`（`right_small` 相对基线偏移 `<= 0.42°`）。
3. **着地负载有效力矩效率 (`loaded_torque_efficiency`)**：在 `21.6–23.7 V` 母线压降与地面负载下，按全 21 段地面实测有效力矩斜率（`mt/ct`，腿取 `|ct| > 4 N·m`、轮取 `|ct| > 0.3 N·m`）将标称 `motor_strength` 中心设在腿 `[0.804, 0.937, 0.867, 0.864]`、轮 `[0.806, 0.812]`，并保留既有 `±16%` `motor_strength` 域随机化。
4. **着地轮端滞后与死区 (`WheelGroundDynamics`)**：在不改变 `wheel_response_v210.json` 悬空模型（`5.5/7.5 ms`）与 1 kHz 腿部 `tau = 6.0 ms` 稳定边界的前提下，针对接地工况下的 M3508/C620 死区、15.62 行星减速背隙与轮胎滚动滞回，新增 `wheel_ground_dynamics`：`extra_actuation_delay_ms` 标称 `7.5 ms`、`[2.5, 10.0] ms`（200 Hz 环形插值延迟）与 `torque_deadband_nm` 标称 `0.20 N·m`、`[0.10, 0.30] N·m`。实车对照表明该项与地面低摩擦（`μ ≈ 0.18–0.24`）及质心/IMU 偏置共同复现了 `1.56–2.34 Hz` 静止轮速振荡、运动膝角跟踪误差（`7.3–11.9°`）及跳跃 `-45°` 前倾跌倒。
5. **实测整车质量与偏后质心标定 (`chassis_calibration`)**：按实车称重 **`23.0 kg`**（在 `21.4417 kg` CAD 原型 `base_link` 增补 `+1.5583 kg` 并按质量比例放大 `base_link` 惯量）与实车静止平衡反推的后移质心 **`base_com_offset_m = [-0.020, 0.0, 0.0]`**（`-2.0 cm`），在施加 `wheel_leg_randomization_study_v2` 质量（`±8%`）与质心（`±1.2 cm`）域随机化**之前**对齐标称物理基线，避免 `23 kg` 落在旧训练分布重尾端导致跳跃推力/腾空高度不足。

## 200 Hz TGS 64/0 训练仿真实现

1. **电机惯量与摩擦原生写入 PhysX**：训练初始化时直接写入 `robot.write_joint_armature_to_sim` 与 `robot.write_joint_friction_coefficient_to_sim`（并在初始化阶段读回校验），关闭 Python 侧 `LegMotorFriction` 以避免重复叠加阻力。`legs_act` 原生力矩上限设为 `60.0 N·m`，策略与 PD 出口电控力矩仍严格限幅在 `±40.0 N·m`。
2. **气簧库仑与粘性阻尼分离建模**：`*_spring_slide` 写入原生库仑摩擦 `[15.9845, 16.6151]` N（`viscous_friction = 0`），而轴向粘性阻尼通过经认证 CAD 闭链雅可比 `GasSpringCompensation.slider_jacobian(q)` 精确投影到四主动轴（$\tau_{\text{damp}} = -c_s J_s^T (J_s \dot{q}_{\text{leg}})$）。该方式在 1 kHz 下与滑块阻尼动力学等价，同时在 200 Hz TGS 64/0 GPU 训练环境下保持数值无条件稳定；TensorBoard 记录 `Port/spring_damping_abs_mean_Nm`。
3. **域随机化与兼容性**：`nominal` 车道或 `--randomization-strength 0` 保持上述标定名义值；`requested` 车道按合同对电机摩擦（`[0.85, 1.2]`）、滑块库仑摩擦（`[0.8, 1.2]`）、滑块粘性阻尼（`[0.85, 1.15]`）和分轴惯量（髋 ±6%、膝 ±20%）做独立缩放，并保持 `static_friction_nm >= dynamic_friction_nm`。历史 `v1`–`v24` 课程与合同完全保持原样。
4. **V25 滞后兼容重整定 PD 参数（Phase 2 锁定）**：`foundation-jump-v25` 通过 [wheelbipe_coupled_real2sim_v25.json](../contracts/wheelbipe_coupled_real2sim_v25.json) 将 `200 Hz` 关节 PD 由 V24 的 `(hip: 90/3.0, knee: 28/0.95)` 调整为 **`(hip: 65.0/2.2, knee: 60.0/1.8)`**：膝关节刚度提升 114% 以压缩摩擦死区与着地冲击下陷，同时结合 `5 ms` 速度 EMA 滤波、反馈/下发滞后及 `6–10 ms` 电机力矩滞后压低 `Kd` 避开 `10–15 Hz` 负阻尼自激，并下调轻惯量髋轴 `Kp` 以消除 `8.6–11.4 Hz` 振颤。注意：**旧 V24 检查点（基于 `90/28` 训练）不可直接加载本组新 PD 上车，须随 Phase 4 从零重训。**
5. **Phase 4 V25 课程/奖励/DR 强化**：[wheelbipe_real2sim_v25.json](../contracts/wheelbipe_real2sim_v25.json) 将着地轮端摩擦区间扩展至 `ground_friction_range = [0.20, 0.55]` 以覆盖实车打滑地坪；`foundation-jump-v25` 启用 `body_ringing` 双频段惩罚（`1.0–5.5 Hz` 低频摆动与 `5.5–14.0 Hz` 高频振颤），收紧 `level_roll / level_pitch` 与 `position_hold` 死区/尺度，第 1 阶段（`1800` 更新）提前解锁全高域 `[0.23, 0.42] m`，并提高跳跃 `air_alignment_scale`、`supported_push_tracking` 与 `push_velocity_scale / release_energy_bonus` 以适配 `23.0 kg` 偏后质心整车；同时修复了 `step_down` 场景覆盖合并 `heading_ramp` 导致的 `ValueError('Invalid step-down heading curriculum')`。
6. **后续版本复用**：V25 之后的课程配置只要在 JSON 中声明 `"real2sim": "contracts/wheelbipe_real2sim_v25.json"`（并在 `training_profile.py` 按同类规则校验 `V25_COUPLED_SCHEMA`），即可直接继承该辨识模型与物理管线，无需指定 `--leg-armature`。

## 启动与评测示例

```bash
trainctl wheelbipe init SESSION --source FROZEN_SOURCE --python ISAAC_PYTHON \
  --name V25-coupled-real2sim -- --training-profile foundation-jump-v25 --task flat \
  --physics-hz 200 --policy-hz 50 --num-envs 2048 --iterations 20000 \
  --solver-type tgs --solver-position-iterations 64 --solver-velocity-iterations 0 \
  --randomization-profile requested --randomization-strength 1 --save-interval 500 \
  --seed 214 --device cuda:0 --headless
trainctl wheelbipe start SESSION
trainctl wheelbipe watch SESSION
```

固定场景与下阶 suites 可使用 `scripts/evaluate_wheelbipe_scenarios.py --training-profile foundation-jump-v25` 进行只读评测；完整能力验收仍须按 [轮腿策略长期验收要求](WHEEL_LEG_ACCEPTANCE.md) 逐项报告。
