# V36 静止与低速轮端抗高频抖动

`foundation-jump-v36` 以 `foundation-jump-v35`（含 V34 全 GPU 采样管线、9–18 Hz 俯仰–轮速增益正则、V35 全高度先缩腿再蹬地跳跃、低姿原地起立、主动弹簧杆小坎与下台阶、以及指令死区 Roll 压弯）为基础，针对 V33 实车静止站立日志中暴露的 **18.7–26.6 Hz 50 Hz 策略 Nyquist 两拍轮端极限环抖动**做系统性训练侧治理。策略仍保持 175D 本体观测与 6 轴输出，历史合同（V28–V35）保持逐字节不变。

## 问题根因（V33 实车静止站立日志与 V34/V35 盲区）

1. **实车着地轮端滞后**：V33 静止站立日志（5 ms 采样）连续时间 ZOH 拟合得到 `Td + tau ≈ 3.3–3.6 ms`（例如 `Td = 0.5 ms, tau = 2.8–3.1 ms`, $R^2 = 0.989$），反馈年龄中位数仅 `~0.02 ms`；V34 的 `wheel_ground_dynamics` 范围（`extra_actuation_delay_ms [0.5, 7.5] ms`、`tau [1.0, 4.0] ms`、`feedback_age [1.0, 4.5] ms`）已足够覆盖该实测滞后。
2. **V34/V35 存在 18–26 Hz Nyquist 频段盲区**：V33 实测站立轮端目标与力矩颤振峰位于 `18.7–26.6 Hz`（50 Hz 策略逐帧反号，`Autocorr(Δv_target, lag=1) = -0.749`，高站位 `h=0.42 m` 甚至触及 `±4.5 Nm` 力矩帽），而 V34/V35 的 `oscillation`（`6–14 Hz`）、`body_ringing`（`5.5–18.0 Hz`）与 `pitch_wheel_gain_regularization`（`9–18 Hz`）上界全部截止在 18 Hz 以下。
3. **缺少 `wheel_vel -> wheel` 高频反馈通道约束与静止/低速专用轮端平滑惩罚**：V33 回归显示 `v_target` 同时受 `prev_wheel (-0.94)` 与 `v_wheel (+1.06)` 强烈高频驱动，而 V34/V35 的 `pitch_wheel_gain_regularization` 未包含 `wheel_vel -> wheel` 通道，且全局 `action_smoothness_wheel = -0.02` 在静止段偏弱、`torque_smoothness_wheel` 未启用。

## V36 改动（通过 `contracts/wheelbipe_coupled_real2sim_v36.json` 启用）

1. **对齐 V34 的共模总线着地轮延迟/时间常数 DR（`contracts/wheelbipe_real2sim_v36.json`）**：
   - 保留 2026-12-18 健康台架标称值（`0.9 / 1.45 / 2.1 ms`）与共模总线 `shared_bus_delay: true`、`per_wheel_delay_jitter_ms: 0.5`；
   - `wheel_ground_dynamics` 与 V34 保持一致：`extra_actuation_delay_ms ∈ [0.5, 7.5] ms`、`torque_time_constant_ms ∈ [1.0, 4.0] ms`、`feedback_age_ms ∈ [1.0, 4.5] ms`。
2. **全链路闭合 18–26 Hz Nyquist 盲区**：
   - `body_ringing_overrides`：高频带由 `[5.5, 18.0]` 扩至 `[5.5, 28.0] Hz`，`wheel_common_ringing` 由 `-0.85` 加强至 `-1.10`；
   - `oscillation_overrides`：`band_hz` 由 `[6, 14]` 扩至 `[6, 28] Hz`；
   - `pitch_wheel_gain_regularization_overrides`：`freq_hz_range` 由 `[9.0, 18.0]` 扩至 `[9.0, 24.5] Hz`。
3. **补齐 `wheel_vel -> wheel` 增益铰链并收紧 `prev_wheel` 自回归上界**：
   - 在 `roll_gain_regularization.py` 为 `pitch_wheel_gain_regularization` 增加可选对称轮速通道 `wheel_vel -> wheel`（`obs[20], obs[21]`，V34/V35 未配置时零开销完全兼容），V36 设为 `wheel_vel_amplitude_rad_s_range = [0.5, 3.0]`、`target_wheel_vel_wheel_gain = 0.05`（等效 `|∂v_target/∂v_meas| ≤ 0.5`）、`wheel_vel_wheel_loss_scale = 1.5`，TensorBoard 记录 `PitchWheelGainReg/wheel_vel_wheel_gain_rms`；
   - 将 `target_prev_wheel_gain` 由 `0.75` 收紧至 `0.55`、`prev_wheel_loss_scale` 由 `1.5` 提至 `2.0`、`weight` 由 `0.005` 调至 `0.008`。
4. **新增静止/低速轮端动作变化率与力矩二阶平滑目标（`WheelStillnessObjectives`）**：
   - 仅在双轮稳定接地、常规姿态（排除跳跃与下台阶过渡）且低速指令段生效，速度权重在 `|vx_cmd| ∈ [0, 0.25] m/s` 与 `|wz_cmd| ∈ [0, 0.35] rad/s` 上线性衰减至 0，不影响行走、过弯、小陀螺、小坎与跳跃敏捷性；
   - `still_wheel_action_rate`（权重 `-0.50`，死区 `0.02`、尺度 `0.15`）直接惩罚静止/低速 50 Hz 策略帧间轮目标跳变；
   - `still_wheel_torque_smoothness`（权重 `-0.50`，死区 `0.25 Nm`、尺度 `1.5 Nm`）对每策略步平均交付轮力矩计算二阶差分 $\bar{\tau}_k - 2\bar{\tau}_{k-1} + \bar{\tau}_{k-2}$，对 1 Hz 缓慢平衡斜坡近乎零惩罚、对 19–25 Hz 逐帧反号力矩震荡呈 $3.5\text{–}4\times$ 放大抑制；
   - 全局 `action_smoothness_wheel` 适度由 `-0.02` 调整至 `-0.04`；TensorBoard 新增 `WheelStillness/eligible_steps`、`WheelStillness/wheel_action_delta_rms` 与 `WheelStillness/wheel_torque_d2_rms_nm`（N·m）。

## V36 主动跳跃确定性蹬地发力与能力门控课程升级

针对 V28–V35 主动跳跃长期停滞或依赖后期偶发“破冰”的根因（站立级 `level_pitch/level_roll` 漏屏蔽制造巨型负回报势垒、二次核在 $v_z=0$ 处梯度消失、共享低 `std` 难以探索高幅 4 轴协同伸腿、`0.20 rad` 过冲约束卡死高速伸腿力矩以及固定轮次硬解锁），V36 在保持 175D 本体观测与 6 轴输出不变的前提下，同步完成训练侧与 RMCS 控制/指令侧优化：

1. **拆除跳跃势垒（`reward_policy_overrides`）**：
   - 在主动跳跃 `crouch + push + flight + landing_buffer`（`contact_age <= 1.0 s`，对齐 `recovery_window_s`）窗口内屏蔽站立级 `level_pitch` / `level_roll`，由跳跃专用姿态约束接管；Stage 0 同步暂停 `post_jump_handover` 避免破冰期提前切换随机指令；
   - 在 `push + flight` 期将 `flat_orientation_*` 降至 `0.25×`，在 `push` 期将 `port_leg_target_projection` 降至 `0.1×`；
   - Stage 0 将 `jump_intent_cost` 设为 `0`，并将 V35 `crouch_course.milestone_bonus` 拆分为 `0.3` 下蹲即时 + `0.7` 随向上蹬地进度兑现。
2. **全程正斜率蹬地激励（`active_sequence.push_course`）**：
   - 早期将 `jump_push_velocity` 混合为线性阶梯（`linear_velocity_fraction = 1.0`，随 `strict_push -> 1` 平滑回归原能量核），消除 $v_z = 0$ 处零梯度；
   - 新增 5 ms 瞬时轮载前导奖励 `jump_push_force`（要求双轮对称超重 `> 1.05 BW` 且腿电机做正功，随 `strict_push -> 1` 衰减归零）；
   - 将 `supported_push_tracking` 宽度由 `0.45` 扩至 `0.95 m/s`，并将 `crouch_course` 早期发力窗从 `0.35 s` 随 `strict_push` 平滑收紧至 `0.14 s`。
3. **RMCS 同步控制/指令升级 + 纯训练侧在策略跳跃探索（`jump_exploration`）**：
   - 仅在 `jump-request` 期间将 `virtual_pair_overtravel_rad` 放宽至 `0.35 rad`，将 `jump_pd_schedule` 调整为 `hip 75/1.6, knee 70/1.4`（普通站立/行走/小陀螺仍保持 `40/45, 1.8/1.8`）；
   - `push` 阶段将 `height_cmd` 直接阶跃至 `push_height_target_m = 0.42 m`（同步 RMCS `JumpCommand::height()` 与 `wheel-leg-infantry-v36.yaml`）；
   - 在训练侧通过 `jump_exploration.py` 包装 `ActorCritic.update_distribution`，对主动跳跃前 `1.2 s` 施加精确在策略腿部探索下限 `leg_std_floor = 0.22 -> 0.0`（与 PPO 更新分布完全一致，零 ONNX/推理改动），TensorBoard 记录 `JumpExploration/{leg_std_floor,active_fraction}`。
4. **能力门控三阶段课程（`jump.mastery_curriculum`）**：
   - 以按完成回合数加权的 EMA 指标驱动阶段跃迁并接入冷恢复状态保存：Stage 0 固定标准站高与低目标 `apex [0.43, 0.45] m` 专注破冰起跳 -> 达成 `flown_ema >= 0.70` 且 `release_vz_ema >= 0.95 m/s` 持续 150 iters 后解锁 Stage 1（全站高 `[0.23, 0.42] m` + 高 `apex` + 空中收腿） -> 达成 `tuck_held_ema >= 0.55` 且 `basic_success_ema >= 0.40` 后解锁 Stage 2（移动跳 / 高速跳 / 40 cm 高跳 / 满 `strict_push`），TensorBoard 记录 `JumpCurriculum/*`。
