# V36 静止与低速轮端抗高频抖动

`foundation-jump-v36` 以 `foundation-jump-v35`（含 V34 全 GPU 采样管线、9–18 Hz 俯仰–轮速增益正则、V35 全高度先缩腿再蹬地跳跃、低姿原地起立、主动弹簧杆小坎与下台阶、以及指令死区 Roll 压弯）为基础，针对 V33 实车静止站立日志中暴露的 **18.7–26.6 Hz 50 Hz 策略 Nyquist 两拍轮端极限环抖动**做系统性训练侧治理。策略仍保持 175D 本体观测与 6 轴输出，历史合同（V28–V35）保持逐字节不变。

## 问题根因（V33 实车静止站立日志与 V34/V35 盲区）

1. **实车着地轮端滞后**：V33 静止站立日志中 `tau_meas[k] = 0.67 * tau_cmd[k-1] + 0.15 * tau_cmd[k-2]`（$R^2 = 0.989$），轮端力矩实际响应滞后约 5 ms、叠加反馈与策略排队后全环路滞后可达 10–15 ms；V33 所用 `wheelbipe_real2sim_v29.json` 轮端延迟上界仅 `2.5 ms`，V34 虽已拓宽至 `7.5 ms` + `tau 4.0 ms`，仍有进一步覆盖至 15 ms 轮侧滞后的空间。
2. **V34/V35 存在 18–26 Hz Nyquist 频段盲区**：V33 实测站立轮端目标与力矩颤振峰位于 `18.7–26.6 Hz`（50 Hz 策略逐帧反号，`Autocorr(Δv_target, lag=1) = -0.749`，高站位 `h=0.42 m` 甚至触及 `±4.5 Nm` 力矩帽），而 V34/V35 的 `oscillation`（`6–14 Hz`）、`body_ringing`（`5.5–18.0 Hz`）与 `pitch_wheel_gain_regularization`（`9–18 Hz`）上界全部截止在 18 Hz 以下。
3. **缺少 `wheel_vel -> wheel` 高频反馈通道约束与静止/低速专用轮端平滑惩罚**：V33 回归显示 `v_target` 同时受 `prev_wheel (-0.94)` 与 `v_wheel (+1.06)` 强烈高频驱动，而 V34/V35 的 `pitch_wheel_gain_regularization` 未包含 `wheel_vel -> wheel` 通道，且全局 `action_smoothness_wheel = -0.02` 在静止段偏弱、`torque_smoothness_wheel` 未启用。

## V36 改动（通过 `contracts/wheelbipe_coupled_real2sim_v36.json` 启用）

1. **拓宽共模总线着地轮延迟/时间常数 DR（`contracts/wheelbipe_real2sim_v36.json`）**：
   - 保留 2026-12-18 健康台架标称值（`0.9 / 1.45 / 2.1 ms`），将 `wheel_ground_dynamics` 的 `extra_actuation_delay_ms` 拓宽至 `[0.5, 10.0] ms`、`torque_time_constant_ms` 拓宽至 `[1.0, 5.0] ms`、`feedback_age_ms` 拓宽至 `[1.0, 5.0] ms`，保留 `shared_bus_delay: true` 与 `per_wheel_delay_jitter_ms: 0.5`。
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
