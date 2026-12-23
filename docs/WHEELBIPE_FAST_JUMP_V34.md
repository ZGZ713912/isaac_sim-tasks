# V34 高速前进跳跃

`foundation-jump-v34` 以 V33 最终课程为基础，并修复了 V33 实训暴露的两项奖励冷启动/退化问题：① 主动跳跃起跳阶段 `air_course` 严格门控的冷启动梯度归零；② 单侧小坎的命令盒停滞规避与撞后收腿前探塑形缺失。策略仍保持 175D 本体观测、6 输出，不向 actor 泄露地形或接触真值。原有普通移动跳跃速度区间 0.5–2.0 m/s、正反方向采样方式和启动进度沿用 V33。主动跳跃仍占全部环境的 18.48%，其中新增的高速前进组按回合独立采样。40 cm 双轮净空、空中收腿、SPIN 和云台课程继承 V33。

## 跳跃冷启动与空中收腿渐进严格化

V32/V33 从第 0 次更新就开启 `earned_push` 硬门控与 $v^2/(2g\cdot 0.08)$ 低速二次折扣（叠加 `energy_shape` 形成 $O(v^4)$ 衰减），同时收腿阶段移除早期单侧探索与过顶点里程碑梯子、`hold_share` 扣留与 `apex_deficit_cost` 在起跳尚未稳固时提前生效，且 `extension_lead_s = 0.22 s` 与 `post_apex_s = 0.03 s` 在中等跳高下窗口紧绷。V34 在 `air_course` 中配置 `strict_push_ramp = [8000, 14000]`（随 `course_updates` 等比例缩放）及 `extension_lead_s = 0.18 s`、`post_apex_s = 0.02 s`：

- 更新 0–8000（`strict_push = 0`）：沿用 V31 经验证的稠密双轮支撑上升速度梯度与基础双侧冲量/25 ms 连续蹬伸确认；有效 `hold_share = stage.hold_share × strict_push` 保持为 0（不扣留离地能量也不施加 `apex_deficit_cost`）；空中收腿塑形保留 V31 的 15% 单侧探索项（`0.85 min + 0.15 mean`）并允许过顶点后的晚收腿先拿到 `tuck_peak_bonus`，确保早期稳步建立起跳与收腿梯度；
- 更新 8000–14000（`strict_push` 线性升至 1）：平滑过渡到严格 `earned_push`（净冲量 + 电机正功截断）、低于 80 mm 弹道上升速度的低速反弹折扣、完整 `hold_share` / `apex_deficit_cost` 门控、纯双侧 `min` 收腿塑形与仅顶点前计分的 `tuck_peak_bonus`；`support_valid` 在 `strict_push >= 0.8`（即 `u ≈ 12800`）切换至严格确认，避免与 `u = 8500` 的 `moving_jump` 启动重叠；
- 更新 14000–25000（`strict_push = 1`）：与 V32/V33 严格起跳防刷分及双侧跨顶点收腿口径完全一致；放宽后的塑形窗口（`extension_lead_s = 0.18 s`、`post_apex_s = 0.02 s`）仅扩大奖励侧 `deploy` 与跨顶点保持间的容错，正式 40 ms 持续收腿、120 ms 正式伸腿窗口与 25 mm 再伸腿验收判据均保持不变。TensorBoard 在 `JumpSequence/jump/strict_push_mean` 记录当前严格度。

## 单侧小坎反射塑形与防拒走

- **去命令盒泄露与渐进高度**：开放高度改为 2–7 cm（第 4000 至 17000 次更新线性解锁），速度拓宽至 0.55–1.35 m/s，车高拓宽至 0.26–0.38 m，并在 `[-0.30, +0.20] m` 随机化起始纵向位置，避免策略通过固定命令盒提前识别并停在第一条坎前。
- **防拒走进度与超时惩罚**：新增单调前沿推进奖励 `bump_progress`（权重 0.8，仅对直立状态下的新最远纵向位移计分，原地或往复不可刷分）；若在合理时限内未进入第一条坎窗口则触发一次 `pre_stall` 事件罚分（`-0.6`）。
- **撞后“收腿抬轮 → 快速前探兜住姿态 → 坎上承重稳态 → 跨过恢复”三段单调塑形**：
  1. 撞坎或进入前沿区后，以平滑 `tuck_prog + clear_prog` 与电机正功系数奖励单侧主动收腿脱卡（上限 0.40/条），取消早期 8° 硬截断以容忍 6 cm 轮盲撞 5 cm 坎的瞬态前倾；
  2. 轮底抬升过坎唇时，按机身前倾角与俯仰角速度动态计算前探捕获目标 `x_target ∈ [0.02, 0.09] m`，奖励撞坎轮在机体系内快速前探并上坎面（上限 0.45/条）；
  3. 撞坎轮在坎面承重后奖励止住俯仰/横滚与保速收腿保持（上限 0.50/条），越过并恢复双腿对称后再给跨过分（上限 0.60/条）与通过事件分（`+1.0`，失败罚分降至 `-0.25`）。
- **窗口冲突项屏蔽**：仅在单侧小坎窗口内屏蔽平地 `level_roll`/`level_pitch`（改由 `bump_level` 3° 死区/4° 尺度约束）、`no_fork`/`no_fork_square`、`leg_diff_action_rate` 与高频振铃惩罚，避免奖励与单侧收腿前探动作正面冲突。TensorBoard 新增 `Bump/{left,right}_mount_sum`、`Bump/impacted_count_per_step` 与 `Bump/pre_stall_count_per_step`。

## 底盘 IMU 臂长与 EKF 观测噪声对齐

V34 使用独立的 `contracts/wheelbipe_real2sim_v34.json`（保留 V32/V33 历史合同不变），与 RMCS 底盘 `Bmi088Ekf` 同步更新两项标定参数：

- `imu_ekf.sensor_position_body_m` 更新为实测 CAD 偏移 `[0.02744, -0.0089, -0.124] m`（补齐原缺失的 `(+2.744, -0.89) cm` 水平偏心，消除高速自旋下的主要离心加速度残差，剩余 `~0.6–0.9 cm` 自旋瞬心偏移由既有 `±2 cm` `lever_arm_offset_error_m` 覆盖）；
- `imu_ekf.ekf_measurement_noise` 由 `0.5 [0.25, 4.0]` 调整为 `20.0 [5.0, 50.0]`（配合 `Q = 2e-4`、1 kHz 加计采样，等效收敛时间常数由 1.58 s 提高至 10.0 s，显著压低自旋残余离心与加减速线性加速度对重力向量的拉偏，同时保留陀螺饱和后的快速恢复）。

## 抗执行器延迟鲁棒性与 9–18 Hz 俯仰–轮速增益约束

针对 V33 实车在 CAN0 轮电机链路延迟升高至 `10.5–12 ms` 时触发 `13–15 Hz` 对称俯仰–轮速自激的问题，V34 在训练侧增加三层互补防护（全部仅作用于 V34 合同，保持 V28–V33 历史合同与标称台架锚点不变）：

1. **共模总线轮延迟与全链路延迟 DR 拓宽（`contracts/wheelbipe_real2sim_v34.json`）**：
   - 轮端 `wheel_ground_dynamics` 保留健康台架标称值（`extra_actuation_delay_ms = 0.9 ms`、`torque_time_constant_ms = 1.45 ms`、`feedback_age_ms = 2.1 ms`），将 DR 上界拓宽至 `extra_actuation_delay_ms ∈ [0.5, 7.5] ms`、`torque_time_constant_ms ∈ [1.0, 4.0] ms`、`feedback_age_ms ∈ [1.0, 4.5] ms`（覆盖实车正常 `4–6 ms` 到异常 `11–13 ms` 轮端滞后），并启用 `shared_bus_delay: true` + `per_wheel_delay_jitter_ms: 0.5` 还原左右轮共享 CAN0 `0x200` 帧时的共模延迟跳变，避免独立双轴均匀采样稀释对称高延迟样本。
   - 同步适度拓宽腿端 `actuation_delay_ms ∈ [3.0, 9.5] ms`、`feedback_age_ms ∈ [1.0, 4.5] ms` 与策略下发 `policy_action_delay_ms ∈ [4.0, 9.0] ms`（标称值均保持 2026-12-18 实测锚点）。
2. **PPO 侧 9–18 Hz 俯仰–轮速正交增益铰链正则（`pitch_wheel_gain_regularization`）**：
   - 与 V28 的 `roll_gain_regularization` 复用同一次融合 actor 前向/反向传播（保持 `type(algorithm) is PPO` 与零额外 update hook 冲突），仅作用于直立（`≤ 20°`）常规模式（`stand/forward/reverse/height/turn/dash/spin`，不约束 `jump/airborne/step_down/bump`），且只约束 `9–18 Hz` 共振频段以保留 `0–8 Hz` 平衡与加速敏捷性。
   - 对 5 个高频对称通道施加按目标平方归一化的无量纲单边铰链惩罚（`weight = 0.005`）：`ωy → wheel (≤ 1.6)`、`ωy → leg (≤ 0.18)`、对称轮 `prev_action → wheel (≤ 0.75，压低高频自回归环路增益至安全低于 1)`、对称 `dq_hip → wheel (≤ 0.28)` 与 `dq_knee → wheel (≤ 0.22)`；TensorBoard 记录 `PitchWheelGainReg/*` 全部通道 RMS 与 loss。
3. **奖励侧振铃频段覆盖扩展（`body_ringing_overrides`）**：
   - 将 `body_ringing` 高频带由 `[5.5, 14.0] Hz` 拓宽至 `[5.5, 18.0] Hz`，并将 `wheel_common_ringing` 权重由 `-0.5` 加强至 `-0.85`，直接覆盖实车 `13–15 Hz` 对称轮力矩振铃峰。

## 课程

第 12000 次 PPO 更新起，每次主动跳跃回合重置时以 35% 概率选入高速组。速度上限从 2.0 m/s 线性提高至第 19000 次更新的 2.7 m/s。高速组目标速度在重置时确定，50% 取 2.5 m/s（受当前速度上限约束），25% 取当前速度上限，25% 在 2.0 m/s 到上限内均匀采样。助跑时间均匀采样 1.8–2.2 s，速度指令在起跳、空中及着地恢复阶段保持一致。其余回合按普通移动跳跃合同采样。

## 奖励和验收

物理速度采用世界水平面速度在底盘水平朝向上的投影，以 m/s 记录。高速组在跳跃请求期间增加连续代价 -1.25 × (sqrt(1 + ((vx-vx_cmd)/0.4)^2)-1)。保持原有主动蹬伸、实际飞行、收腿、净空、再伸腿和着地成功判据。

高速请求成功还要求第一次实际离地速度与目标差值不超过 0.25 m/s，首次着地时速度差值不超过 0.35 m/s，随后满足原有稳定接地窗口。物理候选飞行未确认时，离地速度样本随候选状态重置。速度样本属于奖励和诊断输入。

TensorBoard 在 JumpSequence/jump 下增加 fast 和 over_2_5 两组指标。后者按指令 ≥2.5 m/s 筛选。requested 为完成或终止的请求数，flown、speed_launch、landed、success 的 fraction 均以请求数为分母。runup_vx 为请求前最后的实际水平前进速度，release_vx 和 touch_vx 分别取已确认飞行和实际落地的样本均值。

`scripts/evaluate_wheelbipe_scenarios.py --suite fast_jump --training-profile foundation-jump-v34` 提供 2.0、2.25、2.5、2.7 m/s 与 0.55、0.62、0.705 m 机身顶点的组合评测，仍由原生物理回放判定成功。

RMCS V31 实车配置的 moving_jump_vx_max 为 2.0 m/s，启动时也校验该上限。V34 的新策略经过仿真和实车部署验收后，需要同步更新对应版本的跳跃部署合同与控制配置。
