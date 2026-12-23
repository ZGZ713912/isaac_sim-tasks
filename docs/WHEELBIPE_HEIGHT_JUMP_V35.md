# V35 全高度一致起跳（先缩腿再蹬地）

`foundation-jump-v35` 以 `foundation-jump-v34`（含全 GPU 采样管线、V34 冷启动起跳与空中收腿渐进严格化、单侧小坎反射塑形、IMU 臂长/EKF 标定与 9–18 Hz 俯仰-轮速抗延迟鲁棒性）为基础，针对实车及仿真暴露的「不同站立高度下起跳高度与稳定性严重分化，高站位（0.36–0.42 m）远不如低站位（0.23–0.25 m）」问题进行系统性修复。策略保持 175D 本体观测、6 轴输出，不向 actor 引入接触、地形或特权状态。

## 问题根因（V28–V34 与实车对照）

1. **高位起跳训练域盲区与复位偏差**：V28–V34 的 `pre_jump_height_range_m` 仅覆盖 `[0.25, 0.36] m`（`validate()` 甚至禁止超出 `release_height_m = 0.39 m` 或低于 `crouch_height_m = 0.25 m`），且主动跳跃车道始终以默认站高（约 `0.305 m`）复位、评测网格也全部写死 `height = 0.305 m`，导致 `0.36–0.42 m`（含实车键盘 `Q` 键直达的 `0.42 m`）与 `0.23–0.25 m`（`E` 键）从未得到充分起跳训练与验证。
2. **未真正强制「先缩腿、再蹬地」**：V31 的 `early_push_s = 0.10 s` 与 V32–V34 `air_course` 将蹬地窗口直接开在 `elapsed >= 0`，叠加下蹲追踪总回报（约 0.3）远小于起跳/腾空/收腿总回报（约 20+）且一旦 `push_duration > 0` 即关闭下蹲奖励，策略学到在 `t ≈ 0.12–0.19 s` 就提前发力蹬地：低位本身已缩腿因而拥有完整 14–16 cm 蹬伸行程；中高位（0.305–0.42 m）尚未蹲到 `0.25 m` 就开始蹬地，直接损失 4–6 cm 行程并触发发力时机与收腿时钟碰撞。
3. **固定 0.35 s 下蹲时长对高位不物理可行**：从 `0.42 m` 蹲至 `0.25 m`（Δh = 0.17 m）若强行压缩在 `0.35 s` 三次曲线内，峰值向下加速度达 $6\Delta h/T^2 = 8.33\ \text{m/s}^2$（0.85 g），轮端法向载荷跌至约 0.15 BW 接近失载，导致俯仰失稳、触底重砸与蹬伸延后（超出旧的固定 `max_push_start_s = 0.45 s`）。
4. **RMCS 部署端 `JumpCommand::height()` 硬编码 `0.305 m`**：实车 `rmcs_core/.../wheel_leg/jump.hpp` 在下蹲段未记录起跳瞬间高度 `start_height`，硬编码从 `kStandingHeight = 0.305 m` 插值到 `0.25 m`，高站位按跳瞬间高度指令台阶骤降（最大 -11.5 cm），进一步诱发失载与提前放弃蹬伸。部署 V35 时需同步在 RMCS `JumpCommand` 记录起跳前 `policy_height_` 并按同一外部指令公式计算自适应下蹲时长。

## V35 改动（全部通过 `contracts/wheelbipe_coupled_real2sim_v35.json` 启用）

1. **全高度起跳采样与闭链 IK 原位复位**：
   - `pre_jump_height_range_m` 拓宽至全作业高度 `[0.23, 0.42] m`，第 `1800→7500` 次更新线性放开（早于 `strict_push_ramp [8000, 14000]`）；
   - `pre_jump_height_sampling` 分配 35% 聚焦高站位 `[0.35, 0.42] m`、15% 直击实车快捷键预设 `{0.23, 0.305, 0.42} m`，其余 50% 在当前区间均匀采样；
   - `pre_jump_reset_to_height: true` 使跳跃车道在重置时通过闭链查表（`ResetLookup`）直接复位到 `pre_jump_height` 并按碰撞支撑贴地，保证高/低站位在起跳请求到来前已稳定站立。
2. **纯外部指令的站高自适应平滑下蹲参考（`crouch_profile`）**：
   - 下蹲目标 $h_c = \min(h_0, 0.25\ \text{m})$（低于 `0.25 m` 时平顺保持当前低姿，不再先抬升 2 cm 再下压）；
   - 下蹲时长 $T_c(h_0) = 0.35 + \max(0,\ h_0 - 0.305)\times 1.75\ \text{s}$：`h0 ≤ 0.305 m` 维持 `0.35 s`，`0.36 m` 为 `0.446 s`，`0.42 m` 为 `0.551 s`，全高度区间三次下蹲峰值向下加速度均控制在 `≤ 0.34 g`（轮载 `≥ 0.66 BW`）；
   - 蹬地窗口、飞行相位（含空中收腿气簧补偿窗口 `ref["flight"]`）与 `post_jump_handover` 时长随 `T_c(h_0)` 同步平移，`outcome_seconds` 放宽至 `4.7 s`，仍严格仅依赖外部指令参数与经过时间。
3. **「先缩腿再蹬地」渐进门控与下蹲稳定性约束（`active_sequence.crouch_course`）**：
   - 将 `air_course` 蹬地计分与 `earned_push` 窗口对齐到 `[T_c(h_0) - 0.08 s,\ T_c(h_0) + 0.12 s]`（不再在 `t = 0` 提前开放，且 `max_push_start` 随 `T_c(h_0)` 自适应后移，不再误杀高位下蹲后的正常蹬地）；
   - 统计下蹲期双轮接地有效最小机身高度与完成度 `crouch_progress`（达到 `≤ h_c + 0.015 m` 即满分），对需要下蹲的回合发放单调一次性里程碑奖励 `+1.0`；
   - 新增独立奖励项 `jump_crouch_stability`：下蹲期且尚未蹬地时，对单轮载荷低于 `0.25 BW` 的失载行为施加 `-3.0/s` 二次惩罚，并对超过 `4°` 死区的俯仰晃动施加 `-0.4/s` 惩罚，抑制高位下蹲自由落体失载与甩头；
   - 沿既有 `strict_push_ramp [8000, 14000]` 将 `crouch_progress` 渐进耦合进 `release_energy_bonus`、延迟 `push_payment`、`height_credit`（最小保留系数 `0.25`）以及 `curriculum_succeeded`（`strict_push >= 0.8` 时要求 `crouch_progress >= 0.80`），在保留更新 0–8000 冷启动梯度的同时确保终态必须先蹲到位再全力蹬地。
4. **分站高段 TensorBoard 诊断与专项评测网格**：
   - TensorBoard 在 `JumpSequence/jump/` 下按起始站高分三段（`low_stance < 0.28 m`、`mid_stance 0.28–0.36 m`、`high_stance >= 0.36 m`）独立记录 `requested_episodes_total`、`flown_fraction`、`success_fraction`、`rise_mean_m`、`clearance_mean_m`、`release_pitch_abs_mean_deg`、`crouch_min_height_mean_m`、`crouch_progress_mean`、`crouch_min_load_bw_mean`；
   - `scripts/evaluate_wheelbipe_scenarios.py --suite height_jump --training-profile foundation-jump-v35` 覆盖 `height ∈ {0.23, 0.25, 0.305, 0.36, 0.39, 0.42} m × speed ∈ {0, 1.0} m/s × apex ∈ {0.55, 0.62, 0.705} m` 36 组场景。

## RMCS 部署端同步契约

V35 导出部署到实车时，需与 RMCS `wheel_leg/jump.hpp` 及 `wheel_leg_controller.cpp` 同步：

1. `JumpCommand::request(now, start_height)` 记录起跳瞬间 `*policy_height_`；
2. `JumpCommand::crouch_height()` 取 `std::min(start_height_, kCrouchHeight)`；
3. `JumpCommand::crouch_duration()` 取 `kCrouchSeconds + std::max(0.0, start_height_ - kStandingHeight) * kCrouchExtraSecondsPerMeter`（`1.75 s/m`，由 `scripts/generate_jump_policy_header.py` 从合同导出）；
4. `JumpCommand::height(now)` 在 `kCrouch` 阶段从 `start_height_` 平滑三次插值到 `crouch_height()`，并在 `kPush` / `kFlight` / `kRecover` 使用同一 `crouch_duration()` 与 `crouch_height()`。
