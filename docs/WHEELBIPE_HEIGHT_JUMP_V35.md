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
5. **低姿收腿贴地原地起立复位（`low_crouch_standup_reset`）**：
   - 仅作用于 `stand` 车道的 `50%` 复位（从 `u = 0` 全程保留，其余车道复位完全不变），面向实车自起（`JointReferenceRecoveryController`）与上台阶收腿（`StepUpController::kRetractToCom`）转接 RL 的瞬间工况；
   - 左右对称收腿采样 `leg_length ∈ [0.162, 0.21] m`（机械膝内角 `≈ 40.0°–53.5°`，直立机身高度 `≈ 0.223–0.271 m`，位于默认站高 `0.305 m` 以下并覆盖实车交接点 `0.230–0.232 m`），腿摆角 `[-0.12, +0.12] rad`（轮子位于车体下方），机身俯仰扰动 `[-5°, +5°]`；
   - 通过 `CollisionSupport.ground_minimum_z` 按精确轮圆柱底部与非轮碰撞包络直接贴地放置（`+2 mm` 余量、无悬空下落），初始机身与关节/轮速全部归零；
   - 对该子集设置 `immediate_position_hold: true`，在 `t = 0` 立即锁定 `PositionHold` 原点锚点（跳过常规 `0.3 s` settle 豁免窗口），强约束低姿起立过程原地垂直站起、抑制前漂；同时 `25%` 样本目标高度直击 `0.305 m` 默认站高预设；
   - TensorBoard 在 `StandupReset/` 下记录 `active_envs`、`completed_episodes_total`、`success_fraction`、`terminated_episodes_total`、`drift_max_mean_m`、`pitch_max_mean_deg`、`height_error_mean_m`；配套 `scripts/evaluate_wheelbipe_scenarios.py --suite low_standup --training-profile foundation-jump-v35`（27 组场景，从 `t = 0` 计水平总漂移）。
6. **主动弹簧杆式单侧小坎塑形（`bump_overrides.reflex_reward.mode = "active_suspension"`）**：
   - 替换 V34 的向前甩腿兜姿目标（`x_target ∈ [0.02, 0.09] m`），改为贴坎快收、车身如履平地的主动悬架塑形（仍保持纯本体观测、无前视地形输入，且 V34 历史合同保持不变）；
   - **极速垂向上收（`lift_bonus = 0.55`）**：记录首次触发爬坎时刻 `climb_start_at`，在 `0.10 s` 响应窗内给满分、超时后平滑衰减至 `0.55` 保底（不切断冷启动梯度），并将姿态核 `upright_sigma_deg` 由 `12°` 收紧至 `6.5°`；
   - **中立悬架位贴坎滚上（`mount_bonus = 0.35`）**：去掉正向鼓励前探的偏置，改为同时居中对齐机身原点与对侧轮 X 坐标的双边高斯核（`neutral_x_sigma_m = 0.045 m`），既引导撞坎滞后轮及时拉回机身正下方上坎唇，又抑制过度前甩劈叉；
   - **坎面稳态与跨过收紧（`top_bonus = 0.55`、`cross_bonus = 0.65`）**：`pitch_arrest` 改为对称约束俯仰角速度 `|wy|`（`4° / 0.7 rad/s`）并叠加中立对齐项与 `ratio/0.65` 保速项；`cross_bonus` 叠加峰值姿态衰减核且上限收紧至 `8°`；单条通过门槛调整为 `max_tilt_deg = 6.5°`、`min_speed_ratio = 0.55`、`max_height_dev_m = 0.04 m`；
   - **仅解耦垂向、保留 35% 前后防劈叉与更强平顺约束**：窗内不再一刀切清零 `no_fork` / `no_fork_square`，改为 `scaled_during_window: 0.35` 抑制主动前后劈叉，同时放行 `leg_diff_action_rate` 保证单腿快速缩腿；`bump_level` 调整为权重 `-0.40`（死区 `1.5°`、尺度 `3.5°`），`bump_body_vz` 加强至 `-3.0`；TensorBoard 新增 `Bump/{left,right}_fork_m_sum`、`Bump/{left,right}_lift_time_s_sum` 与 `Bump/{left,right}_lift_done_count`。
7. **主动弹簧杆式下台阶 Z 轴平稳与先探地后降高（`step_down_overrides.support_recovery.mode = "active_suspension"`）**：
   - 保持纯本体观测，与单侧小坎统一为「腿吸收起伏、车身如履平地」口径（V24–V34 历史合同保持不变）：
   - **不对称单轮离台满梯度下探 + 上台腿限位保护**：修复斜下台阶单轮先离台时下探惩罚被 `.mean(-1)` 折半的问题（改为按离台轮数求均值）；单轮仍在 `22–24 cm` 高台阶上时，参考高度下限保护为 `max(hold_height, upper + 0.233 m)` 避免逼迫上台腿顶死 40° 机械限位引发滚转，待第二轮也离台后再连续无缝平滑过渡到 `hold_height`；
   - **严格「双轮持续着地稳住 → 再平滑降高」**：要求双轮在下地面连续承重满 `dual_support_hold_s = 0.08 s` 才锁定 `dual_hold_done` 并启动 `return_s = 0.48 s`（窗口 `window_after_landing_s = 0.70 s`）的三次平滑降高，且 `calm` 与 `success` 同样受 `dual_hold_done` 门控，防止提前塌身刷分；同时 `body_ringing` / `roll_damping` 在 `~dual_hold_done` 期间放行，允许左右腿自由异步垂向下探，而 `no_fork` 持续约束前后不劈叉；
   - **强化 Z 轴平稳、防提前掉高与触地里程碑**：落地前若车身低于目标高度则施加 `1.8×` 不对称塌身惩罚，并将误差尺度收紧至 `0.025 m / 0.025 m / 0.20 m/s`、权重增强至 `step_down_body_height = -2.2`、`step_down_leg_reach = -2.2`、`step_down_vertical_speed = -1.0`、`step_down_level = -2.0`（死区 `1.5°`、尺度 `2.5°`），`calm/success` 倾角收紧至 `4.5° / 8.0°`；新增平顺单轮触地里程碑（`+0.35`/轮）与双轮平稳接地保持里程碑（`+0.60`），以及 TensorBoard 指标 `Mixed/step_down/pre_land_drop_max_m_mean` 与 `Mixed/step_down/dual_hold_done_fraction`。
8. **恢复 V28 级弧线 Roll 压弯并仅屏蔽小幅/短按 A/D 方向微调（`cornering_overrides.reference_mode = "command_deadzone"`）**：
   - **V33 压弯失效根因**：V33 将压弯门控改为实测 `speed * yaw_rate` 并把死区/满压弯抬高到 `activation = 1.0`、`release = 0.75`、`full_bank = 2.1 m/s²`（`1.0 m/s²` 处 smoothstep 仅剩 `9% ≈ 0.53°`，`1.2 m/s²` 仅 `1.8°`），叠加实测转向滞后/欠转正反馈（策略通过压低 `yaw_rate` 避开压弯与腿差代价）以及固定车高几何钳位（`h = 0.42 m` 被压死在 `2.85°`），导致一般弧线与高速弯几乎完全无压弯（MuJoCo 实测 `a_cmd = 1.5–2.5 m/s²` 时 V33 仅 `0.55°–1.97°`，而 V28 为 `8.15°–13.60°`），高位弯道易翻车。
   - **指令驱动小死区 + 5 帧可观短按保持 + 快速满压弯**：改为基于外生指令侧向加速度 `intent = clamp(vx_cmd * wz_cmd, ±2.5)`（杜绝欠转规避压弯的 reward hacking），仅对小幅方向微调设紧凑死区（`activation_m_s2 = 0.45`、`release_m_s2 = 0.35 m/s²`），并引入 `onset_hold_s = 0.10 s`（恰好对应 50 Hz 策略的 5 帧历史窗口，完全 Markov 可观测）滤除 `≤ 0.08 s` 的键盘 A/D 短按微调；超过死区后在 `[0.35, 0.85] m/s²` 内三次平滑过渡，自 `full_bank_m_s2 = 0.85 m/s²`（`4.95°`）起即达到 100% V28 物理压弯角 `atan(a_lat / g)`（`2.5 m/s²` 达 `14.30°`，`max_bank_deg = 14.5°`，`reference_tau_s = 0.18 s`）。
   - **极值站高自适应（`fixed_height_bank = false`）**：沿用 V28 的 `reachable_stance`（`reach_margin_m = 0.005 m` 使 `[0.23, 0.42] m` 直立车高零偏移），常规站高 `0.28–0.36 m`（含 `0.305 m`）车高不变，高位 `0.42 m` 或低位 `0.23 m` 大弧线时平滑微调参考车高以提供完整 `14.3°` 压弯行程、避免高位侧翻；同时调整 `arc_commands_overrides`（`probability = 0.70`、`correction_fraction = 0.24`、`correction_max_m_s2 = 0.32 m/s²`，其中 `35%` 为 `0.04–0.08 s` 高幅 A/D 短按脉冲样本以显式训练短按不晃）并平衡权重（`motion_roll = -0.6`、`arc_height = -0.8`、`cornering_leg_reach = -1.2`、`cornering_low_wheel_load = -1.8`）；V33/V34 历史合同保持不变。

## RMCS 部署端同步契约

V35 导出部署到实车时，需与 RMCS `wheel_leg/jump.hpp` 及 `wheel_leg_controller.cpp` 同步：

1. `JumpCommand::request(now, start_height)` 记录起跳瞬间 `*policy_height_`；
2. `JumpCommand::crouch_height()` 取 `std::min(start_height_, kCrouchHeight)`；
3. `JumpCommand::crouch_duration()` 取 `kCrouchSeconds + std::max(0.0, start_height_ - kStandingHeight) * kCrouchExtraSecondsPerMeter`（`1.75 s/m`，由 `scripts/generate_jump_policy_header.py` 从合同导出）；
4. `JumpCommand::height(now)` 在 `kCrouch` 阶段从 `start_height_` 平滑三次插值到 `crouch_height()`，并在 `kPush` / `kFlight` / `kRecover` 使用同一 `crouch_duration()` 与 `crouch_height()`。
