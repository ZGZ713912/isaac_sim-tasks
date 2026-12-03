# V10 前后速度跟踪与驻停

`foundation-jump-v10` 使用 `contracts/wheelbipe_foundation_jump_v10.json`，开发分支按 `V10-motion-tracking` 命名。它基于 V9，保留 14 种任务的配额、课程时钟、地形、跳跃序列、real2sim v3.2、TGS 64/0、200 Hz 物理反馈、50 Hz 策略、腿 PD 80/1.5 和执行器边界。正常实验从全新 actor、critic 与空 Adam 开始，总预算仍为 20000 个 PPO 更新。

本版本修改普通有符号平移目标、actor 的时间上下文和方向诊断。配置、数学测试和原生接线通过均不表示训练后的前进、倒退或驻停已通过行为验收；增加环境数或更新次数也不提供这种保证。

## V11：移除台阶跳，扩展移动跳跃

`foundation-jump-v11` 使用 `contracts/wheelbipe_foundation_jump_v11.json`，分支为
`dev/V11-no-stair-moving-jump`。它从 V10 移除 `platform` 任务及箱体配置，保留坡道、
下阶、颠簸、球堆、运动跟踪和 175/78/6 接口。移除的 11% 配额全部转给普通 `jump`，
其占比从 13% 增至 24%，其他任务配额保持不变。

普通跳跃车道仍有一半接收前后向移动命令，最终速度绝对值范围由 0.3–1.0 m/s
扩大到 0.3–1.5 m/s；沿用第 2000–7000 次更新的渐进解锁。另一半保留原地跳跃。
坡道跳跃沿用 V10 配置。下阶采用逐轮支撑和落地回收奖励。台阶跳从本 profile 的训练和回归评测任务中移除。
[下台阶训练](WHEELBIPE_SLOPE_STEP_DOWN.md#v11-逐轮下阶支撑)
此处 1.5 m/s 是命令目标，尚未证明策略能在此速度下完成跳跃。

V11 是独立实验，从全新 actor、critic 和空 Adam 开始。使用现有入口的
`--training-profile foundation-jump-v11` 显式选择。

### V11 实车辨识合同

V11 随训练 profile 加载 `contracts/wheelbipe_real2sim_v11.json`。该合同绑定腿部 v3.2、11 月 8 日双轮扫频的 v2.1.0 轮响应和 RMCS 的编码格式。启动时校验两个模型的来源与哈希，并读回 PhysX 的附加轮惯量、关节静／动摩擦和 native 力矩限值。

- 腿部使用 DM 速度滤波、反馈年龄和力矩延迟的 200 Hz 等效模型，保留左右四轴实测动摩擦、11 月 12 日重拟合的物理气簧和髋／膝惯量范围。策略与腿 PD 使用同一轴的编码器零位偏置。位置使用 `2π/65535 rad` 的展开编码网格，速度使用 `90/4095 rad/s`，满量程为 ±45 rad/s。观测层继续使用 v2 噪声和帧龄，以覆盖未独立标定的偏差。
- 轮侧在 15.62 输出轴坐标下使用左右独立的惯量与正反向动摩擦。名义总惯量为左 0.00430495、右 0.00435688 kg·m²。PhysX 只添加扣除已有 CAD 惯量后的部分。左 5.5 ms、右 7.5 ms 聚合延迟按物理步插值一次。右侧是置信度较弱的空载拟合。策略与轮速度环使用 C620 的一个转子 rpm 网格，折算为约 0.006704 rad/s 的轮轴速度步长。
- 整车质量、质心和接触域使用认证 CAD 与 v2 随机化范围。静态脱开力和负载高速力矩包络仍使用 v2.0.2 先验。竖直重力录包、松链条站立估计、温度变化、负载摩擦和背隙仍需可分离的参数或独立验证。旧站立窗口拟合的轮侧神经残差保留在离线研究中。
- V11 的 v2 real2sim 合同使用 1:1 串联弹性腿传动，四轴刚度为 950 N·m/rad、阻尼为 0.65 N·m·s/rad、总背隙为 0°。这些是固定策略的闭环拟合。原关节附加 armature 及其随机化全部转移到显式的电机侧。PhysX 保留连杆和轮的 CAD 惯量，DM 滤波、量化及反馈年龄均作用在电机侧编码器。普通训练显式选择 `--physics-hz 400 --policy-hz 50`。每两个 2.5 ms 物理步更新一次 PC 反馈 PD 和执行器延迟，间隔内重算弹性反力与物理气簧力。每个动作含八个原生物理步和四个反馈周期。

原生回执的 `native.domain.wheel_response` 记录轮端读回值与时序，`native.real2sim` 记录实际加载的腿部合同、时序范围和两份气簧模型哈希。V8 和 V10 的 Wheelbipe 冻结训练已启用腿部 v3.2。旧 `flat_base_finetune_v10` 属于另一条训练入口，使用自己的合同。

### V11 振荡奖励

2026-11-17 实车录包中，V10 近静止段的腿速、轮力矩指令和车体俯仰同在约 10 Hz 出峰。左轮 526 次到帽起点中有 513 次是新目标在同一轮速反馈下把误差推过 9 rad/s。V11 将这两个现象写入平地稳定段的训练目标。

- 每个 5 ms 物理步采样左右各自的髋膝平均速度，以及两轮按部署速度 P 环计算、经软件帽截断的力矩指令。二阶因果带通的半功率点为 6 Hz 和 14 Hz。带内腿速以 1 rad/s、轮指令以 4.5 N·m 归一化，按两轴平均平方值 `x` 计算有界成本 `x/(1+x)`，策略周期内取时间平均。腿、轮两项权重分别为 −0.6、−0.4。
- 每次 20 ms 动作更新的首个物理步，在同一轮速反馈下比较新旧目标对应的未限幅力矩。新目标在当前方向增加的超帽力矩除以 4.5 N·m、逐轮截在 0–1，取两轮平均，权重为 −0.6。该成本允许目标退出饱和及减小超帽误差。继承的奖励入口对这三项统一乘一次策略周期。
- 仅平地站立、前进、倒退、变高、转向、冲刺和自旋车道参与。首次双轮承载及速度或转向指令变化后各有 0.3 s 宽限，单次 ≥1 cm 的高度指令改变也触发宽限。首次承载后短时失载仍保留计量。跳跃、空降、坡道、下阶、颠簸和球堆继续使用各自的过程目标。

训练 event 的 `Port/oscillation/all/*` 与 `Port/oscillation/stand/*` 记录带内 RMS、指令接近 4.5 N·m 的轮样本比例、大阶跃、新目标导致的跨帽比例及有效采样数。`eligible_physics_samples` 按 200 Hz 反馈时钟计数，策略阶跃按 50 Hz 计数。零覆盖的指标记为缺测。`Port/leg_transmission/*` 记录每个策略观测时刻的平均绝对扭角、最高电机侧转速及请求超过仿真连杆力矩上限的轴样本比例。`Perf/physics_steps_per_update` 和 `Perf/feedback_steps_per_update` 分别记录每个 PPO 更新的原生物理和反馈步数。训练效果以同工况振荡、速度跟踪、制动、跳跃和下阶的回归结果评估。

### V11 固定策略振荡复现

只读入口 `scripts/evaluate_wheelbipe_oscillation.py` 可以用同一 V10 actor 并行评测刚性 V11 和 1:1 串联弹性模型。候选模型把每轴附加 armature 移到显式电机侧转动惯量，原生连杆、轮和闭链仍由 PhysX 求解。电机侧状态送入现有 DM 滤波、量化与时序，传动反力按两端转角差和转速差计算。电机端和连杆端分别承受反向和正向的同一反力。主动输入来自原有策略和控制器。

省略 `--cases` 时，评测直接构造正式 V11 的 400 Hz 串联弹性模型，回执中的工况名为 `training_real2sim`。使用 `--cases contracts/wheelbipe_oscillation_probe_cases_v1.json --physics-substeps 2` 可在 400 Hz 重跑刚性对照及其他候选。参数用于复现指定工作点的闭环行为，刚度和阻尼仍需独立的机械辨识。

对照背隙时选择 `--cases contracts/wheelbipe_oscillation_backlash_probe_cases_v1.json`。矩阵在同一串联刚度和阻尼下比较多档机械背隙，并包含刚性对照。参数 `backlash_total_deg` 表示每轴两次啮合边界之间的总角宽，允许给一个标量或按左髋、左膝、右髋、右膝给四个量，缺省为零。例如总宽 0.10° 对应两侧各 0.05° 的游隙。游隙内传动反力为零，跨越啮合边界的步使用弹簧势能差求平均反力，并按啮合时间比例计入耗散。比较回执记录每轴的游隙内采样比例。该矩阵用于背隙敏感性评测，实车背隙宽度需要单独测量。

原生脚本保存每条轨迹的 200 Hz 编码器和连杆腿速、俯仰、轮速、轮力矩指令、传动扭角与连杆力矩请求。比较脚本读取 RMCS 录包的连续有控制权窗口，输出三路 6–25 Hz 谱峰、6–14 Hz RMS、轮力矩指令近帽比例、相干度和相位。幅度筛选为腿共转 RMS 至少 0.5 rad/s、轮指令近帽比例超过 10%。频率筛选为腿共转、俯仰和轮指令的三个主峰都在 10–12 Hz，彼此最大差距为 1 Hz。筛选同时检查姿态、速度跟踪和回合连续性。双轮载荷均超过 2 N 的样本比例作为单独诊断。

复现使用 V10 检查点 SHA-256 `301301b4d945c351d94b3fbfd91c7089c36883c1a71867aa81a08d3cd5e1a98a`，录包 SHA-256 `fa74111dc282d02a5c9ba1ba19af66afacb04ecce3b524145baadfab7d8a38ea`。表中时间均为录包相对首样本的时间，高度命令为 0.305 m。

| 工况 | 前进命令 m/s | 偏航命令 rad/s | 录包窗口 s |
| --- | ---: | ---: | --- |
| 近站立 | 0 | 0.122239094 | 59.5–61.5 |
| 行驶 | 0.833301596 | 0.041705103 | 70–74 |
| 较快行驶 | 1.30873553 | 0.02732403 | 78–82 |

以下命令评测近站立工况。比较脚本可以用 `--require-case` 要求所选工况的全部重复轨迹通过，未通过时返回 2 并保存对照数据。

```sh
"$WHEELED_RL_PYTHON" scripts/evaluate_wheelbipe_oscillation.py \
  --checkpoint "$V10_CHECKPOINT" \
  --output .codex/report/oscillation/stand --command 0 0 0.122239094 \
  --repeats 8 --seed 220 --steps 400
"$WHEELED_RL_PYTHON" scripts/compare_wheelbipe_oscillation.py \
  --sim .codex/report/oscillation/stand --recording "$V10_RECORDING" \
  --record-window 59.5 61.5 --sim-window 4 8 --require-case training_real2sim \
  --output .codex/report/oscillation/stand-comparison.json
```

### V11 平地高速弧线

入弯用有符号的 `a = vx_cmd * yaw_cmd` 决定向心侧。车体 +y 是左侧，内倾参考为 `atan(a / 9.81)`。同一偏航方向在倒车时对应相反的内侧腿。内侧轮在车体坐标下的向下伸达量缩短，外侧轮伸长。以 CAD 轮距约 0.437 m 和原有 2.5 m/s² 命令上限估算，稳态参考约为 14.3° 内倾和 11.1 cm 左右伸达差。参考采用 0.2 s 一阶过渡，直行和原地自旋回到水平。

用 CAD 轮胎外形和两腿 40–110° 行程算平地可达的高度区间，每侧留 1 cm 行程余量。只有原高度超出该区间时，奖励中的高度参考才移到最近的可达值。高速高位时这给外侧腿腾出行程，低位时则给内侧腿保留缩短余量。策略仍收到原始高度、前进及偏航命令。

有效弧线的 `level_roll` 和三个既有 x 轴姿态项改按内倾误差计算，俯仰、速度、偏航跟踪及翻倒终止继续生效。新增伸达差误差成本和 200 Hz 较轻侧支撑不足成本，权重为 −1.0 和 −1.5。支撑成本以整车重力的 18% 为较轻侧的参考下限。只在平地转向、前进、倒退和冲刺车道启用。坡道跳跃、下阶和空降使用原有目标。

从阶段速度上限达到 1.5 m/s 起，普通速度组中抽中弧线的部分样本改在该阶段速度上限的 80–100% 练习，偏航集中在允许区间的上段。低速和直线仍参加训练，末段阶段上限仍为 2.7 m/s，命令 `|vx*yaw|` 上限仍为 2.5 m/s²。

`Port/cornering/*` 用原有训练 event 记录内倾、伸达差、速度与偏航误差和轮端承载。独立 `--suite arc` 专测 1.5/2.7 m/s、0.305/0.42 m 高度命令和四个前后左右方向。先直行 2 s，再入弯，8 s 时回直行。专项判据同时检查持续行驶、偏航、终止和腿部伸达差。较轻轮承载及 ≤2 N 的 5 ms 样本占比单列为诊断，实际离地和 2 ms 容差仍按长期验收口径测量。

## V12 减振权重和小球专项评测

训练入口用 `--training-profile foundation-jump-v12 --physics-hz 400 --policy-hz 50` 选择该版本，反馈 PD 为 200 Hz。针对 V10 录包中腿与轮力矩在约 10 Hz 的同频摆动，V12 将 6–14 Hz 腿共转和轮力矩带通奖励权重由 −0.6、−0.4 调为 −1.2、−0.8。新轮目标致饱和代价权重为 −0.6。三项通过现有 `Mixed/reward/*` 和 `Port/oscillation/*` TensorBoard 指标观察，站立三档高度和直行分别做固定指令回放。

V12 将原来小球的 1.5% 训练配额转给站立，站立配额为 12%。主训练用 `BallField/simulated_bodies` 记录零小球刚体。球场的几何、材料和判据由 `scripts/evaluate_wheelbipe_scenarios.py --suite balls --training-profile foundation-jump-v12` 的独立 0-PPO 评测加载。

## V13 平地站立和匀速行驶的动作平滑

用 `--training-profile foundation-jump-v13 --physics-hz 400 --policy-hz 50` 启用 CAPS。V13 沿用 V12 的课程、real2sim、200 Hz 反馈和带通振荡奖励。CAPS 用确定性 actor 均值的最后两个输出计算轮速目标差，在 PPO 更新的同一次反向传播中计入损失。回报、探索采样和价值目标沿用原训练流程。部署继续使用五帧 175D 观测与六维动作。[CAPS 原论文](https://arxiv.org/abs/2012.06644)

- 空间项对五帧观测施加 10–12 Hz 的连续相位扰动。俯仰陀螺幅值为 0.05 rad/s，每侧髋膝共转速度幅值为 0.10 rad/s。同侧两轴共享扰动。轮速目标的尺度使用归一化动作单位，初始损失权重为 0.2。
- 时间项比较同环境、同回合的相邻合格帧，初始权重为 0.002。每个 PPO mini-batch 分别从该 rollout 的合格观测和连续帧对中均匀抽取至多 256 份。两项权重可分别通过 `--caps-spatial-weight` 和 `--caps-temporal-weight` 选择，零权重关闭对应计算。
- 合格样本来自平地站立、前进和倒退车道。两轮连续承重、接近直立、指令稳定以及同一种运动状态都需要持续 0.5 s，偏航指令绝对值须在 0.20 rad/s 内。指令变化、单轮失载和复位会重新计时。近静止空间样本要求实际平面速度不超过 0.06 m/s、平面指令不超过 0.25 m/s。时间项只用近静止且指令不超过 0.04 m/s 的相邻样本。
- 匀速直行和倒退只使用空间项。前后指令绝对值至少为 0.08 m/s，实际纵向速度同向且低通速度至少为 0.08 m/s。平面速度跟踪误差容差为 0.09 m/s 加前后指令绝对值的 12%。用两级时间常数各为 0.12 s 的速度低通估计加速度，平面低频加速度须在 0.35 m/s² 内，瞬时速度与低通速度差须在 0.18 m/s 内。低通仅用于挑选训练样本，抖动仍保留在 actor 的传感器观测中。启动、刹车、急转、跳跃和地形课目保留原 PPO 目标。切零后的刹车段须等实际速度降下来并满足近静止条件，才重新加入正则。
- `CAPS/spatial_standstill_samples` 与 `CAPS/spatial_cruise_samples` 分别记录两种空间样本数，`CAPS/temporal_pairs` 记录时间帧对覆盖量。 `Loss/caps_spatial`、`Loss/caps_temporal` 记录归一化轮动作平方差，`Loss/caps_weighted` 记录计入 PPO 的加权损失。回放验收分别观察站立、匀速前进和匀速倒退的 10–12 Hz 腿轮 RMS，也检查平面漂移、速度跟踪、起步、急停、转向和跳跃。

## 普通平移目标

速度 `vx` 是世界水平速度投影到归一化的车体水平朝向；正方向与原命令一致。它只用于奖励、诊断和独立评测，不作为 actor 输入。误差 `e = vx - vx_cmd`，新奖励为每秒密度：

```text
motion_tracking = exp(-(e / 0.20 m/s)^2)               weight +2
motion_error    = sqrt(1 + (e / 0.25 m/s)^2) - 1       weight -1
```

两项对正反方向对称。误差成本在远离目标时仍有斜率，不使用原有 ±1 m/s 误差截断，也没有名为 sigma 实际却乘在误差上的隐含缩放。原入口统一乘一次 policy dt；这些项内部不再乘 dt。原 `stand_still_lin_vel`、V9 位置保持和位置漂移奖励继续生效。

普通工况在出生 0.3 s 后使用新项，同时将旧 `track_lin_vel_xy` 和 `track_lin_vel_xy_square` 置零，避免重复计费。出生宽限、有效跳跃/空降请求及 V9 下台阶穿越窗口保持旧平移项，且不支付新项；其跳跃、落地和下台阶专用奖励沿用 V9。`stand_still_deadzone_threshold` 在 V10 收紧到 `1e-6 m/s`，避免将非零的小速度要求当作停车惩罚。

## 175/78/6 观测与动作合同

actor 输入为五个现有 35D 帧，顺序为 `[t, t-20ms, t-40ms, t-60ms, t-80ms]`，展平后为 **175D**。每帧继续包含命令、高度要求、带既有噪声/延迟的 IMU、关节位置和速度、上帧动作、既有控制上下文；裁剪和缩放在入历史之前完成。历史为网络提供轮腿与姿态的时间变化，不能将其宣称为已经验证的车体速度估计器。

critic 仍为 **78D**，动作仍为 **6D**，网络隐藏层继续为 256/128/64、ELU。真实平移速度、位置锚点、接触、地形和球状态不能进入 actor 历史。父类的辅助 `policy_hist` 保持原单帧配置，实际 actor 读取 `policy`。

历史每个策略 tick 只推进一次，重复读取观测不追加时间；单个 lane 复位后，用该 lane 第一帧有效观测填满五帧，不保留旧回合历史。原进程驻留暂停自然保留历史；显式冷恢复沿用原合同，重新开始物理回合及观测历史。

V1–V9 的 35D 检查点不能初始化或恢复成 V10，不复制权重、不补零或重复输入冒充迁移。训练、只读评测和 ONNX 导出按 profile 检查输入维度。V10 ONNX 输入为已经预处理并堆叠的 175D 张量，部署端须按相同 20 ms 时钟、帧顺序和复位填充规则构造历史。导出合同记录这些规则；不自动修改实车 RMCS。

DirectRLEnv 在 done/reward 后先复位完成的环境，再计算返回观测；历史清除与首帧填充遵循该顺序。[Isaac Lab Direct 工作流说明](https://isaac-sim.github.io/IsaacLab/main/source/migration/migrating_from_isaacgymenvs.html)

## TensorBoard 与独立检查

原训练 event 中新增 `Motion/<stand|forward|reverse>/<low|mid|high>/*`。高度分组为 `<0.27 m`、`[0.27,0.37) m`、`>=0.37 m`，按高度命令划分；方向按当前有符号命令划分。记录项包含：

- `sample_envs`：当前有效 lane 数；零表示该组没有测量，不能算作零误差通过。
- `command_mean_m_s`、`actual_mean_m_s`、`signed_error_mean_m_s`、`error_abs_mean_m_s`、`wrong_direction_fraction`。
- `signed_error_sum_m_s`、`error_abs_sum_m_s`：跨 rollout/更新汇总时，以这些分子除以 `sample_envs` 的同窗口和或均值，得到按样本数正确加权的误差，避免空组/变动人数造成抵消。
- `wheel_target_proxy_mean_m_s`、`wheel_speed_proxy_mean_m_s`：轮速目标和轮速测量的有符号折算，用于区分策略目标偏差和执行器跟踪偏差。它们是诊断代理，不能替代车体速度或直接等同于打滑。

上述训练诊断在自动复位之前采样，排除出生宽限、专用请求/下台阶窗口与数值安全复位样本。奖励支付项继续由原 RSL-RL logger 写入同一训练 event。

只读 `motion` 套件包含 39 格：高度 0.23/0.305/0.42 m × 指令 0、±0.05、±0.1、±0.25、±0.5、±1、±2.7 m/s。每格固定指令运行 10 s，并分别报告实际速度、有符号偏差、MAE、反向运动占比、驻停漂移、姿态及失败；默认 nominal 和 requested strength=1 分开测试。动作转换、变高、自旋、跳跃及地形保持原回归/retention 入口，39 格平移套件不能代替完整长期验收清单。

```sh
python scripts/train_wheelbipe_port.py --mode preflight \
  --training-profile foundation-jump-v10 --iterations 20000 \
  --num-envs 64 --steps 150 --physics-hz 200 --headless \
  --output .codex/report/<run>/preflight

python scripts/evaluate_wheelbipe_scenarios.py --suite motion \
  --training-profile foundation-jump-v10 --checkpoint <V10-checkpoint> \
  --output .codex/report/<run>/motion
```

正式训练先提交、冻结源码并使用 `trainctl wheelbipe` 管理；本版本的实现或验证不自动启动正式训练，也不热改既有运行。`scripts/watch_wheelbipe_retention.py --training-profile foundation-jump-v10` 支持相同 ABI 的独立检查点回归，监测与 TensorBoard 不承担训练生命周期。
