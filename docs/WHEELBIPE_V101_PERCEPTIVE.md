# V101 感知一体化策略（去状态机、15 Hz / 1 ms ToF）

V101 基于 V100 架构评估（[架构评估与迭代计划](WHEELBIPE_V100_PERCEPTIVE_ARCHITECTURE.md)）实现，用一个端到端策略直接将地形感知映射到原六轴控制接口，覆盖平地、平地主动跳跃、上坡、下坡、下台阶、上台阶与禁跳停车，完全移除 V100 的前缘拟合状态机。

- 传感器合同：[wheelbipe_tof_v101.json](../contracts/wheelbipe_tof_v101.json)（8×8、15 Hz、1 ms 延迟、支持斜向上安装角 `--tof-pitch` 与自定义光心 `--tof-position`）
- 任务与 PPO 合同：[wheelbipe_perceptive_v101.json](../contracts/wheelbipe_perceptive_v101.json)

## 1. 传感器与记忆表示

- **异步 ToF 传输（`AsyncToFTransport`）**：在 200 Hz 物理步内按 15 Hz（或 CLI 指定的任意帧率）触发采样，按 1 ms（或 CLI 指定的任意延迟 + 抖动）精确交付，不要求传感器帧率等于 50 Hz 策略帧率。
- **安装角约定**：`pitch_down_deg` 为下俯角，**负值表示斜向上倾斜**，允许范围 `[-45°, 50°]`，合同默认 `-6°`，可通过 `--tof-pitch` 与 `--tof-position` 在命令行覆写。
- **解析光线求交（`AnalyticProfileRaycaster`）**：对共享地形库的 2D 剖面执行全向量化 PyTorch 光线求交，替代逐环境 Warp 三角网格，支持 1024–2048 并发环境。
- **确定性自车高程图（`EgocentricElevationMap`）**：无学习参数。每个 50 Hz 策略步按里程计（轮速 + 编码器 + IMU）执行整数栅格无扩散平移与旋转双线性加权，避免未知边界向内渗零；新帧到达时使用 `2×2` 亚像素足迹分布写入 `65 × 15 × 3` 栅格（覆盖车体前后 `[-0.40, 2.20] m`，接住斜向上 `-6°` ToF 在 `1.4–2.2 m` 处的下台阶/下坡落点），沿已测光线对穿过的陈旧浮空高程执行清除，并输出左右轮轨迹 `2 × 40 × 3` 剖面（`[-0.15, 1.80] m`）。
- **原始 8×8 ToF 空间位置与多尺度时序编码（`ToFSpatialEncoder` / `ToFHistoryTCNEncoder`）**：空间卷积引入可学习 `8×8` 光束角位置编码与逐列汇总（使顶行天空 `+inf` 与底行临渊悬空 `+inf` 可区分）；时间卷积采用多膨胀率（1/2/4）并保留最新交付帧直连，默认历史缓存 `24` 帧 @ `15 Hz`（约 `1.60 s`）。
- **记忆与快反射解耦（`CoordConv` + 残差 `GRU` 跳连）**：`MapAndProfileEncoder` 注入归一化体坐标 `(x, y)` 通道；所有循环策略输出 `[fused, gru_out]`，既保留即时本体平衡与最新视觉反应，又保留跨越腾空/盲区的隐状态记忆；`AuxiliaryHead.edge` 使用带符号高差（上坡/上台阶为正，下坡/下台阶为负）。

## 2. 可选架构（`--arch`）

| `--arch` | 感知输入 | 记忆机制 | 是否循环 PPO | 说明 |
|---|---|---|---|---|
| `dual_gru`（默认） | 自车高程图 + 轮轨迹剖面 + 近 8 帧原始 8×8 ToF（约 `0.53 s`） | 扩展高程图（最长 `4.5 s`） + TCN + Miki 门控 + 残差 `GRU(128)` | 是 | 推荐主线：兼具远处未量化斜向上 ToF 与车下长时记忆 |
| `map_gru` | 自车高程图 + 轮轨迹剖面 | 扩展栅格 + Miki 门控 + 残差 `GRU(128)` | 是 | 纯高程图记忆对照组 |
| `map_mlp` | 自车高程图 + 轮轨迹剖面 | 扩展栅格 + 10 步本体 TCN | 否 | 简单稳健对照组（Plan B） |
| `history_tcn` | 24 帧 @ 15 Hz（约 `1.60 s`）配准 ToF 历史 | 长历史帧 + 2D 光束位置编码 + 多膨胀 TCN | 否 | 纯前馈多帧历史记忆方案 |
| `frames_gru` | 最新 1 帧配准 ToF | 残差 `GRU(128)` 隐状态 | 是 | 无显式建图消融组（Plan D） |

所有架构共享：
- **本体独立归一化**：仅对本体历史切片做在线归一化，保留高程图与 ToF 坐标的真实物理量纲；
- **非对称 Critic 与辅助监督**：真实地形（无噪左右轮剖面、体速度、前缘距离/高差、双轮接触）只进入 Critic 与辅助损失，不进入 Actor；
- **数值与探索护栏**：`log_std` 钳制在 `[0.05, 0.80]`，熵系数线性衰减，`NumericalSafetyGuard` 拦截并重置仿真数值爆炸环境。
- **V100 节点复盘专项修复**：
  - **禁止原地打转绕障刷分（`corridor_motion_factors` + `yaw_rate_excess`）**：V100 中机体系 `tracking` 与只看 `heading_w` 的偏航奖励使策略以 `3.8–5.6 rad/s` 原地转圈、世界前向速度 `≈ 0 m/s` 刷满 `tracking`/`posture`；V101 对非 `FLAT` 走廊赛道以 `cos(heading)` 门控 `tracking`/`posture`，同时联合约束 `heading_w` 与期望回正角速度 `wz`，并对超额自旋施加 `yaw_rate_excess` 负惩罚。
  - **高度观测同系对齐与低趴防护**：V100 未约束站立高度导致前期长时间蹲伏擦地（`L_link2` 碰撞触发率 1.0、`base_z ≈ 0.23 m`）并阻塞 ToF 有效帧率；V101 使用同源 `env_origins` 局部系相对高度惩罚 `height_tracking`。
  - **每轮次自适应 KL 调速**：修复单轮内 `4×4=16` 次连续缩放导致学习率在第 0–40 轮剧烈震荡并锁死在 `1e-5` 的问题，改为每 PPO 轮次汇总均值 KL 后调整一次学习率，并限制在 `[3e-5, 1e-3]`。

## 3. 命令与跳跃协议（无状态机）

7 维控制模式槽仅传递操作者意图：

- 槽 0：`~jump_permit`（常规行驶）
- 槽 1：`jump_permit`（显式允许跳台阶或主动跳跃；为 0 时遇到高于 `rollable_step_limit_m` 的台阶需安全刹车停在前缘前）
- 槽 2：`flat_jump_active`（平地主动跳跃请求，为跳台阶提供从 0 开始的跳跃先验）
- 槽 3：`flat_jump_apex`（平地跳跃目标高度）
- 槽 4–6：保留为 0

## 4. 启动示例

所有训练入口自动接入 `trainctl`（进程名 `V101-<arch>`），并输出分地形成功率、课程等级与 `Aux/*` 重建误差到 TensorBoard。

```sh
# 1. 原生预检（不注册 learner）
scripts/train_v101_perceptive.sh --python "$ISAAC_PY" --mode preflight \
  --arch dual_gru --num-envs 12 --steps 45 --physics-hz 200 --policy-hz 50 --seed 101 \
  --output .opencode/report/v101/preflight

# 2. 训练（可按 --arch、--sensor-stage、--tof-pitch、--tof-history-frames 切换实验）
scripts/train_v101_perceptive.sh --python "$ISAAC_PY" --mode train \
  --arch dual_gru --sensor-stage rate15 --tof-pitch -6.0 \
  --num-envs 1024 --iterations 8000 --physics-hz 200 --policy-hz 50 --seed 101 \
  --output .opencode/artifacts/v101/dual_gru_rate15

# 3. 盲走消融评测（验证感知确实作用于动作）
scripts/train_v101_perceptive.sh --python "$ISAAC_PY" --mode evaluate \
  --arch dual_gru --checkpoint "$MODEL" --blind \
  --num-envs 60 --steps 350 --physics-hz 200 --policy-hz 50 --seed 611 \
  --output .opencode/report/v101/eval_blind
```
