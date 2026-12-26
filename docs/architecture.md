# `wheelleg` 仓库架构说明

本仓库以 `src/wheelleg/` 作为统一主包、以 `configs/` 作为声明式配置中心，面向轮腿机器人闭链机构仿真、Real2Sim 动力学对齐、多任务强化学习训练与离线评测。历史 v5/v6/v40/chassis 遗留代码已通过 Git 标签 `archive/pre-v38-refactor` 归档，不再混入主线代码树。

## 1. 分层包结构

```text
src/wheelleg/
├── hardware/       # 硬件与机构层：v2.0.2 认证资产、CAD FK/重置/碰撞、DM/M3508 电机与气弹簧模型、编码器几何
├── sim/            # Real2Sim 与加速层：plant_config、randomization、actuator_dynamics、leg_feedback、EKF、轮端功率限制、MuJoCo 对齐、CUDA Graph
├── config/         # 声明式配置层：通用递归深合并加载器、课程预算缩放、PD/限位控制合同
├── curriculum/     # 课程调度层：validation（任务配额/校验）、task_schedule、jump_mastery、bump_mastery、terrain、spin_course、step_up
├── rewards/        # 奖励与观测器层：jump_objectives、jump_observer、active_jump、launch、terrain（step_down/bump_legacy/terrain_geometry）、bump_observer、cornering、stability、oscillation、body_ringing、roll_damping、roll_gain_reg、wheel_stillness、motion
├── env/            # Isaac Lab 环境层：cfg、port_env、mixed_env、terrain_mixin、ball_field（唯一接触 Isaac Lab / PhysX API 的边界）
├── rl/             # RL 适配层：rsl_compat（RSL-RL 2.3.3 适配）、smoothness_ppo、advantage、jump_exploration、recovery_rollout
├── eval/           # 离线评测层：scenarios（场景网格与记录器）、trial_assessment、diagnostics
└── trainctl/       # 训练生命周期控制：协作暂停、磁盘保存退出、冷恢复（durable_checkpoint / managed_training / shared 协议）
```

## 2. 单向依赖原则

```text
hardware  ──►  sim  ──►  config  ──►  curriculum / rewards  ──►  env  ──►  scripts
                                              │                             ▲
                                              └──────────► rl / eval / trainctl
```

- **CPU 可测试边界**：除 `wheelleg.env.*` 外，其余 8 个子包均不依赖 `isaacsim` / `isaaclab`，可在纯 CPU PyTorch 环境下直接执行快速单元测试与数值回归。
- **上游环境隔离**：`third_party/wheelbipe/` 保留上游 `WheelbipeV14Env` 与 `provenance.json` SHA-256 校验，仅通过 `wheelleg.hardware.model.expose_source()` 在运行入口注入路径。
- **硬件资产校验**：`wheelleg.hardware.full_robot_v202` 绑定 `model/wheel_leg_v2.0.2/friction_v1/isaac/` 的 `manifest.json` 与 `build_receipt.json`，防止模型参数静默漂移。

## 3. 声明式配置体系

- 基线配置位于 `configs/profiles/v37_baseline.json`，实车标定参数位于 `configs/real2sim/v37_plant.json`。
- `wheelleg.config.loader` 自动发现 `configs/profiles/*.json`（同时支持显式传入 JSON 路径与兼容别名 `foundation-jump-v37`）。
- 后续版本迭代只需新增包含 `"base_profile": "v37_baseline"` 与嵌套增量覆盖字段的 JSON 文件，加载器自动完成递归深合并、循环继承检测、`course_updates` 线性里程碑缩放与全量课程校验。

## 4. 训练与监控契约

- 所有训练入口遵循单进程 RSL-RL 2.3.3 + `trainctl` 协作暂停与磁盘冷恢复契约（见 [TRAINCTL.md](TRAINCTL.md)）。
- 训练过程与评测指标统一写入 TensorBoard event，不维护第二套曲线数据源。
- 每次提交均由 `.github/workflows/tests.yml`（全量 `wheelleg` CPU 测试 + 语法/导入检查）与 `.github/workflows/repository-hygiene.yml` 强制门禁。
