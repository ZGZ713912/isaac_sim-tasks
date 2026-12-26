# 代码结构与实验扩展

本项目采用 [PyPA 的 src 布局](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/)，按 [Isaac Lab 外部项目模板](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/overview/own-project/template.html) 分离任务和启动脚本，也参考了 [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab) 的任务与训练入口组织。当前直接构造环境，保留本项目的闭链初始化、观测适配器和托管恢复协议。无需向 Isaac Lab 安装目录写入任务。

## 从入口跟踪一次训练

1. [scripts/train.py](../scripts/train.py) 优先加载当前快照的 `src`。安装后的 `wheelleg-train` 调用同一个 [training.launch](../src/wheelleg/training/launch.py)。
2. [training.arguments](../src/wheelleg/training/arguments.py) 解析配置，检查任务配额、更新预算、物理频率与控制参数。启动前可用 `scripts/list_profiles.py` 单独检查配置及标定。
3. [training.receipts](../src/wheelleg/training/receipts.py) 验证上游代码、记录环境和文件摘要。AppLauncher 启动后才导入 [Direct 任务](../src/wheelleg/tasks/direct/locomotion) 和原生仿真模块。
4. [training.native](../src/wheelleg/training/native.py) 构造配置并检查 PhysX 读回值。环境由 `cfg.py`、车辆适配器 `port_env.py`、混合任务 `mixed_env.py`、重置 `resets.py`、奖励接线 `rewards.py` 和地形模块组成。
5. [preflight](../src/wheelleg/training/preflight.py) 对原生采样进行零更新检查。[ppo](../src/wheelleg/training/ppo.py) 连接 RSL-RL、训练指标和保存边界。[evaluation](../src/wheelleg/training/evaluation.py) 用现有检查点执行冷启动命令诊断。场景矩阵另走 `scripts/evaluate_wheelbipe_scenarios.py`。

## 改动应放在哪里

| 改动 | 位置 |
| --- | --- |
| 模型、关节映射、气弹簧、执行器 | `model/` 与 `src/wheelleg/hardware/` |
| 反馈延迟、传感器观测、Real2Sim、功率限制 | `configs/real2sim/` 与 `src/wheelleg/sim/` |
| 配置解析、继承、控制参数校验 | `configs/profiles/` 与 `src/wheelleg/config/` |
| 任务调度、课程进度、奖励与观察器 | `src/wheelleg/curriculum/`、`src/wheelleg/rewards/` |
| PPO 适配、优势归一化和探索 | `src/wheelleg/rl/` |
| 场景矩阵、指标与诊断 | `src/wheelleg/eval/`、`scripts/diagnostics/` |
| 会话状态、检查点、暂停和恢复 | `src/wheelleg/trainctl/` |
| 机器可读验收标准和通用随机化 | `contracts/` |

`third_party/wheelbipe/` 和 `docs/third_party/wheelbipe/` 共同组成校验清单中的上游快照。移动其中的说明文件也会影响启动认证。模型、标定和上游代码按完整源码树分发。

## 基线与继承

基线来自以下分支头展开的训练配置。移除旧的继承标记，重定位标定路径后，[回归测试](../tests/training/test_entry.py) 对规范化 JSON 做全量摘要比对。它验证参数一致性，物理轨迹与训练成绩还需要独立实测。

| 名称 | 来源 | 继承关系 |
| --- | --- | --- |
| v35 | `dev/V35-height-invariant-jump` · `35a28dee` | 完整基线，使用该分支的 V34 标定 |
| v36 | `dev/V36-wheel-anti-jitter` · `692e0deb` | 继承 V35，共用后续 V37 的标定文件 |
| v37 | `dev/V37-bump-mastery` · `27515b34` | 继承 V36，整段替换云台模型，增加限功与小坎课程 |

例如，在 `configs/profiles/` 新建 `bump_study.json` 后用 `--training-profile bump_study` 选择。如下示例只改变小坎通过率阈值。

```json
{
  "base_profile": "v37",
  "bump": {"mastery": {"pass_fraction": 0.8}}
}
```

字典递归合并，列表整体替换。需要彻底替换不同结构的子模型时，在 `replace_sections` 列出父子配置都包含的顶层键，例如 V37 的 `gimbal_scan`。只改某阶段高度时，用 `phase_height_range_overrides` 按阶段名指定。配置名和仓库相对路径从源码根目录解析。

## 实验分支

深度台阶实验可从 `dev/v102-stair-perceptive` 对照传感器与策略输入，自起实验可从 `dev/self-righting-prone-support` 对照姿态采样和恢复条件。步态或自起若只改变主线课程，可复用调度器与奖励计算。若改变观测、动作、相机启动或重置生命周期，优先在 `tasks/direct/` 下建立独立任务并配套策略与评测。当前主线默认关闭相机，未合并这些实验的模型或权重。

旧分支的 `wheelleg.env.*` 导入迁移到 `wheelleg.tasks.direct.locomotion.*`。原几何构建、行为审计与延迟扫描移入 `scripts/diagnostics/`。依赖旧 35 维单帧策略、旧续训合同或已下线课程的工具可从 Git 历史查阅。
