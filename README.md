# Wheelleg · 轮腿机器人强化学习

基于 Isaac Lab Direct 工作流和 RSL-RL PPO，训练闭链轮腿机器人完成站立、变高、运动、跳跃和地形跨越。当前默认配置为 **V37**。三版主线都使用 200 Hz 物理与反馈控制、50 Hz 策略、5 帧观测历史和 6 维动作。

| 训练配置 | 主要差异 | 实车标定 |
| --- | --- | --- |
| [v35](configs/profiles/v35_baseline.json) | 变高度跳跃、低位起身、主动悬挂 | [V35](configs/real2sim/v35_plant.json) |
| [v36](configs/profiles/v36_baseline.json) | 轮端抗抖、起跳阶段增益、主动跳跃课程 | [V36/V37 共用](configs/real2sim/v37_plant.json) |
| [v37](configs/profiles/v37_baseline.json) | 小坎课程、动态限功、世界系云台扰动 | 同 V36 |

## 本地验证

使用 Python 3.11。在新的 CPU 测试环境中执行以下命令。已有 Isaac 环境请先看[环境搭建](docs/server_setup.md)，保留其 CUDA 版 Torch。

```bash
python -m pip install 'torch==2.7.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
python scripts/list_profiles.py --num-envs 64
CUDA_VISIBLE_DEVICES="" python -m pytest -q
```

## 原生预检与训练

在已配置的 Isaac Sim 5.1 环境中，从仓库根目录执行。输出目录必须尚不存在。预检会检查模型、任务配额、观测维度和仿真状态，不更新策略。

```bash
python scripts/train.py --mode preflight --training-profile v37 \
  --num-envs 64 --steps 200 --output runs/v37-preflight
```

确认 `runs/v37-preflight/receipt.json` 的状态为 `preflight_complete` 后，可启动独立训练。默认读取配置的 25,000 次更新。如需保存退出和冷恢复，从一开始就使用 [trainctl 托管](docs/TRAINCTL.md)。

```bash
python scripts/train.py --training-profile v37 --num-envs 4096 --seed 107 --output runs/v37-seed107
```

`--training-profile` 接受短名、`v37_baseline`、`foundation-jump-v37` 或 JSON 路径。原入口 `scripts/train_wheelbipe_port.py` 保留兼容。缩放课程用 `--course-updates`，同时指定的 `--iterations` 必须与之相等。三版都用 `--task flat`，小坎和下阶在混合课程内分配。

## 评估与导出

从训练回执的 `latest_checkpoint` 取实际文件名。以下示例使用默认 V37 课程，评测单个小坎场景，适合检查接线。完整评测去掉 `--max-cells`，并按[验收要求](docs/WHEEL_LEG_ACCEPTANCE.md)分别报告未测项目。

```bash
checkpoint=$(python -c 'import json; print(json.load(open("runs/v37-seed107/receipt.json"))["latest_checkpoint"])')
python scripts/evaluate_wheelbipe_scenarios.py --suite bump --training-profile v37 \
  --max-cells 1 --checkpoint "$checkpoint" --output outputs/v37-bump
python scripts/export_wheelbipe_port_onnx.py --checkpoint "$checkpoint" --output outputs/v37-onnx
```

ONNX 依赖见[环境搭建](docs/server_setup.md)。实车接入另查 [RMCS 头文件与导出合同](docs/RMCS_JUMP_POLICY_HEADER.md)。训练结束、数值一致和实车验收分别记录。

## 继续开发

[架构与扩展](docs/architecture.md) 说明配置继承、训练模块、深度感知与自起实验的接入位置。[协作约定](AGENTS.md) 列出日常检查。第三方来源与许可保留在 `third_party/`、`docs/third_party/` 和 [SCUT 许可](docs/SCUT_LICENSE.txt)。
