# isaac_wheeled_rl_train

轮腿机器人强化学习训练、Real2Sim 闭链动力学建模与离线评测仓库（`wheelleg` 架构）。

源码、声明式训练配置、正式合同、认证机械模型与长期系统说明进入 Git；AI 报告、训练日志、检查点与导出包保存在本地 `.codex/`、`.opencode/` 或 `.gemini/` 目录。详细规则见 [仓库文件归属](docs/REPOSITORY_LAYOUT.md) 与 [协作约定](AGENTS.md)。

## 目录结构

| 目录 | 职责 |
|---|---|
| `src/wheelleg/` | 主力分层代码包（`hardware` / `sim` / `config` / `curriculum` / `rewards` / `env` / `rl` / `eval` / `trainctl`） |
| `configs/` | 声明式训练配置（`configs/profiles/v37_baseline.json`）与实车标定配置（`configs/real2sim/v37_plant.json`） |
| `contracts/` | 正式验收口径与域随机化合同（如 `wheel_leg_acceptance_requirements_v2.json`） |
| `scripts/` | 训练、预检、评测、ONNX 导出、RMCS 头文件生成、`trainctl` 安装与仓库卫生检查入口 |
| `tests/` | 纯 CPU 可执行的配置等价性、动力学、课程、奖励、评测与 `trainctl` 回归测试 |
| `model/` | 经 SHA-256 认证的 `wheel_leg_v2.0.2/friction_v1/isaac` 资产及实车辨识参数 |
| `third_party/wheelbipe/` | 经 `provenance.json` 校验的上游 `WheelbipeV14Env` 基准环境 |
| `docs/` | 架构说明、环境搭建、`trainctl` 手册与长期能力验收文档 |

架构细节与模块依赖方向见 [docs/architecture.md](docs/architecture.md)。

## 快速开始

### 1. 纯 CPU 验证（无需 GPU / Isaac Sim）

依赖矩阵见 [docs/server_setup.md](docs/server_setup.md)（Python 3.11、Torch `2.7.0`、`rsl-rl-lib==2.3.3`）。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src:$PWD/tests" python -m pytest tests -q
python scripts/check_repository_hygiene.py
```

### 2. 训练与托管控制（Isaac Sim 5.1 + Isaac Lab）

训练入口默认加载声明式基线配置 `v37_baseline`（兼容别名 `foundation-jump-v37`），也支持直接传入 `configs/profiles/*.json` 路径：

```bash
# 零 PPO 原生预检
python scripts/train_wheelbipe_port.py \
  --mode preflight --training-profile v37_baseline \
  --num-envs 64 --steps 200 --output .gemini/artifacts/preflight_check

# 通过 trainctl wheelbipe 托管训练（支持保存退出与冷恢复，详见 docs/TRAINCTL.md）
python scripts/install_trainctl.py
trainctl wheelbipe init <session_dir> --source <frozen_source> --python <isaac_python> -- \
  --task flat --training-profile v37_baseline --num-envs 4096 --iterations 25000 --seed 107
```

### 3. 新增版本配置（无需改动加载器代码）

在 `configs/profiles/` 下新增 JSON 文件并声明 `"base_profile": "v37_baseline"` 与嵌套增量覆盖项即可，加载器会自动执行递归深合并、课程预算缩放与结构校验。

## 关键文档

- [docs/architecture.md](docs/architecture.md)：`src/wheelleg/` 分层架构与单向依赖边界
- [docs/REPOSITORY_LAYOUT.md](docs/REPOSITORY_LAYOUT.md)：仓库文件归属与 Git 卫生检查
- [docs/server_setup.md](docs/server_setup.md)：Python / Torch / RSL-RL / Isaac 环境矩阵
- [docs/TRAINCTL.md](docs/TRAINCTL.md)：协作暂停、磁盘保存退出与冷恢复手册
- [docs/WHEEL_LEG_ACCEPTANCE.md](docs/WHEEL_LEG_ACCEPTANCE.md)：轮腿长期能力验收清单
- [docs/RMCS_JUMP_POLICY_HEADER.md](docs/RMCS_JUMP_POLICY_HEADER.md)：RMCS 部署头文件与导出合同
- [docs/WHEELBIPE_BUMP_V37.md](docs/WHEELBIPE_BUMP_V37.md)：V37 过坎掌握课程与轮端抗抖动说明
