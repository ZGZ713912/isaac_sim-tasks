# 环境搭建

推荐 Linux 和 Python 3.11。CPU 环境用于配置、算法和控制器回归，安装步骤见 [README](../README.md)。原生训练使用下面这组版本。训练入口会核对 Isaac Sim、Torch 和 RSL-RL。

| 组件 | 项目训练环境 |
| --- | --- |
| Isaac Sim | 5.1.x |
| Isaac Lab | 2.3.x，本机参考 2.3.2.post1 |
| PyTorch | 2.7.0+cu128 |
| rsl-rl-lib | 2.3.3 |

按照 [Isaac Lab 2.3 安装说明](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html) 准备模拟器和 Lab，在独立训练环境中核对版本。若模拟器环境已有其他项目使用，另建环境，避免原地替换其依赖。按 NVIDIA 提示先完成许可确认。

```bash
python - <<'PY'
from importlib.metadata import version
for name in ("isaacsim", "isaaclab", "isaaclab-rl", "torch", "rsl-rl-lib"):
    print(name, version(name))
import torch
print("CUDA", torch.cuda.is_available())
PY
python -m pip install -e . --no-deps
python scripts/list_profiles.py --num-envs 64
wheelleg-train --help
```

项目依赖仓库内的模型、标定与上游源码。开发和训练使用可编辑安装或完整源码快照。单独复制 Python 包会缺少这些文件。安装命令会在当前环境的 bin 目录注册 `wheelleg-train`、`trainctl` 和 `wheelbipe-trainctl`。

需要导出时安装 `python -m pip install -e '.[export]'`。在已配置服务器镜像上，`scripts/server_isaac_python.sh` 会读取 `WHEELED_ISAACSIM_ROOT` 和 `WHEELED_ISAAC_PYTHON`。普通虚拟环境可直接用其 Python。

预检按 [README](../README.md) 执行。排查 GPU 编译问题时可显式传 `--sampling-backend eager`。预检和正式训练各用新目录，保留回执里的版本、采样后端与有效课程。
