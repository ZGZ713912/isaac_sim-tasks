# Wheelbipe V8 键盘回放

`scripts/play_wheelbipe.sh` 在本机 Isaac Sim 中加载 V8 `model_*.pt`，只构造 actor 推理，不创建 PPO 或优化器。默认使用单机器人、名义随机化、50 Hz 策略、200 Hz 物理、TGS 64/32，以及 V8 的真实气簧和收腿补偿。

```bash
bash scripts/play_wheelbipe.sh --checkpoint /path/to/model_16500.pt
```

入口优先使用本机 `~/miniconda3/envs/isaaclab/bin/python`，随后由 `scripts/resolve_isaac_python.sh` 解析；可通过 `WHEELED_RL_PYTHON` 或 `--python` 显式指定。入口要求与训练一致的 Isaac Sim 5.1。V8 使用 35 维观测、6 维动作，不能加载 V10 的历史观测模型。

| 按键 | 功能 |
|---|---|
| W / S | 前进 / 后退，松开请求刹停 |
| A / D | 左转 / 右转 |
| Q / E | 左自旋 / 右自旋，默认 80 rpm 指令 |
| 空格 | 发出一次跳跃请求，进行中的请求不重复触发 |
| J | 切换平地跳 / 台阶跳，启动时默认平地跳 |
| T / G | 升高 / 降低普通高度指令 |
| X | 清除运动按键与待发跳跃请求；已发出的跳跃按原时钟完成 |
| P | 暂停 / 继续本机回放 |
| R | 重置机器人并清除跳跃时钟 |
| Esc | 关闭 |

点击视口获取键盘焦点。失去窗口焦点会清除运动按键。速度、转向和自旋分别通过 `--speed`、`--yaw-rate`、`--spin-rpm` 设置。

当前 play 按用户要求补偿静止后漂：未按 W/A/S/D 时，纵向速度指令立即设为 +0.4 m/s。Q/E 自旋、跳跃、松开驾驶键及 X 清除按键后同样使用该偏置；这是一条前进指令，不保证实际速度为零。按下任一 W/A/S/D 后恢复原有驾驶逻辑。暂停时不推进仿真。训练与策略参数不受影响。

场景中的静态碰撞台阶默认高 0.20 m、长 1.2 m、宽 2 m，近边位于初始位置前方 2 m。机器人朝 +X 出生，可在台阶侧面绕行。`--step-distance` 调整距离；`--fixed-camera` 禁用跟随相机。

平地跳使用默认 0.50 m 根坐标目标高度（`--jump-apex`），不是离地净空高度。台阶跳使用操作员明确声明的台阶高度，在原有观测的 stair 槽传入 0.20 m；高度准备轨迹复用训练的抬身、保持、下蹲、推起和飞行参考。`--step-jump` 可直接以台阶跳模式启动。

跳跃请求在按键时开始，不根据真实接触、距离或地形自动触发。接近台阶时应预留抬身准备与推进时间；也可以先在平地观察跳跃。真实地形和接触不会写入 actor 观测或推进命令状态机。策略本身能否完成跳上 20 cm 台阶需要实际观察，入口与场景接通不代表能力通过。

有界无窗口检查示例：

```bash
bash scripts/play_wheelbipe.sh --checkpoint /path/to/model.pt \
  --headless --steps 300 --smoke-jump-at 1
```

每次回放生成新的 `.opencode/report/wheelbipe_play/<时间>/`，包含模型 SHA-256、控制配置、状态检查回执和 TensorBoard event。事件记录命令、实际速度、角速度、高度、跳跃状态和闭链距离；不会在本机启动 TensorBoard 服务。
