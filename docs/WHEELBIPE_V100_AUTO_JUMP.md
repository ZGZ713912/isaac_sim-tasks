# V100 ToF 自动跳台阶对照

冻结 V24 的触发器试验用于对照。[V100 ToF 融合运动策略](WHEELBIPE_V100_TOF_LOCOMOTION.md)说明了直接输出六轴动作的训练入口。

V100 的地形触发器通过现有请求位、计时、目标顶点和前进速度命令调用冻结的 `foundation-jump-v24`。原检查点为 `model_19999.pt`，actor 仍接收 175 维观测并输出六轴动作。物理与反馈为 200 Hz，策略推理为 50 Hz。

## 触发器输入和输出

车头下缘 ToF 为 8 × 8 分区，水平和竖直视场均为 45°，径向量程 0.015–2 m。每区用一条中心射线和实时关节姿态下的原始 CAD 网格计算遮挡。矩形投影的对角视场约 60.7°，设备标称的 65° 单独记录。测距误差模型为均匀 ±1.5 cm，标准差约 0.87 cm。仿真入口默认下俯 12°。[ToF 参数合同](../contracts/wheelbipe_tof_v100.json)

采样为 50 Hz，帧在 15 个策略周期后交付，固定延迟为 300 ms。用采样时刻和当前时刻的轮速、腿编码器几何与 IMU 数据估算相对姿态，将收到的最近三帧点阵配准到当前车头坐标。网络同时接收左右轮速、估算车高及变化率、重力方向和角速度等本体数据，输出台阶置信度、当前前缘距离和台阶高度。触发由标定的距离窗口、有效点、姿态和速度共同约束。额外帧龄达到 40 ms 时屏蔽请求。仿真真值用于标签、真值对照和记录。

## 执行与评测

从 `dev/V100-depth-terrain` 工作树执行。`ISAAC_PY` 为已安装的 Isaac Sim 5.1 Python，`V24_ACTOR` 为原检查点，`V100_TRIGGER` 为监督训练得到的 `trigger.pt`。

```sh
scripts/evaluate_v100_auto_jump.sh --python "$ISAAC_PY" \
  --output .opencode/report/v100-auto-jump/demo \
  --mode auto --sensor tof --tof-pitch 12 --checkpoint "$V24_ACTOR" --trigger "$V100_TRIGGER" \
  --physics-hz 200 --policy-hz 50 --speeds 1.8 --starts 1.85 \
  --rises .20 --seed 173 --sensor-dropout .02 --gui --record --seconds 3.5
```

`--rise-range .15 .24` 按种子对每个场景独立抽样台阶高度，`--rises` 可固定试验高度。`--cases` 可传入 JSON 工况数组。`oracle` 用真值距离扫描请求时机，`--oracle-sensor` 同时记录测距送达情况。`collect` 导出训练数据，`auto` 加载相应传感器和安装角的网络权重。`--record` 将视口写成 `auto_jump.mp4`，彩色点对应已到达的测距，暖色近、冷色远。历史相机和历史权重可用 `--sensor depth` 回放。[历史深度相机预览](WHEELBIPE_V100_DEPTH.md)

使用独立工况采集训练集和验证集。监督训练入口自动注册 `trainctl`，将损失、前缘距离误差、高度误差和分类指标写入 TensorBoard event。ToF 请求窗口来自冻结 V24 的单独试验，只启用合同所列的速度段。[ToF 请求窗口](../contracts/wheelbipe_tof_window_v100.json)

```sh
"$ISAAC_PY" scripts/train_v100_jump_trigger.py \
  --sensor tof --tof-pitch 12 \
  --train "$TRAIN_DATA" --validation "$VALID_DATA" \
  --window contracts/wheelbipe_tof_window_v100.json \
  --epochs 70 --output .opencode/artifacts/v100-jump-trigger
```

测试目标为 15–24 cm 单级台阶和 0.3–2.7 m/s 前进指令。逐轮记录首次承重触地的位置，要求轮胎外缘距台面各边至少 6 cm，并在同一余量内保持双轮稳定支撑至少 0.25 s。回执同时记录越沿净空、碰撞和实际速度。平地、下台阶、立墙、高台和矮凸起作为误触发对照。`--domain` 选择 V24 随机化预设。[落台验收合同](../contracts/wheelbipe_auto_jump_landing_v100.json)
