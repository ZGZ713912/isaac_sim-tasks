# V100 深度自动跳台阶

V100 的视觉触发器以 `foundation-jump-v24` 的 `model_19999.pt` 执行跳跃。原 175 维 actor 观测和六轴动作接口保持一致，物理和反馈为 200 Hz，策略推理为 50 Hz。自动触发器只通过现有请求位、计时、目标顶点和前进速度命令与 V24 交互。相机和触发器由 V100 专用入口启动。

## 触发器输入和输出

前下缘相机采用 [V100 相机安装合同](WHEELBIPE_V100_DEPTH.md)。Isaac Sim 回放根据每个连杆的当前姿态使用原始 CAD 网格计算遮挡。可视化采集 848 × 480 整帧。批量数据采集使用相同标定下的 48 × 28 像素中心，名义采样 90 Hz，模拟时刻取后一个 200 Hz 物理边界。训练和推理使用三个最近采样点阵，每个包含距离、有效掩码、前向坐标和估计的离支撑面高度。距离采用 7–50 cm 径向量程，像素测量加入均匀 ±2% 噪声。

小型 CNN 同时输入左右有符号轮速、腿编码器估算的支撑车高及其变化率、IMU 重力方向和三轴角速度、两侧轮心前伸量、左右支撑高度差、速度指令与深度帧龄。网络输出台阶置信度、前缘距离和当前请求概率。单次触发由前缘距离窗口、帧龄、有效点、姿态和速度共同约束。传输丢帧时沿用最近收到的深度，并按轮速和帧龄补偿前缘距离。帧龄达到 40 ms 或有效点不足时屏蔽请求。模拟器的台阶坐标和接触数据用于标签、对照和结果记录。

## 执行与评测

从 `dev/V100-depth-terrain` 工作树执行。`ISAAC_PY` 为已安装的 Isaac Sim 5.1 Python，`V24_ACTOR` 为原检查点，`V100_TRIGGER` 为监督训练得到的 `trigger.pt`。

```sh
scripts/evaluate_v100_auto_jump.sh --python "$ISAAC_PY" \
  --mode auto --checkpoint "$V24_ACTOR" --trigger "$V100_TRIGGER" \
  --physics-hz 200 --policy-hz 50 --speeds 1.0 --starts .88 \
  --seed 845 --depth-dropout .02 --gui --record --seconds 2.9 \
  --output .opencode/report/v100-auto-jump/demo
```

`--cases` 可传入含 `surface`、`speed`、`start_distance` 等字段的 JSON 工况数组。`oracle` 模式使用指定真值距离进行请求窗口扫描，`collect` 模式导出 V24 接近台阶时的带噪深度与本体观测，`auto` 模式由网络发出请求。`--record` 将 Isaac Sim 视口写成 `auto_jump.mp4`，图中暖色点较近、冷色点较远。回执记录实际请求、确认腾空、双轮越沿、非轮碰撞和双轮在踏面持续支撑的结果。

使用独立工况采集训练集和验证集。时机标签基于 [20 cm 台阶请求窗口](../contracts/wheelbipe_auto_jump_window_v100.json)，其中接近速度为 0.84–1.06 m/s，开始跳跃请求后通过 V24 的前进速度通道逐步给到 1.46 m/s。监督训练入口自动注册 `trainctl`，把损失、距离误差和分类指标写入 TensorBoard event。

```sh
"$ISAAC_PY" scripts/train_v100_jump_trigger.py \
  --train "$TRAIN_DATA" --validation "$VALID_DATA" \
  --window contracts/wheelbipe_auto_jump_window_v100.json \
  --epochs 70 --output .opencode/artifacts/v100-jump-trigger
```

当前验证场景是正向接近单级 20 cm 台阶。台面深度和宽度由测试工况定义，车头下缘镜头在标准站姿时主要观测立面。成功判据检查腾空、越沿净空、双轮在台面连续稳定支撑至少 0.25 s 和撞击事件。接近阶段的速度命令由测试用例给定。平地、下台阶、立墙、高台和矮凸起用来检验是否误发请求。`--domain` 选择 V24 的随机化预设，其中若干预设共用腿部摩擦和转动惯量抽样。
