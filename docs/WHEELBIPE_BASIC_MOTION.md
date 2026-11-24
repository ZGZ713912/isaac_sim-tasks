# 平地基础运动

`basic-motion-v17` 从 V14 的实车辨识、基本运控和修正门控 CAPS 建立。课程有 10,000 次 PPO 更新，400 Hz 物理、200 Hz 反馈、50 Hz 策略和 24 步 rollout。进度按已完成的更新计数。初始策略、价值网络和 Adam 从零开始。

| 场景 | 环境占比 | 指令 |
| --- | ---: | --- |
| 站立 | 22% | 保持 12 秒，覆盖 0.23、0.305、0.42 m 和连续高度 |
| 前进、后退 | 各 17% | 两个方向独立配额，速度逐步扩至 0.055–2.7 m/s，各高度采样 |
| 变高 | 16% | 站立、前进和后退时连续变高 |
| 弧线 | 12% | 前进左转、前进右转、后退左转、后退右转。根据有符号的横向加速度给内倾和双轮承重参考 |
| 加速、制动 | 4% | 双向高速交替回零 |
| 原地自旋 | 12% | 两个方向。100 rpm 覆盖全高度、120 rpm 使用 ≤0.30 m、180 rpm 使用 ≤0.26 m。另外包含一组自旋中变高 |

100、120、180 rpm 的指令上限分别从第 2,400、4,000、6,000 次更新生效。自旋指令以 8 rad/s² 渐进，变高指令以 0.20 m/s 限速。固定车体高度与对应的最大指令以 `contracts/wheelbipe_basic_motion_v17.json` 为准。跳跃、台阶、斜坡、小球和倒地自起由其他训练课程负责。

稳态站立和直行使用 V14 车身振铃与既有腿轮带通及轮目标饱和代价。高度或速度指令改变后先经过命令稳定时间，弧线、专门的变高、自旋和制动保持振铃测量。CAPS 继续在 PPO 损失中约束轮速目标换算为同一前进方向后的平均值，采样由修正版的跟踪门控决定。静止和原地自旋使用世界系 XY 位置漂移代价，零偏航指令时约束航向漂移。平地 roll 目标为 0°，弧线按可达的内倾参考计算 roll 和左右腿长度目标。

`basic-motion-v18` 通过 `contracts/wheelbipe_basic_motion_v18.json` 继承整套平地课程，将高度误差的平方代价从 `-(10e_h)^2` 调整为 `-3(10e_h)^2`。`e_h` 以米计，表达式是时间缩放前的每秒奖励。10 cm 高度误差的该项代价由每秒 1 增至 3，接近指令时仍有原来的窄幅指数追踪项。用 `--training-profile basic-motion-v18` 启动该合同，从零训练。

`basic-motion-v19` 恢复 V17 的全局高度权重，通过 `contracts/wheelbipe_basic_motion_v19.json` 增加低姿高度奖励。第 2,000 至 3,500 次更新逐步加到每秒最多 1.5，0.23 m 指令取全权重，到 0.28 m 线性减至零。高度跟踪的指数项以 0.06 m 为误差宽度，乘现有的水平速度和 yaw 跟踪核。在训练的基础动作已具备后，增加跟住指令同时降高的收益。使用 `--training-profile basic-motion-v19` 从零启动，TensorBoard `Episode/Reward/low_stance_height_tracking` 记录实际贡献。

仿真解锁 CAD 云台 yaw 轴，pitch 保持固定。独立力矩伺服保持每次回合开始时云台连杆的世界航向，使用轮腿 RMCS V14 的航向和角速度 P 环参数，带实际 CAD 质量与反作用。该模型采用名义伺服参数。底盘 actor 仍使用五帧 35 维历史和六维动作，云台状态、世界位置、接触力只用于伺服、奖励和诊断。RMCS V14 的既有底盘 yaw 指令上限为约 100 rpm，120/180 rpm 是本课程仿真目标。

轮腿控制台保留原进程的暂停与继续。正式训练用冻结源和以下参数注册；实际会话名、解释器和目录按运行主机指定。

```bash
trainctl wheelbipe init SESSION --source FROZEN_SOURCE --python ISAAC_PYTHON \
  --name V17-basic-motion -- --training-profile basic-motion-v17 --physics-hz 400 \
  --policy-hz 50 --solver-type tgs --solver-position-iterations 12 --solver-velocity-iterations 6 \
  --num-envs 4096 --iterations 10000 --save-interval 500 --seed 214 --device cuda:0
trainctl wheelbipe start SESSION
```

TensorBoard 的 `BasicMotion/` 记录按任务的速度、高度和角速度误差、roll、XY 漂移和振铃奖励覆盖，自旋按方向记录底盘实速、云台世界系 yaw 误差和云台相对轴速度。用 `BodyRinging/` 和 `CAPS/` 检查振动和正则覆盖。行为验收采用固定指令的只读回放，按高度和运动方向读速度/高度误差、roll、接地载荷、漂移及 5.5–14 Hz 振幅。自旋同时读底盘实速和云台世界系航向，记录两方向的 80、100、120、180 rpm 命令与对应高度。闭链间隙使用训练求解器记录，并可用高精度求解器复核。完整项目能力的评判依照 [轮腿验收要求](WHEEL_LEG_ACCEPTANCE.md)。
