# Wheelbipe V20 轮腿完整课程

`foundation-jump-v20` 基于 V16 的完整混合课程。13 个固定泳道共有站立、前进、后退、变高、弧线、加速制动、自旋、主动跳、落地、上台阶、坡面、下台阶和减速带。主动跳包含静止、前进和后退起跳。上台阶泳道保留平地自起、台面收膝与回髋及 15–27 cm 完整上阶练习。小球泳道、场景刚体、奖励和课程推进已从 V20 删除。

腿传动按刚性 1:1 建模。随机化后的腿电机附加惯量写入 PhysX 四个主动腿关节，反馈由同一批关节位置和速度生成。V20 使用原生 PPO，移除空间和时间 CAPS。关节电机的软件力矩上限为 ±40 N·m，轮端为 ±4.5 N·m。

Real2Sim 继续使用双轮 15.62 减速比、方向相关滚动损失、有效惯量、一次聚合延迟和 C620 速度量化。四个 DM 电机使用 v3.2 单轴摩擦、附加惯量、反馈滤波、量化、采样年龄和执行延迟。实测气簧力曲线及跳跃收腿时的模型补偿由原合同提供。辨识文件及哈希在 [V20 Real2Sim 合同](../contracts/wheelbipe_real2sim_v20.json)中记录。

环境以 200 Hz 积分并计算反馈 PD，策略为 50 Hz。TGS 使用 64 次位置迭代和 0 次速度迭代。Actor 读取五帧 35 维历史，critic 为 78 维，动作 6 维。两支网络分别使用 256、128、64 隐层。每次更新采样 24 个策略步，PPO 使用 5 个 epoch 和 4 个 mini-batch。台阶和自起的被动落稳段保留仿真与反馈时序，并从 PPO 样本与 GAE 中排除。

使用 Isaac Sim 5.1、Python 3.11、Torch 2.7.0+cu128 和 RSL-RL 2.3.3。正式会话从全新 actor、critic 和空 Adam 开始，固定上限为 20,000 次参数更新。同会话保存退出后可通过 trainctl 严格恢复学习状态及原预算。按验证后的 Git 提交冻结源码，再用运行主机上的 Isaac Python 登记并启动。

```bash
trainctl wheelbipe init SESSION --source FROZEN_SOURCE --python ISAAC_PYTHON \
  --name V20-rigid-full -- --training-profile foundation-jump-v20 --task flat \
  --physics-hz 200 --policy-hz 50 --num-envs 1024 --iterations 20000 \
  --solver-type tgs --solver-position-iterations 64 --solver-velocity-iterations 0 \
  --randomization-profile requested --randomization-strength 1 --save-interval 500 \
  --seed 214 --device cuda:0 --headless
trainctl wheelbipe start SESSION
trainctl wheelbipe watch SESSION
```

起始与后期可用同一入口的 `--mode preflight --preflight-course-update 0|20000` 检查原生分配、执行器读回、物理与反馈计数及被动段。该检查执行零次 PPO 更新。学习后的检查点使用 `scripts/evaluate_wheelbipe_scenarios.py --training-profile foundation-jump-v20` 进行固定场景评测。各场景的表现要按[长期验收要求](WHEEL_LEG_ACCEPTANCE.md)分别判定。
