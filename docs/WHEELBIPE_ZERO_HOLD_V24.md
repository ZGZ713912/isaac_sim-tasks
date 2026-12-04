# V24 零速追踪与按任务优势归一化

使用 `--training-profile foundation-jump-v24 --task flat` 选择从 V23 派生的训练合同。`stand` 和 `height` 车道仅在平移和转向指令均为零且满足原追踪奖励资格时，将纵向速度追踪的高斯宽度从 0.20 m/s 收窄到 0.05 m/s。正负速度误差同等计分。奖励权重与观测动作接口沿用 V23。

RSL-RL 2.3.3 先按原算法计算 GAE 和 critic 的回报目标。actor 的优势按固定任务车道在整个 rollout 内减组均值，再除以 `max(组标准差, 0.001)`，PPO 随后使用原 mini-batch 采样与更新流程。`TaskAdvantage/<task>/raw_mean` 和 `raw_std` 记录归一化前的优势，`MixedRollout/<task>/advantage_rms` 记录实际用于 PPO 的优势 RMS。评测任务表现使用固定工况回放。

完整课程默认 20,000 更新。短训对照可以给 V23 和 V24 同时传 `--course-updates N --iterations N`，成比例移动扩档、自旋与跳跃课程里程碑。两组均从新 actor、critic 和空 Adam 开始，并使用相同的种子、执行器、域随机化、环境数、200 Hz 物理和 50 Hz 策略。用相同场景回放匹配更新数的检查点，分别记录三高度站立漂移、平移与转向跟踪、变高、跳跃和落地。

训练使用 [trainctl](TRAINCTL.md)。可用 `scripts/evaluate_wheelbipe_scenarios.py --training-profile foundation-jump-v24` 做固定工况回放，缩放课程时同时指定 `--course-update N --course-updates N`。完整验收要求见 [轮腿策略长期验收要求](WHEEL_LEG_ACCEPTANCE.md)。
