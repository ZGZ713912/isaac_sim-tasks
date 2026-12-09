# Wheelbipe 与 RMCS 的观测合同

V8/V10 部署保留 actor 图与权重。观测合同必须记录进入网络前的确定性缩放；
`normalization=none` 仅表示没有模型级均值/方差归一化，不能省略逐分量 scale。

35D 单帧按以下顺序拼接，所有值进入 ONNX 前转换为 float32：

| 项目 | 宽度 | 尺度 |
|---|---:|---|
| command | 3 | 1 |
| height | 1 | 5 |
| gyro | 3 | 0.5 |
| gravity | 3 | 1 |
| position | 6 | 1 |
| velocity | 6 | 0.1 |
| previous_action | 6 | 1 |
| auxiliary | 7 | `[1,1,1,1,1,5,1]` |

位置、速度和前一动作的轴序适配由 RMCS YAML 的 select 明确给出。auxiliary 为
`[normal,stair,slope,recover,jump,apex,elapsed]`；外部 apex=0.46 m 对应网络输入 2.30。
不改变外部物理量单位，不整体缩放 auxiliary，不在历史拼接后重复应用 scale。

V8 单帧 35D，V10 五帧 175D。RMCS bridge 按 oldest-first 拼接，V10 部署 ONNX 内部
只翻转一次，转换成训练 actor 的 newest-first。交接保留 20 ms 时钟，独立 epoch
清除旧结果，首个有效帧重新填满历史。训练回放、原生 RMCS 软件闭环和实车分别验证。

`motion.observation_contract()` 声明每帧 scales。导出工具要求 RMCS 部署合同声明同一
数组，将其写入 `rmcs_observation_scales` metadata。RMCS YAML 和 ONNX metadata 必须
同时匹配；bridge 启动与 `tool/check_policy.py` 均逐项核对。

`contracts/wheelbipe_rmcs_v8_observation_v2.json` 与
`contracts/wheelbipe_rmcs_v10_observation_v2.json` 固定修正后的部署合同，原训练合同及
历史导出保留。新增模型以独立文件和 deployment receipt 安装，不覆盖旧模型。
模型图不变不代表整个部署合同不变，配置必须绑定新合同 SHA。

RMCS 的请求期间前后速度按 ±1 m/s 和 2 m/s² 变化率约束实时更新，yaw 保持零。
这种命令变化独立于训练奖励，仍需用现有策略做闭环行为回归。

管道回放中执行器为 1000 Hz、反馈 PD 和 Isaac 物理为 200 Hz、策略为 50 Hz，
三种频率分别记录。正式训练仍遵循 trainctl 与版本合同要求；输入修复不启动 PPO。
